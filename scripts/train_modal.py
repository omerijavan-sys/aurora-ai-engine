"""Stage 2 — QLoRA fine-tune Aurora AI on a Modal A10G and push merged weights to the Hub.

Everything heavy runs inside the Modal container: the base model, the dataset,
LoRA checkpoints (persisted on the `aurora-checkpoints` Modal Volume so a
timed-out run resumes), and the merged 16-bit safetensors, which go straight to
the Hugging Face Hub. Nothing is downloaded to the local machine.

Requires the Modal secret `aurora-secrets` containing HF_TOKEN.

Usage:
    modal run scripts/train_modal.py                       # train 2 epochs, merge, push
    modal run --detach scripts/train_modal.py              # keep running if your terminal closes
    modal run scripts/train_modal.py --max-steps 20        # smoke test
    modal run scripts/train_modal.py --push-only           # re-merge + push the saved adapter
"""

from __future__ import annotations

import os

import modal

try:  # local convenience only; python-dotenv is not installed in the Modal image
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

HF_USERNAME = os.environ.get("HF_USERNAME", "YOUR_HF_USERNAME")
BASE_MODEL = "unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit"
DATASET_REPO = os.environ.get("AURORA_DATASET_REPO", f"{HF_USERNAME}/aurora-coder-dataset")
MODEL_REPO = os.environ.get("AURORA_MODEL_REPO", f"{HF_USERNAME}/aurora-coder-7b")
MAX_SEQ_LENGTH = 4096

CHECKPOINT_DIR = "/checkpoints"
HF_CACHE_DIR = "/root/.cache/huggingface"
RUN_NAME = "aurora-coder-7b-qlora"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential")
    .uv_pip_install(
        "unsloth",
        "unsloth_zoo",
        "trl",
        "peft",
        "accelerate",
        "bitsandbytes",
        "datasets",
        "huggingface_hub[hf_transfer]",
        "hf_transfer",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": HF_CACHE_DIR,
            # Bake repo names in so the container sees the same values as the local CLI.
            "AURORA_DATASET_REPO": DATASET_REPO,
            "AURORA_MODEL_REPO": MODEL_REPO,
        }
    )
)

app = modal.App("aurora-train", image=image)

checkpoints_volume = modal.Volume.from_name("aurora-checkpoints", create_if_missing=True)
hf_cache_volume = modal.Volume.from_name("huggingface-cache", create_if_missing=True)


def _filter_kwargs(cls, kwargs: dict) -> dict:
    """Drop kwargs a library version doesn't accept (TRL renames args between releases)."""
    import inspect

    params = inspect.signature(cls.__init__).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        fields = getattr(cls, "__dataclass_fields__", None)
        if fields is None:
            return kwargs
        return {k: v for k, v in kwargs.items() if k in fields}
    return {k: v for k, v in kwargs.items() if k in params}


@app.function(
    gpu="A10G",
    timeout=7200,
    secrets=[modal.Secret.from_name("aurora-secrets")],
    volumes={CHECKPOINT_DIR: checkpoints_volume, HF_CACHE_DIR: hf_cache_volume},
)
def train(epochs: float = 2.0, max_steps: int = -1, push_only: bool = False, private: bool = False) -> str:
    # Unsloth must be imported before transformers/trl/peft to apply its patches.
    from unsloth import FastLanguageModel  # noqa: I001
    from unsloth.chat_templates import get_chat_template, train_on_responses_only

    import glob

    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    hf_token = os.environ["HF_TOKEN"]
    dataset_repo = os.environ["AURORA_DATASET_REPO"]
    model_repo = os.environ["AURORA_MODEL_REPO"]
    run_dir = f"{CHECKPOINT_DIR}/{RUN_NAME}"
    adapter_dir = f"{run_dir}/final-adapter"

    if push_only:
        print(f"Loading saved adapter from {adapter_dir}")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=adapter_dir,
            max_seq_length=MAX_SEQ_LENGTH,
            load_in_4bit=True,
            token=hf_token,
        )
    else:
        print(f"Loading base model {BASE_MODEL}")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=BASE_MODEL,
            max_seq_length=MAX_SEQ_LENGTH,
            load_in_4bit=True,
            dtype=None,  # auto: bf16 on A10G
            token=hf_token,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=16,
            lora_alpha=16,
            lora_dropout=0,
            bias="none",
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",  # attention
                "gate_proj", "up_proj", "down_proj",     # MLP
            ],
            use_gradient_checkpointing="unsloth",
            random_state=3407,
        )
        tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")

        print(f"Loading dataset {dataset_repo}")
        dataset = load_dataset(dataset_repo, token=hf_token)

        def render(batch):
            return {
                "text": [
                    tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                    for msgs in batch["messages"]
                ]
            }

        columns = dataset["train"].column_names
        train_ds = dataset["train"].map(render, batched=True, remove_columns=columns)
        eval_ds = dataset["test"].map(render, batched=True, remove_columns=columns)
        print(f"train={len(train_ds):,} eval={len(eval_ds):,}")

        config_kwargs = dict(
            output_dir=run_dir,
            dataset_text_field="text",
            max_seq_length=MAX_SEQ_LENGTH,  # older TRL
            max_length=MAX_SEQ_LENGTH,      # newer TRL
            packing=False,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            gradient_accumulation_steps=4,
            num_train_epochs=epochs,
            max_steps=max_steps,
            learning_rate=2e-4,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            weight_decay=0.01,
            optim="adamw_8bit",
            bf16=True,
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=200,
            save_strategy="steps",
            save_steps=100,
            save_total_limit=2,
            report_to="none",
            seed=3407,
        )
        args = SFTConfig(**_filter_kwargs(SFTConfig, config_kwargs))

        import inspect

        trainer_params = inspect.signature(SFTTrainer.__init__).parameters
        tok_arg = "processing_class" if "processing_class" in trainer_params else "tokenizer"
        trainer = SFTTrainer(
            model=model,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            args=args,
            **{tok_arg: tokenizer},
        )
        # Only compute loss on assistant turns, not on the system prompt / user request.
        trainer = train_on_responses_only(
            trainer,
            instruction_part="<|im_start|>user\n",
            response_part="<|im_start|>assistant\n",
        )

        resume = bool(glob.glob(f"{run_dir}/checkpoint-*"))
        if resume:
            print("Resuming from latest checkpoint on the aurora-checkpoints volume")
        stats = trainer.train(resume_from_checkpoint=resume or None)
        print(f"Training finished: {stats.metrics}")

        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        checkpoints_volume.commit()

    print(f"Merging LoRA into 16-bit weights and pushing to https://huggingface.co/{model_repo}")
    model.push_to_hub_merged(
        model_repo,
        tokenizer,
        save_method="merged_16bit",
        token=hf_token,
        private=private,
    )
    hf_cache_volume.commit()
    print("Push complete.")
    return model_repo


@app.local_entrypoint()
def main(epochs: float = 2.0, max_steps: int = -1, push_only: bool = False, private: bool = False):
    if MODEL_REPO.startswith("YOUR_HF_USERNAME/"):
        raise SystemExit("Set HF_USERNAME (or AURORA_MODEL_REPO) before running.")
    print(f"Base: {BASE_MODEL}\nData: {DATASET_REPO}\nOut:  {MODEL_REPO}")
    repo = train.remote(epochs=epochs, max_steps=max_steps, push_only=push_only, private=private)
    print(f"Merged model live at https://huggingface.co/{repo}")
