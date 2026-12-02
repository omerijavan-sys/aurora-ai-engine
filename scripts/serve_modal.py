"""Stage 3 — Serve Aurora AI as a protected, OpenAI-compatible API on Modal with vLLM.

Weights are pulled from the Hugging Face Hub into the `huggingface-cache` Modal
Volume (first boot only), so later cold starts skip the download. vLLM's
`--api-key` flag rejects any /v1/* request without `Authorization: Bearer
$AURORA_API_KEY`.

Requires the Modal secret `aurora-secrets` containing HF_TOKEN and AURORA_API_KEY.

Usage:
    modal deploy scripts/serve_modal.py        # prints https://<workspace>--aurora-serve-serve.modal.run
    modal run scripts/serve_modal.py           # deploys an ephemeral copy and runs a smoke test
"""

from __future__ import annotations

import os
import subprocess

import modal

try:  # local convenience only
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

HF_USERNAME = os.environ.get("HF_USERNAME", "YOUR_HF_USERNAME")
MODEL_REPO = os.environ.get("AURORA_MODEL_REPO", f"{HF_USERNAME}/aurora-coder-7b")
SERVED_MODEL_NAME = "aurora-coder-7b"
VLLM_PORT = 8000
MINUTES = 60
HF_CACHE_DIR = "/root/.cache/huggingface"
VLLM_CACHE_DIR = "/root/.cache/vllm"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm", "huggingface_hub[hf_transfer]", "hf_transfer")
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": HF_CACHE_DIR,
            "AURORA_MODEL_REPO": MODEL_REPO,
        }
    )
)

app = modal.App("aurora-serve", image=image)

hf_cache_volume = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_volume = modal.Volume.from_name("vllm-cache", create_if_missing=True)


@app.function(
    gpu="A10G",
    secrets=[modal.Secret.from_name("aurora-secrets")],
    volumes={HF_CACHE_DIR: hf_cache_volume, VLLM_CACHE_DIR: vllm_cache_volume},
    scaledown_window=15 * MINUTES,  # stay warm 15 min after the last request
    timeout=24 * 60 * MINUTES,
    max_containers=1,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=15 * MINUTES)
def serve():
    api_key = os.environ.get("AURORA_API_KEY")
    if not api_key:
        raise RuntimeError("AURORA_API_KEY missing from the aurora-secrets Modal secret")

    cmd = [
        "vllm", "serve", os.environ["AURORA_MODEL_REPO"],
        "--served-model-name", SERVED_MODEL_NAME,
        "--host", "0.0.0.0",
        "--port", str(VLLM_PORT),
        "--api-key", api_key,
        "--dtype", "bfloat16",
        "--max-model-len", "8192",
        "--gpu-memory-utilization", "0.92",
        "--enable-prefix-caching",
        "--uvicorn-log-level", "info",
    ]
    template_path = _aurora_chat_template(os.environ["AURORA_MODEL_REPO"])
    if template_path:
        cmd += ["--chat-template", template_path]

    print("Starting vLLM:", " ".join(c if c != api_key else "***" for c in cmd))
    subprocess.Popen(cmd)


SYSTEM_PROMPT = (
    "You are Aurora AI, an elite full-stack software engineering assistant built by "
    "Aurora Empire. You write clean, production-ready code with zero fluff."
)
QWEN_DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def _aurora_chat_template(repo_id: str) -> str | None:
    """Swap Qwen's built-in default system prompt for the Aurora identity.

    Qwen2.5 templates inject "You are Qwen..." whenever a request has no system
    message; patching it keeps raw API callers on the identity the model was tuned with.
    """
    import json

    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(repo_id, "tokenizer_config.json", token=os.environ.get("HF_TOKEN"))
        with open(path) as f:
            template = json.load(f).get("chat_template")
    except Exception as exc:  # noqa: BLE001
        print(f"Could not read chat template ({exc}); using the model default")
        return None
    if not isinstance(template, str) or QWEN_DEFAULT_SYSTEM not in template:
        return None
    out = "/tmp/aurora_chat_template.jinja"
    with open(out, "w") as f:
        f.write(template.replace(QWEN_DEFAULT_SYSTEM, SYSTEM_PROMPT))
    print("Patched chat template default system prompt -> Aurora AI")
    return out


@app.local_entrypoint()
def smoke_test():
    """`modal run scripts/serve_modal.py` — boots the server and streams one completion."""
    from openai import OpenAI

    api_key = os.environ.get("AURORA_API_KEY")
    if not api_key:
        raise SystemExit("Set AURORA_API_KEY locally to run the smoke test.")

    base_url = serve.get_web_url().rstrip("/") + "/v1"
    print(f"Endpoint: {base_url}\nWaking up Aurora neural engine (cold start can take a few minutes)...")
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=20 * MINUTES)
    stream = client.chat.completions.create(
        model=SERVED_MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Write a TypeScript debounce function."},
        ],
        stream=True,
        max_tokens=400,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
    print()
