# Aurora AI Engine

Fine-tunes Qwen2.5-Coder-7B into "Aurora AI", serves it on Modal with vLLM, and
fronts it with a React chat UI (`aurora-web/`).

## Hard rule: zero local storage
- NEVER download model weights, checkpoints or full datasets to this machine.
- Datasets are streamed (`streaming=True`) and pushed straight to the HF Hub.
- All GPU work (training, merging, inference) runs in Modal containers. Artifacts live
  on the HF Hub and Modal Volumes (`aurora-checkpoints`, `huggingface-cache`, `vllm-cache`).
- Do not `import torch`, `unsloth` or `vllm` locally; they exist only in Modal images.
- Secrets: `HF_TOKEN` / `AURORA_API_KEY` from env vars locally and
  `modal.Secret.from_name("aurora-secrets")` in Modal. Never hardcode secrets.
  The browser never sees `AURORA_API_KEY`; only `aurora-web/server/main.py` does.

## File map
- `scripts/build_dataset.py`: stream Magicoder-Evol-Instruct-110K, filter 5k rows
  (Python/TS/React/Next.js/SQL), format as ChatML, split 95/5, `push_to_hub`.
- `scripts/train_modal.py`: Modal A10G QLoRA (r=16, alpha=16) with Unsloth + TRL; resumes
  from `aurora-checkpoints`; pushes merged 16-bit safetensors to the Hub.
- `scripts/serve_modal.py`: vLLM OpenAI-compatible server on Modal with `--api-key`;
  patches Qwen's default system prompt to the Aurora identity.
- `aurora-web/src/`: React + Vite + Tailwind v4 UI (`App.tsx`, `components/`, `lib/stream.ts`).
- `aurora-web/server/main.py`: FastAPI `/api/chat` proxy that injects the key and the system
  prompt, relays SSE, and emits `aurora-status` / `aurora-error` events (cold start UX).
- `README.md`: the step-by-step runbook.

## Config
`HF_USERNAME` (default `YOUR_HF_USERNAME`), optional `AURORA_DATASET_REPO` and `AURORA_MODEL_REPO`.
The system identity string is duplicated in `build_dataset.py`, `serve_modal.py` and
`server/main.py`. Keep the three copies identical.

## Verification
```bash
pip install -r requirements.txt
python -m py_compile scripts/*.py aurora-web/server/main.py
python scripts/build_dataset.py --dry-run --max-scan 20000   # needs huggingface.co access
cd aurora-web && npm ci && npm run build                     # tsc -b + vite build, must be clean
```
Smoke tests (cost GPU time): `modal run scripts/train_modal.py --max-steps 20`,
`modal run scripts/serve_modal.py`.
