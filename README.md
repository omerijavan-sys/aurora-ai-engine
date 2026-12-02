# aurora-ai-engine

End-to-end pipeline that fine-tunes **Aurora AI**, a custom coding model, and deploys it as a protected
OpenAI-compatible API on Modal. It also includes a full-stack chat UI wired to that API.

```
Magicoder-Evol-Instruct-110K ──stream──▶ build_dataset.py ──push──▶ HF: <you>/aurora-coder-dataset
                                                                          │
                       Modal A10G ◀── train_modal.py (Unsloth QLoRA) ◀────┘
                           │ merge 16-bit
                           ▼
                   HF: <you>/aurora-coder-7b ──▶ serve_modal.py (vLLM, --api-key) on Modal
                                                          ▲  /v1/chat/completions (SSE)
       browser ──▶ aurora-web (React) ──/api/chat──▶ FastAPI proxy (injects AURORA_API_KEY)
```

**Zero local storage:** this machine never holds weights, checkpoints or full datasets. Datasets are
streamed and pushed to the Hub. All GPU work runs on Modal. Artifacts live on the Hugging Face Hub and
in Modal Volumes.

| Setting | Value |
|---|---|
| Base model | `unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit` |
| Dataset repo | `$HF_USERNAME/aurora-coder-dataset` |
| Model repo | `$HF_USERNAME/aurora-coder-7b` |
| Served model name | `aurora-coder-7b` |
| System identity | "You are Aurora AI, an elite full-stack software engineering assistant built by Aurora Empire. You write clean, production-ready code with zero fluff." |

---

## 0. Prerequisites

- Python 3.10+ and Node.js 20+
- A [Hugging Face](https://huggingface.co/settings/tokens) token with **write** access
- A [Modal](https://modal.com) account

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
modal setup                                   # one-time browser login
```

Set your local environment. Copy `.env.example` to `.env`, or export the variables:

```bash
export HF_USERNAME=your-hf-username
export HF_TOKEN=hf_xxx
export AURORA_API_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
```

Create the Modal secret that the training and serving containers read:

```bash
modal secret create aurora-secrets HF_TOKEN="$HF_TOKEN" AURORA_API_KEY="$AURORA_API_KEY"
```

Keep `AURORA_API_KEY` somewhere safe. You will need the same value for `aurora-web`.

## 1. Build the dataset (CPU, about 5–15 min)

```bash
python scripts/build_dataset.py --dry-run --max-scan 20000   # optional: preview filter stats
python scripts/build_dataset.py                              # stream, filter, push
```

The script streams `ise-uiuc/Magicoder-Evol-Instruct-110K` and keeps rows that meet all of these:
- balanced, non-empty code fences
- a non-trivial answer
- an estimated length of 4096 tokens or less

It keeps 5,000 rows across Python (1,800), TypeScript (1,000), React (1,000), Next.js (400) and
SQL (800). Unfilled quota is backfilled from other qualifying rows. Each row becomes ChatML
`messages` that start with the Aurora system prompt, and the data is split 95/5 into `train`/`test`.
Add `--private` to create a private dataset repo.

## 2. Fine-tune on Modal (A10G, about 1.5–2 h)

```bash
modal run scripts/train_modal.py --max-steps 20     # optional smoke test (~10 min)
modal run --detach scripts/train_modal.py           # full run: 2 epochs, merge, push
```

- QLoRA with `r=16` and `lora_alpha=16` on `q/k/v/o/gate/up/down_proj`, `max_seq_length=4096`,
  and loss only on assistant turns.
- Checkpoints go to the `aurora-checkpoints` Modal Volume every 100 steps. If the 2-hour timeout
  hits, run the same command again and training resumes from the latest checkpoint.
- At the end, LoRA is merged into **16-bit safetensors** and pushed to `$HF_USERNAME/aurora-coder-7b`.
- If only the push failed: `modal run scripts/train_modal.py --push-only`.
- Add `--private` to create a private model repo. Serving still works because vLLM uses `HF_TOKEN`.

Follow the logs at https://modal.com/apps or with `modal app logs aurora-train`.

## 3. Deploy the API (vLLM on Modal)

```bash
modal deploy scripts/serve_modal.py
```

Modal prints a URL like `https://<workspace>--aurora-serve-serve.modal.run`. That URL is your
`MODAL_ENDPOINT_URL`.

- The first boot downloads the weights into the `huggingface-cache` volume. Later cold starts load from it.
- Containers scale to zero after 15 minutes idle. A cold start takes about 1–3 minutes.
- Every `/v1/*` route requires `Authorization: Bearer $AURORA_API_KEY`.

Verify it:

```bash
modal run scripts/serve_modal.py            # ephemeral copy + streamed smoke test
```

```bash
curl -N "$MODAL_ENDPOINT_URL/v1/chat/completions" \
  -H "Authorization: Bearer $AURORA_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"aurora-coder-7b","stream":true,"messages":[{"role":"user","content":"Write a SQL upsert for Postgres"}]}'
```

Any OpenAI SDK works too: `OpenAI(base_url=f"{MODAL_ENDPOINT_URL}/v1", api_key=AURORA_API_KEY)`.

## 4. Connect `aurora-web`

```bash
cd aurora-web
cp .env.example .env        # set MODAL_ENDPOINT_URL and AURORA_API_KEY (server-side only)
npm ci
```

**Development:** run the proxy and Vite in two terminals.

```bash
uvicorn server.main:app --port 8787 --reload
```

```bash
npm run dev                 # http://localhost:5173 (/api is proxied to :8787)
```

**Production:** build once, then FastAPI serves both `dist/` and `/api`.

```bash
npm run build
uvicorn server.main:app --host 0.0.0.0 --port 8787
```

How the proxy works:
- `POST /api/chat` adds the Aurora system prompt and the Bearer key, then relays vLLM's SSE stream.
- While the Modal GPU is cold, the proxy retries gateway errors for up to 15 minutes. It also sends
  `aurora-status: waking` events, so the UI shows **"Waking up Aurora neural engine..."** with a timer.
- `AURORA_API_KEY` is never sent to the browser. Do not prefix it with `VITE_`.

## Verification

```bash
python -m py_compile scripts/*.py aurora-web/server/main.py
cd aurora-web && npm run build      # tsc -b + vite build
```

## Costs and cleanup

- Training uses about 2 A10G-hours. Serving is billed only while a container is up, including
  15 minutes of idle time after the last request.
- Stop the API with `modal app stop aurora-serve`.
- Free volume storage with `modal volume delete aurora-checkpoints`.
