"""Aurora AI web proxy.

Keeps AURORA_API_KEY server-side: the browser calls POST /api/chat, this server
adds the Bearer token and the Aurora system identity, and relays the OpenAI-style
SSE stream from the Modal vLLM endpoint (MODAL_ENDPOINT_URL).

While the Modal GPU container is cold-starting, the proxy emits
`event: aurora-status` frames so the UI can show "Waking up Aurora neural engine...".

Run (from aurora-web/):
    uvicorn server.main:app --port 8787 --reload
In production, after `npm run build`, this same server also serves dist/.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import AsyncIterator, Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    load_dotenv()
except ImportError:  # pragma: no cover
    pass

SYSTEM_PROMPT = (
    "You are Aurora AI, an elite full-stack software engineering assistant built by "
    "Aurora Empire. You write clean, production-ready code with zero fluff."
)

MODAL_ENDPOINT_URL = os.environ.get("MODAL_ENDPOINT_URL", "").rstrip("/")
AURORA_API_KEY = os.environ.get("AURORA_API_KEY", "")
AURORA_MODEL = os.environ.get("AURORA_MODEL", "aurora-coder-7b")
COLD_START_BUDGET_S = float(os.environ.get("AURORA_COLD_START_BUDGET_S", "900"))
WAKING_AFTER_S = 2.5        # no upstream headers after this long => GPU is probably cold
HEARTBEAT_S = 5.0
RETRYABLE_STATUS = {502, 503, 504}

app = FastAPI(title="Aurora AI proxy", docs_url=None, redoc_url=None)

allowed_origins = [o.strip() for o in os.environ.get("AURORA_ALLOWED_ORIGINS", "").split(",") if o.strip()]
if allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=32_000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=60)
    temperature: float = Field(default=0.2, ge=0.0, le=1.5)
    max_tokens: int = Field(default=2048, ge=1, le=4096)


def _sse(event: str, data: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


@app.get("/api/health")
async def health() -> dict:
    return {
        "ok": True,
        "configured": bool(MODAL_ENDPOINT_URL and AURORA_API_KEY),
        "model": AURORA_MODEL,
    }


@app.post("/api/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    if not (MODAL_ENDPOINT_URL and AURORA_API_KEY):
        raise HTTPException(503, "Proxy not configured: set MODAL_ENDPOINT_URL and AURORA_API_KEY")

    payload = {
        "model": AURORA_MODEL,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}]
        + [m.model_dump() for m in req.messages],
        "temperature": req.temperature,
        "max_tokens": req.max_tokens,
        "stream": True,
    }
    headers = {"Authorization": f"Bearer {AURORA_API_KEY}", "Accept": "text/event-stream"}
    url = f"{MODAL_ENDPOINT_URL}/v1/chat/completions"

    return StreamingResponse(
        _relay(url, headers, payload),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _relay(url: str, headers: dict, payload: dict) -> AsyncIterator[bytes]:
    timeout = httpx.Timeout(connect=30.0, read=COLD_START_BUDGET_S, write=30.0, pool=30.0)
    started = time.monotonic()
    announced_waking = False

    async with httpx.AsyncClient(timeout=timeout) as client:
        attempt = 0
        while True:
            attempt += 1
            request = client.build_request("POST", url, json=payload, headers=headers)
            send_task = asyncio.create_task(client.send(request, stream=True))
            try:
                # Wait for upstream headers, emitting status/heartbeats meanwhile.
                while not send_task.done():
                    done, _ = await asyncio.wait({send_task}, timeout=WAKING_AFTER_S if not announced_waking else HEARTBEAT_S)
                    if done:
                        break
                    if not announced_waking:
                        announced_waking = True
                        yield _sse("aurora-status", {"state": "waking"})
                    else:
                        yield b": keepalive\n\n"
                response = send_task.result()
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError) as exc:
                if time.monotonic() - started < COLD_START_BUDGET_S:
                    if not announced_waking:
                        announced_waking = True
                        yield _sse("aurora-status", {"state": "waking"})
                    await asyncio.sleep(min(2 * attempt, 10))
                    continue
                yield _sse("aurora-error", {"message": f"Could not reach the Aurora engine: {exc.__class__.__name__}"})
                return
            except httpx.TimeoutException:
                yield _sse("aurora-error", {"message": "Aurora engine timed out while waking up. Try again."})
                return
            except asyncio.CancelledError:
                send_task.cancel()
                raise

            try:
                if response.status_code in RETRYABLE_STATUS and time.monotonic() - started < COLD_START_BUDGET_S:
                    await response.aclose()
                    if not announced_waking:
                        announced_waking = True
                        yield _sse("aurora-status", {"state": "waking"})
                    await asyncio.sleep(min(2 * attempt, 10))
                    continue

                if response.status_code != 200:
                    body = (await response.aread()).decode(errors="replace")[:500]
                    message = {
                        401: "Upstream rejected the API key (check AURORA_API_KEY matches aurora-secrets).",
                        404: "Model or endpoint not found (check MODAL_ENDPOINT_URL and AURORA_MODEL).",
                    }.get(response.status_code, f"Upstream error {response.status_code}: {body}")
                    yield _sse("aurora-error", {"message": message})
                    return

                yield _sse("aurora-status", {"state": "streaming"})
                async for chunk in response.aiter_raw():
                    yield chunk
                return
            finally:
                await response.aclose()


# Serve the built SPA (npm run build) from the same origin in production.
_dist = Path(__file__).resolve().parent.parent / "dist"
if _dist.is_dir():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="spa")
