export type Role = "user" | "assistant";

export interface ChatMessage {
  id: string;
  role: Role;
  content: string;
  error?: string;
}

export type EngineState = "idle" | "connecting" | "waking" | "streaming";

interface StreamHandlers {
  onStatus: (state: EngineState) => void;
  onToken: (token: string) => void;
}

/**
 * POST the conversation to the server-side proxy and consume its SSE stream.
 * The proxy injects AURORA_API_KEY; nothing secret ever reaches the browser.
 */
export async function streamChat(
  messages: Pick<ChatMessage, "role" | "content">[],
  handlers: StreamHandlers,
  signal: AbortSignal,
): Promise<void> {
  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ messages }),
    signal,
  });

  if (!res.ok || !res.body) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = (await res.json()) as { detail?: unknown };
      if (body.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* non-JSON error body */
    }
    throw new Error(detail);
  }

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";

  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;

    let boundary: number;
    while ((boundary = buffer.search(/\r?\n\r?\n/)) !== -1) {
      const raw = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary).replace(/^\r?\n\r?\n/, "");
      if (handleEvent(raw, handlers)) return;
    }
  }
}

/** Returns true when the stream is finished. */
function handleEvent(raw: string, { onStatus, onToken }: StreamHandlers): boolean {
  let event = "message";
  const dataLines: string[] = [];
  for (const line of raw.split(/\r?\n/)) {
    if (line.startsWith(":")) continue; // keepalive comment
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
  }
  if (dataLines.length === 0) return false;
  const data = dataLines.join("\n");

  if (event === "aurora-status") {
    const { state } = JSON.parse(data) as { state: EngineState };
    onStatus(state);
    return false;
  }
  if (event === "aurora-error") {
    const { message } = JSON.parse(data) as { message: string };
    throw new Error(message);
  }
  if (data === "[DONE]") return true;

  const chunk = JSON.parse(data) as {
    choices?: { delta?: { content?: string | null } }[];
    error?: { message?: string };
  };
  if (chunk.error?.message) throw new Error(chunk.error.message);
  const token = chunk.choices?.[0]?.delta?.content;
  if (token) {
    onStatus("streaming");
    onToken(token);
  }
  return false;
}
