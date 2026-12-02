import { useCallback, useEffect, useRef, useState } from "react";
import { Composer } from "./components/Composer.tsx";
import { Markdown } from "./components/Markdown.tsx";
import { TypingDots, WakingIndicator } from "./components/WakingIndicator.tsx";
import { streamChat, type ChatMessage, type EngineState } from "./lib/stream.ts";

const STORAGE_KEY = "aurora.chat.v1";
const CLIENT_WAKING_AFTER_MS = 3000; // fallback if the proxy's status event is delayed

const SUGGESTIONS = [
  { title: "Next.js route handler", prompt: "Write a Next.js App Router route handler that validates a JSON body with zod and stores it in Postgres." },
  { title: "React hook", prompt: "Build a typed React hook `useDebouncedValue<T>` with tests using Vitest and Testing Library." },
  { title: "FastAPI service", prompt: "Create a FastAPI endpoint with JWT auth, Pydantic models and async SQLAlchemy." },
  { title: "SQL optimization", prompt: "Write a SQL query for monthly recurring revenue per plan, and suggest indexes to make it fast." },
];

const uid = () => (crypto.randomUUID?.() ?? `${Date.now()}-${Math.random()}`);

function loadHistory(): ChatMessage[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? (JSON.parse(raw) as ChatMessage[]) : [];
  } catch {
    return [];
  }
}

export default function App() {
  const [messages, setMessages] = useState<ChatMessage[]>(loadHistory);
  const [input, setInput] = useState("");
  const [engine, setEngine] = useState<EngineState>("idle");
  const [configured, setConfigured] = useState<boolean | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const stickToBottom = useRef(true);
  const busy = engine !== "idle";

  useEffect(() => {
    fetch("/api/health")
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then((h: { configured: boolean }) => setConfigured(h.configured))
      .catch(() => setConfigured(false));
  }, []);

  useEffect(() => {
    if (busy) return; // persist only settled conversations
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(messages.slice(-100)));
    } catch {
      /* storage unavailable (private mode) — chat still works */
    }
  }, [messages, busy]);

  useEffect(() => {
    const el = scrollRef.current;
    if (el && stickToBottom.current) el.scrollTop = el.scrollHeight;
  }, [messages, engine]);

  const send = useCallback(
    async (text: string) => {
      const content = text.trim();
      if (!content || busy) return;

      const user: ChatMessage = { id: uid(), role: "user", content };
      const assistantId = uid();
      // Skip failed or empty (stopped) turns so the model only sees real exchanges.
      const history = [...messages.filter((m) => !m.error && m.content.trim()), user];
      setMessages([...messages, user, { id: assistantId, role: "assistant", content: "" }]);
      setInput("");
      setEngine("connecting");
      stickToBottom.current = true;

      const controller = new AbortController();
      abortRef.current = controller;
      const wakeTimer = window.setTimeout(
        () => setEngine((s) => (s === "connecting" ? "waking" : s)),
        CLIENT_WAKING_AFTER_MS,
      );

      const patch = (fn: (m: ChatMessage) => ChatMessage) =>
        setMessages((prev) => prev.map((m) => (m.id === assistantId ? fn(m) : m)));

      try {
        await streamChat(
          history.map(({ role, content }) => ({ role, content })),
          {
            onStatus: (state) => {
              window.clearTimeout(wakeTimer);
              setEngine(state);
            },
            onToken: (token) => patch((m) => ({ ...m, content: m.content + token })),
          },
          controller.signal,
        );
      } catch (err) {
        if (!controller.signal.aborted) {
          const message = err instanceof Error ? err.message : String(err);
          patch((m) => ({ ...m, error: message }));
        }
      } finally {
        window.clearTimeout(wakeTimer);
        abortRef.current = null;
        setEngine("idle");
      }
    },
    [busy, messages],
  );

  const stop = () => abortRef.current?.abort();
  const clear = () => {
    stop();
    setMessages([]);
  };

  const onScroll = () => {
    const el = scrollRef.current;
    if (el) stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  };

  const last = messages[messages.length - 1];

  return (
    <div className="aurora-backdrop flex h-full flex-col">
      <header className="glass sticky top-0 z-10 border-x-0 border-t-0">
        <div className="mx-auto flex max-w-4xl items-center justify-between px-4 py-3">
          <div className="flex items-center gap-3">
            <img src="/aurora.svg" alt="" className="h-8 w-8 rounded-lg shadow-[0_0_18px_-2px_rgb(255_59_59/0.6)]" />
            <div>
              <h1 className="text-base font-semibold tracking-tight">
                <span className="text-aurora">Aurora</span> AI
              </h1>
              <p className="text-[11px] text-zinc-500">Full-stack engineering engine · aurora-coder-7b</p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <StatusPill engine={engine} configured={configured} />
            {messages.length > 0 && (
              <button
                type="button"
                onClick={clear}
                className="rounded-lg px-3 py-1.5 text-xs text-zinc-400 transition hover:bg-white/5 hover:text-white"
              >
                New chat
              </button>
            )}
          </div>
        </div>
      </header>

      <main ref={scrollRef} onScroll={onScroll} className="scrollbar-thin flex-1 overflow-y-auto">
        <div className="mx-auto max-w-4xl px-4 py-8">
          {messages.length === 0 ? (
            <EmptyState onPick={(p) => send(p)} configured={configured} />
          ) : (
            <ol className="space-y-6">
              {messages.map((m) => (
                <li key={m.id}>
                  <MessageView
                    message={m}
                    engine={m.id === last?.id ? engine : "idle"}
                  />
                </li>
              ))}
            </ol>
          )}
        </div>
      </main>

      <footer className="px-4 pb-4 pt-2">
        <div className="mx-auto max-w-4xl">
          <Composer value={input} onChange={setInput} onSubmit={() => send(input)} onStop={stop} busy={busy} />
          <p className="mt-2 text-center text-[11px] text-zinc-600">
            Enter to send · Shift+Enter for a new line · Aurora can make mistakes; review code before shipping.
          </p>
        </div>
      </footer>
    </div>
  );
}

function MessageView({ message, engine }: { message: ChatMessage; engine: EngineState }) {
  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-md border border-ember/25 bg-gradient-to-br from-ember/15 to-gold/10 px-4 py-3 text-[15px] text-zinc-100">
          {message.content}
        </div>
      </div>
    );
  }

  const pending = !message.content && !message.error;
  return (
    <div className="flex gap-3">
      <div className="mt-1 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-gradient-to-br from-ember to-gold text-xs font-bold text-ink-950 shadow-[0_0_14px_-2px_rgb(255_59_59/0.6)]">
        A
      </div>
      <div className="min-w-0 flex-1">
        {pending && engine === "waking" && <WakingIndicator />}
        {pending && engine !== "waking" && engine !== "idle" && <TypingDots />}
        {message.content && (
          <div className="relative">
            <Markdown content={message.content} />
            {engine === "streaming" && (
              <span className="ml-0.5 inline-block h-4 w-2 animate-caret bg-gold align-middle" aria-hidden />
            )}
          </div>
        )}
        {message.error && (
          <div role="alert" className="mt-2 rounded-xl border border-ember/40 bg-ember/10 px-4 py-3 text-sm text-ember-soft">
            {message.error}
          </div>
        )}
        {pending && engine === "idle" && !message.error && (
          <p className="text-sm italic text-zinc-500">Stopped.</p>
        )}
      </div>
    </div>
  );
}

function StatusPill({ engine, configured }: { engine: EngineState; configured: boolean | null }) {
  const map: Record<string, { label: string; dot: string }> = {
    idle: { label: "Ready", dot: "bg-emerald-400" },
    connecting: { label: "Connecting", dot: "bg-gold animate-aurora-pulse" },
    waking: { label: "Waking GPU", dot: "bg-gold animate-aurora-pulse" },
    streaming: { label: "Generating", dot: "bg-ember animate-aurora-pulse" },
    unconfigured: { label: "Not configured", dot: "bg-zinc-500" },
  };
  const key = configured === false && engine === "idle" ? "unconfigured" : engine;
  const { label, dot } = map[key];
  return (
    <span className="glass hidden items-center gap-2 rounded-full px-3 py-1 text-xs text-zinc-300 sm:flex">
      <span className={`h-2 w-2 rounded-full ${dot}`} />
      {label}
    </span>
  );
}

function EmptyState({ onPick, configured }: { onPick: (prompt: string) => void; configured: boolean | null }) {
  return (
    <div className="flex flex-col items-center pt-10 text-center sm:pt-20">
      <div className="relative mb-6">
        <div className="absolute inset-0 animate-aurora-pulse rounded-3xl bg-gradient-to-br from-ember to-gold opacity-40 blur-2xl" />
        <img src="/aurora.svg" alt="" className="relative h-16 w-16 rounded-2xl" />
      </div>
      <h2 className="text-3xl font-semibold tracking-tight sm:text-4xl">
        <span className="text-aurora">Aurora</span> AI
      </h2>
      <p className="mt-3 max-w-md text-sm text-zinc-400">
        Elite full-stack engineering assistant. Production-ready Python, TypeScript, React, Next.js and SQL — zero fluff.
      </p>
      {configured === false && (
        <p className="mt-4 rounded-lg border border-gold/30 bg-gold/10 px-3 py-2 text-xs text-gold-soft">
          Proxy not configured — set MODAL_ENDPOINT_URL and AURORA_API_KEY in aurora-web/.env and restart the server.
        </p>
      )}
      <div className="mt-10 grid w-full max-w-2xl gap-3 sm:grid-cols-2">
        {SUGGESTIONS.map((s) => (
          <button
            key={s.title}
            type="button"
            onClick={() => onPick(s.prompt)}
            className="glass group rounded-xl p-4 text-left transition hover:border-gold/40 hover:shadow-[0_0_24px_-8px_rgb(245_196_81/0.5)]"
          >
            <p className="text-sm font-medium text-zinc-100 group-hover:text-gold">{s.title}</p>
            <p className="mt-1 line-clamp-2 text-xs text-zinc-500">{s.prompt}</p>
          </button>
        ))}
      </div>
    </div>
  );
}
