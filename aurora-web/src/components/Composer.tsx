import { useEffect, useRef, type FormEvent, type KeyboardEvent } from "react";

interface Props {
  value: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  onStop: () => void;
  busy: boolean;
}

export function Composer({ value, onChange, onSubmit, onStop, busy }: Props) {
  const ref = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "0px";
    el.style.height = `${Math.min(el.scrollHeight, 240)}px`;
  }, [value]);

  function handleKey(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      if (!busy && value.trim()) onSubmit();
    }
  }

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (busy) onStop();
    else if (value.trim()) onSubmit();
  }

  return (
    <form onSubmit={handleSubmit} className="glass glow-ring flex items-end gap-2 rounded-2xl p-2 pl-4">
      <label htmlFor="aurora-input" className="sr-only">
        Message Aurora AI
      </label>
      <textarea
        id="aurora-input"
        ref={ref}
        rows={1}
        value={value}
        autoFocus
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={handleKey}
        placeholder="Ask Aurora to build, debug or refactor..."
        className="scrollbar-thin max-h-60 min-h-[44px] flex-1 resize-none bg-transparent py-2.5 text-[15px] text-zinc-100 placeholder:text-zinc-500 focus:outline-none"
      />
      <button
        type="submit"
        disabled={!busy && !value.trim()}
        aria-label={busy ? "Stop generating" : "Send message"}
        className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-xl transition disabled:cursor-not-allowed disabled:opacity-30 ${
          busy
            ? "border border-ember/50 bg-ember/15 text-ember hover:bg-ember/25"
            : "bg-gradient-to-br from-ember to-gold text-ink-950 shadow-[0_0_20px_-4px_rgb(255_59_59/0.7)] hover:brightness-110"
        }`}
      >
        {busy ? (
          <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden>
            <rect x="5" y="5" width="14" height="14" rx="2" />
          </svg>
        ) : (
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" aria-hidden>
            <path d="M12 19V5M5 12l7-7 7 7" />
          </svg>
        )}
      </button>
    </form>
  );
}
