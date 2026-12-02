import { useEffect, useState } from "react";

export function WakingIndicator() {
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    const started = Date.now();
    const id = window.setInterval(() => setElapsed(Math.floor((Date.now() - started) / 1000)), 1000);
    return () => window.clearInterval(id);
  }, []);

  return (
    <div role="status" aria-live="polite" className="glass glow-ring flex items-center gap-4 rounded-2xl px-5 py-4">
      <div className="relative h-10 w-10 shrink-0">
        <div className="absolute inset-0 animate-aurora-spin rounded-full bg-[conic-gradient(from_0deg,var(--color-ember),var(--color-gold),transparent_70%)] opacity-80" />
        <div className="absolute inset-[3px] rounded-full bg-ink-900" />
        <div className="absolute inset-[11px] animate-aurora-pulse rounded-full bg-gradient-to-br from-ember to-gold blur-[2px]" />
      </div>
      <div className="min-w-0">
        <p className="text-sm font-semibold text-aurora">Waking up Aurora neural engine...</p>
        <p className="mt-0.5 text-xs text-zinc-400">
          Spinning up a GPU and loading weights. Cold starts usually take 1–3 minutes
          <span className="ml-1 font-mono text-zinc-500">· {elapsed}s</span>
        </p>
      </div>
    </div>
  );
}

export function TypingDots() {
  return (
    <div className="flex items-center gap-1.5 py-2" aria-label="Aurora is thinking">
      {[0, 1, 2].map((i) => (
        <span
          key={i}
          className="h-2 w-2 animate-aurora-pulse rounded-full bg-gradient-to-br from-ember to-gold"
          style={{ animationDelay: `${i * 0.2}s` }}
        />
      ))}
    </div>
  );
}
