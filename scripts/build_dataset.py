"""Stage 1 — Build the Aurora AI fine-tuning dataset entirely in memory.

Streams ise-uiuc/Magicoder-Evol-Instruct-110K (nothing is written to local disk),
keeps 5,000 high-signal Python / TypeScript / React / Next.js / SQL examples,
formats them as ChatML `messages` with the Aurora AI system identity, splits
95/5 in memory and pushes straight to the Hugging Face Hub.

Usage:
    export HF_TOKEN=hf_xxx HF_USERNAME=your-name
    python scripts/build_dataset.py                 # full run, pushes to the Hub
    python scripts/build_dataset.py --dry-run       # filter + stats only, no push
"""

from __future__ import annotations

import argparse
import os
import random
import re
import sys
from collections import Counter

try:  # optional: load a local .env if present (never committed)
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

from datasets import Dataset, DatasetDict, load_dataset

SOURCE_DATASET = "ise-uiuc/Magicoder-Evol-Instruct-110K"
SYSTEM_PROMPT = (
    "You are Aurora AI, an elite full-stack software engineering assistant built by "
    "Aurora Empire. You write clean, production-ready code with zero fluff."
)

TARGET_TOTAL = 5000
MAX_TOKENS = 4096
# Conservative chars-per-token estimate for code with a Qwen2.5 BPE tokenizer.
# Using an estimate keeps this stage tokenizer-free (no files fetched to disk);
# underestimating chars/token means we err on the side of dropping long rows.
CHARS_PER_TOKEN = 3.0
CHATML_OVERHEAD_TOKENS = 32  # <|im_start|>/<|im_end|> markers + role names

# Category quotas (sum == TARGET_TOTAL). Unfilled quota is backfilled from the
# overflow pool so the final dataset always reaches TARGET_TOTAL if possible.
QUOTAS = {
    "python": 1800,
    "typescript": 1000,
    "react": 1000,
    "nextjs": 400,
    "sql": 800,
}
OVERFLOW_CAP = 4000  # bounded in-memory pool of extra qualifying rows

FENCE_RE = re.compile(r"```([\w+#.-]*)[^\n]*\n(.*?)```", re.DOTALL)
NEXTJS_RE = re.compile(
    r"next\.js|nextjs|from ['\"]next/|getServerSideProps|getStaticProps|"
    r"app router|use server|use client|next\.config",
    re.IGNORECASE,
)
REACT_RE = re.compile(
    r"from ['\"]react['\"]|useState|useEffect|React\.|ReactDOM|\bJSX\b|className=",
)
LOW_SIGNAL_RE = re.compile(
    r"as an ai (language )?model|i (can(no|')t|am unable to) (help|assist)|"
    r"i'm sorry, but",
    re.IGNORECASE,
)

LANG_ALIASES = {
    "python": {"python", "py", "python3"},
    "typescript": {"typescript", "ts"},
    "tsx": {"tsx"},
    "jsx": {"jsx"},
    "javascript": {"javascript", "js"},
    "sql": {"sql", "postgresql", "postgres", "mysql", "sqlite", "plsql", "tsql"},
}


def estimate_tokens(*texts: str) -> int:
    return int(sum(len(t) for t in texts) / CHARS_PER_TOKEN) + CHATML_OVERHEAD_TOKENS


def fenced_blocks(text: str) -> list[tuple[str, str]] | None:
    """Return [(lang, code)] if every code fence is balanced and non-empty, else None."""
    if text.count("```") == 0 or text.count("```") % 2 != 0:
        return None
    blocks = [(lang.lower(), code) for lang, code in FENCE_RE.findall(text)]
    if not blocks or any(not code.strip() for _, code in blocks):
        return None
    return blocks


def canonical_lang(tag: str) -> str | None:
    for name, aliases in LANG_ALIASES.items():
        if tag in aliases:
            return name
    return None


def classify(instruction: str, response: str) -> str | None:
    """Assign a row to one target category, or None to drop it."""
    blocks = fenced_blocks(response)
    if blocks is None:
        return None

    langs = {canonical_lang(tag) for tag, _ in blocks} - {None}
    code = "\n".join(c for _, c in blocks)
    full = f"{instruction}\n{response}"

    if langs & {"typescript", "tsx", "jsx", "javascript"}:
        if NEXTJS_RE.search(full):
            return "nextjs"
        if "tsx" in langs or "jsx" in langs or REACT_RE.search(code):
            return "react"
        if langs & {"typescript", "tsx"}:
            return "typescript"
        return None  # plain JavaScript is out of scope
    if "sql" in langs:
        return "sql"
    if "python" in langs:
        return "python"
    return None


def is_high_signal(instruction: str, response: str) -> bool:
    if not instruction.strip() or not response.strip():
        return False
    if len(response.strip()) < 120:  # too short to teach anything
        return False
    if LOW_SIGNAL_RE.search(response):
        return False
    return estimate_tokens(SYSTEM_PROMPT, instruction, response) <= MAX_TOKENS


def to_chatml(instruction: str, response: str, category: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": instruction.strip()},
            {"role": "assistant", "content": response.strip()},
        ],
        "category": category,
    }


def collect(max_scan: int | None, seed: int) -> list[dict]:
    stream = load_dataset(SOURCE_DATASET, split="train", streaming=True)
    stream = stream.shuffle(seed=seed, buffer_size=10_000)

    buckets: dict[str, list[dict]] = {k: [] for k in QUOTAS}
    overflow: list[dict] = []
    seen: set[int] = set()
    scanned = 0

    for row in stream:
        scanned += 1
        if max_scan and scanned > max_scan:
            break
        if scanned % 10_000 == 0:
            filled = sum(len(v) for v in buckets.values())
            print(f"  scanned {scanned:>7,}  kept {filled:>5,}/{TARGET_TOTAL}", flush=True)

        instruction = row.get("instruction") or ""
        response = row.get("response") or ""
        if not is_high_signal(instruction, response):
            continue

        key = hash(instruction.strip().lower())
        if key in seen:
            continue

        category = classify(instruction, response)
        if category is None:
            continue
        seen.add(key)

        example = to_chatml(instruction, response, category)
        if len(buckets[category]) < QUOTAS[category]:
            buckets[category].append(example)
        elif len(overflow) < OVERFLOW_CAP:
            overflow.append(example)

        if all(len(buckets[k]) >= QUOTAS[k] for k in QUOTAS):
            break

    rows = [ex for bucket in buckets.values() for ex in bucket]
    shortfall = TARGET_TOTAL - len(rows)
    if shortfall > 0 and overflow:
        print(f"  backfilling {min(shortfall, len(overflow))} rows from overflow pool")
        rows.extend(overflow[:shortfall])

    print(f"Scanned {scanned:,} source rows.")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=None, help="Target dataset repo (default: $HF_USERNAME/aurora-coder-dataset)")
    parser.add_argument("--private", action="store_true", help="Create the dataset repo as private")
    parser.add_argument("--dry-run", action="store_true", help="Filter and report stats without pushing")
    parser.add_argument("--max-scan", type=int, default=None, help="Stop after scanning N source rows")
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    username = os.environ.get("HF_USERNAME", "YOUR_HF_USERNAME")
    repo_id = args.repo or os.environ.get("AURORA_DATASET_REPO") or f"{username}/aurora-coder-dataset"
    token = os.environ.get("HF_TOKEN")
    if not args.dry_run:
        if not token:
            print("ERROR: HF_TOKEN is not set.", file=sys.stderr)
            return 1
        if repo_id.startswith("YOUR_HF_USERNAME/"):
            print("ERROR: set HF_USERNAME (or --repo) to your Hugging Face username.", file=sys.stderr)
            return 1

    print(f"Streaming {SOURCE_DATASET} (in memory, no local download)...")
    rows = collect(args.max_scan, args.seed)
    if not rows:
        print("ERROR: no rows passed the filters.", file=sys.stderr)
        return 1

    random.Random(args.seed).shuffle(rows)
    counts = Counter(r["category"] for r in rows)
    print(f"Selected {len(rows):,} examples: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))

    dataset = Dataset.from_list(rows)
    split = dataset.train_test_split(test_size=0.05, seed=args.seed)
    dataset_dict = DatasetDict({"train": split["train"], "test": split["test"]})
    print(f"Split: train={len(dataset_dict['train']):,}  test={len(dataset_dict['test']):,}")

    if args.dry_run:
        sample = dataset_dict["train"][0]["messages"]
        print("\nSample user turn:\n" + sample[1]["content"][:400])
        print("\nDry run complete — nothing pushed.")
        return 0

    print(f"Pushing to https://huggingface.co/datasets/{repo_id} ...")
    dataset_dict.push_to_hub(
        repo_id,
        token=token,
        private=args.private,
        commit_message="Aurora AI coder dataset (ChatML, 95/5 split)",
    )
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
