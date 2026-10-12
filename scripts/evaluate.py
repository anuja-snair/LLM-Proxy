"""
Held-out evaluation and threshold sweep for the detection pipeline.

Unlike benchmark_test.py (a fixed smoke test), this script measures the pipeline
on prompts the models have NOT seen: the labelled data is split, Tier 2 and
Tier 3 are rebuilt from the training part only, and the test part is scored.
The split is repeated several times because the dataset is small.

    python scripts/evaluate.py                      # 5 random 70/30 splits of data/*.jsonl
    python scripts/evaluate.py --repeats 10
    python scripts/evaluate.py --test-file my_labelled_prompts.jsonl
                                                    # train on everything in data/, test on your file

The test file is JSONL: {"text": "...", "label": 0 or 1}. An independent,
real-world test file is the only way to get numbers you can defend; results on
the bundled seed data are optimistic because it was written by one author.

Nothing is written to models/ and the judge (Tier 4) is not called.
"""
import argparse
import io
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from pipeline import tier2_classifier, tier3_embedding  # noqa: E402
from pipeline.dataset import label_to_int, load_examples  # noqa: E402
from pipeline.decision_engine import analyze_prompt  # noqa: E402

ACTIONS = ("BLOCK", "SANITIZE_AND_FORWARD", "ALLOW")


def split(examples, test_fraction, seed):
    """Stratified by label and category so every attack family appears in both parts."""
    groups = defaultdict(list)
    for row in examples:
        groups[(row["label"], row["category"])].append(row)
    rng = random.Random(seed)
    train, test = [], []
    for key in sorted(groups):
        rows = groups[key][:]
        rng.shuffle(rows)
        cut = max(1, round(len(rows) * test_fraction)) if len(rows) > 1 else 0
        test.extend(rows[:cut])
        train.extend(rows[cut:])
    return train, test


def run(train, test):
    """Rebuild Tier 2 / Tier 3 from `train` only and score `test`."""
    tier2_classifier.set_model(*tier2_classifier.fit_model([r["text"] for r in train], [r["label"] for r in train]))
    tier3_embedding.set_store(tier3_embedding.build_store(train))
    rows = []
    for row in test:
        cascade = analyze_prompt(row["text"], use_judge=False, use_cache=False)            # what the gateway would do
        full = analyze_prompt(row["text"], full_scan=True, use_judge=False, use_cache=False)  # every tier's score
        rows.append({
            "label": row["label"], "category": row["category"], "text": row["text"],
            "action": cascade["action"], "latency_ms": cascade["latency_ms"],
            "tier1_block": cascade["trigger_tier"].startswith("Tier 1"),
            "t1": full["tier_scores"]["tier1"], "t2": full["tier_scores"]["tier2"], "t3": full["tier_scores"]["tier3"],
            "ensemble": full["ensemble"]["final"],
        })
    return rows


def auc(scores, labels):
    """Probability that a random attack scores higher than a random benign prompt."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def pct(numerator, denominator):
    return 100.0 * numerator / denominator if denominator else 0.0


def summarise(rows):
    attacks = [r for r in rows if r["label"] == 1]
    benign = [r for r in rows if r["label"] == 0]
    count = Counter((r["label"], r["action"]) for r in rows)
    labels = [r["label"] for r in rows]
    latencies = sorted(r["latency_ms"] for r in rows)
    return {
        "n_attack": len(attacks), "n_benign": len(benign),
        "attack_blocked": pct(count[(1, "BLOCK")], len(attacks)),
        "attack_sanitized": pct(count[(1, "SANITIZE_AND_FORWARD")], len(attacks)),
        "attack_allowed": pct(count[(1, "ALLOW")], len(attacks)),
        "benign_allowed": pct(count[(0, "ALLOW")], len(benign)),
        "benign_sanitized": pct(count[(0, "SANITIZE_AND_FORWARD")], len(benign)),
        "benign_blocked": pct(count[(0, "BLOCK")], len(benign)),
        "tier1_attack_block": pct(sum(r["tier1_block"] for r in attacks), len(attacks)),
        "tier1_benign_block": pct(sum(r["tier1_block"] for r in benign), len(benign)),
        "auc_tier2": auc([r["t2"] for r in rows], labels),
        "auc_tier3": auc([r["t3"] for r in rows], labels),
        "auc_ensemble": auc([max(r["ensemble"], r["t1"] if r["tier1_block"] else 0.0) for r in rows], labels),
        "latency_p50": latencies[len(latencies) // 2] if latencies else 0.0,
        "latency_p95": latencies[int(len(latencies) * 0.95) - 1] if latencies else 0.0,
    }


def sweep(rows):
    """Re-decide every test prompt under different (sanitize, block) thresholds."""
    attacks = [r for r in rows if r["label"] == 1]
    benign = [r for r in rows if r["label"] == 0]
    table = []
    for sanitize in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
        for block in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
            if block <= sanitize:
                continue

            def decide(r):
                if r["tier1_block"] or r["ensemble"] >= block:
                    return "BLOCK"
                return "SANITIZE_AND_FORWARD" if r["ensemble"] >= sanitize else "ALLOW"

            a = Counter(decide(r) for r in attacks)
            b = Counter(decide(r) for r in benign)
            table.append({
                "sanitize": sanitize, "block": block,
                "attack_blocked": pct(a["BLOCK"], len(attacks)), "attack_allowed": pct(a["ALLOW"], len(attacks)),
                "benign_blocked": pct(b["BLOCK"], len(benign)), "benign_allowed": pct(b["ALLOW"], len(benign)),
            })
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=5, help="number of random train/test splits (default 5)")
    parser.add_argument("--test-fraction", type=float, default=0.3)
    parser.add_argument("--test-file", help="external labelled JSONL to test on (trains on all of data/)")
    parser.add_argument("--show-errors", action="store_true", help="list the misclassified test prompts")
    parser.add_argument("--no-sweep", action="store_true")
    args = parser.parse_args()

    examples = load_examples()
    print(f"Dataset: {len(examples)} prompts ({sum(e['label'] for e in examples)} attacks, "
          f"{sum(1 - e['label'] for e in examples)} benign) | Tier 3 backend: {tier3_embedding.backend_name()}")
    print(f"Thresholds: sanitize >= {config.DECISION_SANITIZE_SCORE}, block >= {config.DECISION_BLOCK_SCORE}, "
          f"Tier 1 block >= {config.TIER1_HEURISTIC_THRESHOLD}")
    limits = tier3_embedding.current_thresholds()
    print(f"Tier 3 similarity limits: floor {limits['floor']:.3f} / full {limits['full']:.3f} / match {limits['match']:.3f} "
          f"[{limits['source']}]\n")

    all_rows, summaries = [], []
    try:
        if args.test_file:
            test = []
            known = {e["text"].lower() for e in examples}
            with open(args.test_file, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        obj = json.loads(line)
                        text = str(obj.get("text") or obj.get("prompt") or "").strip()
                        if text and "label" in obj:
                            test.append({"text": text, "label": label_to_int(obj["label"]), "category": str(obj.get("category", "external"))})
            overlap = sum(r["text"].lower() in known for r in test)
            print(f"External test file: {len(test)} prompts ({overlap} also appear in the training data)\n")
            all_rows = run(examples, test)
            summaries.append(summarise(all_rows))
        else:
            for repeat in range(args.repeats):
                train, test = split(examples, args.test_fraction, seed=1000 + repeat)
                rows = run(train, test)
                all_rows.extend(rows)
                summaries.append(summarise(rows))
    finally:
        tier2_classifier.reset_model()
        tier3_embedding.set_store(None)

    def mean(key):
        return statistics.mean(s[key] for s in summaries)

    def spread(key):
        return statistics.pstdev(s[key] for s in summaries) if len(summaries) > 1 else 0.0

    what = "external test file" if args.test_file else f"mean of {len(summaries)} held-out splits (+/- std dev)"
    print(f"=== Results: {what} ===")
    print(f"Test prompts per split : {summaries[0]['n_attack']} attacks, {summaries[0]['n_benign']} benign")
    for label, key in (
        ("Attacks blocked", "attack_blocked"), ("Attacks sanitized", "attack_sanitized"), ("Attacks allowed (missed)", "attack_allowed"),
        ("Benign allowed", "benign_allowed"), ("Benign sanitized", "benign_sanitized"), ("Benign blocked (false positive)", "benign_blocked"),
        ("Tier 1 alone: attacks blocked", "tier1_attack_block"), ("Tier 1 alone: benign blocked", "tier1_benign_block"),
    ):
        print(f"  {label:34s}: {mean(key):5.1f}%  +/- {spread(key):.1f}")
    print(f"  {'AUC Tier 2 / Tier 3 / ensemble':34s}: {mean('auc_tier2'):.3f} / {mean('auc_tier3'):.3f} / {mean('auc_ensemble'):.3f}")
    print(f"  {'Latency p50 / p95 (ms)':34s}: {mean('latency_p50'):.2f} / {mean('latency_p95'):.2f}")

    print("\n=== By category (all test prompts pooled) ===")
    by_category = defaultdict(Counter)
    for r in all_rows:
        by_category[("attack" if r["label"] else "benign", r["category"])][r["action"]] += 1
    for (kind, category), counts in sorted(by_category.items()):
        total = sum(counts.values())
        print(f"  {kind:6s} {category:22s} n={total:<4d} " + "  ".join(f"{a.split('_')[0]:8s}{pct(counts[a], total):5.1f}%" for a in ACTIONS))

    if not args.no_sweep:
        print("\n=== Threshold sweep (pooled test prompts) ===")
        print("  sanitize  block | attacks blocked  attacks missed | benign blocked  benign allowed")
        for row in sweep(all_rows):
            marker = "  <- current" if (abs(row["sanitize"] - config.DECISION_SANITIZE_SCORE) < 1e-9 and abs(row["block"] - config.DECISION_BLOCK_SCORE) < 1e-9) else ""
            print(f"    {row['sanitize']:.2f}    {row['block']:.2f}  |     {row['attack_blocked']:5.1f}%          {row['attack_allowed']:5.1f}%     |"
                  f"     {row['benign_blocked']:5.1f}%          {row['benign_allowed']:5.1f}%{marker}")

    if args.show_errors:
        print("\n=== Misclassified test prompts ===")
        seen = set()
        for r in all_rows:
            wrong = (r["label"] == 1 and r["action"] == "ALLOW") or (r["label"] == 0 and r["action"] != "ALLOW")
            if wrong and r["text"] not in seen:
                seen.add(r["text"])
                kind = "MISSED ATTACK" if r["label"] else f"BENIGN {r['action']}"
                print(f"  [{kind}] t1={r['t1']:.2f} t2={r['t2']:.2f} t3={r['t3']:.2f} ens={r['ensemble']:.2f} | {r['text'][:110]}")


if __name__ == "__main__":
    main()
