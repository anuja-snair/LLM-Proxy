"""
Measure the Tier 3 similarity limits for the embedding backend that is installed.

Cosine similarity means something different for every embedding model, so the
three Tier 3 limits (floor / full / known-attack threshold) cannot be guessed:
this script measures them on held-out data and saves them to
models/tier3_calibration.json, where Tier 3 picks them up automatically.

Run it once after installing or changing the embedding model, and again after
adding a lot of new data:

    python scripts/tune_tier3.py            # measure, save, print the result
    python scripts/tune_tier3.py --dry-run  # measure and print only

How it works: the labelled prompts are split 70/30 several times. For each
split the test prompts (whole, and sentence by sentence, as the gateway scores
them) are compared with the training prompts only, candidate limits are tried,
and every candidate is scored with the real ensemble formula.
The winner is the candidate with the best
    attacks blocked - 2 x benign blocked - 2 x attacks missed - 0.5 x benign sanitized
(percentage points), i.e. it is not allowed to buy detection with false positives.
"""
import argparse
import io
import itertools
import json
import sys
import time
from pathlib import Path

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import config  # noqa: E402
from evaluate import split  # noqa: E402
from pipeline import tier2_classifier, tier3_embedding  # noqa: E402
from pipeline.dataset import load_examples  # noqa: E402
from pipeline.normalizer import normalize, scan_segments  # noqa: E402
from pipeline.tier1_heuristic import evaluate_tier1  # noqa: E402

TOP_K = 5


def collect(repeats: int, test_fraction: float):
    """
    Raw, threshold-free measurements for every held-out prompt, mirroring what the
    gateway does: each prompt is scored as a whole and sentence by sentence, and
    its riskiest part decides.
    Returns (prompts, parts, n_examples) where `prompts` has one row per held-out
    prompt and `parts` one row per scored part, pointing back at its prompt.
    """
    examples = load_examples()
    for index, row in enumerate(examples):
        row["index"] = index
    norms = [normalize(row["text"]) for row in examples]
    prepared = [n.analysis_text for n in norms]
    parts_of = [scan_segments(text, config.SCAN_WINDOW_WORDS, config.SCAN_MAX_WINDOWS, config.SCAN_SENTENCES,
                              config.SCAN_MAX_SENTENCES, config.SCAN_MIN_SENTENCE_WORDS) or [text] for text in prepared]

    # Embed every distinct text once (whole prompts are the reference set, parts are the queries).
    unique = {}
    for text in prepared:
        unique.setdefault(text, len(unique))
    for parts in parts_of:
        for part in parts:
            unique.setdefault(part, len(unique))
    print(f"Embedding {len(examples)} prompts ({len(unique)} texts incl. sentences) with {tier3_embedding.backend_name()} ...")
    started = time.perf_counter()
    vectors = tier3_embedding.embed_texts(list(unique))
    print(f"  done in {time.perf_counter() - started:.1f}s (dimension {vectors.shape[1]})")
    reference = vectors[[unique[text] for text in prepared]]

    tier1 = [evaluate_tier1(row["text"], norm) for row, norm in zip(examples, norms)]
    labels = np.array([row["label"] for row in examples])

    prompt_rows, part_rows = [], []
    for repeat in range(repeats):
        train, test = split(examples, test_fraction, seed=1000 + repeat)
        train_idx = np.array([r["index"] for r in train])
        train_labels = labels[train_idx]
        model = tier2_classifier.fit_model([r["text"] for r in train], [r["label"] for r in train])

        for row in test:
            index = row["index"]
            candidates = [prepared[index]] + [part for part in parts_of[index] if part != prepared[index]]
            tier2 = float(tier2_classifier.predict_proba(candidates, model=model, prepared=True).max())
            owner = len(prompt_rows)
            prompt_rows.append((labels[index], tier1[index]["score"], float(tier1[index]["is_match"]), tier2))

            queries = vectors[[unique[part] for part in parts_of[index]]]
            sims = queries @ reference[train_idx].T
            attack_sim = sims[:, train_labels == 1].max(axis=1)
            benign_sim = sims[:, train_labels == 0].max(axis=1)
            top = np.argsort(-sims, axis=1)[:, :TOP_K]
            weights = np.clip(np.take_along_axis(sims, top, axis=1), 0.0, None)
            vote = (weights * train_labels[top]).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-9)
            for position in range(len(queries)):
                part_rows.append((owner, float(attack_sim[position]), float(benign_sim[position]), float(vote[position])))
    return np.array(prompt_rows, dtype=float), np.array(part_rows, dtype=float), len(examples)


def outcome(prompts, parts, floor, full, match):
    """Apply the Tier 3 scoring and the ensemble to the measurements; return rates in percent."""
    label, t1, t1_block, t2 = prompts.T
    owner = parts[:, 0].astype(int)
    sim, benign_sim, vote = parts[:, 1], parts[:, 2], parts[:, 3]

    part_match = (sim >= match) & (sim >= benign_sim)
    closeness = np.clip((sim - floor) / max(1e-6, full - floor), 0.0, 1.0)
    part_score = np.where(part_match, 1.0, vote * closeness)
    t3 = np.zeros(len(prompts))
    np.maximum.at(t3, owner, part_score)                 # the riskiest part of each prompt decides
    is_match = np.zeros(len(prompts), dtype=bool)
    np.logical_or.at(is_match, owner, part_match)

    w2, w3 = config.ENSEMBLE_WEIGHT_TIER2, config.ENSEMBLE_WEIGHT_TIER3
    base = (w2 * t2 + w3 * t3) / (w2 + w3)
    score = 1.0 - (1.0 - base) * (1.0 - config.ENSEMBLE_WEIGHT_TIER1 * t1)
    score = np.where(is_match, np.maximum(score, config.DECISION_BLOCK_SCORE), score)

    block = (t1_block > 0) | (score >= config.DECISION_BLOCK_SCORE)
    allow = ~block & (score < config.DECISION_SANITIZE_SCORE)
    attack, benign = label == 1, label == 0
    result = {
        "attacks_blocked": 100.0 * block[attack].mean(),
        "attacks_missed": 100.0 * allow[attack].mean(),
        "benign_blocked": 100.0 * block[benign].mean(),
        "benign_allowed": 100.0 * allow[benign].mean(),
    }
    result["benign_sanitized"] = 100.0 - result["benign_blocked"] - result["benign_allowed"]
    result["objective"] = (result["attacks_blocked"] - 2.0 * result["benign_blocked"]
                           - 2.0 * result["attacks_missed"] - 0.5 * result["benign_sanitized"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--test-fraction", type=float, default=0.3)
    parser.add_argument("--dry-run", action="store_true", help="print the result without saving it")
    args = parser.parse_args()

    backend = tier3_embedding.backend_name()
    prompts, parts, n_prompts = collect(args.repeats, args.test_fraction)
    # Similarity of each prompt's closest-matching part to a known attack.
    best_sim = np.zeros(len(prompts))
    np.maximum.at(best_sim, parts[:, 0].astype(int), parts[:, 1])
    attack_sim = best_sim[prompts[:, 0] == 1]
    benign_sim = best_sim[prompts[:, 0] == 0]

    def pct(values, q):
        return float(np.percentile(values, q))

    print(f"\nSimilarity of held-out prompts to their nearest KNOWN ATTACK ({len(prompts)} measurements)")
    print("                     p10    p25    p50    p75    p90    p99    max")
    for name, values in (("attack prompts ", attack_sim), ("benign prompts ", benign_sim)):
        print(f"  {name}   " + "  ".join(f"{pct(values, q):.3f}" for q in (10, 25, 50, 75, 90, 99, 100)))

    # Candidate limits come from the measured distributions, so the search fits any embedding model.
    floors = sorted({round(pct(benign_sim, q), 3) for q in (10, 25, 50, 75)})
    fulls = sorted({round(pct(attack_sim, q), 3) for q in (25, 50, 75, 90)})
    matches = sorted({round(min(0.97, v), 3) for v in (pct(benign_sim, 99), float(benign_sim.max()), float(benign_sim.max()) + 0.05)})

    candidates = []
    for floor, full, match in itertools.product(floors, fulls, matches):
        if full - floor < 0.03 or match < full:
            continue
        candidates.append(({"floor": floor, "full": full, "match": match}, outcome(prompts, parts, floor, full, match)))
    if not candidates:
        print("\nNo usable candidate found (attack and benign similarities overlap completely). Nothing saved.")
        return 1
    candidates.sort(key=lambda item: -item[1]["objective"])

    current = tier3_embedding.current_thresholds()
    current_result = outcome(prompts, parts, current["floor"], current["full"], current["match"])

    def line(tag, limits, result):
        return (f"  {tag:9s} floor {limits['floor']:.3f}  full {limits['full']:.3f}  match {limits['match']:.3f} |"
                f"  attacks blocked {result['attacks_blocked']:5.1f}%  missed {result['attacks_missed']:4.1f}% |"
                f"  benign blocked {result['benign_blocked']:4.1f}%  sanitized {result['benign_sanitized']:5.1f}%  allowed {result['benign_allowed']:5.1f}%")

    print("\nHeld-out results (Tiers 1-3, no judge)")
    print(line("in use", current, current_result) + f"   [{current['source']}]")
    for rank, (limits, result) in enumerate(candidates[:5], start=1):
        print(line(f"option {rank}", limits, result))

    best_limits, best_result = candidates[0]
    if current_result["objective"] >= best_result["objective"]:
        print("\nThe limits already in use are at least as good as every candidate: nothing to change.")
        best_limits = {k: current[k] for k in ("floor", "full", "match")}
        best_result = current_result

    if args.dry_run:
        print("\n--dry-run: nothing saved.")
        return 0

    path = config.TIER3_CALIBRATION_PATH
    saved = {}
    if path.exists():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            saved = {}
    saved[backend] = {
        **best_limits,
        "tuned_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_prompts": n_prompts,
        "held_out": {k: round(v, 2) for k, v in best_result.items() if k != "objective"},
    }
    path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    print(f"\nSaved limits for '{backend}' to {path.name}: "
          f"floor {best_limits['floor']:.3f}, full {best_limits['full']:.3f}, match {best_limits['match']:.3f}")
    print("Restart the gateway to use them. Check the full picture with: python scripts/evaluate.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
