"""Recompute the independent development comparison from paired score rows."""

import argparse
import json
import random
from pathlib import Path

METRICS = ("acting_score", "emotion2vec_target_prob", "rav_target_prob",
           "superb_target_prob", "wer", "speaker_cosine", "wpm")
DEFAULT_PAIRS = Path(__file__).resolve().parent / "results/independent_dev_pairs.jsonl"


def summarize_pairs(rows, bootstrap_samples=10000, seed=20261129):
    paired = {}
    for row in rows:
        if row["variant"] not in ("strong", "genetic"):
            raise ValueError(f"Unexpected variant: {row['variant']}")
        key = row["id"]
        paired.setdefault(key, {})
        if row["variant"] in paired[key]:
            raise ValueError(f"Duplicate pair row: {key}, {row['variant']}")
        paired[key][row["variant"]] = row
    if not paired or any(set(pair) != {"strong", "genetic"} for pair in paired.values()):
        raise ValueError("Every utterance must have strong and genetic rows")
    ids = sorted(paired)
    n = len(ids)
    result = {"n": n}
    for variant in ("strong", "genetic"):
        result[variant] = {metric: sum(paired[case_id][variant][metric] for case_id in ids) / n
                           for metric in METRICS}
    result["delta"] = {metric: result["genetic"][metric] - result["strong"][metric]
                       for metric in METRICS}
    differences = [paired[case_id]["genetic"]["acting_score"] -
                   paired[case_id]["strong"]["acting_score"] for case_id in ids]
    rng = random.Random(seed)
    estimates = sorted(sum(rng.choice(differences) for _ in range(n)) / n
                       for _ in range(bootstrap_samples))
    result["acting_delta_ci95"] = [estimates[int(.025 * bootstrap_samples)],
                                   estimates[int(.975 * bootstrap_samples) - 1]]
    result["meets_prespecified_delta_0_03"] = result["delta"]["acting_score"] >= .03
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.pairs.read_text().splitlines() if line.strip()]
    print(json.dumps(summarize_pairs(rows), indent=2))


if __name__ == "__main__":
    main()
