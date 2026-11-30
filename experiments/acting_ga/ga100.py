"""Replay or rerun the MELD 100-sentence, 20-generation acting prompt search.

Recorded scores replay the original genetic search without downloading models.
Live mode uses the published MELD split manifest and generates new audio.
"""

import argparse
import gzip
import json
import random
from pathlib import Path

from .ga_search import EMOTIONS, child, initial, load_cases

ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "data" / "ga100_split_manifest.json"
DEFAULT_SCORES = ROOT / "data" / "ga100_replay_scores.jsonl.gz"


class CompressedReplayScores:
    """Published per-utterance scores, keyed by utterance, prompt, and seed."""

    def __init__(self, path):
        self.seed = 2027
        self.rows = {}
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    key = (row["id"], row["instruction"], int(row["seed"]))
                    if key in self.rows:
                        raise ValueError(f"Duplicate replay score: {key[0]}")
                    self.rows[key] = row

    def score(self, case, instruction):
        key = (case["id"], instruction, self.seed)
        if key not in self.rows:
            raise KeyError(f"Missing recorded score: {case['id']} / {instruction[:45]}")
        return self.rows[key]


def evaluate(candidate, cases, evaluator):
    rows = [evaluator.score(case, candidate["text"]) for case in cases]
    n = len(rows)
    return {
        "n": n,
        "fitness": sum(row["score"] for row in rows) / n,
        "emotion_prob": sum(row["emotion2vec_target_prob"] for row in rows) / n,
        "wer": sum(row["wer"] for row in rows) / n,
        "wpm": sum(row["wpm"] for row in rows) / n,
        "quality_pass": sum(row["wer"] <= .1 and 100 <= row["wpm"] <= 230
                            for row in rows),
        "case_scores": {row["id"]: row["score"] for row in rows},
    }


def run_class(emotion, cases, screen_ids, evaluator, generations=20, children=4):
    if emotion not in EMOTIONS:
        raise ValueError(f"Unsupported emotion: {emotion}")
    if generations < 1 or children < 1:
        raise ValueError("generations and children must be positive")
    train = {case["id"]: case for case in cases["train"] if case["emotion"] == emotion}
    screen = [train[case_id] for case_id in screen_ids]
    dev = [case for case in cases["dev"] if case["emotion"] == emotion]
    if len(screen) != 100 or len(dev) != 12:
        raise ValueError(f"Expected 100 train and 12 dev cases for {emotion}")

    rng = random.Random(20261129)
    population = initial(emotion)
    for candidate in population:
        candidate["screen"] = evaluate(candidate, screen, evaluator)
    for generation in range(1, generations + 1):
        for index in range(children):
            candidate = child(emotion, population, generation, index, rng)
            candidate["screen"] = evaluate(candidate, screen, evaluator)
            population.append(candidate)

    ranked = sorted(population, key=lambda item: item["screen"]["fitness"], reverse=True)
    finalists = [population[0]] + [item for item in ranked if item["name"] != "strong"][:4]
    for candidate in finalists:
        candidate["dev"] = evaluate(candidate, dev, evaluator)
    baseline = population[0]["dev"]
    eligible = [item for item in finalists if item["name"] != "strong"
                and item["dev"]["fitness"] >= baseline["fitness"] + .05
                and item["dev"]["emotion_prob"] > baseline["emotion_prob"]
                and item["dev"]["wer"] <= baseline["wer"] + .03]
    winner = max(eligible, key=lambda item: item["dev"]["fitness"]) if eligible else population[0]
    return {
        "emotion": emotion,
        "generations": generations,
        "screen_n": len(screen),
        "population": population,
        "screen_ids": list(screen_ids),
        "dev_finalists": [item["name"] for item in finalists],
        "winner": winner["name"],
        "winner_text": winner["text"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("replay", "live"), default="replay")
    parser.add_argument("--emotion", choices=EMOTIONS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--meld-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ga100"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--children", type=int, default=4)
    parser.add_argument("--tts-model", default="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
    parser.add_argument("--ser-model", default="iic/emotion2vec_plus_base")
    parser.add_argument("--asr-model", default="openai/whisper-base.en")
    args = parser.parse_args()
    if args.backend == "live" and args.meld_dir is None:
        parser.error("--backend live requires --meld-dir")

    cases, screen_ids = load_cases(args.manifest, args.meld_dir)
    if args.backend == "replay":
        evaluator = CompressedReplayScores(args.scores)
    else:
        from .audio_evaluator import LiveEvaluator
        evaluator = LiveEvaluator(args.output_dir, args.tts_model, args.ser_model,
                                  args.asr_model, args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for emotion in ((args.emotion,) if args.emotion else EMOTIONS):
        result = run_class(emotion, cases, screen_ids[emotion], evaluator,
                           args.generations, args.children)
        output = args.output_dir / f"ga_result_{emotion}.json"
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(f"{emotion}: {result['winner']} → {output}")


if __name__ == "__main__":
    main()
