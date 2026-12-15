"""Replayable genetic search over three-clause acting instructions.

The search constants and candidate order match the completed GA10 experiment.
Run ``python -m experiments.acting_ga.ga_search --help`` from the repo root.
"""

import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path

EMOTIONS = ("anger", "happiness", "sadness")
DEFAULT_ROOT = Path(__file__).resolve().parent
SEED_POLICY = {
    "anger": "Make the anger and frustration unmistakably audible. Give the key complaint a firm, emphatic edge while keeping the voice believable and the words clear.",
    "happiness": "Make the joy and excitement unmistakably audible. Brighten the tone and lift the energy on the good news while keeping the voice believable and the words clear.",
    "sadness": "Make the sadness unmistakably audible. Let the loss or disappointment carry restrained emotional weight while keeping the voice believable and the words clear.",
}
GEPA_ALT = {
    "anger": "Emphasize the anger with a strong, clear tone and deliberate pace—let each word land with weight, especially in the complaint. Keep the voice natural and grounded so the emotion feels real, not forced.",
    "happiness": "Make the voice sound warm, lively, and genuinely excited—use a bright, natural tone with clear pacing and full expression, without rushing or slowing down, so the happiness feels real and the words stay perfectly clear.",
    "sadness": "Let the sadness show naturally through tone and pacing—soft, quiet, and weighted with genuine sorrow, without forcing it or slowing down.",
}
BANKS = {
    "anger": (
        ("Sound genuinely angry about the situation", "Let clear frustration come through",
         "Convey an unmistakably irritated complaint", "Sound sharply upset but believable",
         "Let controlled impatience be audible"),
        ("Give the key complaint a firm edge", "Put sharp emphasis on the disputed words",
         "Keep the delivery grounded and direct", "Use a firm natural rhythm",
         "Let the strongest words land with weight"),
    ),
    "happiness": (
        ("Sound genuinely delighted and pleased", "Let warm excitement be unmistakable",
         "Convey spontaneous joy with an easy smile in the voice",
         "Express bright happiness with lively energy", "Sound warmly thrilled by the good news"),
        ("Lift the good-news words with natural pitch movement",
         "Keep the tone lively and conversational",
         "Let excitement rise on the key phrase, then settle naturally",
         "Use a bright tone and relaxed rhythmic flow",
         "Put a clear happy emphasis on the main point"),
    ),
    "sadness": (
        ("Sound quietly sad and vulnerable", "Convey sincere disappointment",
         "Let restrained grief be audible", "Express gentle regret and sorrow",
         "Sound moved by the loss without forcing it"),
        ("Give the final phrase a little emotional weight",
         "Keep the tone soft but the pace natural",
         "Use a reflective tone without dragging the words",
         "Let the vulnerable words carry the feeling",
         "Deliver the thought gently and conversationally"),
    ),
}
CLARITY = (
    "Speak every word clearly and completely at a normal pace",
    "Keep the sentence fluent and every word intact",
    "Avoid stretched syllables and keep words crisp",
    "Preserve natural pronunciation and the same voice",
    "Speak fluidly without adding or dropping words",
)


def load_cases(manifest_path, meld_dir=None):
    """Load manifest cases, optionally attaching verified MELD CSV utterances."""
    manifest = json.loads(Path(manifest_path).read_text())
    lookup = {}
    if meld_dir is not None:
        for split, rows in manifest["splits"].items():
            if not rows:
                continue
            path = Path(meld_dir) / f"{split}_sent_emo.csv"
            with path.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    key = f"{split}_{int(row['Dialogue_ID'])}_{int(row['Utterance_ID'])}"
                    lookup[key] = re.sub(r"\s+", " ", row["Utterance"].replace("’", "'").replace("‘", "'")).strip()
    cases = {}
    for split, rows in manifest["splits"].items():
        cases[split] = []
        for row in rows:
            case = {"id": row["id"], "emotion": row["emotion"], "split": split}
            if meld_dir is not None:
                text = lookup.get(row["id"])
                if text is None:
                    raise KeyError(f"Missing MELD utterance: {row['id']}")
                if hashlib.sha256(text.encode()).hexdigest() != row["text_sha256"]:
                    raise ValueError(f"MELD text hash mismatch: {row['id']}")
                case["text"] = text
            cases[split].append(case)
    return cases, manifest["screen_ids"]


class ReplayScores:
    """Recorded per-utterance scores; no models or MELD text needed."""

    def __init__(self, path):
        self.rows = {}
        for line in Path(path).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                self.rows[(row["id"], row["instruction"], int(row["seed"]))] = row
        self.seed = 2027

    def score(self, case, instruction):
        key = (case["id"], instruction, self.seed)
        if key not in self.rows:
            raise KeyError(f"Missing recorded score: {case['id']} / {instruction[:45]}")
        return self.rows[key]


def render(genes):
    return " ".join(gene.rstrip(" .!") + "." for gene in genes)


def make(name, genes, text=None, origin="initial", parents=()):
    return {"name": name, "genes": list(genes), "text": text or render(genes),
            "origin": origin, "parents": list(parents)}


def initial(emotion):
    affect, delivery = BANKS[emotion]
    return [
        make("strong", (f"Make {emotion} unmistakably audible",
                        "Keep the expression natural and clear",
                        "Say every word completely"), text=SEED_POLICY[emotion]),
        make("gepa", (f"Convey believable {emotion}",
                      "Let the feeling emerge through natural tone and pacing",
                      "Keep the words clear"), text=GEPA_ALT[emotion]),
        make("variant_1", (affect[0], delivery[0], CLARITY[0])),
        make("variant_2", (affect[1], delivery[1], CLARITY[1])),
        make("variant_3", (affect[2], delivery[2], CLARITY[2])),
        make("variant_4", (affect[3], delivery[3], CLARITY[3])),
    ]


def stat(rows):
    n = len(rows)
    return {"n": n,
            "fitness": sum(row["score"] for row in rows) / n,
            "emotion_prob": sum(row["emotion2vec_target_prob"] for row in rows) / n,
            "wer": sum(row["wer"] for row in rows) / n,
            "wpm": sum(row["wpm"] for row in rows) / n,
            "quality_pass": sum(row["wer"] <= .1 and 100 <= row["wpm"] <= 230
                                for row in rows)}


def evaluate(candidate, cases, evaluator):
    return stat([evaluator.score(case, candidate["text"]) for case in cases])


def tournament(population, rng):
    return max(rng.sample(population, min(3, len(population))),
               key=lambda item: item["screen"]["fitness"])


def child(emotion, population, generation, index, rng):
    affect, delivery = BANKS[emotion]
    existing = {candidate["text"] for candidate in population}
    for _ in range(100):
        first, second = tournament(population, rng), tournament(population, rng)
        genes = [first["genes"][0], second["genes"][1], rng.choice(CLARITY)]
        slot = rng.randrange(3)
        genes[slot] = rng.choice((affect, delivery, CLARITY)[slot])
        prompt = render(genes)
        if prompt not in existing:
            return make(f"g{generation}_c{index}", genes, origin="crossover+mutation",
                        parents=(first["name"], second["name"]))
    raise RuntimeError("No novel genetic child")


def run_class(emotion, cases, screen_ids, evaluator, generations=10, children=4):
    """Search one class, matching the GA10 screening and selection protocol."""
    if emotion not in EMOTIONS:
        raise ValueError(f"Unsupported emotion: {emotion}")
    if generations < 1 or children < 1:
        raise ValueError("generations and children must be positive")
    rng = random.Random(20261129)
    train = [case for case in cases["train"] if case["emotion"] == emotion]
    dev = [case for case in cases["dev"] if case["emotion"] == emotion]
    by_id = {case["id"]: case for case in train}
    screen = [by_id[case_id] for case_id in screen_ids]
    population = initial(emotion)
    for candidate in population:
        candidate["screen"] = evaluate(candidate, screen, evaluator)
    baseline = population[0]["screen"]
    for generation in range(1, generations + 1):
        for index in range(children):
            candidate = child(emotion, population, generation, index, rng)
            candidate["screen"] = evaluate(candidate, screen, evaluator)
            population.append(candidate)
        leader = max(population, key=lambda item: item["screen"]["fitness"])
        if generation == 5:
            promising = (leader["screen"]["fitness"] >= baseline["fitness"] + .03 or
                         (leader["screen"]["emotion_prob"] >= baseline["emotion_prob"] + .05 and
                          leader["screen"]["wer"] <= baseline["wer"] + .03))
            if not promising:
                break
    ranked = sorted(population, key=lambda item: item["screen"]["fitness"], reverse=True)
    full = [population[0]] + [item for item in ranked if item["name"] != "strong"][:6]
    for candidate in full:
        candidate["train_full"] = evaluate(candidate, train, evaluator)
    ranked_full = sorted(full, key=lambda item: item["train_full"]["fitness"], reverse=True)
    finalists = [population[0]] + [item for item in ranked_full if item["name"] != "strong"][:4]
    for candidate in finalists:
        candidate["dev"] = evaluate(candidate, dev, evaluator)
    base = population[0]["dev"]
    eligible = [item for item in finalists if item["name"] != "strong" and
                item["dev"]["fitness"] >= base["fitness"] + .05 and
                item["dev"]["emotion_prob"] > base["emotion_prob"] and
                item["dev"]["wer"] <= base["wer"] + .03]
    winner = max(eligible, key=lambda item: item["dev"]["fitness"]) if eligible else population[0]
    return {"emotion": emotion, "generations": generation, "population": population,
            "screen_ids": list(screen_ids), "full_train_candidates": [x["name"] for x in full],
            "dev_finalists": [x["name"] for x in finalists],
            "winner": winner["name"], "winner_text": winner["text"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("replay", "live"), default="replay")
    parser.add_argument("--emotion", choices=EMOTIONS, help="Default: all three emotions")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_ROOT / "data/split_manifest.json")
    parser.add_argument("--scores", type=Path, default=DEFAULT_ROOT / "data/ga10_replay_scores.jsonl")
    parser.add_argument("--meld-dir", type=Path, help="Directory containing official MELD train/dev CSVs")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/acting_ga"))
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--children", type=int, default=4)
    parser.add_argument("--tts-model", default="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
    parser.add_argument("--ser-model", default="iic/emotion2vec_plus_base")
    parser.add_argument("--asr-model", default="openai/whisper-base.en")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.backend == "live" and args.meld_dir is None:
        parser.error("--backend live requires --meld-dir")
    cases, screen_ids = load_cases(args.manifest, args.meld_dir)
    if args.backend == "replay":
        evaluator = ReplayScores(args.scores)
    else:
        from .audio_evaluator import LiveEvaluator
        evaluator = LiveEvaluator(args.output_dir, args.tts_model, args.ser_model,
                                  args.asr_model, args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for emotion in ((args.emotion,) if args.emotion else EMOTIONS):
        result = run_class(emotion, cases, screen_ids[emotion], evaluator,
                           args.generations, args.children)
        path = args.output_dir / f"ga_{emotion}.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(f"{emotion}: {result['winner']} → {path}")


if __name__ == "__main__":
    main()
