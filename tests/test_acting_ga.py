"""Checks that the published GA trace replays the original experiment."""

import csv
import hashlib
import json
from pathlib import Path

import pytest

from experiments.acting_ga.audio_evaluator import score_row, word_error_rate
from experiments.acting_ga.ga_search import ReplayScores, load_cases, run_class
from experiments.acting_ga.report import summarize_pairs

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "acting_ga"


def test_published_scores_replay_original_winners_and_stages():
    cases, screen_ids = load_cases(ROOT / "data" / "split_manifest.json")
    scores = ReplayScores(ROOT / "data" / "ga10_replay_scores.jsonl")
    expected = json.loads((ROOT / "results" / "ga10_summary.json").read_text())

    for emotion, original in expected["search"].items():
        actual = run_class(emotion, cases, screen_ids[emotion], scores)
        assert actual["winner"] == original["winner"]
        assert actual["winner_text"] == original["winner_text"]
        assert actual["generations"] == original["generations"] == 10
        assert actual["screen_ids"] == original["screen_ids"]
        assert actual["full_train_candidates"] == original["full_train_candidates"]
        assert actual["dev_finalists"] == original["dev_finalists"]
        assert len(actual["population"]) == len(original["population"]) == 46
        for candidate, reference in zip(actual["population"], original["population"]):
            assert candidate["name"] == reference["name"]
            assert candidate["genes"] == reference["genes"]
            assert candidate["text"] == reference["text"]
            assert candidate["parents"] == reference["parents"]
            for stage in ("screen", "train_full", "dev"):
                if stage in reference:
                    assert candidate[stage]["fitness"] == pytest.approx(reference[stage]["fitness"])
                    assert candidate[stage]["emotion_prob"] == pytest.approx(reference[stage]["emotion_prob"])
                    assert candidate[stage]["wer"] == pytest.approx(reference[stage]["wer"])


def test_missing_replay_score_fails(tmp_path):
    empty_scores = tmp_path / "empty.jsonl"
    empty_scores.write_text("")
    cases, screen_ids = load_cases(ROOT / "data" / "split_manifest.json")
    with pytest.raises(KeyError, match="Missing recorded score"):
        run_class("anger", cases, screen_ids["anger"], ReplayScores(empty_scores))


def test_meld_csv_hash_check(tmp_path):
    clean_text = "I'm happy."
    manifest = {
        "splits": {"train": [{"id": "train_1_2", "emotion": "happiness",
                              "text_sha256": hashlib.sha256(clean_text.encode()).hexdigest()}],
                   "dev": []},
        "screen_ids": {"happiness": ["train_1_2"]},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with (tmp_path / "train_sent_emo.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=["Dialogue_ID", "Utterance_ID", "Utterance"])
        writer.writeheader()
        writer.writerow({"Dialogue_ID": 1, "Utterance_ID": 2, "Utterance": "I’m happy. "})
    cases, _ = load_cases(path, tmp_path)
    assert cases["train"][0]["text"] == clean_text

    manifest["splits"]["train"][0]["text_sha256"] = "bad"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="hash mismatch"):
        load_cases(path, tmp_path)


def test_original_quality_score_and_wer():
    assert word_error_rate("I'm happy", "I am happy") == 0.3333
    assert score_row(0.8, 0.10, 240) == pytest.approx(0.8 - 0.075 - 10 / 120)


def test_independent_dev_rows_reproduce_published_means():
    rows = [json.loads(line) for line in
            (ROOT / "results" / "independent_dev_pairs.jsonl").read_text().splitlines()]
    actual = summarize_pairs(rows)
    expected = json.loads((ROOT / "results" / "ga10_summary.json").read_text())["independent_dev"]
    assert actual["n"] == 36
    for variant, key in (("strong", "baseline"), ("genetic", "genetic")):
        for metric in ("acting_score", "emotion2vec_target_prob", "rav_target_prob",
                       "superb_target_prob", "wer", "speaker_cosine", "wpm"):
            assert actual[variant][metric] == pytest.approx(expected[key][metric])
