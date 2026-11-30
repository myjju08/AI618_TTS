"""Replay the full search and verify its charts stop at generation ten."""

import csv
import json
from pathlib import Path

import pytest

from experiments.acting_ga.ga_search import load_cases

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "acting_ga"


@pytest.mark.parametrize("emotion", ("anger", "happiness", "sadness"))
def test_ga100_replay_matches_published_search(emotion):
    from experiments.acting_ga.ga100 import CompressedReplayScores, run_class

    cases, screen_ids = load_cases(ROOT / "data" / "ga100_split_manifest.json")
    scores = CompressedReplayScores(ROOT / "data" / "ga100_replay_scores.jsonl.gz")
    actual = run_class(emotion, cases, screen_ids[emotion], scores)
    expected = json.loads((ROOT / "results" / "ga100" /
                           f"ga_result_{emotion}.json").read_text())

    assert actual["generations"] == expected["generations"] == 20
    assert actual["screen_ids"] == expected["screen_ids"]
    assert actual["dev_finalists"] == expected["dev_finalists"]
    assert actual["winner"] == expected["winner"]
    assert actual["winner_text"] == expected["winner_text"]
    assert len(actual["population"]) == len(expected["population"]) == 86
    for candidate, reference in zip(actual["population"], expected["population"]):
        assert candidate["name"] == reference["name"]
        assert candidate["genes"] == reference["genes"]
        assert candidate["text"] == reference["text"]
        assert candidate["parents"] == reference["parents"]
        for stage in ("screen", "dev"):
            if stage in reference:
                assert candidate[stage]["fitness"] == pytest.approx(reference[stage]["fitness"])
                assert candidate[stage]["emotion_prob"] == pytest.approx(reference[stage]["emotion_prob"])
                assert candidate[stage]["wer"] == pytest.approx(reference[stage]["wer"])
                assert len(candidate[stage]["case_scores"]) == (100 if stage == "screen" else 12)


def test_generation_curves_match_published_chart_data():
    from experiments.acting_ga.plot_ga100 import curve

    results = ROOT / "results" / "ga100"
    by_emotion = {
        emotion: curve(json.loads((results / f"ga_result_{emotion}.json").read_text()))
        for emotion in ("anger", "happiness", "sadness")
    }
    with (results / "ga100_g10_cumulative_best.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 11
    for row in rows:
        generation = int(row["generation"])
        for emotion, scores in by_emotion.items():
            assert float(row[emotion]) == pytest.approx(scores[generation], abs=5e-7)

    sadness_result = json.loads((results / "ga_result_sadness.json").read_text())
    assert len(curve(sadness_result, max_generation=20)) == 21
    assert curve(sadness_result, max_generation=20)[-1] > by_emotion["sadness"][-1]


def test_replay_archive_covers_full_search_and_dev_scores():
    from experiments.acting_ga.ga100 import CompressedReplayScores

    scores = CompressedReplayScores(ROOT / "data" / "ga100_replay_scores.jsonl.gz")
    assert len(scores.rows) == 3 * (6 + 4 * 20) * 100 + 3 * 5 * 12


def test_chart_command_writes_only_ten_generation_outputs(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from experiments.acting_ga import plot_ga100

    monkeypatch.setattr("sys.argv", ["plot_ga100", "--output-dir", str(tmp_path)])
    plot_ga100.main()
    assert {path.name for path in tmp_path.iterdir()} == {
        "ga100_g10_cumulative_best.csv",
        "ga100_g10_cumulative_best.png",
        "ga100_g10_anger_cumulative_best.png",
        "ga100_g10_happiness_cumulative_best.png",
        "ga100_g10_sadness_cumulative_best.png",
    }
    with (tmp_path / "ga100_g10_cumulative_best.csv").open(newline="") as handle:
        assert [int(row["generation"]) for row in csv.DictReader(handle)] == list(range(11))
