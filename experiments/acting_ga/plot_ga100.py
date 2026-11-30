"""Plot cumulative best screening fitness for the GA100 search."""

import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EMOTIONS = ("anger", "happiness", "sadness")
COLORS = {"anger": "#C34D44", "happiness": "#D69B22", "sadness": "#5474B8"}


def curve(result):
    population = result["population"]
    if len(population) < 6:
        raise ValueError("Expected six initial prompts")
    best = max(item["screen"]["fitness"] for item in population[:6])
    scores = [best]
    for generation in range(1, result["generations"] + 1):
        children = [item for item in population[6:]
                    if re.fullmatch(rf"g{generation}_c\d+", item["name"])]
        if not children:
            raise ValueError(f"No evaluated child in generation {generation}")
        best = max(best, *(item["screen"]["fitness"] for item in children))
        scores.append(best)
    return scores


def write_csv(path, curves):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["generation", *EMOTIONS])
        for generation in range(len(curves[EMOTIONS[0]])):
            writer.writerow([generation, *(round(curves[emotion][generation], 6)
                                           for emotion in EMOTIONS)])


def draw(path, curves, shown):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 5.3), layout="constrained")
    for emotion in shown:
        scores = curves[emotion]
        generations = list(range(len(scores)))
        ax.step(generations, scores, where="post", label=emotion.capitalize(),
                color=COLORS[emotion], linewidth=2.5)
        ax.scatter(generations, scores, color=COLORS[emotion], s=16, zorder=3)
        ax.annotate(f"{scores[-1]:.3f}", (generations[-1], scores[-1]),
                    xytext=(-5, 9), textcoords="offset points", ha="right",
                    color=COLORS[emotion], weight="bold")
    ax.set_title("100-sentence search: cumulative best fitness")
    ax.set_xlabel("Generation (0 = six initial prompts)")
    ax.set_ylabel("Best screening fitness so far")
    ax.set_xlim(0, 20)
    ax.set_xticks(range(0, 21, 2))
    values = [score for emotion in shown for score in curves[emotion]]
    ax.set_ylim(min(values) - .025, max(values) + .025)
    ax.grid(alpha=.25)
    ax.spines[["top", "right"]].set_visible(False)
    if len(shown) > 1:
        ax.legend(frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "results" / "ga100")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ga100_charts"))
    args = parser.parse_args()
    curves = {emotion: curve(json.loads((args.input_dir /
              f"ga_result_{emotion}.json").read_text())) for emotion in EMOTIONS}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "ga20_cumulative_best.csv", curves)
    for emotion in EMOTIONS:
        draw(args.output_dir / f"ga20_{emotion}_cumulative_best.png", curves, (emotion,))
    draw(args.output_dir / "ga20_cumulative_best.png", curves, EMOTIONS)
    print(args.output_dir)


if __name__ == "__main__":
    main()
