"""The figure in the README, from results/evaluation.json.

    python3 scripts/plot.py        (after evaluate.py)
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
BLUE, PALE, RED, GREY, GREEN, ORANGE = "#1a73e8", "#a8c7fa", "#d93025", "#5f6368", "#188038", "#f29900"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=pathlib.Path, default=ROOT / "results/evaluation.json")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/overview.png")
    arguments = parser.parse_args()
    if not arguments.results.exists():
        raise SystemExit(f"{arguments.results} is missing: run `python3 train.py --run main` and then `python3 evaluate.py` first")
    results = json.loads(arguments.results.read_text())
    methods, runs = results["methods"], results["runs"]
    figure, (finding, needs, sizes) = plt.subplots(1, 3, figsize=(16, 4.9))

    rows = [("Word counting\n(BM25)", methods["BM25"]), ("Word counting\n(TF-IDF)", methods["TF-IDF cosine"]),
            ("Trained\nembedding", runs["main"]), ("Embedding and\nBM25 fused", methods["BM25 fused with the embedding"])]
    where = np.arange(len(rows))
    finding.bar(where - 0.2, [100 * row["first"] for _, row in rows], 0.4, color=BLUE, label="first")
    finding.bar(where + 0.2, [100 * row["in_first_ten"] for _, row in rows], 0.4, color=PALE, label="in the first ten")
    for x, (_, row) in zip(where, rows):
        finding.text(x - 0.2, 100 * row["first"] + 1.5, f"{100 * row['first']:.1f}", ha="center", fontsize=8.5)
    finding.set_xticks(where)
    finding.set_xticklabels([name for name, _ in rows], fontsize=8.5)
    finding.set_ylabel(f"a story's own second half, among {results['stories']:,} (%)")
    finding.set_title("Finding the rest of a story from its first half")
    finding.legend(frameon=False, fontsize=9, loc="upper left")

    # Only the runs that have been trained and scored are drawn: the main one is enough for a figure.
    rows = [("As trained", runs["main"], BLUE)]
    rows += [(name, runs[run], ORANGE) for name, run in (("Batches of 32,\nnot 256", "small-batch"), ("A tenth of\nthe stories", "tenth")) if run in runs]
    rows.append(("Words of each\nfirst half scrambled", runs["main"]["words_scrambled"], GREY))
    colours = [colour for _, _, colour in rows]
    rows = [(name, row) for name, row, _ in rows]
    where = np.arange(len(rows))
    needs.bar(where, [100 * row["first"] for _, row in rows], 0.55, color=colours)
    for x, (_, row) in zip(where, rows):
        needs.text(x, 100 * row["first"] + 1.5, f"{100 * row['first']:.1f}", ha="center", fontsize=8.5)
    needs.axhline(100 * methods["BM25"]["first"], color=GREY, lw=1, ls="--")
    needs.text(len(rows) - 1.5, 100 * methods["BM25"]["first"] + 1.5, "BM25", color=GREY, fontsize=8.5, ha="center")
    needs.set_xticks(where)
    needs.set_xticklabels([name for name, _ in rows], fontsize=8.5)
    needs.set_ylabel("comes first (%)")
    needs.set_title("What it needs, and what it ignores")

    listed = [int(size) for size in runs["main"]["by_size"]]
    sizes.plot(listed, [100 * runs["main"]["by_size"][str(size)]["first"] for size in listed], "o-", color=BLUE, label="trained at full size, then cut short")
    if "nested" in runs:
        sizes.plot(listed, [100 * runs["nested"]["by_size"][str(size)]["first"] for size in listed], "s-", color=GREEN,
                   label="trained to work at 32, 64, 128 and 192")
    sizes.axhline(100 * methods["BM25"]["first"], color=GREY, lw=1, ls="--")
    sizes.text(listed[-1], 100 * methods["BM25"]["first"] - 4.5, "BM25", color=GREY, fontsize=8.5, ha="right")
    sizes.set_xscale("log", base=2)
    sizes.set_xticks(listed)
    sizes.set_xticklabels([str(size) for size in listed])
    sizes.set_xlabel("numbers kept from each vector")
    sizes.set_ylabel("comes first (%)")
    sizes.set_title("Shorter vectors")
    sizes.legend(frameon=False, fontsize=9, loc="lower right")

    for axis in (finding, needs, sizes):
        axis.set_ylim(0, 100)
        axis.grid(alpha=0.25, axis="y")
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    arguments.out.parent.mkdir(exist_ok=True)
    figure.savefig(arguments.out, dpi=120, metadata={"Software": None})


if __name__ == "__main__":
    main()
