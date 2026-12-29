"""Find the second half of 10,000 held-out stories, with every trained model and with word counting.

    python3 evaluate.py

Reads weights/*.pt for the runs in train.py and TinyStoriesV2-GPT4-valid.txt. Writes results/evaluation.json: for
each method, how often a story's own second half comes first and in the first ten; the same for vectors cut short;
for word order scrambled; and for word counting and the best embedding fused. Everything is scored on the CPU.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch

from embed import data, search
from embed.model import load
from train import RUNS

ROOT = pathlib.Path(__file__).resolve().parent
SIZES = (8, 16, 32, 64, 128, 192)


@torch.no_grad()
def vectors(model, tokens, rows=500):
    """The encoder's outputs, before any scaling, for rows of tokens."""
    return torch.cat([model.encoder(torch.from_numpy(tokens[i:i + rows])) for i in range(0, len(tokens), rows)]).numpy()


def unit(table, size=None):
    table = table if size is None else table[:, :size]
    return table / np.maximum(np.linalg.norm(table, axis=1, keepdims=True), 1e-9)


def scrambled(texts, seed=0):
    """The same words in a random order."""
    rng = np.random.default_rng(seed)
    return [list(rng.permutation(tokens)) for tokens in texts]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=pathlib.Path, default=data.DATA)
    parser.add_argument("--stories", type=int, default=10_000)
    arguments = parser.parse_args()
    if not (ROOT / "weights/main.pt").exists():
        raise SystemExit("no trained model at weights/main.pt: run `python3 train.py --run main` first")
    try:
        _, _, vocabulary = data.prepare(arguments.data)
        pairs = data.test_pairs(arguments.data, arguments.stories)
    except FileNotFoundError as error:
        raise SystemExit(str(error))
    asked, answers = [pair[0][:data.LENGTH] for pair in pairs], [pair[1][:data.LENGTH] for pair in pairs]   # every method reads the same words
    results = {"stories": len(pairs), "words": data.LENGTH, "chance_first": 1 / len(pairs), "methods": {}, "runs": {}}

    counts = search.Counts(answers)
    tables = {"BM25": counts.bm25(asked), "TF-IDF cosine": counts.tfidf(asked)}
    for name, blocks in tables.items():
        results["methods"][name] = search.summary(search.blocks_places(blocks))
        print(f"{name}: first {100 * results['methods'][name]['first']:.1f}%, in the first ten {100 * results['methods'][name]['in_first_ten']:.1f}%", flush=True)

    asked_tokens, answer_tokens = vocabulary.encode(asked), vocabulary.encode(answers)
    mixed_tokens = vocabulary.encode(scrambled(asked))
    for run in RUNS:
        path = ROOT / f"weights/{run}.pt"
        if not path.exists():
            continue
        model = load(path)[0]
        queries, passages = vectors(model, asked_tokens), vectors(model, answer_tokens)
        row = {"temperature": 1 / model.sharpness.exp().item(), **search.summary(search.dense_places(unit(queries), unit(passages))),
               "by_size": {str(size): search.summary(search.dense_places(unit(queries, size), unit(passages, size))) for size in SIZES},
               "words_scrambled": search.summary(search.dense_places(unit(vectors(model, mixed_tokens)), unit(passages)))}
        sample = unit(passages)[:2000]
        row["mean_similarity_of_unrelated_passages"] = float((sample @ sample.T)[~np.eye(len(sample), dtype=bool)].mean())
        results["runs"][run] = row
        print(f"{run}: first {100 * row['first']:.1f}%, in the first ten {100 * row['in_first_ten']:.1f}%; cut to 32 numbers {100 * row['by_size']['32']['first']:.1f}%; "
              f"words scrambled {100 * row['words_scrambled']['first']:.1f}%", flush=True)
        if run == "main":
            results["methods"]["BM25 fused with the embedding"] = search.summary(search.fused_places(tables["BM25"], unit(queries), unit(passages)))
            row = results["methods"]["BM25 fused with the embedding"]
            print(f"BM25 fused with the embedding: first {100 * row['first']:.1f}%, in the first ten {100 * row['in_first_ten']:.1f}%", flush=True)
    results["methods"]["BM25, words scrambled"] = search.summary(search.blocks_places(counts.bm25(scrambled(asked))))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/evaluation.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
