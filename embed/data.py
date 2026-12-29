"""Stories cut in two: the first half is a question, the second half is the passage that answers it.

TinyStories is a corpus of short stories in simple English. A story's two halves share its characters and what is
going on, so "find the second half of this story among ten thousand second halves" is a retrieval task with a
known right answer for every query, and it needs no labels.
"""

from __future__ import annotations

import collections
import pathlib
import re

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT.parent / "datasets/tinystories"
END = "<|endoftext|>"
LENGTH = 64
PAD, UNKNOWN = 0, 1


def stories(path, count, least=40):
    """The first `count` stories of a file that have at least `least` words."""
    out, rest = [], ""
    with open(path, encoding="utf-8") as handle:
        while len(out) < count:
            block = handle.read(4_000_000)
            if not block:
                break
            parts = (rest + block).split(END)
            rest = parts.pop()
            out.extend(part.strip() for part in parts if len(part.split()) >= least)
    return out[:count]


def words(text):
    """A text as lower-case words, numbers and punctuation marks."""
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[^\sa-z0-9]", text.lower())


def halves(text):
    """The words of a story before and after the sentence end nearest its middle."""
    tokens = words(text)
    ends = [index + 1 for index, token in enumerate(tokens) if token in ".!?"]
    ends = [end for end in ends if 8 <= end <= len(tokens) - 8] or [len(tokens) // 2]
    cut = min(ends, key=lambda end: abs(end - len(tokens) / 2))
    return tokens[:cut], tokens[cut:]


class Vocabulary:
    """The commonest words, numbered from 2; 0 is padding and 1 is every other word."""

    def __init__(self, listed):
        self.words = list(listed)
        self.number = {word: index + 2 for index, word in enumerate(self.words)}

    @classmethod
    def build(cls, texts, size=8000):
        counts = collections.Counter(token for tokens in texts for token in tokens)
        return cls(word for word, _ in counts.most_common(size - 2))

    def __len__(self):
        return len(self.words) + 2

    def encode(self, texts, length=LENGTH):
        """Rows of word numbers, cut or padded to `length`."""
        out = np.zeros((len(texts), length), np.int64)
        for row, tokens in enumerate(texts):
            tokens = tokens[:length]
            out[row, :len(tokens)] = [self.number.get(token, UNKNOWN) for token in tokens]
        return out


def downloaded(root, name):
    """The path of one of the TinyStories files, or a clear complaint if it is not there."""
    path = pathlib.Path(root) / "download" / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: download {name} from TinyStories (see Run it in the README), "
                                "or pass the folder that holds download/ with --data")
    return path


def prepare(root=DATA, count=100_000):
    """Training pairs as word numbers, and the vocabulary. Made once and kept beside the download."""
    root = pathlib.Path(root)
    cache = root / "cache-embeddings" / f"pairs_{count}.npz"
    if cache.exists():
        stored = np.load(cache)
        if stored["first"].shape[1] == LENGTH:
            return stored["first"].astype(np.int64), stored["second"].astype(np.int64), Vocabulary(stored["words"].tolist())
    pairs = [halves(text) for text in stories(downloaded(root, "TinyStoriesV2-GPT4-train.txt"), count)]
    vocabulary = Vocabulary.build([tokens for pair in pairs for tokens in pair])
    first, second = vocabulary.encode([pair[0] for pair in pairs]), vocabulary.encode([pair[1] for pair in pairs])
    cache.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache, first=first.astype(np.int16), second=second.astype(np.int16), words=np.array(vocabulary.words))
    return first, second, vocabulary


def test_pairs(root=DATA, count=10_000):
    """Held-out stories cut in two, as lists of words: none of them is in the training file."""
    return [halves(text) for text in stories(downloaded(root, "TinyStoriesV2-GPT4-valid.txt"), count)]
