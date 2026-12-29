import pathlib
import tempfile
import unittest

import numpy as np
import torch

import evaluate
from embed import data, search
from embed.model import Embedder, Encoder, load, save
from train import RUNS, fit

STORY = ("Once upon a time there was a little cat named Tom. Tom liked to play with a red ball. One day the ball rolled "
         "into the pond! Tom was sad. A kind duck pushed the ball back to him. Tom said thank you, and they played all day.")


def toy_pairs(count=600, seed=0, words=40):
    """Made-up 'stories': each has its own few words, which both of its halves use, among words that every story shares."""
    rng = np.random.default_rng(seed)
    first, second = [], []
    for _ in range(count):
        own = rng.integers(20, 500, 4)
        for half in (first, second):
            tokens = rng.integers(2, 20, words)
            tokens[rng.choice(words, 12, replace=False)] = rng.choice(own, 12)
            half.append(tokens)
    return np.array(first), np.array(second)


class Text(unittest.TestCase):
    def test_words(self):
        self.assertEqual(data.words("Tom's ball, 2 balls!"), ["tom's", "ball", ",", "2", "balls", "!"])
        self.assertEqual(data.words("  \n "), [])

    def test_a_story_is_cut_at_a_sentence_end_near_its_middle(self):
        first, second = data.halves(STORY)
        self.assertEqual(first + second, data.words(STORY))
        self.assertIn(first[-1], ".!?")
        self.assertLess(abs(len(first) - len(second)), 12)
        first, second = data.halves("no sentence ends anywhere in this short run of words at all so it is cut in the middle")
        self.assertLessEqual(abs(len(first) - len(second)), 1)

    def test_reading_stories_from_a_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "stories.txt"
            path.write_text((" word" * 50 + "\n<|endoftext|>\n") * 3 + "too short\n<|endoftext|>\n" + " last" * 60 + "\n<|endoftext|>\n")
            self.assertEqual([len(s.split()) for s in data.stories(path, 10)], [50, 50, 50, 60])
            self.assertEqual(len(data.stories(path, 2)), 2)

    def test_vocabulary(self):
        vocabulary = data.Vocabulary.build([["a", "a", "a", "b", "b", "c"]], size=4)
        self.assertEqual((vocabulary.words, len(vocabulary)), (["a", "b"], 4))
        np.testing.assert_array_equal(vocabulary.encode([["a", "c", "b"], ["b"] * 9], length=5), [[2, 1, 3, 0, 0], [3, 3, 3, 3, 3]])


class Searching(unittest.TestCase):
    def test_places_and_summary(self):
        scores = np.array([[0.9, 0.1, 0.2], [0.8, 0.5, 0.9], [0.3, 0.2, 0.1]])
        np.testing.assert_array_equal(search.places(scores), [0, 2, 2])
        row = search.summary(np.array([0, 2, 2, 20]))
        self.assertEqual((row["first"], row["in_first_ten"], row["median_place"]), (0.25, 0.75, 3.0))
        self.assertAlmostEqual(row["mean_reciprocal_rank"], (1 + 1 / 3 + 1 / 3 + 1 / 21) / 4)

    def test_dense_places_in_blocks_match_the_whole_table(self):
        rng = np.random.default_rng(0)
        queries, passages = evaluate.unit(rng.normal(size=(250, 16))), evaluate.unit(rng.normal(size=(250, 16)))
        np.testing.assert_array_equal(search.dense_places(queries, passages, rows=64), search.places(queries @ passages.T))

    def test_bm25_against_the_formula(self):
        passages = [["cat", "cat", "sat"], ["dog", "sat", "sat", "sat", "down"], ["bird"]]
        counts = search.Counts(passages)
        table = np.vstack(counts.bm25([["cat", "sat", "unknown"]], k1=1.2, b=0.75))
        mean_length = 3.0

        def one(word, passage):
            holding = sum(word in p for p in passages)
            rarity = np.log(1 + (3 - holding + 0.5) / (holding + 0.5))
            count = passage.count(word)
            return rarity * count * 2.2 / (count + 1.2 * (0.25 + 0.75 * len(passage) / mean_length))

        np.testing.assert_allclose(table[0], [one("cat", p) + one("sat", p) for p in passages], rtol=1e-5)
        self.assertEqual(table[0, 2], 0.0)

    def test_word_counting_finds_a_passage_with_the_same_rare_words(self):
        first, second = toy_pairs(200)
        counts = search.Counts([list(row) for row in second])
        asked = [list(row) for row in first]
        self.assertGreater(search.summary(search.blocks_places(counts.bm25(asked)))["first"], 0.9)
        self.assertGreater(search.summary(search.blocks_places(counts.tfidf(asked)))["first"], 0.9)
        np.testing.assert_allclose(np.vstack(counts.tfidf(asked[:5])).max(), 1.0, atol=0.5)   # cosines, so never above 1
        self.assertLessEqual(np.vstack(counts.tfidf(asked[:5])).max(), 1.0 + 1e-5)

    def test_fusing_a_method_with_noise_does_not_beat_it_and_with_itself_changes_nothing(self):
        rng = np.random.default_rng(1)
        vectors = evaluate.unit(rng.normal(size=(120, 24)))
        noisy = evaluate.unit(vectors + 0.6 * rng.normal(size=vectors.shape))
        table = [noisy @ vectors.T]
        alone = search.blocks_places(table)
        np.testing.assert_array_equal(search.fused_places(table, noisy, vectors), alone)
        self.assertGreaterEqual((search.fused_places(table, vectors, vectors) == 0).mean(), (alone == 0).mean())


class Model(unittest.TestCase):
    def test_padding_changes_nothing_and_word_order_does(self):
        torch.manual_seed(0)
        encoder = Encoder(50, width=32, layers=2, heads=4, length=12).eval()
        short = torch.tensor([[5, 6, 7, 8]])
        padded = torch.tensor([[5, 6, 7, 8, 0, 0, 0]])
        torch.testing.assert_close(encoder(short), encoder(padded), atol=1e-6, rtol=1e-5)
        self.assertGreater((encoder(short) - encoder(torch.tensor([[8, 7, 6, 5]]))).abs().max().item(), 1e-3)

    def test_vectors_have_length_one_at_every_size(self):
        torch.manual_seed(0)
        model = Embedder(50, width=32, layers=1, heads=4, length=12)
        tokens = torch.randint(2, 50, (6, 12))
        for size in (None, 8, 16):
            out = model.embed(tokens, size)
            self.assertEqual(out.shape, (6, size or 32))
            torch.testing.assert_close(out.norm(dim=1), torch.ones(6))

    def test_loss_is_log_of_the_batch_for_no_knowledge_and_zero_for_a_perfect_match(self):
        model = Embedder(50, width=32, layers=1, heads=4, length=12)
        same = torch.ones(8, 16)
        self.assertAlmostEqual(model.contrast(same, same).item(), np.log(8), places=4)
        with torch.no_grad():
            model.sharpness.fill_(np.log(100.0))
        self.assertLess(model.contrast(torch.eye(8), torch.eye(8)).item(), 1e-4)

    def test_nested_sizes_are_each_asked_to_work(self):
        torch.manual_seed(0)
        plain, nested = Embedder(50, width=32, layers=1, heads=4, length=12), Embedder(50, nested=(8, 32), width=32, layers=1, heads=4, length=12)
        nested.load_state_dict(plain.state_dict())
        first, second = torch.randint(2, 50, (6, 12)), torch.randint(2, 50, (6, 12))
        a, b = plain.encoder(first), plain.encoder(second)
        wanted = 0.5 * (plain.contrast(a[:, :8], b[:, :8]) + plain.contrast(a, b))
        torch.testing.assert_close(nested.loss(first, second), wanted)
        torch.testing.assert_close(plain.loss(first, second), plain.contrast(a, b))

    def test_learns_to_match_halves_that_share_words(self):
        """300 steps on made-up stories: each first half then finds its own second half among 100 it never saw.
        (About 0.85 where the limit is 0.5 and chance is 0.01, on each of three seeds tried.)"""
        first, second = toy_pairs(700)
        torch.manual_seed(0)
        model = Embedder(500, width=32, layers=1, heads=4, length=40)
        fit(model, first[:600], second[:600], steps=300, rows=64, device="cpu", peak=2e-3)
        queries, passages = evaluate.unit(evaluate.vectors(model.eval(), first[600:])), evaluate.unit(evaluate.vectors(model, second[600:]))
        self.assertGreater(search.summary(search.dense_places(queries, passages))["first"], 0.5)

    def test_saving(self):
        torch.manual_seed(0)
        model = Embedder(50, nested=(8, 32), width=32, layers=1, heads=4, length=12).eval()
        tokens = torch.randint(2, 50, (3, 12))
        with tempfile.TemporaryDirectory() as folder:
            save(model, pathlib.Path(folder) / "m.pt", run="x")
            again, stored = load(pathlib.Path(folder) / "m.pt")
        self.assertEqual((stored["run"], again.nested), ("x", (8, 32)))
        torch.testing.assert_close(model.embed(tokens), again.embed(tokens))


class Study(unittest.TestCase):
    def test_scrambling_keeps_the_words(self):
        texts = [["a", "b", "c", "d", "e", "f", "g", "h"], ["x"]]
        mixed = evaluate.scrambled(texts)
        self.assertEqual([sorted(m) for m in mixed], [sorted(t) for t in texts])
        self.assertNotEqual(mixed[0], texts[0])

    def test_cutting_vectors_short(self):
        table = np.array([[3.0, 4.0, 12.0]])
        np.testing.assert_allclose(evaluate.unit(table), [[3 / 13, 4 / 13, 12 / 13]])
        np.testing.assert_allclose(evaluate.unit(table, 2), [[0.6, 0.8]])

    def test_runs(self):
        self.assertEqual(set(RUNS), {"main", "small-batch", "nested", "tenth"})
        self.assertEqual(max(RUNS["nested"]["nested"]), 192)
        self.assertTrue(set(evaluate.SIZES) >= set(RUNS["nested"]["nested"]))


if __name__ == "__main__":
    unittest.main()
