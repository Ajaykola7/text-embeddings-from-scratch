# text-embeddings-from-scratch

A text embedding model trained from scratch with a contrastive objective, and measured the way a search system
would use it: given the first half of a story, find its second half among 10,000.

A 2.9-million-parameter encoder trained for ten minutes on a laptop puts the right passage first 68.9% of the time.
BM25, the standard word-counting method, manages 45.6% on the same passages. The rest of the repository is about
what that result depends on: the batch size, the amount of text, how long the vectors are, and one thing it does
not depend on at all, the order of the words.

## Results

![Finding a story's second half by word counting, by the trained embedding and by the two fused; what the embedding
needs and ignores; and how vectors cut short compare with vectors trained to be cut](docs/overview.png)

The stories are TinyStories, and the 10,000 used for testing are from its held-out file. A query is the first half
of a story and the passages are the second halves, each cut to 64 words. Chance is 0.01%.

| | Right passage first | In the first ten |
|---|---|---|
| BM25 | 45.6% | 70.4% |
| TF-IDF with cosine similarity | 45.8% | 77.3% |
| **Trained embedding, 192 numbers** | **68.9%** | **88.8%** |
| The embedding and BM25 fused | 65.4% | 87.7% |
| Embedding trained with batches of 32, not 256 | 53.1% | 78.7% |
| Embedding trained on a tenth of the stories | 54.4% | 77.7% |
| Embedding, the words of each query scrambled | 68.5% | 88.4% |

Right passage first (%), by how many numbers of each vector are kept:

| Numbers kept | 8 | 16 | 32 | 64 | 128 | 192 |
|---|---|---|---|---|---|---|
| Trained at full size, then cut short | 2.3 | 13.6 | 36.6 | 55.7 | 65.3 | 68.9 |
| Trained to work at 32, 64, 128 and 192 | 6.2 | 31.4 | 56.9 | 64.5 | 67.3 | 67.9 |

- **It beats word counting by 23 points.** The two halves of a story share names and a few nouns, which is what
  takes BM25 to 45.6%. The embedding also has to learn which endings go with which beginnings.
- **The batch is the lesson.** Each story's wrong answers are the other stories in its batch. With 31 of them in
  place of 255, the same model trained for the same number of steps loses about 16 points.
- **So is the amount of text.** On 10,000 stories in place of 100,000 the training loss falls to 0.002, against
  0.054: the model has learned those pairs by heart, and scores 54.4% on stories it has not seen.
- **Vectors can be trained to be cut.** Keeping the first 32 numbers of an ordinary vector drops it to 36.6%,
  below BM25. Asking during training that the first 32, 64 and 128 numbers each work alone (Kusupati et al., 2022)
  gives 56.9% at 32 numbers, a sixth of the storage, for about one point lost at full length. It is better at 16 and 8
  numbers too, sizes it was never asked for.
- **It does not read word order.** Shuffling the words of every query changes the result from 68.9% to 68.5%. The
  encoder has a position for every word and a test shows the positions reach its output; nothing in this task
  rewarded using them, so it learned a weighted bag of words.
- **Fusing with BM25 made it worse here,** by 3.5 points. Reciprocal rank fusion gives each method an equal say,
  which pays when the two are about as good as each other and wrong in different places. Here one is much the
  better, and the other's vote mostly pulls right answers down.

## How it works

1. **Pairs** ([`embed/data.py`](embed/data.py)). Each story is cut at the sentence end nearest its middle. The
   first 64 words of each half are kept, from a vocabulary of the 8,000 commonest words. 100,000 stories give
   100,000 pairs for training.
2. **The encoder** ([`embed/model.py`](embed/model.py)) is a three-layer transformer of width 192 with a learned
   vector per position. A passage's vector is the mean of the outputs over its words, scaled to length 1.
3. **Training** ([`train.py`](train.py)). In a batch of 256 pairs, every first half is compared with every second
   half by the cosine of their vectors, divided by a learned temperature. Each first half must pick out its own
   second half and each second half its own first: the InfoNCE loss, both ways round. The nested run adds the
   same loss on the first 32, 64 and 128 numbers of every vector.
4. **Word counting** ([`embed/search.py`](embed/search.py)). BM25 with k1 = 1.2 and b = 0.75, and TF-IDF vectors
   compared by cosine, both on sparse matrices. Fusion is reciprocal rank fusion with the usual constant of 60.
5. **Scoring** ([`evaluate.py`](evaluate.py)) is on the CPU: for each query, the place of its own passage among
   all 10,000.

## Limits

- **A small, simple domain.** Children's stories in a few thousand words, where two halves of a story often share
  a character's name. The gap to BM25 would be different on other text.
- **Halves of a story are not questions and answers.** A search query is short and worded unlike the passage it
  wants. This task has neither property.
- **One training run of each model.** Differences of a point, such as nested against ordinary at full length, are
  within what a second run might reverse.
- **No hard negatives.** The wrong answers are whatever else is in the batch. Mining passages that are nearly
  right is the usual next step and is not done here.
- **No pretrained model for comparison.** Nothing was downloaded, so there is no row for an off-the-shelf
  embedding model, which would be expected to do better.

## Run it

Python 3.9 or later.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
```

The tests need no data. To train, download `TinyStoriesV2-GPT4-train.txt` and `TinyStoriesV2-GPT4-valid.txt` from
[TinyStories on Hugging Face](https://huggingface.co/datasets/roneneldan/TinyStories) (about 2.2 GB) into
`../datasets/tinystories/download`, or pass another folder with `--data`.

```bash
python3 train.py --run main          # about 10 minutes on a laptop GPU; also nested, small-batch, tenth
python3 evaluate.py                  # every trained model, and word counting
python3 scripts/plot.py
```

## Tests

18 tests. Text: splitting into words; cutting a story at a sentence end near its middle; reading stories from a
file; the vocabulary. Searching: places and their summary; scoring in blocks matching the whole table; BM25
against its formula; word counting finding a passage with the same rare words; fusing with noise and with itself.
The model: padding changing nothing and word order something; vectors of length 1 at every size; the loss with no
knowledge and with a perfect match; every nested size being trained; learning to match halves that share words;
saving. The study: scrambling keeping the words; cutting vectors short; the runs.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). TinyStories is by Eldan and Li (2023) and is not included. The nested vectors are
from Kusupati et al., "Matryoshka Representation Learning" (2022); reciprocal rank fusion from Cormack, Clarke and
Büttcher (2009); BM25 from Robertson and Zaragoza, "The Probabilistic Relevance Framework" (2009).
