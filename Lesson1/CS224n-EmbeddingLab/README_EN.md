# Word vector comparison: from one-hot to BERT / Qwen3

This is a hands-on experiment for **CS224N Week 1**. Week 1 is about "where word vectors come from": the limitations of one-hot, the distributional hypothesis, co-occurrence matrices + SVD, word2vec, negative sampling, and GloVe.

> How far behind are these classic 2013–2014 methods compared with today's BERT and Qwen3?

This project answers that question by evaluating the classic methods from the course together with current mainstream embeddings on the same small tasks, producing figures and rankings so the gap is directly visible.

---

## 1. Overview: three experiments, three questions

| Experiment | Question | Methods | Figure |
| --- | --- | --- | --- |
| 1. Which words are close? | How do different methods judge "similar words"? | one-hot, co-occurrence matrix + SVD (raw / log counts), word2vec negative sampling, pretrained GloVe | `figures/01-static-word-similarity.png` |
| 2. Does `bank` change with the sentence? | Does a word always have a single vector? | GloVe (static) vs BERT (contextual) | `figures/02-bank-in-context.png` |
| 3. Can a search for `hotel` find `inn`? | Can a rephrased query still be matched? | TF-IDF, the 4 static vectors from Experiment 1, BGE, Qwen3-Embedding | `figures/03-search-rankings.png` |

---

## 2. Experiment 1: Which words are close?

**What it does**: sample 4,000 IMDb reviews, train word vectors with four static methods, then look at the nearest neighbours of good / actor / comedy and compute the cosine similarity between good and bad.

**Baseline**: one-hot is included as the worst case.

**Results**

**Cosine similarity**

| Word pair | one-hot | Raw counts + SVD | Log counts + SVD | word2vec SGNS | GloVe |
| --- | --- | --- | --- | --- | --- |
| good ↔ great (synonyms) | 0 | 0.974 | 0.869 | 0.645 | 0.701 |
| good ↔ bad (antonyms) | 0 | 0.956 | 0.887 | 0.610 | 0.711 |
| actor ↔ actress | 0 | 0.945 | 0.890 | 0.757 | 0.751 |
| actor ↔ screenplay | 0 | 0.873 | 0.795 | 0.499 | 0.547 |

**Nearest neighbours of good**

| Method | 5 closest words to good |
| --- | --- |
| Raw counts + SVD | great, comedy, very, simple, bad |
| Log counts + SVD | bad, pretty, great, though, funny |
| word2vec SGNS | decent, solid, nice, great, smart |
| GloVe (pretrained) | better, really, always, sure, you |

**Interpretation**:

1. **one-hot cannot tell any pair apart**: all similarities are 0.
2. **The SVD family pulls antonyms close together**: good and bad reach 0.956 / 0.887, even closer than good and great. The reason is the distributional hypothesis — `the movie was good` and `the movie was bad` share almost the same context, so by context statistics good and bad end up close. Word vectors capture *substitutability in context*, not strict synonymy.
3. **Taking the logarithm is necessary**: with raw counts good/bad is 0.956, dropping to 0.887 after log — the dominance of high-frequency words is mitigated.
4. **word2vec's neighbours match human intuition best**: decent / solid / nice / great / smart are all positive adjectives. But good ↔ bad is still 0.610, because antonyms genuinely co-occur often in reviews.
5. **GloVe's neighbours lean "functional"**: better / really / always / sure / you. good is used more as an evaluative word, so it co-occurs more with these words.

> Figure 1 is a 2×3 heatmap with panels for one-hot and the static methods; the axes are 12 words and the colour is cosine similarity (red = close, blue = far).

---

## 3. Experiment 2: Does `bank` change with the sentence?

**What it does**: construct 16 sentences containing bank — 8 meaning "bank" (finance) and 8 meaning "riverbank" (river). Compare the static vector from a GloVe lookup with BERT's contextual vectors computed per sentence. Then compute pairwise cosine similarity among the 16 vectors and see whether same-sense or cross-sense pairs are closer.

**Results**

| Model | Mean within-sense cosine | Mean cross-sense cosine | Gap |
| --- | --- | --- | --- |
| GloVe (static) | 1.000 | 1.000 | +0.000 |
| BERT (contextual) | 0.772 | 0.482 | +0.290 |

**Interpretation**:

1. **GloVe's gap is 0**: the 16 sentences all use the same vector for bank, so after normalisation every self dot product is 1 and same-sense vs cross-sense are indistinguishable. This is the structural ceiling of static word vectors.
2. **BERT's gap is +0.290**: within the same sense, bank vectors have similarity 0.772; across senses only 0.482. Contextual representations can separate "bank" and "riverbank" by sentence — the core reason ELMo/BERT replaced word2vec after 2018.

> Figure 2 is two side-by-side 16×16 heatmaps: GloVe on the left is all one colour (all 1s); BERT on the right splits into two bright "finance × finance, river × river" blocks with dark off-diagonal blocks. White lines separate the two senses.

---

## 4. Experiment 3: Can a search for `hotel` find `inn`?

**What it does**: build a small retrieval set — 20 queries and 60 candidate passages, each query with 2 truly relevant passages + 1 hard negative (lexically overlapping the query but factually wrong). Seven methods rank the passages and their accuracy is compared.

**Results**

| Method | MRR@5 | Recall@5 | Hard-negative-first rate |
| --- | --- | --- | --- |
| TF-IDF (lexical match) | 0.900 | 0.575 | 20% |
| Raw counts + SVD | 0.162 | 0.175 | 30% |
| Log counts + SVD | 0.212 | 0.200 | 30% |
| word2vec SGNS (self-trained) | 0.483 | 0.400 | 40% |
| GloVe (pretrained) | 0.825 | 0.975 | 35% |
| BGE (small) | 0.875 | 1.000 | 25% |
| Qwen3-Embedding-0.6B | 0.900 | 1.000 | 20% |

For the query "quiet hotel near the station", each method's top-1 passage:

| Method | Top-1 result |
| --- | --- |
| TF-IDF | hard negative: a guide to "hotel development, with no rooms available" |
| Raw / Log counts + SVD | completely irrelevant (swimming lessons, theatre booking) |
| word2vec SGNS | hard negative |
| GloVe | relevant: "this quiet hotel is across from the station..." |
| BGE / Qwen3 | relevant |

**Metrics**:

- **MRR@5**: for each query, take the rank of the first relevant passage and compute `1 ÷ rank`; 0 if the first relevant passage is beyond rank 5; average over all queries. Closer to 1 means relevant passages rank higher.
- **Recall@5**: the fraction of the query's relevant passages (here 2) retrieved within the top 5.
- **Hard-negative-first rate (hard negative wins)**: the fraction of queries where the lexically-similar-but-wrong passage outranks every correct passage. Lower is better.
- **Token coverage**: for static methods, how many words in the text exist in their vocabulary; unknown words are dropped. This explains why the SVD family is weak — a vocabulary built from 4,000 reviews is too small, so many retrieval words are out-of-vocabulary.

**Interpretation**:

1. **TF-IDF's MRR is decent (0.900) but Recall@5 is only 0.575**: it matches words exactly (hotel, station), so the top result is often right; but once the wording changes (inn, lodge, railway terminal) it fails. Typical of lexical matching: precise but incomplete.
2. **The SVD family is the weakest (MRR 0.162–0.212)**: token coverage is only ~80% (many out-of-vocabulary words), and the co-occurrence vectors trained on 4,000 reviews are weak. Both method and data scale hold it back.
3. **Among self-trained methods, word2vec SGNS (0.483) clearly beats SVD (0.212)**: confirming the course claim that predictive methods usually beat count-based ones.
4. **Pretrained GloVe pulls far ahead (0.825 / 0.975)**: near-100% token coverage and trained on 6 billion tokens. For word vectors, the gap from data scale can be even larger than the gap from method.
5. **BGE and Qwen3 are the strongest**: Recall is 1.0 for both (the top 5 always recover both relevant passages), and Qwen3 reaches 0.900 MRR. They are trained specifically for semantic retrieval and compress whole-sentence meaning into one vector rather than stitching words together.
6. **Hard negatives best reveal whether a model truly understands meaning**: 30%–40% of SVD / SGNS queries are fooled by the hard negative; TF-IDF and Qwen3 only 20%. These hard negatives are hand-crafted "lexically overlapping but irrelevant" distractors that separate word-matching from meaning.

> Figure 3 is two horizontal bar charts: the left shows MRR@5 and Recall@5, the right shows the hard-negative-first rate, with the 7 methods listed top to bottom.

---

## 5. Conclusion: what the three experiments say together

1. **one-hot is the worst baseline, and SVD / word2vec / GloVe improve step by step**: the gains come both from method (count → predict → hybrid) and from data scale (4,000 reviews → 6 billion tokens).
2. **Static word vectors have a structural ceiling**: handling polysemy requires contextual models such as BERT.
3. **To "understand meaning" rather than "match words", use models trained for semantic retrieval** — yet even the strongest models still rank the hard negative first 20% of the time.

So this week's content is not outdated history; it is the foundation for understanding modern embeddings.

---

## 6. Files

| File | Purpose |
| --- | --- |
| `run_experiments.py` | main script: implements the three experiments + plots + saves `results.json` |
| `embedding-experiments.ipynb` | executed Jupyter version with figures and numbers shown inline |
| `notebook_experiments.py` | helper functions that display figures and tables in the notebook |
| `examples.json` | hand-labelled 20 queries, 60 passages, 16 bank sentences |
| `results.json` | full scores and per-query full rankings |
| `figures/` | the three result figures |
| `requirements.txt` / `requirements-notebook.txt` | dependency lists |
| `.cache/assets/` | downloaded model weights and IMDb data (~1.7 GB; auto-downloaded on first run) |
| `.venv/` | project virtual environment |

---

## 7. How to run

**Command line**:

~~~powershell
cd cs224n-embedding-lab
.\.venv\Scripts\Activate.ps1
python run_experiments.py
~~~

The script prints progress and results for the three experiments, then updates the three figures in `figures/` and `results.json`. To save output to a separate directory, add:

~~~powershell
python run_experiments.py --output-dir local-run
~~~

**Jupyter**:

~~~powershell
.\.venv\Scripts\Activate.ps1
jupyter lab embedding-experiments.ipynb
~~~

Then choose **Kernel → Restart Kernel and Run All Cells**.

**Requirements**: Python 3.11 or 3.12. The first run downloads about 2 GB of model weights and data (skipped if already in `.cache/assets/`). CPU-only works; the script auto-detects CUDA.

---

## 8. Making your own changes

- **Change the words for neighbours**: edit the `words` list in `analyze_static_vectors` in `run_experiments.py`, or edit `focus` directly.
- **Add retrieval queries**: edit `examples.json`, following the `relevant` (2) and `hard_negative` (1) format for each query.
- **Switch models**: edit the `MODELS` dict and add the new retrieval prompt to `prompts`.
- **Save runs separately**: use `--output-dir` to keep multiple runs apart for comparison.
