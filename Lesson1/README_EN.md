# CS224N Week 1 · Study Materials

This directory contains study materials and companion blog posts for **Week 1 of Stanford's CS224N (Deep Learning for Natural Language Processing)**, covering **word vectors**: from one-hot, co-occurrence matrices, and SVD to word2vec, negative sampling, and GloVe, along with evaluation and polysemy.

## Directory Structure

```
Lesson1/
├── CS224N_Week1_Blog.docx     # Chinese blog (Word)
├── CS224N_Week1_Blog.pdf      # Chinese blog (PDF)
├── CS224N_Week1_Blog_EN.docx  # English blog (Word)
├── CS224N_Week1_Blog_EN.pdf   # English blog (PDF)
├── CS224n-EmbeddingLab/       # Word vector comparison experiments
└── Week1/                     # Course materials
    ├── Lecture1/              # Lecture 1: Word Vectors I
    ├── Lecture2/              # Lecture 2: Word Vectors II
    ├── a1.zip                 # Assignment 1 (problem set)
    ├── gensim_2024.zip        # gensim word-vector library tutorial
    └── 2024 CS224N Python Review Session Slides.pptx.pdf  # Python review session slides
```

## Root Files (Blog Posts)

| File | Description |
| :-- | :-- |
| `CS224N_Week1_Blog.docx` | **Chinese** blog post — an accessible introduction to word vectors, suitable for beginners |
| `CS224N_Week1_Blog.pdf` | PDF export of the Chinese blog post |
| `CS224N_Week1_Blog_EN.docx` | **English** blog post — English translation of the Chinese version |
| `CS224N_Week1_Blog_EN.pdf` | PDF export of the English blog post |

> The blog's main thread: starting from "a small problem in the search box," it explains how a computer learns word-to-word relationships from a corpus.

## CS224n-EmbeddingLab / Word Vector Comparison

A runnable hands-on experiment that pits the classic methods from the course against current mainstream embeddings on the same small tasks: three experiments (nearest neighbours, the polysemy of "bank", passage retrieval), three visualizations, and a pre-executed Jupyter notebook. See `CS224n-EmbeddingLab/README.md` for details.

| File | Description |
| :-- | :-- |
| `CS224n-EmbeddingLab/README.md` | Experiment walkthrough (Chinese, with results and interpretation) |
| `CS224n-EmbeddingLab/README_EN.md` | Experiment walkthrough (English) |
| `CS224n-EmbeddingLab/run_experiments.py` | Main script: implements the three experiments + plotting |
| `CS224n-EmbeddingLab/embedding-experiments.ipynb` | Executed Jupyter version |
| `CS224n-EmbeddingLab/examples.json` / `results.json` | Labelled data / full scores and rankings |
| `CS224n-EmbeddingLab/figures/` | The three result figures |

## Week1 / Course Materials

### Lecture 1 (Word Vectors I)

| File | Description |
| :-- | :-- |
| `Lecture1/cs224n-2025-lecture01-wordvecs1.pdf` | Lecture 1 slides (2025 edition) |
| `Lecture1/cs224n_winter2023_lecture1_notes_draft.pdf` | Lecture 1 official notes (2023 edition) |
| `Lecture1/Papers/glove.pdf` | GloVe original paper (Pennington et al., EMNLP 2014) |
| `Lecture1/Papers/NeurIPS-2018-on-the-dimensionality-of-word-embedding-Paper.pdf` | On the Dimensionality of Word Embedding (Yin & Shen, NeurIPS 2018) |
| `Lecture1/Papers/pkpadmin,+1346-galley.pdf` | Linear Algebraic Structure of Word Senses, with Applications to Polysemy (Arora et al., TACL 2018) |

### Lecture 2 (Word Vectors II)

| File | Description |
| :-- | :-- |
| `Lecture2/cs224n-2025-lecture02-wordvecs2.pdf` | Lecture 2 slides (2025 edition) |
| `Lecture2/cs224n-2019-notes02-wordvecs2.pdf` | Lecture 2 official notes (2019 edition) |
| `Lecture2/Papers/1301.3781v3.pdf` | word2vec paper: Efficient Estimation of Word Representations in Vector Space (Mikolov et al., 2013) |
| `Lecture2/Papers/NIPS-2013-distributed-representations-of-words-and-phrases-and-their-compositionality-Paper.pdf` | Negative sampling paper: Distributed Representations of Words and Phrases and their Compositionality (Mikolov et al., NIPS 2013) |

### Other

| File | Description |
| :-- | :-- |
| `a1.zip` | Assignment 1 (problem set) |
| `gensim_2024.zip` | gensim (Python word-vector library) tutorial materials |
| `2024 CS224N Python Review Session Slides.pptx.pdf` | Python review session slides |
