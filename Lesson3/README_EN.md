# CS224N Week 3 · Study Materials

This directory contains study materials and companion blog posts for **Week 3 of Stanford's CS224N (Deep Learning for Natural Language Processing)**, covering **language models, recurrent neural networks, and neural machine translation**: from language modeling, n-grams and perplexity to RNNs, LSTMs, seq2seq, and attention.

## Directory Structure

~~~
Lesson3/
├── CS224N_Week3_Blog.docx     # Chinese blog (Word)
├── CS224N_Week3_Blog.pdf      # Chinese blog (PDF)
├── CS224N_Week3_Blog_EN.docx  # English blog (Word)
├── CS224N_Week3_Blog_EN.pdf   # English blog (PDF)
└── Week3/                     # Course materials
    ├── Assignments/           # Assignment 3
    │   ├── a3.pdf             # Assignment statement (PDF)
    │   ├── a3_tex.zip         # Assignment LaTeX source
    │   └── a3/                # Assignment code and data
    │       └── student/       # Starter code (nmt_model.py, run.py, zh_en_data/, etc.)
    ├── Lecture1/              # Lecture 5: Language Models and RNNs
    │   ├── cs224n-2025-lecture05-rnnlm.pdf
    │   ├── cs224n-2019-notes05-LM_RNN.pdf
    │   └── Papers/            # Papers and supplementary notes
    └── Lecture2/              # Lecture 6: LSTM RNNs and Neural Machine Translation
        ├── cs224n-2025-lecture06-fancy-rnn.pdf
        ├── cs224n-2019-notes05-LM_RNN.pdf
        └── Papers/            # Papers
~~~

## Root Files (Blog Posts)

| File | Description |
|:--- |:--- |
| `CS224N_Week3_Blog.docx` | **Chinese** blog post on language models, recurrent neural networks, and neural machine translation |
| `CS224N_Week3_Blog.pdf` | PDF export of the Chinese blog post |
| `CS224N_Week3_Blog_EN.docx` | **English** blog post — English translation of the Chinese version |
| `CS224N_Week3_Blog_EN.pdf` | PDF export of the English blog post |

> The blog's main thread: starting from next-word prediction, it explains language models and the limits of n-gram models, the training and gradient problems of RNNs, and then LSTM, seq2seq, and attention; a final section walks through the model architecture of Assignment A3.

## Week3 / Course Materials

### Lecture 1 (Language Models and RNNs) — CS224N Lecture 5

| File | Description |
|:--- |:--- |
| `Lecture1/cs224n-2025-lecture05-rnnlm.pdf` | Lecture 5 slides (2025 edition): Language Models and Recurrent Neural Networks |
| `Lecture1/cs224n-2019-notes05-LM_RNN.pdf` | Lecture 5 official notes (2019 edition): Language Models, RNN, GRU and LSTM |
| `Lecture1/Papers/3.pdf` | Jurafsky & Martin, Speech and Language Processing, Chapter 3: N-gram Language Models (January 2025 draft) |

### Lecture 2 (LSTM RNNs and Neural Machine Translation) — CS224N Lecture 6

| File | Description |
|:--- |:--- |
| `Lecture2/cs224n-2025-lecture06-fancy-rnn.pdf` | Lecture 6 slides (2025 edition): LSTM RNNs and Neural Machine Translation |
| `Lecture2/cs224n-2019-notes05-LM_RNN.pdf` | Lecture 5 official notes (2019 edition; same file as in Lecture1) |
| `Lecture2/Papers/1211.5063v2.pdf` | On the Difficulty of Training Recurrent Neural Networks (Pascanu, Mikolov & Bengio, ICML 2013) |
| `Lecture2/Papers/1706.03762v7.pdf` | Attention Is All You Need (Vaswani et al., NeurIPS 2017) |

### Other (Assignment)

| File | Description |
|:--- |:--- |
| `Assignments/a3.pdf` | Assignment 3 statement (Neural Machine Translation with RNNs / Analyzing NMT Systems) |
| `Assignments/a3_tex.zip` | Assignment 3 LaTeX source |
| `Assignments/a3/student/` | Assignment 3 starter code and data (nmt_model.py, model_embeddings.py, utils.py, run.py, zh_en_data/, etc.) |
