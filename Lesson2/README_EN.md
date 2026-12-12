# CS224N Week 2 · Study Materials

This directory contains study materials and companion blog posts for **Week 2 of Stanford's CS224N (Deep Learning for Natural Language Processing)**, covering **neural networks and dependency parsing**: from how neural networks are trained with gradient descent (backpropagation, Adam, Dropout) to how neural networks are used for dependency parsing.

## Directory Structure

~~~
Lesson2/
├── CS224N_Week2_Blog.docx     # Chinese blog (Word)
├── CS224N_Week2_Blog.pdf      # Chinese blog (PDF)
├── CS224N_Week2_Blog_EN.docx  # English blog (Word)
├── CS224N_Week2_Blog_EN.pdf   # English blog (PDF)
└── Week2/                     # Course materials
    ├── Assignments/           # Assignment 2
    │   ├── a2.pdf             # Assignment statement (PDF)
    │   ├── a2.zip             # Assignment code package
    │   └── a2_tex.zip         # Assignment LaTeX source
    ├── Lecture1/              # Lecture 3: Neural Networks
    │   ├── cs224n-2025-lecture03-neuralnets.pdf
    │   ├── cs224n-2019-notes03-neuralnets.pdf
    │   └── Papers/            # Papers and supplementary notes
    └── Lecture2/              # Lecture 4: Dependency Parsing
        ├── cs224n-2025-lecture04-dep-parsing.pdf
        ├── cs224n-2019-notes04-dependencyparsing.pdf
        └── Papers/            # Papers
~~~

## Root Files (Blog Posts)

| File | Description |
|:--- |:--- |
| `CS224N_Week2_Blog.docx` | **Chinese** blog post on neural-network training and dependency parsing, useful for building an overall picture before reading the slides |
| `CS224N_Week2_Blog.pdf` | PDF export of the Chinese blog post |
| `CS224N_Week2_Blog_EN.docx` | **English** blog post — English translation of the Chinese version |
| `CS224N_Week2_Blog_EN.pdf` | PDF export of the English blog post |

> The blog's main thread: starting from "how a neural network is trained," it explains the mathematics and algorithms of backpropagation and then applies them to dependency parsing; along the way it covers Adam, Dropout, and other training techniques required by the assignment.

## Week2 / Course Materials

### Lecture 1 (Neural Networks) — CS224N Lecture 3

| File | Description |
|:--- |:--- |
| `Lecture1/cs224n-2025-lecture03-neuralnets.pdf` | Lecture 3 slides (2025 edition): Gradients by hand and backpropagation |
| `Lecture1/cs224n-2019-notes03-neuralnets.pdf` | Lecture 3 official notes (2019 edition) |
| `Lecture1/Papers/backprop_old.pdf` | The original backpropagation paper: Learning representations by back-propagating errors (Rumelhart, Hinton & Williams, Nature 1986) |
| `Lecture1/Papers/collobert11a.pdf` | Natural Language Processing (Almost) from Scratch (Collobert et al., JMLR 2011) |
| `Lecture1/Papers/derivatives.pdf` | Matrix calculus review notes |
| `Lecture1/Papers/gradient-notes.pdf` | Backpropagation and gradient computation notes (CS231n supplementary material) |
| `Lecture1/Papers/review-differential-calculus.pdf` | Review of Differential Calculus |

### Lecture 2 (Dependency Parsing) — CS224N Lecture 4

| File | Description |
|:--- |:--- |
| `Lecture2/cs224n-2025-lecture04-dep-parsing.pdf` | Lecture 4 slides (2025 edition): Dependency Parsing |
| `Lecture2/cs224n-2019-notes04-dependencyparsing.pdf` | Lecture 4 official notes (2019 edition) |
| `Lecture2/Papers/EMNLP2014082.pdf` | Neural dependency parsing paper: A Fast and Accurate Dependency Parser using Neural Networks (Chen & Manning, EMNLP 2014) |
| `Lecture2/Papers/1603.06042v2.pdf` | Globally Normalized Transition-Based Neural Networks (Andor et al., 2016) |
| `Lecture2/Papers/USD_LREC14_UD_revision.pdf` | Universal Stanford Dependencies: A Cross-linguistic Typology (de Marneffe et al., LREC 2014) |
| `Lecture2/Papers/W04-0308.pdf` | Incrementality in Deterministic Dependency Parsing (Nivre, 2004) |
| `Lecture2/Papers/19.pdf` | Online Large-Margin Training of Dependency Parsers (McDonald, Crammer & Pereira, ACL 2005) |

### Other (Assignment)

| File | Description |
|:--- |:--- |
| `Assignments/a2.pdf` | Assignment 2 statement (Word2Vec and Dependency Parsing) |
| `Assignments/a2.zip` | Assignment 2 code package (parser_transitions.py, parser_model.py, run.py, etc.) |
| `Assignments/a2_tex.zip` | Assignment 2 LaTeX source |
