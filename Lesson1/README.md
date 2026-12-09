# CS224N 第 1 周 · 学习资料

本目录存放斯坦福 **CS224N（深度学习与自然语言处理）第 1 周** 的学习资料与配套博客，主题是「词向量（Word Vectors）」：从 one-hot、共现矩阵、SVD，到 word2vec、负采样、GloVe，并涵盖词向量的评估与一词多义问题。

## 目录结构

```
Lesson1/
├── CS224N_Week1_Blog.docx     # 中文版博客（Word）
├── CS224N_Week1_Blog.pdf      # 中文版博客（PDF）
├── CS224N_Week1_Blog_EN.docx  # 英文版博客（Word）
├── CS224N_Week1_Blog_EN.pdf   # 英文版博客（PDF）
├── CS224n-EmbeddingLab/       # 词向量对比实验（说明、代码、结果图）
└── Week1/                     # 课程配套资料
    ├── Lecture1/              # Lecture 1：Word Vectors I
    ├── Lecture2/              # Lecture 2：Word Vectors II
    ├── a1.zip                 # Assignment 1 作业包
    ├── gensim_2024.zip        # gensim 词向量库教程
    └── 2024 CS224N Python Review Session Slides.pptx.pdf  # Python 复习课幻灯片
```

## 根目录文件（博客）

| 文件                          | 说明                                     |
|:--------------------------- |:-------------------------------------- |
| `CS224N_Week1_Blog.docx`    | **中文版**博客，用通俗的方式讲解词向量，适合零基础入门          |
| `CS224N_Week1_Blog.pdf`     | 中文版博客的 PDF                             |
| `CS224N_Week1_Blog_EN.docx` | **英文版**博客，中文版的英文翻译                     |
| `CS224N_Week1_Blog_EN.pdf`  | 英文版博客的 PDF |

> 博客主线：从「搜索框里的一点小麻烦」出发，讲清楚计算机如何从语料中学习词与词的关系。

## CS224n-EmbeddingLab / 词向量对比实验

一个可运行的动手实验：把课程里的经典方法与当前主流 embedding 放在同一组小任务上对比，包含三个实验（近义词判断、bank 一词多义、段落检索）、三张可视化图和已跑通的 Jupyter notebook。详细说明见 `CS224n-EmbeddingLab/README.md`。

| 文件 | 说明 |
|:--- |:--- |
| `CS224n-EmbeddingLab/README.md` | 实验说明（中文，含结果与解读） |
| `CS224n-EmbeddingLab/README_EN.md` | 实验说明（英文） |
| `CS224n-EmbeddingLab/run_experiments.py` | 主脚本：三个实验的实现 + 画图 |
| `CS224n-EmbeddingLab/embedding-experiments.ipynb` | 已跑通的 Jupyter 版 |
| `CS224n-EmbeddingLab/examples.json` / `results.json` | 标注数据 / 完整分数与排序 |
| `CS224n-EmbeddingLab/figures/` | 三张结果图 |

## Week1 / 课程资料

### Lecture 1（Word Vectors I）

| 文件                                                                               | 说明                                                                                                  |
|:-------------------------------------------------------------------------------- |:--------------------------------------------------------------------------------------------------- |
| `Lecture1/cs224n-2025-lecture01-wordvecs1.pdf`                                   | 2025 版 Lecture 1 幻灯片                                                                                |
| `Lecture1/cs224n_winter2023_lecture1_notes_draft.pdf`                            | 2023 版 Lecture 1 官方笔记                                                                               |
| `Lecture1/Papers/glove.pdf`                                                      | GloVe 原始论文（Pennington et al., EMNLP 2014）                                                           |
| `Lecture1/Papers/NeurIPS-2018-on-the-dimensionality-of-word-embedding-Paper.pdf` | 《On the Dimensionality of Word Embedding》（Yin & Shen, NeurIPS 2018）                                 |
| `Lecture1/Papers/pkpadmin,+1346-galley.pdf`                                      | 《Linear Algebraic Structure of Word Senses, with Applications to Polysemy》（Arora et al., TACL 2018） |

### Lecture 2（Word Vectors II）

| 文件                                                                                                                | 说明                                                                                                            |
|:----------------------------------------------------------------------------------------------------------------- |:------------------------------------------------------------------------------------------------------------- |
| `Lecture2/cs224n-2025-lecture02-wordvecs2.pdf`                                                                    | 2025 版 Lecture 2 幻灯片                                                                                          |
| `Lecture2/cs224n-2019-notes02-wordvecs2.pdf`                                                                      | 2019 版 Lecture 2 官方笔记                                                                                         |
| `Lecture2/Papers/1301.3781v3.pdf`                                                                                 | word2vec 论文《Efficient Estimation of Word Representations in Vector Space》（Mikolov et al., 2013）               |
| `Lecture2/Papers/NIPS-2013-distributed-representations-of-words-and-phrases-and-their-compositionality-Paper.pdf` | 负采样论文《Distributed Representations of Words and Phrases and their Compositionality》（Mikolov et al., NIPS 2013） |

### 其他

| 文件                                                  | 说明                      |
|:--------------------------------------------------- |:----------------------- |
| `a1.zip`                                            | Assignment 1 作业包        |
| `gensim_2024.zip`                                   | gensim（Python 词向量库）教程资料 |
| `2024 CS224N Python Review Session Slides.pptx.pdf` | Python 复习课幻灯片           |
