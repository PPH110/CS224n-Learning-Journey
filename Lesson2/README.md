# CS224N 第 2 周 · 学习资料

本目录存放斯坦福 **CS224N（深度学习与自然语言处理）第 2 周** 的学习资料与配套博客，主题是「神经网络与依存句法分析（Neural Networks & Dependency Parsing）」：从神经网络如何通过梯度下降进行训练（反向传播、Adam、Dropout），到如何用神经网络完成依存句法分析。

## 目录结构

```
Lesson2/
├── CS224N_Week2_Blog.docx     # 中文版博客（Word）
├── CS224N_Week2_Blog.pdf      # 中文版博客（PDF）
├── CS224N_Week2_Blog_EN.docx  # 英文版博客（Word）
├── CS224N_Week2_Blog_EN.pdf   # 英文版博客（PDF）
└── Week2/                     # 课程配套资料
    ├── Assignments/           # Assignment 2 作业
    │   ├── a2.pdf             # 作业题目（PDF）
    │   ├── a2.zip             # 作业代码包
    │   └── a2_tex.zip         # 作业 LaTeX 源码
    ├── Lecture1/              # Lecture 3：Neural Networks
    │   ├── cs224n-2025-lecture03-neuralnets.pdf
    │   ├── cs224n-2019-notes03-neuralnets.pdf
    │   └── Papers/            # 论文与补充讲义
    └── Lecture2/              # Lecture 4：Dependency Parsing
        ├── cs224n-2025-lecture04-dep-parsing.pdf
        ├── cs224n-2019-notes04-dependencyparsing.pdf
        └── Papers/            # 论文
```

## 根目录文件（博客）

| 文件                          | 说明                                       |
|:--------------------------- |:---------------------------------------- |
| `CS224N_Week2_Blog.docx`    | **中文版**博客，讲神经网络的训练与依存句法分析，适合在阅读课件前建立整体认识 |
| `CS224N_Week2_Blog.pdf`     | 中文版博客的 PDF                               |
| `CS224N_Week2_Blog_EN.docx` | **英文版**博客，中文版的英文翻译                       |
| `CS224N_Week2_Blog_EN.pdf`  | 英文版博客的 PDF                               |

> 博客主线：从「神经网络怎么训练」出发，讲清楚反向传播的数学与算法，再到依存句法分析这一具体应用；中间穿插 Adam、Dropout 等作业要求的训练技术。

## Week2 / 课程资料

### Lecture 1（Neural Networks）——对应 CS224N Lecture 3

| 文件                                                 | 说明                                                                                                       |
|:-------------------------------------------------- |:-------------------------------------------------------------------------------------------------------- |
| `Lecture1/cs224n-2025-lecture03-neuralnets.pdf`    | 2025 版 Lecture 3 幻灯片（Gradients by hand and backpropagation）                                              |
| `Lecture1/cs224n-2019-notes03-neuralnets.pdf`      | 2019 版 Lecture 3 官方笔记                                                                                    |
| `Lecture1/Papers/backprop_old.pdf`                 | 反向传播原始论文《Learning representations by back-propagating errors》（Rumelhart, Hinton & Williams, Nature 1986） |
| `Lecture1/Papers/collobert11a.pdf`                 | 《Natural Language Processing (Almost) from Scratch》（Collobert et al., JMLR 2011）                         |
| `Lecture1/Papers/derivatives.pdf`                  | 矩阵求导（Matrix Calculus）复习讲义                                                                                |
| `Lecture1/Papers/gradient-notes.pdf`               | 反向传播与梯度计算讲义（CS231n 补充材料）                                                                                 |
| `Lecture1/Papers/review-differential-calculus.pdf` | 微分学复习讲义（Review of Differential Calculus）                                                                 |

### Lecture 2（Dependency Parsing）——对应 CS224N Lecture 4

| 文件                                                   | 说明                                                                                                |
|:---------------------------------------------------- |:------------------------------------------------------------------------------------------------- |
| `Lecture2/cs224n-2025-lecture04-dep-parsing.pdf`     | 2025 版 Lecture 4 幻灯片（Dependency Parsing）                                                          |
| `Lecture2/cs224n-2019-notes04-dependencyparsing.pdf` | 2019 版 Lecture 4 官方笔记                                                                             |
| `Lecture2/Papers/EMNLP2014082.pdf`                   | 神经依存解析论文《A Fast and Accurate Dependency Parser using Neural Networks》（Chen & Manning, EMNLP 2014） |
| `Lecture2/Papers/1603.06042v2.pdf`                   | 《Globally Normalized Transition-Based Neural Networks》（Andor et al., 2016）                        |
| `Lecture2/Papers/USD_LREC14_UD_revision.pdf`         | 《Universal Stanford Dependencies: A Cross-linguistic Typology》（de Marneffe et al., LREC 2014）     |
| `Lecture2/Papers/W04-0308.pdf`                       | 《Incrementality in Deterministic Dependency Parsing》（Nivre, 2004）                                 |
| `Lecture2/Papers/19.pdf`                             | 《Online Large-Margin Training of Dependency Parsers》（McDonald, Crammer & Pereira, ACL 2005）       |

### 其他（作业）

| 文件                       | 说明                                                                 |
|:------------------------ |:------------------------------------------------------------------ |
| `Assignments/a2.pdf`     | Assignment 2 作业题目（Word2Vec and Dependency Parsing）                 |
| `Assignments/a2.zip`     | Assignment 2 代码包（含 parser_transitions.py、parser_model.py、run.py 等） |
| `Assignments/a2_tex.zip` | Assignment 2 LaTeX 源码                                              |
