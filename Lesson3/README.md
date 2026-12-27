# CS224N 第 3 周 · 学习资料

本目录存放斯坦福 **CS224N（深度学习与自然语言处理）第 3 周** 的学习资料与配套博客，主题是「语言模型、循环神经网络与神经机器翻译（Language Models, RNNs & Machine Translation）」：从语言模型、n-gram 与困惑度，到 RNN、LSTM、seq2seq 和注意力机制。

## 目录结构

```
Lesson3/
├── CS224N_Week3_Blog.docx     # 中文版博客（Word）
├── CS224N_Week3_Blog.pdf      # 中文版博客（PDF）
├── CS224N_Week3_Blog_EN.docx  # 英文版博客（Word）
├── CS224N_Week3_Blog_EN.pdf   # 英文版博客（PDF）
└── Week3/                     # 课程配套资料
    ├── Assignments/           # Assignment 3 作业
    │   ├── a3.pdf             # 作业题目（PDF）
    │   ├── a3_tex.zip         # 作业 LaTeX 源码
    │   └── a3/                # 作业代码与数据
    │       └── student/       # 起始代码（nmt_model.py、run.py、zh_en_data/ 等）
    ├── Lecture1/              # Lecture 5：Language Models and RNNs
    │   ├── cs224n-2025-lecture05-rnnlm.pdf
    │   ├── cs224n-2019-notes05-LM_RNN.pdf
    │   └── Papers/            # 论文与补充讲义
    └── Lecture2/              # Lecture 6：LSTM RNNs and Neural Machine Translation
        ├── cs224n-2025-lecture06-fancy-rnn.pdf
        ├── cs224n-2019-notes05-LM_RNN.pdf
        └── Papers/            # 论文
```

## 根目录文件（博客）

| 文件 | 说明 |
|:--- |:--- |
| `CS224N_Week3_Blog.docx` | **中文版**博客，讲语言模型、循环神经网络与神经机器翻译 |
| `CS224N_Week3_Blog.pdf` | 中文版博客的 PDF |
| `CS224N_Week3_Blog_EN.docx` | **英文版**博客，中文版的英文翻译 |
| `CS224N_Week3_Blog_EN.pdf` | 英文版博客的 PDF |

> 博客主线：从「预测下一个词」出发，讲清楚语言模型与 n-gram 的局限、RNN 的训练与梯度问题，再到 LSTM、seq2seq 和注意力机制；最后用一节过一遍作业 A3 的模型结构。

## Week3 / 课程资料

### Lecture 1（Language Models and RNNs）——对应 CS224N Lecture 5

| 文件 | 说明 |
|:--- |:--- |
| `Lecture1/cs224n-2025-lecture05-rnnlm.pdf` | 2025 版 Lecture 5 幻灯片（Language Models and Recurrent Neural Networks） |
| `Lecture1/cs224n-2019-notes05-LM_RNN.pdf` | 2019 版 Lecture 5 官方笔记（Language Models, RNN, GRU and LSTM） |
| `Lecture1/Papers/3.pdf` | Jurafsky & Martin《Speech and Language Processing》第 3 章：N-gram Language Models（2025 年 1 月版） |

### Lecture 2（LSTM RNNs and Neural Machine Translation）——对应 CS224N Lecture 6

| 文件 | 说明 |
|:--- |:--- |
| `Lecture2/cs224n-2025-lecture06-fancy-rnn.pdf` | 2025 版 Lecture 6 幻灯片（LSTM RNNs and Neural Machine Translation） |
| `Lecture2/cs224n-2019-notes05-LM_RNN.pdf` | 2019 版 Lecture 5 官方笔记（与 Lecture1 为同一份） |
| `Lecture2/Papers/1211.5063v2.pdf` | 《On the Difficulty of Training Recurrent Neural Networks》（Pascanu, Mikolov & Bengio, ICML 2013） |
| `Lecture2/Papers/1706.03762v7.pdf` | 《Attention Is All You Need》（Vaswani et al., NeurIPS 2017） |

### 其他（作业）

| 文件 | 说明 |
|:--- |:--- |
| `Assignments/a3.pdf` | Assignment 3 作业题目（Neural Machine Translation with RNNs / Analyzing NMT Systems） |
| `Assignments/a3_tex.zip` | Assignment 3 LaTeX 源码 |
| `Assignments/a3/student/` | Assignment 3 起始代码与数据（nmt_model.py、model_embeddings.py、utils.py、run.py、zh_en_data/ 等） |
