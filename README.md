# 灾害推文分类器

[打开在线演示](https://hjun92461-ops.github.io/disaster-tweet-bert/)

输入英文短文或点选示例，点击 Submit。输出标签为 0（非灾害）或 1（灾害相关）。推理在浏览器的 Web Worker 中运行，无需登录。模型只分析文本内容，不能核实事件真伪。

## 训练与评估

采用 [Google 的四层 BERT](https://huggingface.co/google/bert_uncased_L-4_H-256_A-4) 进行全参数微调，数据为 [Disaster Tweets](https://huggingface.co/datasets/venetis/disaster_tweets)。
按分词结果去重，移除标签冲突组，再按类别分层划分。训练集 5,467 条，验证集和测试集各 683 条。最大长度 64，批大小 32，AdamW 峰值学习率 4e-5。训练 4 轮，按验证集灾害类 F1 选取第 4 轮权重。

独立测试集正确 556 条，准确率 81.41%，灾害类 F1 为 0.7608。网页部署使用 FP16 存储权重，浏览器版与原始 PyTorch 版在 683 条测试样本上的分类标签一致。

## 本地运行

在本目录运行 `python3 -m http.server 8000 --bind 127.0.0.1`，访问 http://127.0.0.1:8000/ 。首次加载需下载约 22 MB 权重。

## Attribution

The fine-tuned weights and vocabulary derive from Google BERT (Apache License 2.0, see LICENSE.txt). The encoder has been fine-tuned for disaster tweet classification, with a new binary head. Weights have been converted to FP16 and split into four files for browser inference.
