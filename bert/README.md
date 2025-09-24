# BERT 情感分类项目

本项目从零开始手动实现BERT模型，用于情感分类任务。所有核心组件（多头注意力、Transformer编码器、位置编码等）都是完全手动实现，没有使用预训练的BERT模型。

## 🌟 项目特点

- **完全手动实现**: 所有BERT核心组件都从头实现
- **清晰的代码结构**: 模块化设计，易于理解和扩展
- **详细的注释**: 每个函数和类都有详细的文档说明
- **完整的训练流程**: 包含数据预处理、训练、验证和测试
- **情感分析应用**: 专门针对情感分类任务优化

## 📁 项目结构

```
bert/
├── README.md                 # 项目说明文档
├── requirements.txt          # 依赖包列表
├── train.py                 # 训练脚本
├── test.py                  # 测试脚本
├── data/
│   └── preprocess.py        # 数据预处理模块
├── model/
│   ├── __init__.py         # 模型模块初始化
│   ├── attention.py        # 多头注意力机制
│   ├── positional_encoding.py  # 位置编码
│   ├── transformer.py      # Transformer编码器
│   ├── embedding.py        # BERT嵌入层
│   └── bert.py             # BERT主模型
└── utils/
    ├── __init__.py         # 工具模块初始化
    ├── metrics.py          # 评估指标
    └── model_utils.py      # 模型工具函数
```

## 🔧 核心组件

### 1. 多头注意力机制 (`model/attention.py`)
- 实现缩放点积注意力
- 支持多头并行计算
- 包含注意力掩码处理

### 2. Transformer编码器 (`model/transformer.py`)
- 前馈神经网络
- 层归一化
- 残差连接
- 完整的Transformer编码器层

### 3. BERT嵌入层 (`model/embedding.py`)
- Token嵌入
- 位置嵌入
- 段嵌入（句子A/B区分）

### 4. BERT主模型 (`model/bert.py`)
- 完整的BERT架构
- 序列分类适配器
- 支持情感分类任务

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 训练模型

```bash
python train.py
```

训练脚本会：
- 使用内置的示例数据（也可以替换为你自己的数据）
- 自动构建词汇表
- 训练BERT模型进行情感分类
- 保存最佳模型到 `./checkpoints/` 目录

### 3. 测试模型

```bash
# 批量测试
python test.py

# 交互式测试
python test.py --interactive
```

## 📊 模型配置

默认模型配置（可在训练脚本中修改）：

```python
model = BERTForSequenceClassification(
    vocab_size=30000,      # 词汇表大小
    num_classes=2,         # 分类类别数（正面/负面）
    d_model=512,          # 模型维度
    n_heads=8,            # 注意力头数
    n_layers=6,           # Transformer层数
    d_ff=2048,           # 前馈网络隐藏层维度
    max_len=512,         # 最大序列长度
    dropout=0.1          # Dropout率
)
```

## 📈 训练过程

训练过程包括：

1. **数据预处理**: 文本清理、分词、构建词汇表
2. **模型初始化**: 创建BERT模型和分类头
3. **训练循环**: 
   - 前向传播
   - 损失计算
   - 反向传播
   - 参数更新
4. **验证**: 每个epoch后在验证集上评估
5. **模型保存**: 保存最佳模型和每个epoch的模型

## 🎯 使用自己的数据

要使用自己的数据进行训练，请修改 `data/preprocess.py` 中的 `load_imdb_data` 函数，或者准备CSV格式的数据文件，包含以下列：
- `text`: 文本内容
- `label`: 标签（0表示负面，1表示正面）

然后在训练脚本中指定数据文件路径：

```python
data_info = prepare_sentiment_data(
    data_file='your_data.csv',  # 指定你的数据文件
    vocab_file='vocab.json',
    max_vocab_size=30000,
    test_size=0.2,
    max_length=512,
    batch_size=16
)
```

## 📋 主要功能

### 训练功能
- 支持GPU/CPU训练
- 学习率调度
- 梯度裁剪
- 早停机制
- 模型检查点保存

### 评估功能
- 准确率、精确率、召回率、F1分数
- 混淆矩阵
- 置信度统计
- 详细的性能报告

### 推理功能
- 单文本预测
- 批量预测
- 概率分布输出
- 交互式测试界面

## 🔍 模型细节

### 注意力机制
- 使用缩放点积注意力：$\text{Attention}(Q,K,V) = \text{softmax}(\frac{QK^T}{\sqrt{d_k}})V$
- 支持多头并行计算
- 包含注意力掩码处理

### 位置编码
- 使用可学习的位置嵌入
- 支持最大序列长度512

### Transformer层
- 包含多头自注意力和前馈网络
- 使用GELU激活函数
- 层归一化和残差连接

## 🛠️ 扩展建议

1. **数据增强**: 添加同义词替换、回译等技术
2. **模型优化**: 尝试不同的模型尺寸和超参数
3. **多任务学习**: 扩展到其他NLP任务
4. **预训练**: 在大规模语料上进行预训练
5. **知识蒸馏**: 使用更大的教师模型进行知识蒸馏

## 📚 参考资料

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/)

## 🤝 贡献

欢迎提交Issue和Pull Request来改进这个项目！

## 📄 许可证

MIT License