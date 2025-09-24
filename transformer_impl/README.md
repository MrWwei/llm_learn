# Transformer Implementation from Scratch

这是一个从零开始实现的Transformer模型，用于深入学习和理解Transformer的核心原理。该实现基于"Attention Is All You Need"论文，包含了完整的编码器-解码器架构以及多种变体。

## ✨ 特性

- 🧩 **模块化设计**: 每个组件都是独立的模块，便于理解和调试
- 📚 **详细注释**: 代码包含详细的中文注释和原理解释
- 🔧 **多种变体**: 实现了标准Transformer及其变体（Pre-Norm、GLU、SwiGLU等）
- 🧪 **完整测试**: 包含组件测试和使用示例
- 📖 **教程文档**: 提供详细的实现教程和原理解析
- 🎯 **易于扩展**: 灵活的配置系统，支持自定义参数

## 🚀 快速开始

### 方法1: 自动安装和测试
```bash
chmod +x run_setup.sh
./run_setup.sh
```

### 方法2: 手动安装
```bash
# 安装依赖
pip install -r requirements.txt

# 运行测试
python examples/test_components.py

# 运行示例
python examples/usage_example.py
```

## 📁 项目结构
```
transformer_impl/
├── transformer/                # 核心实现模块
│   ├── __init__.py             # 模块导入
│   ├── position_encoding.py    # 位置编码
│   ├── attention.py            # 多头注意力机制
│   ├── feed_forward.py         # 前馈神经网络
│   ├── encoder.py              # 编码器层和编码器
│   ├── decoder.py              # 解码器层和解码器
│   └── transformer.py          # 完整的Transformer模型
├── examples/                   # 使用示例和测试
│   ├── usage_example.py        # 完整使用示例
│   └── test_components.py      # 组件测试
├── requirements.txt            # 依赖包
├── TUTORIAL.md                 # 详细教程
├── README.md                   # 项目说明
└── run_setup.sh               # 快速安装脚本
```

## 🧩 核心组件

### 1. 位置编码 (Position Encoding)
- 使用正弦/余弦函数为序列位置编码
- 支持任意长度的序列外推
- 可视化位置编码模式

### 2. 多头注意力 (Multi-Head Attention)
- 实现缩放点积注意力
- 支持多头并行处理
- 包含自注意力和交叉注意力

### 3. 前馈网络 (Feed Forward Network)
- 标准FFN: ReLU激活函数
- GLU变体: 门控线性单元
- SwiGLU变体: Swish门控激活

### 4. 编码器 (Encoder)
- 多层编码器堆叠
- 残差连接和层归一化
- 支持Pre-Norm变体

### 5. 解码器 (Decoder)
- 掩码自注意力机制
- 编码器-解码器交叉注意力
- 支持GPT风格的仅解码器架构

### 6. 完整模型 (Transformer)
- 端到端的序列到序列模型
- 灵活的配置系统
- 支持权重共享和多种解码策略

## 💻 使用示例

### 基本使用
```python
from transformer import Transformer, TransformerConfig

# 创建配置
config = TransformerConfig(
    src_vocab_size=10000,
    tgt_vocab_size=10000,
    d_model=512,
    num_layers=6,
    num_heads=8
)

# 创建模型
model = Transformer(**config.to_dict())

# 前向传播
output = model(src_tokens, tgt_tokens)
```

### 训练示例
```python
# 详细训练代码请参考 examples/usage_example.py
import torch.nn as nn
import torch.optim as optim

criterion = nn.CrossEntropyLoss(ignore_index=0)
optimizer = optim.Adam(model.parameters(), lr=0.0001)

for epoch in range(num_epochs):
    for batch in dataloader:
        output = model(src, tgt_input)
        loss = criterion(output.view(-1, vocab_size), tgt_output.view(-1))
        loss.backward()
        optimizer.step()
```

## 📊 模型规模

| 模型 | 参数量 | d_model | 层数 | 注意力头 |
|------|--------|---------|------|----------|
| Tiny | ~1M | 128 | 2 | 4 |
| Small | ~25M | 256 | 4 | 8 |
| Base | ~65M | 512 | 6 | 8 |
| Large | ~340M | 1024 | 24 | 16 |

## 🔬 进阶功能

- **注意力可视化**: 可视化注意力权重分布
- **多种解码策略**: 贪婪解码、束搜索、采样解码
- **性能基准测试**: 不同规模模型的性能对比
- **梯度检查**: 验证梯度流的正确性
- **内存优化**: 支持可逆层和混合精度训练

## 📚 学习资源

1. **[TUTORIAL.md](TUTORIAL.md)**: 详细的实现教程和原理解析
2. **[examples/](examples/)**: 完整的使用示例和测试代码
3. **代码注释**: 每个模块都有详细的中文注释

## 🎯 应用场景

- **机器翻译**: 序列到序列翻译任务
- **文本摘要**: 长文本摘要生成
- **对话系统**: 聊天机器人和问答系统
- **代码生成**: 自然语言到代码的转换
- **语言建模**: 文本生成和补全

## 🔧 自定义扩展

该实现的模块化设计使得扩展变得容易：

```python
# 自定义注意力机制
class CustomAttention(MultiHeadAttention):
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        # 自定义注意力计算
        pass

# 自定义前馈网络
class CustomFFN(FeedForward):
    def forward(self, x):
        # 自定义前馈计算
        pass
```

## 🧪 测试验证

```bash
# 运行所有组件测试
python examples/test_components.py

# 运行使用示例
python examples/usage_example.py
```

## 📈 性能优化建议

1. **梯度裁剪**: 防止梯度爆炸
2. **学习率调度**: 使用warmup + decay
3. **混合精度**: 使用FP16节省内存
4. **批量大小**: 根据显存调整批量大小
5. **序列长度**: 合理设置最大序列长度

## 🤝 贡献

欢迎提交Issue和Pull Request来改进这个实现！

## 📄 许可证

本项目采用MIT许可证。

## 🙏 致谢

感谢Vaswani等人的开创性工作"Attention Is All You Need"，以及PyTorch团队提供的优秀框架。

---

**Happy Learning! 🚀**
