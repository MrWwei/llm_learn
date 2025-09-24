"""
BERT情感分类项目配置文件
"""

# 模型配置
MODEL_CONFIG = {
    "d_model": 512,         # 模型维度
    "n_heads": 8,           # 注意力头数
    "n_layers": 6,          # Transformer层数
    "d_ff": 2048,          # 前馈网络隐藏层维度
    "max_len": 512,        # 最大序列长度
    "dropout": 0.1,        # Dropout率
    "num_classes": 2,      # 分类类别数
}

# 训练配置
TRAINING_CONFIG = {
    "batch_size": 16,      # 批次大小
    "learning_rate": 2e-5, # 学习率
    "num_epochs": 3,       # 训练轮数
    "warmup_steps": 100,   # 学习率预热步数
    "max_grad_norm": 1.0,  # 梯度裁剪阈值
    "save_dir": "./checkpoints",  # 模型保存目录
}

# 数据配置
DATA_CONFIG = {
    "max_vocab_size": 30000,  # 最大词汇表大小
    "test_size": 0.2,         # 测试集比例
    "max_length": 512,        # 最大序列长度
    "vocab_file": "vocab.json",  # 词汇表文件
}

# 设备配置
DEVICE_CONFIG = {
    "use_gpu": True,       # 是否使用GPU
    "gpu_id": 0,          # GPU ID
}

# 日志配置
LOG_CONFIG = {
    "log_dir": "./logs",   # 日志目录
    "log_level": "INFO",   # 日志级别
}

# 特殊token
SPECIAL_TOKENS = {
    'PAD': '[PAD]',       # 填充token
    'UNK': '[UNK]',       # 未知token
    'CLS': '[CLS]',       # 分类token
    'SEP': '[SEP]',       # 分隔token
    'MASK': '[MASK]',     # 掩码token
}

# 标签映射
LABEL_MAP = {
    0: 'negative',
    1: 'positive'
}
