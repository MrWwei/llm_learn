"""
位置编码模块
Position Encoding Module

位置编码是Transformer架构中的关键组件，因为自注意力机制本身无法捕获序列中元素的位置信息。
位置编码为模型提供了关于令牌在序列中位置的信息。

该实现使用正弦和余弦函数生成位置编码：
- 对于偶数维度使用sin函数
- 对于奇数维度使用cos函数
"""

import torch
import torch.nn as nn
import numpy as np


class PositionalEncoding(nn.Module):
    """
    位置编码层
    
    根据Attention Is All You Need论文中的公式实现位置编码：
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    
    其中：
    - pos 是位置
    - i 是维度
    - d_model 是模型维度
    """
    
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        """
        初始化位置编码
        
        Args:
            d_model (int): 模型的维度
            max_len (int): 支持的最大序列长度
            dropout (float): dropout比率
        """
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        
        # 创建位置索引 [0, 1, 2, ..., max_len-1]
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # 创建维度索引的分母项 10000^(2i/d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-np.log(10000.0) / d_model))
        
        # 应用正弦和余弦函数
        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数维度使用sin
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数维度使用cos
        
        # 添加batch维度并注册为buffer（不参与梯度更新）
        pe = pe.unsqueeze(0).transpose(0, 1)  # shape: [max_len, 1, d_model]
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x (Tensor): 输入张量，shape: [seq_len, batch_size, d_model]
            
        Returns:
            Tensor: 加上位置编码的张量，shape: [seq_len, batch_size, d_model]
        """
        # 将位置编码添加到输入中
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


def get_positional_encoding(seq_len, d_model, device='cpu'):
    """
    获取位置编码矩阵的工具函数
    
    Args:
        seq_len (int): 序列长度
        d_model (int): 模型维度
        device (str): 设备类型
        
    Returns:
        Tensor: 位置编码矩阵，shape: [seq_len, d_model]
    """
    pe = torch.zeros(seq_len, d_model)
    position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
    
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                        (-np.log(10000.0) / d_model))
    
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    
    return pe.to(device)


def visualize_positional_encoding(d_model=512, max_len=100):
    """
    可视化位置编码的函数
    
    Args:
        d_model (int): 模型维度
        max_len (int): 序列长度
    """
    import matplotlib.pyplot as plt
    
    pe = get_positional_encoding(max_len, d_model)
    
    plt.figure(figsize=(15, 5))
    
    # 显示位置编码的热力图
    plt.subplot(1, 2, 1)
    plt.imshow(pe.numpy(), cmap='RdYlBu')
    plt.xlabel('模型维度')
    plt.ylabel('位置')
    plt.title('位置编码可视化')
    plt.colorbar()
    
    # 显示几个特定维度的位置编码曲线
    plt.subplot(1, 2, 2)
    positions = torch.arange(max_len)
    for i in [0, 1, 4, 5, 64, 65]:
        if i < d_model:
            plt.plot(positions, pe[:, i], label=f'维度 {i}')
    plt.xlabel('位置')
    plt.ylabel('编码值')
    plt.title('不同维度的位置编码曲线')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # 测试位置编码
    d_model = 512
    seq_len = 100
    batch_size = 32
    
    # 创建位置编码层
    pos_encoding = PositionalEncoding(d_model)
    
    # 创建示例输入
    x = torch.randn(seq_len, batch_size, d_model)
    
    # 应用位置编码
    x_with_pos = pos_encoding(x)
    
    print(f"输入shape: {x.shape}")
    print(f"位置编码后shape: {x_with_pos.shape}")
    print("位置编码模块测试完成！")
    
    # 可视化位置编码（如果有matplotlib）
    try:
        visualize_positional_encoding(d_model=64, max_len=50)
    except ImportError:
        print("matplotlib未安装，跳过可视化")
