"""
位置编码实现
"""
import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """位置编码"""
    
    def __init__(self, d_model, max_len=5000):
        """
        Args:
            d_model: 模型维度
            max_len: 最大序列长度
        """
        super(PositionalEncoding, self).__init__()
        
        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # 计算除数项
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        # 计算正弦和余弦编码
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # 添加batch维度并注册为buffer
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        """
        前向传播
        Args:
            x: 输入张量 [seq_len, batch_size, d_model]
        Returns:
            添加位置编码后的张量
        """
        return x + self.pe[:x.size(0), :]


class LearnablePositionalEncoding(nn.Module):
    """可学习的位置编码"""
    
    def __init__(self, d_model, max_len=512):
        """
        Args:
            d_model: 模型维度
            max_len: 最大序列长度
        """
        super(LearnablePositionalEncoding, self).__init__()
        self.position_embeddings = nn.Embedding(max_len, d_model)
        
    def forward(self, x):
        """
        前向传播
        Args:
            x: 输入张量 [batch_size, seq_len, d_model]
        Returns:
            添加位置编码后的张量
        """
        batch_size, seq_len, d_model = x.size()
        
        # 创建位置序列
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)
        
        # 获取位置编码
        position_encodings = self.position_embeddings(positions)
        
        return x + position_encodings
