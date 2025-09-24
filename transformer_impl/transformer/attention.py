"""
多头注意力机制模块
Multi-Head Attention Module

多头注意力机制是Transformer的核心组件。它允许模型在不同的表示子空间中
并行地关注来自不同位置的信息。

核心思想：
1. 将输入投影到多个不同的子空间（多个头）
2. 在每个子空间中独立计算注意力
3. 将所有头的输出连接起来并通过线性层变换
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    """
    多头注意力机制
    
    实现Attention Is All You Need论文中的多头注意力：
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h)W^O
    其中 head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
    """
    
    def __init__(self, d_model, num_heads, dropout=0.1):
        """
        初始化多头注意力
        
        Args:
            d_model (int): 模型维度
            num_heads (int): 注意力头的数量
            dropout (float): dropout比率
        """
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度
        
        # 线性变换层：Q, K, V和输出投影
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """
        缩放点积注意力
        
        Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
        
        Args:
            Q (Tensor): Query矩阵，shape: [batch_size, num_heads, seq_len, d_k]
            K (Tensor): Key矩阵，shape: [batch_size, num_heads, seq_len, d_k]
            V (Tensor): Value矩阵，shape: [batch_size, num_heads, seq_len, d_k]
            mask (Tensor, optional): 注意力掩码
            
        Returns:
            tuple: (注意力输出, 注意力权重)
        """
        d_k = Q.size(-1)
        
        # 计算注意力分数: QK^T / sqrt(d_k)   shape: [batch_size, num_heads, seq_len, seq_len]
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
        
        # 应用掩码（如果提供）
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # 应用softmax获得注意力权重
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 计算加权的值
        context = torch.matmul(attention_weights, V)
        
        return context, attention_weights
    
    def forward(self, query, key, value, mask=None):
        """
        前向传播
        
        Args:
            query (Tensor): Query张量，shape: [batch_size, seq_len, d_model]
            key (Tensor): Key张量，shape: [batch_size, seq_len, d_model]
            value (Tensor): Value张量，shape: [batch_size, seq_len, d_model]
            mask (Tensor, optional): 注意力掩码
            
        Returns:
            Tensor: 多头注意力输出，shape: [batch_size, seq_len, d_model]
        """
        batch_size = query.size(0)
        
        # 1. 通过线性层得到Q, K, V
        Q = self.w_q(query)  # [batch_size, seq_len, d_model]
        K = self.w_k(key)    # [batch_size, seq_len, d_model]
        V = self.w_v(value)  # [batch_size, seq_len, d_model]
        
        # 2. 将Q, K, V分割成多个头
        # reshape: [batch_size, seq_len, d_model] -> [batch_size, seq_len, num_heads, d_k]
        # transpose: [batch_size, seq_len, num_heads, d_k] -> [batch_size, num_heads, seq_len, d_k]
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # 3. 应用缩放点积注意力
        context, attention_weights = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # 4. 连接所有头的输出
        # transpose: [batch_size, num_heads, seq_len, d_k] -> [batch_size, seq_len, num_heads, d_k]
        # contiguous: 确保内存连续
        # view: [batch_size, seq_len, num_heads, d_k] -> [batch_size, seq_len, d_model]
        context = context.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )
        
        # 5. 通过输出投影层
        output = self.w_o(context)
        
        return output


class SelfAttention(nn.Module):
    """
    自注意力机制
    自注意力是多头注意力的特殊情况，其中Q, K, V都来自同一输入
    """
    
    def __init__(self, d_model, num_heads, dropout=0.1):
        super(SelfAttention, self).__init__()
        self.multihead_attn = MultiHeadAttention(d_model, num_heads, dropout)
    
    def forward(self, x, mask=None):
        """
        前向传播
        
        Args:
            x (Tensor): 输入张量，shape: [batch_size, seq_len, d_model]
            mask (Tensor, optional): 注意力掩码
            
        Returns:
            Tensor: 自注意力输出，shape: [batch_size, seq_len, d_model]
        """
        return self.multihead_attn(x, x, x, mask)


def create_padding_mask(seq, pad_idx=0):
    """
    创建填充掩码
    
    Args:
        seq (Tensor): 输入序列，shape: [batch_size, seq_len]
        pad_idx (int): 填充标记的索引
        
    Returns:
        Tensor: 填充掩码，shape: [batch_size, 1, 1, seq_len]
    """
    mask = (seq != pad_idx).unsqueeze(1).unsqueeze(2)
    return mask


def create_look_ahead_mask(size):
    """
    创建前瞻掩码（用于解码器）
    
    Args:
        size (int): 序列长度
        
    Returns:
        Tensor: 前瞻掩码，shape: [1, 1, size, size]
    """
    mask = torch.triu(torch.ones(size, size), diagonal=1)
    return (mask == 0).unsqueeze(0).unsqueeze(0)


def visualize_attention_weights(attention_weights, input_tokens=None, output_tokens=None):
    """
    可视化注意力权重
    
    Args:
        attention_weights (Tensor): 注意力权重，shape: [num_heads, seq_len, seq_len]
        input_tokens (list, optional): 输入标记列表
        output_tokens (list, optional): 输出标记列表
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    num_heads = attention_weights.size(0)
    
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    
    for head in range(min(num_heads, 8)):
        ax = axes[head]
        
        # 绘制注意力权重热力图
        im = ax.imshow(attention_weights[head].detach().numpy(), cmap='Blues')
        
        # 设置标签
        if input_tokens:
            ax.set_xticks(range(len(input_tokens)))
            ax.set_xticklabels(input_tokens, rotation=45)
        if output_tokens:
            ax.set_yticks(range(len(output_tokens)))
            ax.set_yticklabels(output_tokens)
        
        ax.set_title(f'Head {head + 1}')
        plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # 测试多头注意力
    batch_size = 2
    seq_len = 10
    d_model = 512
    num_heads = 8
    
    # 创建多头注意力层
    mha = MultiHeadAttention(d_model, num_heads)
    
    # 创建示例输入
    x = torch.randn(batch_size, seq_len, d_model)
    
    # 前向传播
    output = mha(x, x, x)
    
    print(f"输入shape: {x.shape}")
    print(f"输出shape: {output.shape}")
    print("多头注意力测试完成！")
    
    # 测试自注意力
    self_attn = SelfAttention(d_model, num_heads)
    self_output = self_attn(x)
    
    print(f"自注意力输出shape: {self_output.shape}")
    
    # 测试掩码
    padding_mask = create_padding_mask(torch.randint(0, 100, (batch_size, seq_len)))
    look_ahead_mask = create_look_ahead_mask(seq_len)
    
    print(f"填充掩码shape: {padding_mask.shape}")
    print(f"前瞻掩码shape: {look_ahead_mask.shape}")
    print(look_ahead_mask)
    print("掩码测试完成！")
