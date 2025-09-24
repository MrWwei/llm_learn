"""
多头注意力机制的实现
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    """多头注意力机制"""
    
    def __init__(self, d_model, n_heads, dropout=0.1):
        """
        Args:
            d_model: 模型维度
            n_heads: 注意力头数
            dropout: dropout率
        """
        super(MultiHeadAttention, self).__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        # 线性变换层
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """
        缩放点积注意力
        Args:
            Q: 查询矩阵 [batch_size, n_heads, seq_len, d_k]
            K: 键矩阵 [batch_size, n_heads, seq_len, d_k]
            V: 值矩阵 [batch_size, n_heads, seq_len, d_k]
            mask: 注意力掩码
        Returns:
            注意力输出和注意力权重
        """
        d_k = Q.size(-1)
        
        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
        
        # 应用掩码
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # 计算注意力权重
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 应用注意力权重到值
        output = torch.matmul(attention_weights, V)
        
        return output, attention_weights
    
    def forward(self, query, key, value, mask=None):
        """
        前向传播
        Args:
            query: [batch_size, seq_len, d_model]
            key: [batch_size, seq_len, d_model] 
            value: [batch_size, seq_len, d_model]
            mask: 注意力掩码
        Returns:
            输出张量 [batch_size, seq_len, d_model]
        """
        batch_size, seq_len, d_model = query.size()
        
        # 线性变换
        Q = self.w_q(query)  # [batch_size, seq_len, d_model]
        K = self.w_k(key)    # [batch_size, seq_len, d_model]
        V = self.w_v(value)  # [batch_size, seq_len, d_model]
        
        # 重塑为多头形式
        Q = Q.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        
        # 应用缩放点积注意力
        attention_output, attention_weights = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # 合并多头
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, d_model
        )
        
        # 最终线性变换
        output = self.w_o(attention_output)
        
        return output


class SelfAttention(MultiHeadAttention):
    """自注意力机制"""
    
    def forward(self, x, mask=None):
        """
        自注意力前向传播
        Args:
            x: 输入张量 [batch_size, seq_len, d_model]
            mask: 注意力掩码
        Returns:
            输出张量 [batch_size, seq_len, d_model]
        """
        return super().forward(x, x, x, mask)
