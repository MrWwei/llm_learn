"""
编码器模块
Encoder Module

编码器是Transformer的核心组件之一，负责理解和编码输入序列。
编码器由多个相同的编码器层堆叠而成，每个编码器层包含：
1. 多头自注意力机制
2. 位置前馈网络
3. 残差连接和层归一化
"""

import torch
import torch.nn as nn
from .attention import MultiHeadAttention
from .feed_forward import FeedForward
from .position_encoding import PositionalEncoding


class EncoderLayer(nn.Module):
    """
    编码器层
    
    每个编码器层包含：
    1. 多头自注意力子层
    2. 前馈网络子层
    每个子层都有残差连接和层归一化
    """
    
    def __init__(self, d_model, num_heads, d_ff=None, dropout=0.1, activation='relu'):
        """
        初始化编码器层
        
        Args:
            d_model (int): 模型维度
            num_heads (int): 注意力头数
            d_ff (int, optional): 前馈网络维度
            dropout (float): dropout比率
            activation (str): 激活函数类型
        """
        super(EncoderLayer, self).__init__()
        
        # 多头自注意力
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        
        # 前馈网络
        self.feed_forward = FeedForward(d_model, d_ff, dropout, activation)
        
        # 层归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        """
        前向传播
        
        Args:
            x (Tensor): 输入张量，shape: [batch_size, seq_len, d_model]
            mask (Tensor, optional): 注意力掩码
            
        Returns:
            Tensor: 输出张量，shape: [batch_size, seq_len, d_model]
        """
        # 自注意力子层 + 残差连接 + 层归一化
        attn_output = self.self_attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # 前馈网络子层 + 残差连接 + 层归一化
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x


class Encoder(nn.Module):
    """
    完整的编码器
    
    由多个编码器层堆叠而成，包含：
    1. 输入嵌入层
    2. 位置编码
    3. 多个编码器层
    4. 最终的层归一化（可选）
    """
    
    def __init__(self, vocab_size, d_model, num_layers, num_heads, 
                 d_ff=None, max_seq_len=5000, dropout=0.1, activation='relu'):
        """
        初始化编码器
        
        Args:
            vocab_size (int): 词汇表大小
            d_model (int): 模型维度
            num_layers (int): 编码器层数
            num_heads (int): 注意力头数
            d_ff (int, optional): 前馈网络维度
            max_seq_len (int): 最大序列长度
            dropout (float): dropout比率
            activation (str): 激活函数类型
        """
        super(Encoder, self).__init__()
        
        self.d_model = d_model
        self.num_layers = num_layers
        
        # 输入嵌入层
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # 位置编码
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # 编码器层堆叠
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout, activation)
            for _ in range(num_layers)
        ])
        
        # 最终层归一化（可选）
        self.final_norm = nn.LayerNorm(d_model)
        
        # 初始化参数
        self._init_parameters()
    
    def _init_parameters(self):
        """初始化模型参数"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, src, src_mask=None):
        """
        前向传播
        
        Args:
            src (Tensor): 源序列，shape: [batch_size, seq_len]
            src_mask (Tensor, optional): 源序列掩码
            
        Returns:
            Tensor: 编码器输出，shape: [batch_size, seq_len, d_model]
        """
        # 输入嵌入并缩放
        x = self.embedding(src) * math.sqrt(self.d_model)
        
        # 添加位置编码
        # 转换维度：[batch_size, seq_len, d_model] -> [seq_len, batch_size, d_model]
        x = x.transpose(0, 1)
        x = self.pos_encoding(x)
        # 转换回来：[seq_len, batch_size, d_model] -> [batch_size, seq_len, d_model]
        x = x.transpose(0, 1)
        
        # 通过所有编码器层
        for layer in self.layers:
            x = layer(x, src_mask)
        
        # 最终层归一化
        x = self.final_norm(x)
        
        return x


class PreNormEncoderLayer(nn.Module):
    """
    Pre-Norm编码器层
    
    与标准编码器层不同，Pre-Norm在子层之前应用层归一化：
    x = x + sublayer(norm(x))
    
    这种结构在深层网络中通常具有更好的训练稳定性
    """
    
    def __init__(self, d_model, num_heads, d_ff=None, dropout=0.1, activation='relu'):
        super(PreNormEncoderLayer, self).__init__()
        
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout, activation)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        """前向传播"""
        # Pre-Norm自注意力
        norm_x = self.norm1(x)
        attn_output = self.self_attention(norm_x, norm_x, norm_x, mask)
        x = x + self.dropout(attn_output)
        
        # Pre-Norm前馈网络
        norm_x = self.norm2(x)
        ff_output = self.feed_forward(norm_x)
        x = x + self.dropout(ff_output)
        
        return x


class ReversibleEncoderLayer(nn.Module):
    """
    可逆编码器层
    
    基于可逆残差网络的思想，可以节省内存
    使用RevNet的思想：
    y1 = x1 + F(x2)
    y2 = x2 + G(y1)
    """
    
    def __init__(self, d_model, num_heads, d_ff=None, dropout=0.1):
        super(ReversibleEncoderLayer, self).__init__()
        
        assert d_model % 2 == 0, "d_model必须是偶数以支持可逆层"
        
        self.half_dim = d_model // 2
        
        # F函数：自注意力
        self.attention = MultiHeadAttention(self.half_dim, num_heads, dropout)
        
        # G函数：前馈网络
        self.feed_forward = FeedForward(self.half_dim, d_ff//2 if d_ff else None, dropout)
        
        self.norm1 = nn.LayerNorm(self.half_dim)
        self.norm2 = nn.LayerNorm(self.half_dim)
    
    def forward(self, x, mask=None):
        """前向传播"""
        # 将输入分成两半
        x1, x2 = torch.chunk(x, 2, dim=-1)
        
        # 可逆操作
        y1 = x1 + self.attention(self.norm1(x2), self.norm1(x2), self.norm1(x2), mask)
        y2 = x2 + self.feed_forward(self.norm2(y1))
        
        # 连接输出
        return torch.cat([y1, y2], dim=-1)


import math


def create_encoder_variants():
    """创建不同类型的编码器变体"""
    d_model = 512
    num_heads = 8
    
    variants = {
        'Standard': EncoderLayer(d_model, num_heads),
        'Pre-Norm': PreNormEncoderLayer(d_model, num_heads),
        'Reversible': ReversibleEncoderLayer(d_model, num_heads),
    }
    
    return variants


def compare_encoder_outputs():
    """比较不同编码器变体的输出"""
    batch_size = 8
    seq_len = 50
    d_model = 512
    
    # 创建测试输入
    x = torch.randn(batch_size, seq_len, d_model)
    
    # 获取编码器变体
    variants = create_encoder_variants()
    
    print("编码器变体比较:")
    print("-" * 50)
    
    for name, encoder in variants.items():
        with torch.no_grad():
            output = encoder(x)
        
        print(f"{name} Encoder:")
        print(f"  输入shape: {x.shape}")
        print(f"  输出shape: {output.shape}")
        print(f"  参数量: {sum(p.numel() for p in encoder.parameters()):,}")
        print()


if __name__ == "__main__":
    # 测试单个编码器层
    batch_size = 8
    seq_len = 50
    d_model = 512
    num_heads = 8
    
    # 创建编码器层
    encoder_layer = EncoderLayer(d_model, num_heads)
    
    # 创建测试输入
    x = torch.randn(batch_size, seq_len, d_model)
    
    # 前向传播
    output = encoder_layer(x)
    
    print(f"编码器层测试:")
    print(f"输入shape: {x.shape}")
    print(f"输出shape: {output.shape}")
    print(f"参数量: {sum(p.numel() for p in encoder_layer.parameters()):,}")
    print()
    
    # 测试完整编码器
    vocab_size = 10000
    num_layers = 6
    
    encoder = Encoder(vocab_size, d_model, num_layers, num_heads)
    
    # 创建整数输入（词汇索引）
    src = torch.randint(0, vocab_size, (batch_size, seq_len))
    
    # 前向传播
    encoder_output = encoder(src)
    
    print(f"完整编码器测试:")
    print(f"输入shape: {src.shape}")
    print(f"输出shape: {encoder_output.shape}")
    print(f"参数量: {sum(p.numel() for p in encoder.parameters()):,}")
    print()
    
    # 比较不同变体
    print("="*60)
    compare_encoder_outputs()
