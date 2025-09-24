"""
前馈神经网络模块
Feed Forward Network Module

前馈神经网络是Transformer中每个子层的重要组成部分。
它由两个线性变换组成，中间有一个ReLU激活函数。

FFN(x) = max(0, xW1 + b1)W2 + b2

这个模块在每个位置上独立且相同地应用，
因此也被称为位置前馈网络(Position-wise Feed-Forward Network)。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForward(nn.Module):
    """
    位置前馈网络
    
    实现Transformer论文中的前馈网络：
    FFN(x) = max(0, xW1 + b1)W2 + b2
    
    通常d_ff = 4 * d_model
    """
    
    def __init__(self, d_model, d_ff=None, dropout=0.1, activation='relu'):
        """
        初始化前馈网络
        
        Args:
            d_model (int): 模型维度
            d_ff (int, optional): 前馈网络中间层维度，默认为4*d_model
            dropout (float): dropout比率
            activation (str): 激活函数类型，支持'relu', 'gelu', 'swish'
        """
        super(FeedForward, self).__init__()
        
        if d_ff is None:
            d_ff = 4 * d_model
            
        self.d_model = d_model
        self.d_ff = d_ff
        
        # 两个线性变换层
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        
        # Dropout层
        self.dropout = nn.Dropout(dropout)
        
        # 激活函数
        self.activation = self._get_activation(activation)
    
    def _get_activation(self, activation):
        """获取激活函数"""
        if activation == 'relu':
            return F.relu
        elif activation == 'gelu':
            return F.gelu
        elif activation == 'swish':
            return lambda x: x * torch.sigmoid(x)
        else:
            raise ValueError(f"不支持的激活函数: {activation}")
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x (Tensor): 输入张量，shape: [batch_size, seq_len, d_model]
            
        Returns:
            Tensor: 输出张量，shape: [batch_size, seq_len, d_model]
        """
        # 第一个线性变换 + 激活函数
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        
        # 第二个线性变换
        x = self.linear2(x)
        
        return x


class GLU(nn.Module):
    """
    门控线性单元 (Gated Linear Unit)
    
    GLU是一种门控机制，可以替代传统的ReLU激活：
    GLU(x) = (xW + b) ⊗ σ(xV + c)
    其中 ⊗ 是逐元素乘法，σ 是sigmoid函数
    """
    
    def __init__(self, d_model, d_ff=None, dropout=0.1):
        """
        初始化GLU
        
        Args:
            d_model (int): 模型维度
            d_ff (int, optional): 前馈网络中间层维度
            dropout (float): dropout比率
        """
        super(GLU, self).__init__()
        
        if d_ff is None:
            d_ff = 4 * d_model
            
        self.d_model = d_model
        self.d_ff = d_ff
        
        # 线性变换层
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_model, d_ff)  # 门控
        self.linear3 = nn.Linear(d_ff, d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x (Tensor): 输入张量，shape: [batch_size, seq_len, d_model]
            
        Returns:
            Tensor: 输出张量，shape: [batch_size, seq_len, d_model]
        """
        # 计算门控输出
        gate = torch.sigmoid(self.linear2(x))
        output = self.linear1(x) * gate
        output = self.dropout(output)
        
        # 最终线性变换
        output = self.linear3(output)
        
        return output


class ConvolutionalFeedForward(nn.Module):
    """
    卷积前馈网络
    
    使用1D卷积替代线性层，可以捕获局部依赖关系
    """
    
    def __init__(self, d_model, d_ff=None, kernel_size=3, dropout=0.1):
        """
        初始化卷积前馈网络
        
        Args:
            d_model (int): 模型维度
            d_ff (int, optional): 前馈网络中间层维度
            kernel_size (int): 卷积核大小
            dropout (float): dropout比率
        """
        super(ConvolutionalFeedForward, self).__init__()
        
        if d_ff is None:
            d_ff = 4 * d_model
            
        self.d_model = d_model
        self.d_ff = d_ff
        
        # 一维卷积层
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size, padding=kernel_size//2)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size, padding=kernel_size//2)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x (Tensor): 输入张量，shape: [batch_size, seq_len, d_model]
            
        Returns:
            Tensor: 输出张量，shape: [batch_size, seq_len, d_model]
        """
        batch_size, seq_len, d_model = x.size()
        
        # 转换维度以适应卷积层: [batch_size, seq_len, d_model] -> [batch_size, d_model, seq_len]
        x = x.transpose(1, 2)
        
        # 应用卷积
        x = self.conv1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x)
        
        # 转换回原维度: [batch_size, d_model, seq_len] -> [batch_size, seq_len, d_model]
        x = x.transpose(1, 2)
        
        return x


class SwiGLU(nn.Module):
    """
    SwiGLU激活函数
    
    SwiGLU是GLU的变体，使用Swish激活函数替代sigmoid：
    SwiGLU(x) = Swish(xW + b) ⊗ (xV + c)
    其中 Swish(x) = x * sigmoid(x)
    """
    
    def __init__(self, d_model, d_ff=None, dropout=0.1):
        """
        初始化SwiGLU
        
        Args:
            d_model (int): 模型维度
            d_ff (int, optional): 前馈网络中间层维度
            dropout (float): dropout比率
        """
        super(SwiGLU, self).__init__()
        
        if d_ff is None:
            d_ff = 4 * d_model
            
        # 为了保持输出维度，中间层需要额外的空间给门控
        self.linear1 = nn.Linear(d_model, d_ff * 2)  # 输出分为两部分
        self.linear2 = nn.Linear(d_ff, d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x (Tensor): 输入张量，shape: [batch_size, seq_len, d_model]
            
        Returns:
            Tensor: 输出张量，shape: [batch_size, seq_len, d_model]
        """
        # 线性变换并分割 
        x = self.linear1(x)
        x, gate = x.chunk(2, dim=-1)  # 分割成两部分
        
        # 应用SwiGLU
        x = F.silu(x) * gate  # F.silu 是 Swish 激活函数
        x = self.dropout(x)
        
        # 最终线性变换
        x = self.linear2(x)
        
        return x


def compare_feedforward_variants():
    """
    比较不同前馈网络变体的参数量和计算复杂度
    """
    d_model = 512
    d_ff = 2048
    batch_size = 32
    seq_len = 100
    
    # 创建不同的前馈网络
    variants = {
        'Standard FFN': FeedForward(d_model, d_ff),
        'GLU': GLU(d_model, d_ff),
        'Conv FFN': ConvolutionalFeedForward(d_model, d_ff),
        'SwiGLU': SwiGLU(d_model, d_ff),
    }
    
    # 测试输入
    x = torch.randn(batch_size, seq_len, d_model)
    
    print("前馈网络变体比较:")
    print("-" * 50)
    
    for name, model in variants.items():
        # 计算参数量
        num_params = sum(p.numel() for p in model.parameters())
        
        # 测试前向传播
        with torch.no_grad():
            output = model(x)
        
        print(f"{name}:")
        print(f"  参数量: {num_params:,}")
        print(f"  输出shape: {output.shape}")
        print()


if __name__ == "__main__":
    # 测试标准前馈网络
    d_model = 512
    d_ff = 2048
    batch_size = 32
    seq_len = 100
    
    # 创建前馈网络
    ffn = FeedForward(d_model, d_ff)
    
    # 创建测试输入
    x = torch.randn(batch_size, seq_len, d_model)
    
    # 前向传播
    output = ffn(x)
    
    print(f"输入shape: {x.shape}")
    print(f"输出shape: {output.shape}")
    print("前馈网络测试完成！")
    
    # 比较不同变体
    print("\n" + "="*60)
    compare_feedforward_variants()
