"""
完整的Transformer模型
Complete Transformer Model

这个模块实现了完整的Transformer模型，包括编码器和解码器。
Transformer模型可以用于各种序列到序列的任务，如机器翻译、文本摘要等。

模型架构：
1. 编码器堆栈：处理输入序列
2. 解码器堆栈：生成输出序列
3. 输入/输出嵌入层
4. 位置编码
5. 最终的线性层和softmax
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from .encoder import Encoder
from .decoder import Decoder
from .attention import create_padding_mask, create_look_ahead_mask


class Transformer(nn.Module):
    """
    完整的Transformer模型
    
    实现了"Attention Is All You Need"论文中的Transformer架构
    """
    
    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model=512,
        num_layers=6,
        num_heads=8,
        d_ff=2048,
        max_seq_len=5000,
        dropout=0.1,
        activation='relu',
        share_embeddings=False
    ):
        """
        初始化Transformer模型
        
        Args:
            src_vocab_size (int): 源语言词汇表大小
            tgt_vocab_size (int): 目标语言词汇表大小
            d_model (int): 模型维度
            num_layers (int): 编码器/解码器层数
            num_heads (int): 注意力头数
            d_ff (int): 前馈网络维度
            max_seq_len (int): 最大序列长度
            dropout (float): dropout比率
            activation (str): 激活函数类型
            share_embeddings (bool): 是否共享输入输出嵌入
        """
        super(Transformer, self).__init__()
        
        self.d_model = d_model
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        
        # 编码器
        self.encoder = Encoder(
            vocab_size=src_vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            max_seq_len=max_seq_len,
            dropout=dropout,
            activation=activation
        )
        
        # 解码器
        self.decoder = Decoder(
            vocab_size=tgt_vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            max_seq_len=max_seq_len,
            dropout=dropout,
            activation=activation
        )
        
        # 如果启用嵌入共享
        if share_embeddings:
            # 确保源和目标词汇表大小相同
            assert src_vocab_size == tgt_vocab_size, "共享嵌入要求源和目标词汇表大小相同"
            self.decoder.embedding.weight = self.encoder.embedding.weight
            # 输出投影层也可以共享嵌入权重
            self.decoder.final_linear.weight = self.encoder.embedding.weight
        
        # 初始化参数
        self._init_parameters()
    
    def _init_parameters(self):
        """初始化模型参数"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def create_masks(self, src, tgt):
        """
        创建训练时使用的掩码
        
        Args:
            src (Tensor): 源序列，shape: [batch_size, src_len]
            tgt (Tensor): 目标序列，shape: [batch_size, tgt_len]
            
        Returns:
            tuple: (src_mask, tgt_mask, memory_mask)
        """
        # 源序列填充掩码
        src_mask = create_padding_mask(src)
        
        # 目标序列掩码（前瞻掩码 + 填充掩码）
        tgt_len = tgt.size(1)
        tgt_padding_mask = create_padding_mask(tgt)
        tgt_look_ahead_mask = create_look_ahead_mask(tgt_len)
        
        # 组合目标掩码
        tgt_mask = tgt_padding_mask & tgt_look_ahead_mask
        
        # 记忆掩码（编码器输出的掩码，与源掩码相同）
        memory_mask = src_mask
        
        return src_mask, tgt_mask, memory_mask
    
    def forward(self, src, tgt, src_mask=None, tgt_mask=None, memory_mask=None):
        """
        前向传播
        
        Args:
            src (Tensor): 源序列，shape: [batch_size, src_len]
            tgt (Tensor): 目标序列，shape: [batch_size, tgt_len]
            src_mask (Tensor, optional): 源序列掩码
            tgt_mask (Tensor, optional): 目标序列掩码
            memory_mask (Tensor, optional): 记忆掩码
            
        Returns:
            Tensor: 输出概率分布，shape: [batch_size, tgt_len, tgt_vocab_size]
        """
        # 如果没有提供掩码，自动创建
        if src_mask is None or tgt_mask is None or memory_mask is None:
            src_mask, tgt_mask, memory_mask = self.create_masks(src, tgt)
        
        # 编码器前向传播
        encoder_output = self.encoder(src, src_mask)
        
        # 解码器前向传播
        decoder_output = self.decoder(tgt, encoder_output, memory_mask, tgt_mask)
        
        return decoder_output
    
    def encode(self, src, src_mask=None):
        """
        仅编码器前向传播
        
        Args:
            src (Tensor): 源序列
            src_mask (Tensor, optional): 源序列掩码
            
        Returns:
            Tensor: 编码器输出
        """
        if src_mask is None:
            src_mask = create_padding_mask(src)
        
        return self.encoder(src, src_mask)
    
    def decode(self, tgt, encoder_output, tgt_mask=None, memory_mask=None):
        """
        仅解码器前向传播
        
        Args:
            tgt (Tensor): 目标序列
            encoder_output (Tensor): 编码器输出
            tgt_mask (Tensor, optional): 目标序列掩码
            memory_mask (Tensor, optional): 记忆掩码
            
        Returns:
            Tensor: 解码器输出
        """
        if tgt_mask is None:
            tgt_len = tgt.size(1)
            tgt_mask = create_look_ahead_mask(tgt_len)
        
        return self.decoder(tgt, encoder_output, memory_mask, tgt_mask)


class TransformerConfig:
    """Transformer配置类"""
    
    def __init__(
        self,
        src_vocab_size=10000,
        tgt_vocab_size=10000,
        d_model=512,
        num_layers=6,
        num_heads=8,
        d_ff=2048,
        max_seq_len=5000,
        dropout=0.1,
        activation='relu',
        share_embeddings=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2
    ):
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.dropout = dropout
        self.activation = activation
        self.share_embeddings = share_embeddings
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
    
    def to_dict(self):
        """转换为字典"""
        return {k: v for k, v in self.__dict__.items()}
    
    @classmethod
    def from_dict(cls, config_dict):
        """从字典创建配置"""
        return cls(**config_dict)


def create_transformer_variants():
    """创建不同规模的Transformer模型变体"""
    
    # 小型模型（用于测试和快速实验）
    tiny_config = TransformerConfig(
        d_model=128,
        num_layers=2,
        num_heads=4,
        d_ff=512
    )
    
    # 基础模型（类似BERT-Base）
    base_config = TransformerConfig(
        d_model=768,
        num_layers=12,
        num_heads=12,
        d_ff=3072
    )
    
    # 大型模型（类似BERT-Large）
    large_config = TransformerConfig(
        d_model=1024,
        num_layers=24,
        num_heads=16,
        d_ff=4096
    )
    
    return {
        'tiny': tiny_config,
        'base': base_config,
        'large': large_config
    }


def count_parameters(model):
    """统计模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model, input_size=(2, 50)):
    """打印模型摘要"""
    print("=" * 70)
    print(f"{'模型摘要':^70}")
    print("=" * 70)
    
    # 统计参数
    total_params = count_parameters(model)
    
    print(f"总参数量: {total_params:,}")
    print(f"模型大小 (MB): {total_params * 4 / 1024 / 1024:.2f}")
    
    # 测试前向传播
    batch_size, seq_len = input_size
    src = torch.randint(0, model.src_vocab_size, (batch_size, seq_len))
    tgt = torch.randint(0, model.tgt_vocab_size, (batch_size, seq_len))
    
    model.eval()
    with torch.no_grad():
        output = model(src, tgt)
    
    print(f"输入形状: src={src.shape}, tgt={tgt.shape}")
    print(f"输出形状: {output.shape}")
    print("=" * 70)


def greedy_decode(model, src, src_mask, max_len, start_symbol, device):
    """
    贪婪解码
    
    Args:
        model: Transformer模型
        src: 源序列
        src_mask: 源序列掩码
        max_len: 最大解码长度
        start_symbol: 开始符号
        device: 设备
        
    Returns:
        解码结果
    """
    # 编码源序列
    encoder_output = model.encode(src, src_mask)
    
    # 初始化目标序列
    ys = torch.ones(1, 1).fill_(start_symbol).type_as(src.data).to(device)
    
    for i in range(max_len - 1):
        # 创建目标掩码
        tgt_mask = create_look_ahead_mask(ys.size(1)).to(device)
        
        # 解码
        out = model.decode(ys, encoder_output, tgt_mask, src_mask)
        
        # 获取下一个token的概率
        prob = F.softmax(out[:, -1], dim=-1)
        _, next_word = torch.max(prob, dim=1)
        next_word = next_word.item()
        
        # 添加到序列中
        ys = torch.cat([ys, torch.ones(1, 1).type_as(src.data).fill_(next_word).to(device)], dim=1)
        
        # 如果遇到结束符号则停止
        if next_word == 2:  # 假设2是EOS token
            break
    
    return ys


if __name__ == "__main__":
    # 测试Transformer模型
    config = TransformerConfig(
        src_vocab_size=1000,
        tgt_vocab_size=1000,
        d_model=512,
        num_layers=6,
        num_heads=8,
        d_ff=2048
    )
    
    # 创建模型
    model = Transformer(**config.to_dict())
    
    print("Transformer模型创建成功！")
    
    # 打印模型摘要
    model_summary(model)
    
    # 测试前向传播
    batch_size = 8
    src_len = 50
    tgt_len = 40
    
    src = torch.randint(0, config.src_vocab_size, (batch_size, src_len))
    tgt = torch.randint(0, config.tgt_vocab_size, (batch_size, tgt_len))
    
    print("\n前向传播测试:")
    print(f"源序列shape: {src.shape}")
    print(f"目标序列shape: {tgt.shape}")
    
    model.eval()
    with torch.no_grad():
        output = model(src, tgt)
    
    print(f"输出shape: {output.shape}")
    print("Transformer测试完成！")
    
    # 展示不同规模的模型
    print("\n不同规模的Transformer模型:")
    variants = create_transformer_variants()
    
    for name, variant_config in variants.items():
        variant_model = Transformer(**variant_config.to_dict())
        params = count_parameters(variant_model)
        print(f"{name.upper()}: {params:,} 参数")
    
    print("\n✅ 所有Transformer组件实现完成！")
