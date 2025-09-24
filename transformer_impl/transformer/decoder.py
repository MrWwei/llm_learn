"""
解码器模块
Decoder Module

解码器是Transformer的另一个核心组件，负责生成输出序列。
解码器由多个相同的解码器层堆叠而成，每个解码器层包含：
1. 掩码多头自注意力机制（Masked Self-Attention）
2. 编码器-解码器注意力机制（Cross-Attention）
3. 位置前馈网络
4. 残差连接和层归一化
"""

import torch
import torch.nn as nn
import math
from .attention import MultiHeadAttention, create_look_ahead_mask
from .feed_forward import FeedForward
from .position_encoding import PositionalEncoding


class DecoderLayer(nn.Module):
    """
    解码器层
    
    每个解码器层包含三个子层：
    1. 掩码多头自注意力
    2. 多头交叉注意力（编码器-解码器注意力）
    3. 位置前馈网络
    """
    
    def __init__(self, d_model, num_heads, d_ff=None, dropout=0.1, activation='relu'):
        """
        初始化解码器层
        
        Args:
            d_model (int): 模型维度
            num_heads (int): 注意力头数
            d_ff (int, optional): 前馈网络维度
            dropout (float): dropout比率
            activation (str): 激活函数类型
        """
        super(DecoderLayer, self).__init__()
        
        # 掩码自注意力
        self.masked_self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        
        # 编码器-解码器交叉注意力
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout)
        
        # 前馈网络
        self.feed_forward = FeedForward(d_model, d_ff, dropout, activation)
        
        # 层归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        """
        前向传播
        
        Args:
            x (Tensor): 目标序列，shape: [batch_size, tgt_len, d_model]
            encoder_output (Tensor): 编码器输出，shape: [batch_size, src_len, d_model]
            src_mask (Tensor, optional): 源序列掩码
            tgt_mask (Tensor, optional): 目标序列掩码（前瞻掩码）
            
        Returns:
            Tensor: 输出张量，shape: [batch_size, tgt_len, d_model]
        """
        # 1. 掩码自注意力子层
        masked_attn_output = self.masked_self_attention(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(masked_attn_output))
        
        # 2. 编码器-解码器交叉注意力子层
        cross_attn_output = self.cross_attention(x, encoder_output, encoder_output, src_mask)
        x = self.norm2(x + self.dropout(cross_attn_output))
        
        # 3. 前馈网络子层
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))
        
        return x


class Decoder(nn.Module):
    """
    完整的解码器
    
    由多个解码器层堆叠而成，包含：
    1. 输出嵌入层
    2. 位置编码
    3. 多个解码器层
    4. 最终的线性层和softmax（用于生成概率分布）
    """
    
    def __init__(self, vocab_size, d_model, num_layers, num_heads,
                 d_ff=None, max_seq_len=5000, dropout=0.1, activation='relu'):
        """
        初始化解码器
        
        Args:
            vocab_size (int): 词汇表大小
            d_model (int): 模型维度
            num_layers (int): 解码器层数
            num_heads (int): 注意力头数
            d_ff (int, optional): 前馈网络维度
            max_seq_len (int): 最大序列长度
            dropout (float): dropout比率
            activation (str): 激活函数类型
        """
        super(Decoder, self).__init__()
        
        self.d_model = d_model
        self.num_layers = num_layers
        
        # 输出嵌入层
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # 位置编码
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # 解码器层堆叠
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout, activation)
            for _ in range(num_layers)
        ])
        
        # 最终的线性投影层
        self.final_linear = nn.Linear(d_model, vocab_size)
        
        # 最终层归一化（可选）
        self.final_norm = nn.LayerNorm(d_model)
        
        # 初始化参数
        self._init_parameters()
    
    def _init_parameters(self):
        """初始化模型参数"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, tgt, encoder_output, src_mask=None, tgt_mask=None):
        """
        前向传播
        
        Args:
            tgt (Tensor): 目标序列，shape: [batch_size, tgt_len]
            encoder_output (Tensor): 编码器输出，shape: [batch_size, src_len, d_model]
            src_mask (Tensor, optional): 源序列掩码
            tgt_mask (Tensor, optional): 目标序列掩码
            
        Returns:
            Tensor: 输出概率分布，shape: [batch_size, tgt_len, vocab_size]
        """
        # 输出嵌入并缩放
        x = self.embedding(tgt) * math.sqrt(self.d_model)
        
        # 添加位置编码
        # 转换维度：[batch_size, seq_len, d_model] -> [seq_len, batch_size, d_model]
        x = x.transpose(0, 1)
        x = self.pos_encoding(x)
        # 转换回来：[seq_len, batch_size, d_model] -> [batch_size, seq_len, d_model]
        x = x.transpose(0, 1)
        
        # 通过所有解码器层
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        
        # 最终层归一化
        x = self.final_norm(x)
        
        # 线性投影到词汇表大小
        output = self.final_linear(x)
        
        return output


class GPTDecoderLayer(nn.Module):
    """
    GPT风格的解码器层
    
    只包含掩码自注意力和前馈网络，没有交叉注意力
    这种结构用于语言模型任务
    """
    
    def __init__(self, d_model, num_heads, d_ff=None, dropout=0.1, activation='relu'):
        super(GPTDecoderLayer, self).__init__()
        
        # 掩码自注意力
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        
        # 前馈网络
        self.feed_forward = FeedForward(d_model, d_ff, dropout, activation)
        
        # 层归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        """前向传播"""
        # 掩码自注意力子层
        attn_output = self.self_attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # 前馈网络子层
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x


class GPTDecoder(nn.Module):
    """
    GPT风格的解码器
    
    用于自回归语言建模任务
    """
    
    def __init__(self, vocab_size, d_model, num_layers, num_heads,
                 d_ff=None, max_seq_len=5000, dropout=0.1, activation='relu'):
        super(GPTDecoder, self).__init__()
        
        self.d_model = d_model
        self.num_layers = num_layers
        
        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # 位置编码
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # 解码器层
        self.layers = nn.ModuleList([
            GPTDecoderLayer(d_model, num_heads, d_ff, dropout, activation)
            for _ in range(num_layers)
        ])
        
        # 输出层
        self.final_norm = nn.LayerNorm(d_model)
        self.final_linear = nn.Linear(d_model, vocab_size)
        
        # 初始化参数
        self._init_parameters()
    
    def _init_parameters(self):
        """初始化模型参数"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, x, mask=None):
        """前向传播"""
        # 词嵌入
        x = self.embedding(x) * math.sqrt(self.d_model)
        
        # 位置编码
        x = x.transpose(0, 1)
        x = self.pos_encoding(x)
        x = x.transpose(0, 1)
        
        # 通过解码器层
        for layer in self.layers:
            x = layer(x, mask)
        
        # 输出投影
        x = self.final_norm(x)
        output = self.final_linear(x)
        
        return output


def generate_text(model, start_tokens, max_length=50, temperature=1.0, device='cpu'):
    """
    使用训练好的解码器模型生成文本
    
    Args:
        model: 训练好的解码器模型
        start_tokens (list): 起始token列表
        max_length (int): 最大生成长度
        temperature (float): 温度参数，控制随机性
        device (str): 设备
        
    Returns:
        list: 生成的token序列
    """
    model.eval()
    
    with torch.no_grad():
        # 初始化输入
        input_ids = torch.tensor([start_tokens], device=device)
        
        for _ in range(max_length - len(start_tokens)):
            # 创建前瞻掩码
            seq_len = input_ids.size(1)
            mask = create_look_ahead_mask(seq_len).to(device)
            
            # 前向传播
            outputs = model(input_ids, mask)
            
            # 获取最后一个位置的logits
            next_token_logits = outputs[0, -1, :] / temperature
            
            # 采样下一个token
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, 1)
            
            # 添加到序列中
            input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)
    
    return input_ids.squeeze(0).tolist()


def beam_search(model, start_tokens, beam_size=5, max_length=50, device='cpu'):
    """
    使用束搜索进行文本生成
    
    Args:
        model: 训练好的解码器模型
        start_tokens (list): 起始token列表
        beam_size (int): 束大小
        max_length (int): 最大生成长度
        device (str): 设备
        
    Returns:
        list: 最佳生成序列
    """
    model.eval()
    
    with torch.no_grad():
        # 初始化束
        sequences = [[start_tokens]]
        scores = [0.0]
        
        for _ in range(max_length - len(start_tokens)):
            candidates = []
            
            for seq, score in zip(sequences, scores):
                # 准备输入
                input_ids = torch.tensor([seq], device=device)
                seq_len = input_ids.size(1)
                mask = create_look_ahead_mask(seq_len).to(device)
                
                # 前向传播
                outputs = model(input_ids, mask)
                next_token_logits = outputs[0, -1, :]
                
                # 获取top-k候选
                top_k_logits, top_k_indices = torch.topk(next_token_logits, beam_size)
                
                for i in range(beam_size):
                    candidate_seq = seq + [top_k_indices[i].item()]
                    candidate_score = score + top_k_logits[i].item()
                    candidates.append((candidate_seq, candidate_score))
            
            # 选择最佳候选
            candidates.sort(key=lambda x: x[1], reverse=True)
            sequences = [seq for seq, _ in candidates[:beam_size]]
            scores = [score for _, score in candidates[:beam_size]]
    
    return sequences[0]


if __name__ == "__main__":
    # 测试解码器层
    batch_size = 8
    src_len = 50
    tgt_len = 40
    d_model = 512
    num_heads = 8
    
    # 创建解码器层
    decoder_layer = DecoderLayer(d_model, num_heads)
    
    # 创建测试输入
    x = torch.randn(batch_size, tgt_len, d_model)
    encoder_output = torch.randn(batch_size, src_len, d_model)
    
    # 创建掩码
    tgt_mask = create_look_ahead_mask(tgt_len)
    
    # 前向传播
    output = decoder_layer(x, encoder_output, tgt_mask=tgt_mask)
    
    print(f"解码器层测试:")
    print(f"输入shape: {x.shape}")
    print(f"编码器输出shape: {encoder_output.shape}")
    print(f"输出shape: {output.shape}")
    print(f"参数量: {sum(p.numel() for p in decoder_layer.parameters()):,}")
    print()
    
    # 测试完整解码器
    vocab_size = 10000
    num_layers = 6
    
    decoder = Decoder(vocab_size, d_model, num_layers, num_heads)
    
    # 创建整数输入
    tgt = torch.randint(0, vocab_size, (batch_size, tgt_len))
    
    # 前向传播
    decoder_output = decoder(tgt, encoder_output, tgt_mask=tgt_mask)
    
    print(f"完整解码器测试:")
    print(f"目标输入shape: {tgt.shape}")
    print(f"输出shape: {decoder_output.shape}")
    print(f"参数量: {sum(p.numel() for p in decoder.parameters()):,}")
    print()
    
    # 测试GPT解码器
    gpt_decoder = GPTDecoder(vocab_size, d_model, num_layers, num_heads)
    
    # 前向传播
    gpt_output = gpt_decoder(tgt, tgt_mask)
    
    print(f"GPT解码器测试:")
    print(f"输入shape: {tgt.shape}")
    print(f"输出shape: {gpt_output.shape}")
    print(f"参数量: {sum(p.numel() for p in gpt_decoder.parameters()):,}")
    print("解码器测试完成！")
