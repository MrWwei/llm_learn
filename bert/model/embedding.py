"""
BERT嵌入层实现
"""
import torch
import torch.nn as nn
from .positional_encoding import LearnablePositionalEncoding


class BERTEmbedding(nn.Module):
    """BERT嵌入层，包括token embedding、segment embedding和position embedding"""
    
    def __init__(self, vocab_size, d_model, max_len=512, n_segments=2, dropout=0.1):
        """
        Args:
            vocab_size: 词汇表大小
            d_model: 模型维度
            max_len: 最大序列长度
            n_segments: 句子段数（通常为2）
            dropout: dropout率
        """
        super(BERTEmbedding, self).__init__()
        
        # Token嵌入
        self.token_embeddings = nn.Embedding(vocab_size, d_model)
        
        # 位置嵌入
        self.position_embeddings = nn.Embedding(max_len, d_model)
        
        # 段嵌入（句子A或句子B）
        self.segment_embeddings = nn.Embedding(n_segments, d_model)
        
        # 层归一化和dropout
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, input_ids, segment_ids=None):
        """
        前向传播
        Args:
            input_ids: token ID [batch_size, seq_len]
            segment_ids: 段ID [batch_size, seq_len]
        Returns:
            嵌入向量 [batch_size, seq_len, d_model]
        """
        batch_size, seq_len = input_ids.size()
        
        # 创建位置序列
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        
        # 获取各种嵌入
        token_emb = self.token_embeddings(input_ids)
        position_emb = self.position_embeddings(positions)
        
        # 如果没有提供segment_ids，则默认为0
        if segment_ids is None:
            segment_ids = torch.zeros_like(input_ids)
        segment_emb = self.segment_embeddings(segment_ids)
        
        # 求和并应用层归一化和dropout
        embeddings = token_emb + position_emb + segment_emb
        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)
        
        return embeddings
