"""
BERT模型主体实现
"""
import torch
import torch.nn as nn
from .embedding import BERTEmbedding
from .transformer import TransformerEncoder


class BERTModel(nn.Module):
    """BERT模型"""
    
    def __init__(self, vocab_size, d_model=768, n_heads=12, n_layers=12, 
                 d_ff=3072, max_len=512, n_segments=2, dropout=0.1):
        """
        Args:
            vocab_size: 词汇表大小
            d_model: 模型维度
            n_heads: 注意力头数
            n_layers: Transformer层数
            d_ff: 前馈网络隐藏层维度
            max_len: 最大序列长度
            n_segments: 句子段数
            dropout: dropout率
        """
        super(BERTModel, self).__init__()
        
        # 嵌入层
        self.embeddings = BERTEmbedding(vocab_size, d_model, max_len, n_segments, dropout)
        
        # Transformer编码器
        self.encoder = TransformerEncoder(d_model, n_heads, d_ff, n_layers, dropout)
        
        # 池化层（用于获取[CLS]表示）
        self.pooler = nn.Linear(d_model, d_model)
        self.pooler_activation = nn.Tanh()
        
        self.d_model = d_model
        
    def create_attention_mask(self, input_ids, padding_token_id=0):
        """
        创建注意力掩码
        Args:
            input_ids: 输入token ID [batch_size, seq_len]
            padding_token_id: padding token的ID
        Returns:
            注意力掩码 [batch_size, 1, 1, seq_len]
        """
        # 创建padding掩码
        mask = (input_ids != padding_token_id).unsqueeze(1).unsqueeze(1)
        return mask.to(dtype=torch.float32)
    
    def forward(self, input_ids, segment_ids=None, attention_mask=None):
        """
        前向传播
        Args:
            input_ids: token ID [batch_size, seq_len]
            segment_ids: 段ID [batch_size, seq_len]
            attention_mask: 注意力掩码 [batch_size, seq_len]
        Returns:
            last_hidden_state: 最后一层的隐藏状态 [batch_size, seq_len, d_model]
            pooler_output: 池化后的[CLS]表示 [batch_size, d_model]
        """
        # 如果没有提供attention_mask，则根据input_ids创建
        if attention_mask is None:
            attention_mask = self.create_attention_mask(input_ids)
        else:
            # 扩展attention_mask的维度以适应多头注意力
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)
        
        # 嵌入层
        embeddings = self.embeddings(input_ids, segment_ids)
        
        # Transformer编码器
        hidden_states = self.encoder(embeddings, attention_mask)
        
        # 池化[CLS] token的表示
        cls_representation = hidden_states[:, 0]  # [batch_size, d_model]
        pooler_output = self.pooler_activation(self.pooler(cls_representation))
        
        return {
            'last_hidden_state': hidden_states,
            'pooler_output': pooler_output
        }


class BERTForSequenceClassification(nn.Module):
    """用于序列分类的BERT模型"""
    
    def __init__(self, vocab_size, num_classes, d_model=768, n_heads=12, 
                 n_layers=12, d_ff=3072, max_len=512, n_segments=2, 
                 dropout=0.1, classifier_dropout=0.1):
        """
        Args:
            vocab_size: 词汇表大小
            num_classes: 分类类别数
            d_model: 模型维度
            n_heads: 注意力头数
            n_layers: Transformer层数
            d_ff: 前馈网络隐藏层维度
            max_len: 最大序列长度
            n_segments: 句子段数
            dropout: dropout率
            classifier_dropout: 分类器dropout率
        """
        super(BERTForSequenceClassification, self).__init__()
        
        # BERT基础模型
        self.bert = BERTModel(vocab_size, d_model, n_heads, n_layers, 
                             d_ff, max_len, n_segments, dropout)
        
        # 分类头
        self.dropout = nn.Dropout(classifier_dropout)
        self.classifier = nn.Linear(d_model, num_classes)
        
        self.num_classes = num_classes
        
    def forward(self, input_ids, segment_ids=None, attention_mask=None, labels=None):
        """
        前向传播
        Args:
            input_ids: token ID [batch_size, seq_len]
            segment_ids: 段ID [batch_size, seq_len]
            attention_mask: 注意力掩码 [batch_size, seq_len]
            labels: 标签 [batch_size]
        Returns:
            如果提供labels，返回loss和logits；否则只返回logits
        """
        # BERT编码
        outputs = self.bert(input_ids, segment_ids, attention_mask)
        pooler_output = outputs['pooler_output']
        
        # 分类
        pooler_output = self.dropout(pooler_output)
        logits = self.classifier(pooler_output)
        
        result = {'logits': logits}
        
        # 如果提供了标签，计算损失
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(logits, labels)
            result['loss'] = loss
            
        return result
