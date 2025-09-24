"""
数据预处理模块
处理文本数据，包括tokenization、数据加载等功能
"""
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import re
import json
from typing import List, Dict, Tuple, Optional


class SimpleTokenizer:
    """简单的分词器实现"""
    
    def __init__(self, vocab_file: Optional[str] = None, max_vocab_size: int = 30000):
        """
        Args:
            vocab_file: 词汇表文件路径
            max_vocab_size: 最大词汇表大小
        """
        self.max_vocab_size = max_vocab_size
        
        # 特殊token
        self.special_tokens = {
            '[PAD]': 0,    # 填充token
            '[UNK]': 1,    # 未知token
            '[CLS]': 2,    # 分类token
            '[SEP]': 3,    # 分隔token
            '[MASK]': 4    # 掩码token
        }
        
        if vocab_file and os.path.exists(vocab_file):
            self.load_vocab(vocab_file)
        else:
            self.token2id = self.special_tokens.copy()
            self.id2token = {v: k for k, v in self.token2id.items()}
    
    def clean_text(self, text: str) -> str:
        """文本清理"""
        # 转换为小写
        text = text.lower()
        # 移除特殊字符，保留字母、数字、空格和标点
        text = re.sub(r'[^a-zA-Z0-9\s\.\,\!\?\;\:]', '', text)
        # 合并多个空格
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def basic_tokenize(self, text: str) -> List[str]:
        """基础分词"""
        # 清理文本
        text = self.clean_text(text)
        
        # 简单的空格分词
        tokens = text.split()
        
        # 处理标点符号
        result = []
        for token in tokens:
            # 分离标点符号
            token = re.sub(r'([.!?;:,])', r' \1 ', token)
            result.extend(token.split())
        
        return [token for token in result if token.strip()]
    
    def build_vocab(self, texts: List[str]) -> None:
        """构建词汇表"""
        word_freq = {}
        
        # 统计词频
        for text in texts:
            tokens = self.basic_tokenize(text)
            for token in tokens:
                word_freq[token] = word_freq.get(token, 0) + 1
        
        # 按频率排序
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        
        # 构建词汇表
        self.token2id = self.special_tokens.copy()
        
        for word, freq in sorted_words:
            if len(self.token2id) >= self.max_vocab_size:
                break
            if word not in self.token2id:
                self.token2id[word] = len(self.token2id)
        
        self.id2token = {v: k for k, v in self.token2id.items()}
    
    def encode(self, text: str, max_length: int = 512, 
               add_special_tokens: bool = True) -> Dict[str, torch.Tensor]:
        """
        编码文本
        Args:
            text: 输入文本
            max_length: 最大长度
            add_special_tokens: 是否添加特殊token
        Returns:
            编码结果字典
        """
        tokens = self.basic_tokenize(text)
        
        # 添加特殊token
        if add_special_tokens:
            tokens = ['[CLS]'] + tokens + ['[SEP]']
        
        # 截断或填充
        if len(tokens) > max_length:
            tokens = tokens[:max_length]
        
        # 转换为ID
        input_ids = []
        for token in tokens:
            if token in self.token2id:
                input_ids.append(self.token2id[token])
            else:
                input_ids.append(self.token2id['[UNK]'])
        
        # 创建attention mask
        attention_mask = [1] * len(input_ids)
        
        # 填充
        while len(input_ids) < max_length:
            input_ids.append(self.token2id['[PAD]'])
            attention_mask.append(0)
        
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long)
        }
    
    def decode(self, input_ids: List[int]) -> str:
        """解码token ID序列"""
        tokens = []
        for token_id in input_ids:
            if token_id in self.id2token:
                token = self.id2token[token_id]
                if token not in ['[PAD]', '[CLS]', '[SEP]']:
                    tokens.append(token)
        return ' '.join(tokens)
    
    def save_vocab(self, vocab_file: str) -> None:
        """保存词汇表"""
        with open(vocab_file, 'w', encoding='utf-8') as f:
            json.dump(self.token2id, f, ensure_ascii=False, indent=2)
    
    def load_vocab(self, vocab_file: str) -> None:
        """加载词汇表"""
        with open(vocab_file, 'r', encoding='utf-8') as f:
            self.token2id = json.load(f)
        self.id2token = {v: k for k, v in self.token2id.items()}


class SentimentDataset(Dataset):
    """情感分析数据集"""
    
    def __init__(self, texts: List[str], labels: List[int], 
                 tokenizer: SimpleTokenizer, max_length: int = 512):
        """
        Args:
            texts: 文本列表
            labels: 标签列表
            tokenizer: 分词器
            max_length: 最大序列长度
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]
        label = self.labels[idx]
        
        # 编码文本
        encoding = self.tokenizer.encode(text, self.max_length)
        
        return {
            'input_ids': encoding['input_ids'],
            'attention_mask': encoding['attention_mask'],
            'labels': torch.tensor(label, dtype=torch.long)
        }


def load_imdb_data(data_file: str) -> Tuple[List[str], List[int]]:
    """
    加载IMDB数据集
    Args:
        data_file: 数据文件路径
    Returns:
        文本列表和标签列表
    """
    texts = []
    labels = []
    
    # 假设数据格式为CSV，包含text和label列
    try:
        df = pd.read_csv(data_file)
        texts = df['text'].tolist()
        labels = df['label'].tolist()
    except Exception as e:
        print(f"Error loading data: {e}")
        # 创建示例数据
        texts = [
            "This movie is absolutely wonderful! I loved every minute of it.",
            "Terrible film, waste of time. Would not recommend.",
            "Great acting and storyline. Highly recommended!",
            "Boring and predictable. Not worth watching.",
            "Excellent cinematography and direction.",
            "Poor script and bad acting throughout."
        ]
        labels = [1, 0, 1, 0, 1, 0]  # 1: positive, 0: negative
    
    return texts, labels


def create_data_loaders(train_texts: List[str], train_labels: List[int],
                       val_texts: List[str], val_labels: List[int],
                       tokenizer: SimpleTokenizer, 
                       batch_size: int = 16, max_length: int = 512) -> Tuple[DataLoader, DataLoader]:
    """
    创建数据加载器
    Args:
        train_texts: 训练文本
        train_labels: 训练标签
        val_texts: 验证文本
        val_labels: 验证标签
        tokenizer: 分词器
        batch_size: 批次大小
        max_length: 最大序列长度
    Returns:
        训练和验证数据加载器
    """
    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer, max_length)
    val_dataset = SentimentDataset(val_texts, val_labels, tokenizer, max_length)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader


def prepare_sentiment_data(data_file: Optional[str] = None, 
                          vocab_file: Optional[str] = None,
                          max_vocab_size: int = 30000,
                          test_size: float = 0.2,
                          max_length: int = 512,
                          batch_size: int = 16) -> Dict:
    """
    准备情感分析数据
    Args:
        data_file: 数据文件路径
        vocab_file: 词汇表文件路径
        max_vocab_size: 最大词汇表大小
        test_size: 测试集比例
        max_length: 最大序列长度
        batch_size: 批次大小
    Returns:
        包含数据加载器和分词器的字典
    """
    # 加载数据
    texts, labels = load_imdb_data(data_file) if data_file else load_imdb_data('')
    
    # 分割训练和验证集
    split_idx = int(len(texts) * (1 - test_size))
    train_texts, val_texts = texts[:split_idx], texts[split_idx:]
    train_labels, val_labels = labels[:split_idx], labels[split_idx:]
    
    # 创建分词器
    tokenizer = SimpleTokenizer(vocab_file, max_vocab_size)
    
    # 如果没有现有词汇表，则构建新的
    if not vocab_file or not os.path.exists(vocab_file):
        print("Building vocabulary...")
        tokenizer.build_vocab(train_texts)
        if vocab_file:
            tokenizer.save_vocab(vocab_file)
    
    # 创建数据加载器
    train_loader, val_loader = create_data_loaders(
        train_texts, train_labels, val_texts, val_labels,
        tokenizer, batch_size, max_length
    )
    
    print(f"Vocabulary size: {len(tokenizer.token2id)}")
    print(f"Training samples: {len(train_texts)}")
    print(f"Validation samples: {len(val_texts)}")
    
    return {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'tokenizer': tokenizer,
        'vocab_size': len(tokenizer.token2id),
        'num_classes': len(set(labels))
    }


# 导入os模块
import os