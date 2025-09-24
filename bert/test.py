"""
模型推理和测试脚本
"""
import torch
import numpy as np
from typing import List, Dict, Tuple

from model.bert import BERTForSequenceClassification
from data.preprocess import SimpleTokenizer
from utils.model_utils import load_model, get_device
from utils.metrics import compute_metrics, print_metrics


class SentimentPredictor:
    """情感分析预测器"""
    
    def __init__(self, model_path: str, vocab_file: str, device: str = 'auto'):
        """
        Args:
            model_path: 模型文件路径
            vocab_file: 词汇表文件路径
            device: 设备
        """
        # 设置设备
        if device == 'auto':
            self.device = get_device()
        else:
            self.device = torch.device(device)
        
        # 加载分词器
        self.tokenizer = SimpleTokenizer(vocab_file)
        
        # 创建模型
        vocab_size = len(self.tokenizer.token2id)
        self.model = BERTForSequenceClassification(
            vocab_size=vocab_size,
            num_classes=2,  # 二分类：正面/负面
            d_model=512,
            n_heads=8,
            n_layers=6,
            d_ff=2048
        )
        
        # 加载模型权重
        load_model(self.model, model_path, device=self.device)
        self.model.to(self.device)
        self.model.eval()
        
        # 标签映射
        self.label_map = {0: 'negative', 1: 'positive'}
        
    def predict(self, text: str, return_probs: bool = False) -> Dict:
        """
        预测单个文本的情感
        Args:
            text: 输入文本
            return_probs: 是否返回概率
        Returns:
            预测结果字典
        """
        # 编码文本
        encoding = self.tokenizer.encode(text, max_length=512)
        input_ids = encoding['input_ids'].unsqueeze(0).to(self.device)
        attention_mask = encoding['attention_mask'].unsqueeze(0).to(self.device)
        
        # 推理
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs['logits']
            
            # 计算概率
            probs = torch.softmax(logits, dim=-1)
            predicted_class = torch.argmax(logits, dim=-1).item()
            confidence = probs[0][predicted_class].item()
        
        result = {
            'text': text,
            'predicted_class': predicted_class,
            'predicted_label': self.label_map[predicted_class],
            'confidence': confidence
        }
        
        if return_probs:
            result['probabilities'] = {
                'negative': probs[0][0].item(),
                'positive': probs[0][1].item()
            }
        
        return result
    
    def predict_batch(self, texts: List[str], batch_size: int = 16) -> List[Dict]:
        """
        批量预测文本情感
        Args:
            texts: 文本列表
            batch_size: 批次大小
        Returns:
            预测结果列表
        """
        results = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_results = []
            
            # 编码批次
            input_ids_list = []
            attention_mask_list = []
            
            for text in batch_texts:
                encoding = self.tokenizer.encode(text, max_length=512)
                input_ids_list.append(encoding['input_ids'])
                attention_mask_list.append(encoding['attention_mask'])
            
            # 堆叠为批次张量
            input_ids = torch.stack(input_ids_list).to(self.device)
            attention_mask = torch.stack(attention_mask_list).to(self.device)
            
            # 推理
            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs['logits']
                
                probs = torch.softmax(logits, dim=-1)
                predicted_classes = torch.argmax(logits, dim=-1)
                
                # 处理每个样本的结果
                for j, text in enumerate(batch_texts):
                    pred_class = predicted_classes[j].item()
                    confidence = probs[j][pred_class].item()
                    
                    batch_results.append({
                        'text': text,
                        'predicted_class': pred_class,
                        'predicted_label': self.label_map[pred_class],
                        'confidence': confidence,
                        'probabilities': {
                            'negative': probs[j][0].item(),
                            'positive': probs[j][1].item()
                        }
                    })
            
            results.extend(batch_results)
        
        return results


def test_model():
    """测试模型功能"""
    # 测试文本
    test_texts = [
        "This movie is absolutely wonderful! I loved every minute of it.",
        "Terrible film, complete waste of time. Would not recommend to anyone.",
        "The acting was great and the storyline was engaging.",
        "Boring and predictable. Nothing new or interesting.",
        "Outstanding performance by all actors. Highly recommended!",
        "Poor script and terrible direction. Very disappointed."
    ]
    
    # 真实标签（用于测试）
    true_labels = [1, 0, 1, 0, 1, 0]  # 1: positive, 0: negative
    
    try:
        # 创建预测器
        predictor = SentimentPredictor(
            model_path='./checkpoints/best_model.pth',
            vocab_file='vocab.json'
        )
        
        print("开始测试模型...")
        print("=" * 50)
        
        # 单个预测测试
        print("\n单个预测测试:")
        for i, text in enumerate(test_texts[:3]):
            result = predictor.predict(text, return_probs=True)
            true_label = "positive" if true_labels[i] == 1 else "negative"
            
            print(f"\n文本: {text}")
            print(f"真实标签: {true_label}")
            print(f"预测标签: {result['predicted_label']}")
            print(f"置信度: {result['confidence']:.4f}")
            print(f"概率分布: {result['probabilities']}")
        
        # 批量预测测试
        print(f"\n批量预测测试:")
        batch_results = predictor.predict_batch(test_texts)
        
        predictions = [result['predicted_class'] for result in batch_results]
        
        # 计算指标
        metrics = compute_metrics(predictions, true_labels)
        print_metrics(metrics, "测试结果")
        
        # 详细结果
        print(f"\n详细预测结果:")
        for i, result in enumerate(batch_results):
            true_label = "positive" if true_labels[i] == 1 else "negative"
            correct = "✓" if result['predicted_class'] == true_labels[i] else "✗"
            
            print(f"{correct} 文本: {result['text'][:50]}...")
            print(f"   真实: {true_label}, 预测: {result['predicted_label']}, 置信度: {result['confidence']:.4f}")
        
    except Exception as e:
        print(f"测试失败: {e}")
        print("请确保模型已训练并保存在正确路径")


def interactive_test():
    """交互式测试"""
    try:
        predictor = SentimentPredictor(
            model_path='./checkpoints/best_model.pth',
            vocab_file='vocab.json'
        )
        
        print("交互式情感分析测试")
        print("输入文本进行情感分析，输入 'quit' 退出")
        print("=" * 50)
        
        while True:
            text = input("\n请输入文本: ").strip()
            
            if text.lower() == 'quit':
                break
            
            if not text:
                continue
            
            result = predictor.predict(text, return_probs=True)
            
            print(f"预测结果: {result['predicted_label']}")
            print(f"置信度: {result['confidence']:.4f}")
            print(f"概率分布: {result['probabilities']}")
    
    except Exception as e:
        print(f"交互式测试失败: {e}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == '--interactive':
        interactive_test()
    else:
        test_model()
