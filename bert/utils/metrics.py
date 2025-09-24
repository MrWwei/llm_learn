"""
评估指标计算模块
"""
import numpy as np
from typing import List, Dict
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix


def compute_metrics(predictions: List[int], labels: List[int]) -> Dict[str, float]:
    """
    计算分类指标
    Args:
        predictions: 预测结果列表
        labels: 真实标签列表
    Returns:
        包含各种指标的字典
    """
    # 准确率
    accuracy = accuracy_score(labels, predictions)
    
    # 精确率、召回率、F1分数
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='weighted', zero_division=0
    )
    
    # 混淆矩阵
    cm = confusion_matrix(labels, predictions)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm.tolist()
    }


def compute_binary_metrics(predictions: List[int], labels: List[int]) -> Dict[str, float]:
    """
    计算二分类指标
    Args:
        predictions: 预测结果列表
        labels: 真实标签列表
    Returns:
        包含二分类指标的字典
    """
    # 基础指标
    metrics = compute_metrics(predictions, labels)
    
    # 混淆矩阵元素
    cm = confusion_matrix(labels, predictions)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        
        # 特异性
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        # 敏感性（召回率）
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        metrics.update({
            'specificity': specificity,
            'sensitivity': sensitivity,
            'true_positive': int(tp),
            'true_negative': int(tn),
            'false_positive': int(fp),
            'false_negative': int(fn)
        })
    
    return metrics


def print_metrics(metrics: Dict[str, float], title: str = "Evaluation Metrics"):
    """
    打印评估指标
    Args:
        metrics: 指标字典
        title: 标题
    """
    print(f"\n{title}")
    print("=" * len(title))
    
    for key, value in metrics.items():
        if key == 'confusion_matrix':
            print(f"{key.replace('_', ' ').title()}:")
            cm = np.array(value)
            print(cm)
        elif isinstance(value, float):
            print(f"{key.replace('_', ' ').title()}: {value:.4f}")
        else:
            print(f"{key.replace('_', ' ').title()}: {value}")


def evaluate_model_performance(model, data_loader, device, tokenizer=None):
    """
    评估模型性能
    Args:
        model: 训练好的模型
        data_loader: 数据加载器
        device: 设备
        tokenizer: 分词器（可选）
    Returns:
        评估指标字典
    """
    import torch
    
    model.eval()
    all_predictions = []
    all_labels = []
    all_logits = []
    
    with torch.no_grad():
        for batch in data_loader:
            # 移动数据到设备
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # 前向传播
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs['logits']
            
            # 获取预测结果
            predictions = torch.argmax(logits, dim=-1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_logits.extend(logits.cpu().numpy())
    
    # 计算指标
    metrics = compute_metrics(all_predictions, all_labels)
    
    # 添加置信度统计
    all_logits = np.array(all_logits)
    softmax_probs = np.exp(all_logits) / np.sum(np.exp(all_logits), axis=1, keepdims=True)
    max_probs = np.max(softmax_probs, axis=1)
    
    metrics.update({
        'mean_confidence': float(np.mean(max_probs)),
        'std_confidence': float(np.std(max_probs)),
        'min_confidence': float(np.min(max_probs)),
        'max_confidence': float(np.max(max_probs))
    })
    
    return metrics, all_predictions, all_labels
