"""
模型工具函数
"""
import torch
import torch.nn as nn
import os
import json
from typing import Dict, Any, Optional


def save_model(model: nn.Module, save_path: str, 
               optimizer: Optional[torch.optim.Optimizer] = None,
               epoch: Optional[int] = None,
               loss: Optional[float] = None,
               metrics: Optional[Dict[str, float]] = None) -> None:
    """
    保存模型
    Args:
        model: 要保存的模型
        save_path: 保存路径
        optimizer: 优化器（可选）
        epoch: 当前epoch（可选）
        loss: 损失值（可选）
        metrics: 评估指标（可选）
    """
    # 准备保存的数据
    save_data = {
        'model_state_dict': model.state_dict(),
    }
    
    if optimizer is not None:
        save_data['optimizer_state_dict'] = optimizer.state_dict()
    
    if epoch is not None:
        save_data['epoch'] = epoch
        
    if loss is not None:
        save_data['loss'] = loss
        
    if metrics is not None:
        save_data['metrics'] = metrics
    
    # 创建目录
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # 保存模型
    torch.save(save_data, save_path)
    print(f"模型已保存到: {save_path}")


def load_model(model: nn.Module, load_path: str,
               optimizer: Optional[torch.optim.Optimizer] = None,
               device: str = 'cpu') -> Dict[str, Any]:
    """
    加载模型
    Args:
        model: 要加载权重的模型
        load_path: 模型文件路径
        optimizer: 优化器（可选）
        device: 设备
    Returns:
        包含加载信息的字典
    """
    if not os.path.exists(load_path):
        raise FileNotFoundError(f"模型文件不存在: {load_path}")
    
    # 加载检查点
    checkpoint = torch.load(load_path, map_location=device)
    
    # 加载模型权重
    model.load_state_dict(checkpoint['model_state_dict'])
    
    result = {'model_loaded': True}
    
    # 加载优化器状态
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        result['optimizer_loaded'] = True
    
    # 返回其他信息
    for key in ['epoch', 'loss', 'metrics']:
        if key in checkpoint:
            result[key] = checkpoint[key]
    
    print(f"模型已从 {load_path} 加载")
    return result


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    统计模型参数数量
    Args:
        model: 模型
    Returns:
        参数统计字典
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'non_trainable_parameters': total_params - trainable_params
    }


def print_model_info(model: nn.Module, model_name: str = "Model") -> None:
    """
    打印模型信息
    Args:
        model: 模型
        model_name: 模型名称
    """
    param_stats = count_parameters(model)
    
    print(f"\n{model_name} 信息:")
    print("-" * 40)
    print(f"总参数数量: {param_stats['total_parameters']:,}")
    print(f"可训练参数: {param_stats['trainable_parameters']:,}")
    print(f"不可训练参数: {param_stats['non_trainable_parameters']:,}")
    
    # 打印模型结构概述
    print(f"\n模型结构:")
    for name, module in model.named_children():
        param_count = sum(p.numel() for p in module.parameters())
        print(f"  {name}: {param_count:,} 参数")


def freeze_layers(model: nn.Module, layer_names: list) -> None:
    """
    冻结指定层的参数
    Args:
        model: 模型
        layer_names: 要冻结的层名称列表
    """
    for name, param in model.named_parameters():
        for layer_name in layer_names:
            if layer_name in name:
                param.requires_grad = False
                print(f"冻结层: {name}")


def unfreeze_layers(model: nn.Module, layer_names: list) -> None:
    """
    解冻指定层的参数
    Args:
        model: 模型
        layer_names: 要解冻的层名称列表
    """
    for name, param in model.named_parameters():
        for layer_name in layer_names:
            if layer_name in name:
                param.requires_grad = True
                print(f"解冻层: {name}")


def save_config(config: Dict[str, Any], config_path: str) -> None:
    """
    保存配置文件
    Args:
        config: 配置字典
        config_path: 配置文件路径
    """
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    
    print(f"配置已保存到: {config_path}")


def load_config(config_path: str) -> Dict[str, Any]:
    """
    加载配置文件
    Args:
        config_path: 配置文件路径
    Returns:
        配置字典
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    print(f"配置已从 {config_path} 加载")
    return config


def get_device(prefer_gpu: bool = True) -> torch.device:
    """
    获取最佳可用设备
    Args:
        prefer_gpu: 是否优先使用GPU
    Returns:
        PyTorch设备对象
    """
    if prefer_gpu and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"使用GPU: {torch.cuda.get_device_name()}")
    else:
        device = torch.device('cpu')
        print("使用CPU")
    
    return device


def set_seed(seed: int = 42) -> None:
    """
    设置随机种子以确保结果可复现
    Args:
        seed: 随机种子
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import numpy as np
    import random
    np.random.seed(seed)
    random.seed(seed)
    
    # 确保CUDA的确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print(f"随机种子设置为: {seed}")


def move_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    """
    将批次数据移动到指定设备
    Args:
        batch: 批次数据
        device: 目标设备
    Returns:
        移动后的批次数据
    """
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value 
            for key, value in batch.items()}
