"""
模型训练脚本
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import time
import os
from typing import Dict, List, Tuple

from model.bert import BERTForSequenceClassification
from data.preprocess import prepare_sentiment_data
from utils.metrics import compute_metrics
from utils.model_utils import save_model, load_model


class BERTTrainer:
    """BERT训练器"""
    
    def __init__(self, model, train_loader, val_loader, device='cuda', 
                 learning_rate=2e-5, num_epochs=3, warmup_steps=500,
                 save_dir='./checkpoints'):
        """
        Args:
            model: BERT模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            device: 设备
            learning_rate: 学习率
            num_epochs: 训练轮数
            warmup_steps: 学习率预热步数
            save_dir: 模型保存目录
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_epochs = num_epochs
        self.save_dir = save_dir
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 优化器
        self.optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
        
        # 学习率调度器
        total_steps = len(train_loader) * num_epochs
        self.scheduler = optim.lr_scheduler.LinearLR(
            self.optimizer, start_factor=0.1, total_iters=warmup_steps
        )
        
        # 训练历史
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        
    def train_epoch(self) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        num_batches = len(self.train_loader)
        
        for batch_idx, batch in enumerate(self.train_loader):
            # 移动数据到设备
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # 前向传播
            outputs = self.model(input_ids=input_ids, 
                               attention_mask=attention_mask, 
                               labels=labels)
            loss = outputs['loss']
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # 更新参数
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += loss.item()
            
            # 打印进度
            if batch_idx % 10 == 0:
                print(f'Batch {batch_idx}/{num_batches}, Loss: {loss.item():.4f}')
        
        return total_loss / num_batches
    
    def validate(self) -> Tuple[float, float]:
        """验证模型"""
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in self.val_loader:
                # 移动数据到设备
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # 前向传播
                outputs = self.model(input_ids=input_ids, 
                                   attention_mask=attention_mask, 
                                   labels=labels)
                
                loss = outputs['loss']
                logits = outputs['logits']
                
                total_loss += loss.item()
                
                # 获取预测结果
                predictions = torch.argmax(logits, dim=-1)
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(self.val_loader)
        
        # 计算准确率
        accuracy = compute_metrics(all_predictions, all_labels)['accuracy']
        
        return avg_loss, accuracy
    
    def train(self):
        """训练模型"""
        print("开始训练...")
        print(f"训练轮数: {self.num_epochs}")
        print(f"设备: {self.device}")
        print(f"训练批次数: {len(self.train_loader)}")
        print(f"验证批次数: {len(self.val_loader)}")
        
        best_accuracy = 0
        
        for epoch in range(self.num_epochs):
            print(f"\nEpoch {epoch + 1}/{self.num_epochs}")
            print("-" * 50)
            
            # 训练
            start_time = time.time()
            train_loss = self.train_epoch()
            train_time = time.time() - start_time
            
            # 验证
            start_time = time.time()
            val_loss, val_accuracy = self.validate()
            val_time = time.time() - start_time
            
            # 记录历史
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_accuracy)
            
            print(f"训练损失: {train_loss:.4f} (时间: {train_time:.2f}s)")
            print(f"验证损失: {val_loss:.4f}, 准确率: {val_accuracy:.4f} (时间: {val_time:.2f}s)")
            
            # 保存最佳模型
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                best_model_path = os.path.join(self.save_dir, 'best_model.pth')
                save_model(self.model, best_model_path)
                print(f"保存最佳模型: {best_model_path}")
            
            # 保存当前epoch模型
            epoch_model_path = os.path.join(self.save_dir, f'model_epoch_{epoch+1}.pth')
            save_model(self.model, epoch_model_path)
        
        print(f"\n训练完成！最佳验证准确率: {best_accuracy:.4f}")
        return self.train_losses, self.val_losses, self.val_accuracies


def main():
    """主函数"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 准备数据
    print("准备数据...")
    data_info = prepare_sentiment_data(
        data_file=None,  # 使用示例数据
        vocab_file='vocab.json',
        max_vocab_size=30000,
        test_size=0.2,
        max_length=512,
        batch_size=8
    )
    
    train_loader = data_info['train_loader']
    val_loader = data_info['val_loader']
    vocab_size = data_info['vocab_size']
    num_classes = data_info['num_classes']
    
    # 创建模型
    print("创建模型...")
    model = BERTForSequenceClassification(
        vocab_size=vocab_size,
        num_classes=num_classes,
        d_model=512,      # 减小模型尺寸以适应示例
        n_heads=8,
        n_layers=6,
        d_ff=2048,
        max_len=512,
        dropout=0.1
    )
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数总数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    
    # 创建训练器
    trainer = BERTTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=2e-5,
        num_epochs=3,
        warmup_steps=100,
        save_dir='./checkpoints'
    )
    
    # 开始训练
    train_losses, val_losses, val_accuracies = trainer.train()
    
    # 打印训练历史
    print("\n训练历史:")
    for i, (train_loss, val_loss, val_acc) in enumerate(zip(train_losses, val_losses, val_accuracies)):
        print(f"Epoch {i+1}: 训练损失={train_loss:.4f}, 验证损失={val_loss:.4f}, 验证准确率={val_acc:.4f}")


if __name__ == "__main__":
    main()
