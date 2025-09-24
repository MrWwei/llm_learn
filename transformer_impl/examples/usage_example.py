"""
Transformer使用示例
Transformer Usage Examples

这个文件提供了如何使用我们实现的Transformer模型的完整示例，
包括模型创建、训练流程、推理等。
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
import math
import time
import numpy as np

from transformer.transformer import Transformer, TransformerConfig
from transformer.attention import create_padding_mask, create_look_ahead_mask


class DummyTranslationDataset(Dataset):
    """
    虚拟的翻译数据集
    用于演示Transformer的使用
    """
    
    def __init__(self, src_vocab_size, tgt_vocab_size, num_samples=1000, 
                 max_len=50, pad_token=0, bos_token=1, eos_token=2):
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.num_samples = num_samples
        self.max_len = max_len
        self.pad_token = pad_token
        self.bos_token = bos_token
        self.eos_token = eos_token
        
        # 生成虚拟数据
        self.data = self._generate_data()
    
    def _generate_data(self):
        """生成虚拟的翻译数据"""
        data = []
        
        for _ in range(self.num_samples):
            # 随机生成源序列长度
            src_len = torch.randint(5, self.max_len - 2, (1,)).item()
            tgt_len = torch.randint(5, self.max_len - 2, (1,)).item()
            
            # 生成源序列（避免特殊token）
            src = torch.randint(3, self.src_vocab_size, (src_len,))
            # 添加填充
            src_padded = torch.cat([src, torch.full((self.max_len - src_len,), self.pad_token)])
            
            # 生成目标序列
            tgt = torch.randint(3, self.tgt_vocab_size, (tgt_len,))
            # 添加BOS和EOS
            tgt_input = torch.cat([torch.tensor([self.bos_token]), tgt])
            tgt_output = torch.cat([tgt, torch.tensor([self.eos_token])])
            
            # 填充到最大长度
            tgt_input_padded = torch.cat([tgt_input, torch.full((self.max_len - len(tgt_input),), self.pad_token)])
            tgt_output_padded = torch.cat([tgt_output, torch.full((self.max_len - len(tgt_output),), self.pad_token)])
            
            data.append((src_padded, tgt_input_padded, tgt_output_padded))
        
        return data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]


def create_model():
    """创建Transformer模型"""
    config = TransformerConfig(
        src_vocab_size=1000,
        tgt_vocab_size=1000,
        d_model=256,
        num_layers=4,
        num_heads=8,
        d_ff=1024,
        max_seq_len=100,
        dropout=0.1,
        activation='relu'
    )
    
    model = Transformer(**config.to_dict())
    return model, config


def train_step(model, src, tgt_input, tgt_output, criterion, optimizer, device):
    """单步训练"""
    model.train()
    
    # 移动到设备
    src = src.to(device)
    tgt_input = tgt_input.to(device)
    tgt_output = tgt_output.to(device)
    
    # 前向传播
    output = model(src, tgt_input)
    
    # 计算损失（忽略填充token）
    output = output.reshape(-1, output.size(-1))
    tgt_output = tgt_output.reshape(-1)
    
    loss = criterion(output, tgt_output)
    
    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    
    # 梯度裁剪
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    
    optimizer.step()
    
    return loss.item()


def evaluate(model, dataloader, criterion, device):
    """评估模型"""
    model.eval()
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for src, tgt_input, tgt_output in dataloader:
            src = src.to(device)
            tgt_input = tgt_input.to(device)
            tgt_output = tgt_output.to(device)
            
            output = model(src, tgt_input)
            
            output = output.reshape(-1, output.size(-1))
            tgt_output = tgt_output.reshape(-1)
            
            loss = criterion(output, tgt_output)
            total_loss += loss.item()
            num_batches += 1
    
    return total_loss / num_batches


def train_model():
    """训练Transformer模型"""
    print("开始训练Transformer模型...")
    
    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建模型
    model, config = create_model()
    model.to(device)
    
    # 创建数据集
    train_dataset = DummyTranslationDataset(
        config.src_vocab_size, 
        config.tgt_vocab_size, 
        num_samples=5000
    )
    val_dataset = DummyTranslationDataset(
        config.src_vocab_size, 
        config.tgt_vocab_size, 
        num_samples=1000
    )
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # 忽略填充token
    optimizer = optim.Adam(model.parameters(), lr=0.0001, betas=(0.9, 0.98), eps=1e-9)
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    
    # 训练参数
    num_epochs = 10
    print_interval = 50
    
    # 训练循环
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        
        for batch_idx, (src, tgt_input, tgt_output) in enumerate(train_loader):
            loss = train_step(model, src, tgt_input, tgt_output, criterion, optimizer, device)
            total_loss += loss
            
            if (batch_idx + 1) % print_interval == 0:
                avg_loss = total_loss / print_interval
                print(f'Epoch {epoch+1}/{num_epochs}, Batch {batch_idx+1}, Loss: {avg_loss:.4f}')
                total_loss = 0
        
        # 验证
        val_loss = evaluate(model, val_loader, criterion, device)
        print(f'Epoch {epoch+1}/{num_epochs}, Validation Loss: {val_loss:.4f}')
        
        # 更新学习率
        scheduler.step()
        
        print(f'Current learning rate: {scheduler.get_last_lr()[0]:.6f}')
        print('-' * 50)
    
    print("训练完成！")
    return model


def greedy_decode_example(model, src, src_mask, max_len, start_symbol, end_symbol, device):
    """
    贪婪解码示例
    """
    model.eval()
    
    with torch.no_grad():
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
            if next_word == end_symbol:
                break
        
        return ys


def translation_example():
    """翻译示例"""
    print("\n" + "="*60)
    print("翻译示例")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建模型
    model, config = create_model()
    model.to(device)
    
    # 创建示例输入
    src = torch.tensor([[5, 10, 15, 20, 25, 0, 0, 0]])  # 示例源序列
    src = src.to(device)
    
    # 创建源序列掩码
    src_mask = create_padding_mask(src).to(device)
    
    print(f"源序列: {src.squeeze().tolist()}")
    
    # 贪婪解码
    result = greedy_decode_example(
        model, src, src_mask, 
        max_len=20, 
        start_symbol=1,  # BOS
        end_symbol=2,    # EOS
        device=device
    )
    
    print(f"翻译结果: {result.squeeze().tolist()}")


def attention_visualization_example():
    """注意力可视化示例"""
    print("\n" + "="*60)
    print("注意力可视化示例")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建简单的模型用于可视化
    from transformer.attention import MultiHeadAttention
    
    d_model = 64
    num_heads = 4
    seq_len = 10
    
    attention = MultiHeadAttention(d_model, num_heads)
    attention.to(device)
    
    # 创建示例输入
    x = torch.randn(1, seq_len, d_model).to(device)
    
    # 获取注意力权重
    with torch.no_grad():
        output = attention(x, x, x)
    
    print(f"输入shape: {x.shape}")
    print(f"输出shape: {output.shape}")
    print("注意力权重已计算完成（可视化需要matplotlib）")


def benchmark_model():
    """模型性能基准测试"""
    print("\n" + "="*60)
    print("模型性能基准测试")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 测试不同规模的模型
    configs = {
        'Tiny': TransformerConfig(d_model=128, num_layers=2, num_heads=4, d_ff=512),
        'Small': TransformerConfig(d_model=256, num_layers=4, num_heads=8, d_ff=1024),
        'Base': TransformerConfig(d_model=512, num_layers=6, num_heads=8, d_ff=2048),
    }
    
    batch_size = 16
    seq_len = 50
    
    for name, config in configs.items():
        model = Transformer(**config.to_dict())
        model.to(device)
        
        # 计算参数量
        params = sum(p.numel() for p in model.parameters())
        
        # 测试前向传播时间
        src = torch.randint(0, config.src_vocab_size, (batch_size, seq_len)).to(device)
        tgt = torch.randint(0, config.tgt_vocab_size, (batch_size, seq_len)).to(device)
        
        model.eval()
        
        # 预热
        with torch.no_grad():
            for _ in range(10):
                _ = model(src, tgt)
        
        # 计时
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start_time = time.time()
        
        with torch.no_grad():
            for _ in range(100):
                output = model(src, tgt)
        
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        end_time = time.time()
        
        avg_time = (end_time - start_time) / 100
        
        print(f"{name} Model:")
        print(f"  参数量: {params:,}")
        print(f"  前向传播时间: {avg_time*1000:.2f} ms")
        print(f"  输出shape: {output.shape}")
        print()


if __name__ == "__main__":
    print("Transformer模型使用示例")
    print("="*60)
    
    # 1. 简单的模型创建和测试
    print("1. 创建并测试Transformer模型")
    model, config = create_model()
    print(f"模型创建成功！参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 2. 翻译示例
    translation_example()
    
    # 3. 注意力可视化
    attention_visualization_example()
    
    # 4. 性能基准测试
    benchmark_model()
    
    # 5. 询问是否进行训练演示
    print("\n" + "="*60)
    response = input("是否进行训练演示？(输入'yes'开始训练，其他键跳过): ")
    if response.lower() == 'yes':
        trained_model = train_model()
        print("训练演示完成！")
    else:
        print("跳过训练演示。")
    
    print("\n✅ 所有示例运行完成！")
    print("\n使用说明：")
    print("- 可以修改TransformerConfig来调整模型参数")
    print("- 可以替换DummyTranslationDataset为真实数据集")
    print("- 可以添加更多的评估指标和可视化功能")
    print("- 可以实现beam search等更高级的解码策略")
