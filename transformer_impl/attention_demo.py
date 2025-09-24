"""
Transformer注意力机制直观演示
通过可视化和实例让你深刻理解注意力的工作原理
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from transformer.attention import MultiHeadAttention, create_look_ahead_mask, create_padding_mask
from transformer.position_encoding import PositionalEncoding

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class AttentionVisualizer:
    """注意力可视化工具"""
    
    def __init__(self):
        self.d_model = 128
        self.num_heads = 8
        self.max_len = 20
        
        # 创建组件
        self.attention = MultiHeadAttention(self.d_model, self.num_heads, dropout=0.0)
        self.pos_encoding = PositionalEncoding(self.d_model, self.max_len)
        
    def create_sentence_embeddings(self, sentences, vocab_size=1000):
        """创建句子嵌入"""
        # 简单的词汇表映射
        word_to_id = {}
        embeddings = []
        
        for sentence in sentences:
            words = sentence.split()
            ids = []
            for word in words:
                if word not in word_to_id:
                    word_to_id[word] = len(word_to_id) + 1  # 0保留给padding
                ids.append(word_to_id[word])
            embeddings.append(ids)
        
        # 填充到相同长度
        max_len = max(len(emb) for emb in embeddings)
        padded_embeddings = []
        for emb in embeddings:
            padded = emb + [0] * (max_len - len(emb))
            padded_embeddings.append(padded)
        
        # 转换为嵌入向量 (简化：使用随机嵌入)
        torch.manual_seed(42)  # 确保可重复性
        embedding_layer = nn.Embedding(vocab_size, self.d_model)
        
        input_ids = torch.tensor(padded_embeddings, dtype=torch.long)
        embeddings = embedding_layer(input_ids)
        
        # 添加位置编码
        embeddings = self.pos_encoding(embeddings)
        
        return embeddings, input_ids, word_to_id

class AttentionDemo:
    """注意力演示类"""
    
    def __init__(self):
        self.visualizer = AttentionVisualizer()
        
    def demo_1_basic_attention(self):
        """演示1: 基础注意力机制"""
        print("🎯 演示1: 基础注意力机制")
        print("=" * 50)
        
        # 创建简单句子
        sentences = [
            "I love machine learning",
            "The cat sits on mat"
        ]
        
        print("输入句子:")
        for i, sentence in enumerate(sentences):
            print(f"  {i+1}. {sentence}")
        print()
        
        # 获取嵌入
        embeddings, input_ids, word_to_id = self.visualizer.create_sentence_embeddings(sentences)
        
        # 计算自注意力
        with torch.no_grad():
            # 获取注意力权重
            batch_size = embeddings.size(0)
            
            # 手动计算注意力以获取权重
            Q = self.visualizer.attention.w_q(embeddings)
            K = self.visualizer.attention.w_k(embeddings)
            V = self.visualizer.attention.w_v(embeddings)
            
            # 重塑为多头
            Q = Q.view(batch_size, -1, self.visualizer.num_heads, self.visualizer.d_model // self.visualizer.num_heads).transpose(1, 2)
            K = K.view(batch_size, -1, self.visualizer.num_heads, self.visualizer.d_model // self.visualizer.num_heads).transpose(1, 2)
            V = V.view(batch_size, -1, self.visualizer.num_heads, self.visualizer.d_model // self.visualizer.num_heads).transpose(1, 2)
            
            # 计算注意力分数
            scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.visualizer.d_model // self.visualizer.num_heads)
            attention_weights = F.softmax(scores, dim=-1)
        
        # 可视化第一个句子的注意力
        self._visualize_attention_matrix(
            attention_weights[0], 
            sentences[0].split(), 
            title="基础自注意力权重 - 句子1",
            save_name="basic_attention"
        )
        
        return attention_weights, sentences
    
    def demo_2_masked_attention(self):
        """演示2: 带掩码的注意力 (模拟解码器)"""
        print("🎭 演示2: 带掩码的注意力 (解码器风格)")
        print("=" * 50)
        
        sentence = "The quick brown fox jumps"
        words = sentence.split()
        
        print(f"输入句子: {sentence}")
        print("模拟解码过程中的注意力模式...")
        print()
        
        # 创建嵌入
        embeddings, _, _ = self.visualizer.create_sentence_embeddings([sentence])
        seq_len = len(words)
        
        # 创建look-ahead掩码
        mask = create_look_ahead_mask(seq_len).squeeze()
        
        with torch.no_grad():
            # 计算带掩码的注意力
            Q = self.visualizer.attention.w_q(embeddings)
            K = self.visualizer.attention.w_k(embeddings)
            V = self.visualizer.attention.w_v(embeddings)
            
            # 重塑
            batch_size = 1
            Q = Q.view(batch_size, -1, self.visualizer.num_heads, -1).transpose(1, 2)
            K = K.view(batch_size, -1, self.visualizer.num_heads, -1).transpose(1, 2)
            V = V.view(batch_size, -1, self.visualizer.num_heads, -1).transpose(1, 2)
            
            # 计算分数
            scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.visualizer.d_model // self.visualizer.num_heads)
            
            # 应用掩码
            scores_masked = scores.masked_fill(mask == 0, -1e9)
            attention_weights = F.softmax(scores_masked, dim=-1)
        
        # 可视化掩码效果
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 原始注意力 (第一个头)
        scores_unmasked = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.visualizer.d_model // self.visualizer.num_heads)
        attention_unmasked = F.softmax(scores_unmasked, dim=-1)
        
        sns.heatmap(attention_unmasked[0, 0, :seq_len, :seq_len].numpy(), 
                   annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=words, yticklabels=words, ax=ax1)
        ax1.set_title('无掩码注意力 (可以看到未来)')
        ax1.set_xlabel('Key (被关注的词)')
        ax1.set_ylabel('Query (当前词)')
        
        # 带掩码注意力
        sns.heatmap(attention_weights[0, 0, :seq_len, :seq_len].numpy(), 
                   annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=words, yticklabels=words, ax=ax2)
        ax2.set_title('带掩码注意力 (只能看到过去)')
        ax2.set_xlabel('Key (被关注的词)')
        ax2.set_ylabel('Query (当前词)')
        
        plt.tight_layout()
        plt.savefig('/tmp/masked_attention_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 解释每个位置能看到什么
        print("🔍 解码过程中每个位置的注意力范围:")
        for i, word in enumerate(words):
            visible_words = words[:i+1]
            print(f"  位置 {i} ('{word}'): 可以关注 {visible_words}")
        
        return attention_weights
    
    def demo_3_attention_patterns(self):
        """演示3: 不同类型的注意力模式"""
        print("🎨 演示3: 不同类型的注意力模式")
        print("=" * 50)
        
        # 测试不同类型的句子
        test_sentences = [
            "The cat that I saw yesterday",  # 长距离依赖
            "John loves Mary and she loves him",  # 代词指代
            "The big red beautiful car",  # 修饰关系
            "I think that you know what I mean"  # 嵌套结构
        ]
        
        print("测试句子:")
        for i, sentence in enumerate(test_sentences):
            print(f"  {i+1}. {sentence}")
        print()
        
        # 为每个句子生成注意力模式
        all_patterns = []
        
        for i, sentence in enumerate(test_sentences):
            words = sentence.split()
            embeddings, _, _ = self.visualizer.create_sentence_embeddings([sentence])
            
            with torch.no_grad():
                # 计算注意力
                output = self.visualizer.attention(embeddings, embeddings, embeddings)
                
                # 手动获取权重用于可视化
                Q = self.visualizer.attention.w_q(embeddings)
                K = self.visualizer.attention.w_k(embeddings)
                
                Q = Q.view(1, -1, self.visualizer.num_heads, -1).transpose(1, 2)
                K = K.view(1, -1, self.visualizer.num_heads, -1).transpose(1, 2)
                
                scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.visualizer.d_model // self.visualizer.num_heads)
                attention_weights = F.softmax(scores, dim=-1)
            
            all_patterns.append((sentence, words, attention_weights))
        
        # 可视化所有模式
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        for idx, (sentence, words, weights) in enumerate(all_patterns):
            ax = axes[idx]
            seq_len = len(words)
            
            # 使用第一个头的注意力权重
            attention_matrix = weights[0, 0, :seq_len, :seq_len].numpy()
            
            sns.heatmap(attention_matrix, annot=True, fmt='.2f', cmap='Blues',
                       xticklabels=words, yticklabels=words, ax=ax)
            ax.set_title(f'句子 {idx+1}: {sentence}')
            ax.set_xlabel('Key (被关注的词)')
            ax.set_ylabel('Query (当前词)')
            
            # 旋转标签以防重叠
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
            ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
        
        plt.tight_layout()
        plt.savefig('/tmp/attention_patterns.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return all_patterns
    
    def demo_4_multi_head_comparison(self):
        """演示4: 多头注意力对比"""
        print("🎭 演示4: 多头注意力 - 不同头关注不同信息")
        print("=" * 50)
        
        sentence = "The student who studies hard gets good grades"
        words = sentence.split()
        
        print(f"测试句子: {sentence}")
        print(f"分析前 {min(4, self.visualizer.num_heads)} 个注意力头的模式...")
        print()
        
        embeddings, _, _ = self.visualizer.create_sentence_embeddings([sentence])
        seq_len = len(words)
        
        with torch.no_grad():
            Q = self.visualizer.attention.w_q(embeddings)
            K = self.visualizer.attention.w_k(embeddings)
            
            Q = Q.view(1, -1, self.visualizer.num_heads, -1).transpose(1, 2)
            K = K.view(1, -1, self.visualizer.num_heads, -1).transpose(1, 2)
            
            scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.visualizer.d_model // self.visualizer.num_heads)
            attention_weights = F.softmax(scores, dim=-1)
        
        # 可视化前4个头
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        for head_idx in range(min(4, self.visualizer.num_heads)):
            ax = axes[head_idx]
            
            attention_matrix = attention_weights[0, head_idx, :seq_len, :seq_len].numpy()
            
            sns.heatmap(attention_matrix, annot=True, fmt='.2f', cmap='Blues',
                       xticklabels=words, yticklabels=words, ax=ax)
            ax.set_title(f'注意力头 {head_idx + 1}')
            ax.set_xlabel('Key (被关注的词)')
            ax.set_ylabel('Query (当前词)')
            
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig('/tmp/multi_head_attention.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 分析每个头的特点
        print("🔍 每个注意力头的特点分析:")
        for head_idx in range(min(4, self.visualizer.num_heads)):
            matrix = attention_weights[0, head_idx, :seq_len, :seq_len].numpy()
            
            # 计算一些统计量
            diagonal_strength = np.mean(np.diag(matrix))  # 自注意力强度
            off_diagonal_strength = np.mean(matrix - np.diag(np.diag(matrix)))  # 交叉注意力强度
            max_attention = np.max(matrix)
            
            print(f"  头 {head_idx + 1}:")
            print(f"    - 自注意力强度: {diagonal_strength:.3f}")
            print(f"    - 交叉注意力强度: {off_diagonal_strength:.3f}")
            print(f"    - 最大注意力值: {max_attention:.3f}")
            
            # 找到最强的注意力连接
            max_pos = np.unravel_index(np.argmax(matrix), matrix.shape)
            print(f"    - 最强连接: '{words[max_pos[0]]}' → '{words[max_pos[1]]}'")
        
        return attention_weights
    
    def demo_5_padding_effect(self):
        """演示5: 填充对注意力的影响"""
        print("📄 演示5: 填充掩码的效果")
        print("=" * 50)
        
        # 创建不同长度的句子
        sentences = [
            "Short sentence",
            "This is a much longer sentence with more words"
        ]
        
        print("测试句子 (长度不同):")
        for i, sentence in enumerate(sentences):
            print(f"  {i+1}. {sentence} (长度: {len(sentence.split())})")
        print()
        
        # 创建嵌入 (会自动填充)
        embeddings, input_ids, _ = self.visualizer.create_sentence_embeddings(sentences)
        
        print(f"填充后的输入ID:")
        print(f"  句子1: {input_ids[0].tolist()}")
        print(f"  句子2: {input_ids[1].tolist()}")
        print(f"  (0表示填充位置)")
        print()
        
        # 创建填充掩码
        padding_mask = create_padding_mask(input_ids, pad_idx=0)
        
        with torch.no_grad():
            # 不带掩码的注意力
            Q = self.visualizer.attention.w_q(embeddings)
            K = self.visualizer.attention.w_k(embeddings)
            
            Q = Q.view(2, -1, self.visualizer.num_heads, -1).transpose(1, 2)
            K = K.view(2, -1, self.visualizer.num_heads, -1).transpose(1, 2)
            
            scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.visualizer.d_model // self.visualizer.num_heads)
            
            # 无掩码注意力
            attention_no_mask = F.softmax(scores, dim=-1)
            
            # 带掩码注意力
            scores_masked = scores.masked_fill(padding_mask.squeeze(1) == 0, -1e9)
            attention_with_mask = F.softmax(scores_masked, dim=-1)
        
        # 可视化第二个句子 (有填充)
        sentence_idx = 1
        seq_len = input_ids.size(1)
        
        # 创建标签 (包括填充位置)
        words = sentences[sentence_idx].split()
        labels = words + ['[PAD]'] * (seq_len - len(words))
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # 无掩码
        sns.heatmap(attention_no_mask[sentence_idx, 0].numpy(), 
                   annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=labels, yticklabels=labels, ax=ax1)
        ax1.set_title('无填充掩码 (注意到填充位置)')
        ax1.set_xlabel('Key')
        ax1.set_ylabel('Query')
        
        # 带掩码
        sns.heatmap(attention_with_mask[sentence_idx, 0].numpy(), 
                   annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=labels, yticklabels=labels, ax=ax2)
        ax2.set_title('有填充掩码 (忽略填充位置)')
        ax2.set_xlabel('Key')
        ax2.set_ylabel('Query')
        
        plt.tight_layout()
        plt.savefig('/tmp/padding_mask_effect.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 量化分析
        print("🔍 填充掩码效果分析:")
        pad_positions = (input_ids[sentence_idx] == 0).nonzero().flatten()
        print(f"  填充位置: {pad_positions.tolist()}")
        
        for pos in pad_positions[:2]:  # 只分析前两个填充位置
            no_mask_attention = attention_no_mask[sentence_idx, 0, :, pos].sum().item()
            with_mask_attention = attention_with_mask[sentence_idx, 0, :, pos].sum().item()
            
            print(f"  位置 {pos} 的总注意力:")
            print(f"    - 无掩码: {no_mask_attention:.6f}")
            print(f"    - 有掩码: {with_mask_attention:.6f}")
        
        return attention_no_mask, attention_with_mask
    
    def demo_6_context_aggregation(self):
        """演示6: 上下文信息聚合"""
        print("🔄 演示6: 注意力如何聚合上下文信息")
        print("=" * 50)
        
        sentence = "The word 'bank' has multiple meanings"
        words = sentence.split()
        
        print(f"测试句子: {sentence}")
        print("观察词 'bank' 如何根据上下文获得不同的表示...")
        print()
        
        embeddings, _, _ = self.visualizer.create_sentence_embeddings([sentence])
        seq_len = len(words)
        
        # 找到 'bank' 的位置
        bank_position = words.index("'bank'") if "'bank'" in words else None
        if bank_position is None:
            bank_position = words.index("bank") if "bank" in words else 1  # 默认位置
        
        with torch.no_grad():
            # 计算注意力和输出
            Q = self.visualizer.attention.w_q(embeddings)
            K = self.visualizer.attention.w_k(embeddings)
            V = self.visualizer.attention.w_v(embeddings)
            
            Q = Q.view(1, -1, self.visualizer.num_heads, -1).transpose(1, 2)
            K = K.view(1, -1, self.visualizer.num_heads, -1).transpose(1, 2)
            V = V.view(1, -1, self.visualizer.num_heads, -1).transpose(1, 2)
            
            scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.visualizer.d_model // self.visualizer.num_heads)
            attention_weights = F.softmax(scores, dim=-1)
            
            # 计算上下文向量
            context = torch.matmul(attention_weights, V)
            
            # 获取原始嵌入和上下文化嵌入
            original_embedding = embeddings[0, bank_position]
            contextualized_embedding = context[0, 0, bank_position]  # 第一个头
        
        # 可视化注意力权重
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # 注意力权重矩阵
        attention_matrix = attention_weights[0, 0, :seq_len, :seq_len].numpy()
        sns.heatmap(attention_matrix, annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=words, yticklabels=words, ax=ax1)
        ax1.set_title('注意力权重矩阵')
        ax1.set_xlabel('Key (被关注的词)')
        ax1.set_ylabel('Query (当前词)')
        
        # 目标词的注意力分布
        target_attention = attention_matrix[bank_position, :]
        ax2.bar(range(len(words)), target_attention)
        ax2.set_title(f"'{words[bank_position]}' 的注意力分布")
        ax2.set_xlabel('词位置')
        ax2.set_ylabel('注意力权重')
        ax2.set_xticks(range(len(words)))
        ax2.set_xticklabels(words, rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig('/tmp/context_aggregation.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 分析上下文聚合
        print(f"🎯 '{words[bank_position]}' 的上下文分析:")
        print(f"  位置: {bank_position}")
        
        attention_dist = attention_weights[0, 0, bank_position, :seq_len]
        print(f"  注意力分布:")
        for i, (word, weight) in enumerate(zip(words, attention_dist)):
            print(f"    {word}: {weight:.3f}")
        
        # 找到最相关的词
        top_attention_idx = torch.topk(attention_dist, k=3).indices
        print(f"  最关注的3个词:")
        for idx in top_attention_idx:
            print(f"    {words[idx]}: {attention_dist[idx]:.3f}")
        
        return attention_weights, context
    
    def _visualize_attention_matrix(self, attention_weights, words, title="注意力权重", save_name="attention"):
        """辅助函数：可视化注意力矩阵"""
        # 使用第一个头的权重
        seq_len = len(words)
        attention_matrix = attention_weights[0, :seq_len, :seq_len].numpy()
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(attention_matrix, annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=words, yticklabels=words)
        plt.title(title)
        plt.xlabel('Key (被关注的词)')
        plt.ylabel('Query (当前词)')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(f'/tmp/{save_name}.png', dpi=300, bbox_inches='tight')
        plt.show()

def run_comprehensive_demo():
    """运行完整演示"""
    print("🎭 Transformer注意力机制完整演示")
    print("=" * 70)
    print("本演示将通过6个实例让你直观理解注意力机制的工作原理")
    print()
    
    demo = AttentionDemo()
    
    try:
        # 运行所有演示
        print("开始演示...")
        
        demo.demo_1_basic_attention()
        print("\n" + "="*70 + "\n")
        
        demo.demo_2_masked_attention()
        print("\n" + "="*70 + "\n")
        
        demo.demo_3_attention_patterns()
        print("\n" + "="*70 + "\n")
        
        demo.demo_4_multi_head_comparison()
        print("\n" + "="*70 + "\n")
        
        demo.demo_5_padding_effect()
        print("\n" + "="*70 + "\n")
        
        demo.demo_6_context_aggregation()
        
        print("\n" + "="*70)
        print("🎉 所有演示完成！")
        print("\n📋 总结:")
        print("1. 基础注意力: 展示了词与词之间的关联强度")
        print("2. 掩码注意力: 解码器中防止看到未来信息")
        print("3. 注意力模式: 不同句子结构产生不同的注意力模式")
        print("4. 多头注意力: 不同头关注不同类型的信息")
        print("5. 填充掩码: 忽略无意义的填充位置")
        print("6. 上下文聚合: 如何将全局信息融合到每个词")
        print("\n💡 关键洞察:")
        print("- 注意力权重反映了词之间的语义关联")
        print("- 掩码机制确保模型按正确的方式学习")
        print("- 多头机制让模型从多个角度理解句子")
        print("- 上下文化使得相同的词在不同句子中有不同表示")
        
    except Exception as e:
        print(f"❌ 演示过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # 检查依赖
    try:
        import matplotlib
        import seaborn
        print("✅ 所有依赖已安装")
    except ImportError as e:
        print(f"❌ 缺少依赖: {e}")
        print("请运行: pip install matplotlib seaborn")
        exit(1)
    
    # 运行演示
    run_comprehensive_demo()
