"""
Transformer注意力机制简化测试
快速验证和理解注意力效果的轻量级版本
"""

import torch
import torch.nn.functional as F
import numpy as np
from transformer.attention import MultiHeadAttention

class SimpleAttentionTest:
    """简化的注意力测试"""
    
    def __init__(self):
        self.d_model = 64
        self.num_heads = 4
        self.attention = MultiHeadAttention(self.d_model, self.num_heads, dropout=0.0)
        
        # 设置随机种子确保可重现
        torch.manual_seed(42)
    
    def test_1_attention_weights_interpretation(self):
        """测试1: 注意力权重的含义"""
        print("🎯 测试1: 理解注意力权重的含义")
        print("=" * 50)
        
        # 创建简单的3个词的例子
        sentence = ["cat", "sits", "mat"]
        seq_len = len(sentence)
        
        # 创建简单的嵌入 (为了演示，使用固定值)
        # 每个词用不同的向量表示
        embeddings = torch.zeros(1, seq_len, self.d_model)
        embeddings[0, 0, :self.d_model//3] = 1.0  # "cat"
        embeddings[0, 1, self.d_model//3:2*self.d_model//3] = 1.0  # "sits"  
        embeddings[0, 2, 2*self.d_model//3:] = 1.0  # "mat"
        
        print(f"句子: {' '.join(sentence)}")
        print(f"嵌入形状: {embeddings.shape}")
        
        with torch.no_grad():
            # 手动计算注意力权重
            Q = self.attention.w_q(embeddings)
            K = self.attention.w_k(embeddings)
            V = self.attention.w_v(embeddings)
            
            # 简化：只看第一个头
            d_k = self.d_model // self.num_heads
            Q_head = Q[:, :, :d_k]  # [1, 3, 16]
            K_head = K[:, :, :d_k]  # [1, 3, 16]
            V_head = V[:, :, :d_k]  # [1, 3, 16]
            
            # 计算注意力分数
            scores = torch.matmul(Q_head, K_head.transpose(-2, -1)) / np.sqrt(d_k)
            attention_weights = F.softmax(scores, dim=-1)
            
            # 计算上下文
            context = torch.matmul(attention_weights, V_head)
        
        print("\n📊 注意力权重矩阵:")
        print("     ", end="")
        for word in sentence:
            print(f"{word:>8}", end="")
        print()
        
        for i, query_word in enumerate(sentence):
            print(f"{query_word:>4} ", end="")
            for j in range(seq_len):
                print(f"{attention_weights[0, i, j].item():>8.3f}", end="")
            print()
        
        print("\n🔍 解释:")
        print("• 每行代表一个query词")
        print("• 每列代表一个key词") 
        print("• 数值表示query对key的关注度")
        print("• 每行和为1.0 (概率分布)")
        
        # 分析每个词最关注什么
        print("\n🎯 每个词最关注的对象:")
        for i, query_word in enumerate(sentence):
            max_attention_idx = torch.argmax(attention_weights[0, i]).item()
            max_attention_val = attention_weights[0, i, max_attention_idx].item()
            print(f"• '{query_word}' 最关注 '{sentence[max_attention_idx]}' (权重: {max_attention_val:.3f})")
        
        return attention_weights
    
    def test_2_masked_vs_unmasked(self):
        """测试2: 掩码的直观效果"""
        print("\n🎭 测试2: 掩码机制的效果")
        print("=" * 50)
        
        sentence = ["I", "am", "learning", "transformers"]
        seq_len = len(sentence)
        
        # 创建嵌入
        embeddings = torch.randn(1, seq_len, self.d_model)
        
        with torch.no_grad():
            # 计算无掩码注意力
            Q = self.attention.w_q(embeddings)
            K = self.attention.w_k(embeddings)
            
            d_k = self.d_model // self.num_heads
            Q_head = Q[:, :, :d_k]
            K_head = K[:, :, :d_k]
            
            scores = torch.matmul(Q_head, K_head.transpose(-2, -1)) / np.sqrt(d_k)
            attention_unmasked = F.softmax(scores, dim=-1)
            
            # 创建look-ahead掩码并应用
            mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1) == 1
            scores_masked = scores.masked_fill(mask, -1e9)
            attention_masked = F.softmax(scores_masked, dim=-1)
        
        print(f"句子: {' '.join(sentence)}")
        
        print("\n📊 无掩码注意力 (可以看到所有词):")
        self._print_attention_matrix(attention_unmasked[0], sentence)
        
        print("\n📊 带掩码注意力 (只能看到之前的词):")
        self._print_attention_matrix(attention_masked[0], sentence)
        
        print("\n🔍 对比分析:")
        for i, word in enumerate(sentence):
            future_attention_unmasked = attention_unmasked[0, i, i+1:].sum().item()
            future_attention_masked = attention_masked[0, i, i+1:].sum().item()
            
            print(f"• '{word}' 对未来词的注意力:")
            print(f"  - 无掩码: {future_attention_unmasked:.6f}")
            print(f"  - 有掩码: {future_attention_masked:.6f}")
        
        return attention_unmasked, attention_masked
    
    def test_3_context_effect(self):
        """测试3: 上下文对词表示的影响"""
        print("\n🔄 测试3: 上下文如何改变词的表示")
        print("=" * 50)
        
        # 同一个词在不同上下文中
        sentences = [
            ["bank", "river", "water"],     # 河岸
            ["bank", "money", "account"],   # 银行
        ]
        
        print("测试相同词在不同上下文中的表示:")
        for i, sentence in enumerate(sentences):
            print(f"  句子{i+1}: {' '.join(sentence)}")
        
        results = []
        
        for sentence in sentences:
            seq_len = len(sentence)
            # 为了演示，给'bank'相同的初始嵌入
            embeddings = torch.randn(1, seq_len, self.d_model)
            # 确保两个句子中'bank'的初始嵌入相同
            if len(results) == 0:
                bank_embedding = embeddings[0, 0].clone()
            else:
                embeddings[0, 0] = bank_embedding
            
            with torch.no_grad():
                # 计算自注意力输出
                output = self.attention(embeddings, embeddings, embeddings)
                
                # 获取注意力权重用于分析
                Q = self.attention.w_q(embeddings)
                K = self.attention.w_k(embeddings)
                
                d_k = self.d_model // self.num_heads
                Q_head = Q[:, :, :d_k]
                K_head = K[:, :, :d_k]
                
                scores = torch.matmul(Q_head, K_head.transpose(-2, -1)) / np.sqrt(d_k)
                attention_weights = F.softmax(scores, dim=-1)
            
            results.append({
                'sentence': sentence,
                'output': output,
                'attention': attention_weights,
                'input_embedding': embeddings[0, 0]
            })
        
        # 分析'bank'在两个上下文中的表示
        print("\n🔍 'bank' 在不同上下文中的分析:")
        
        for i, result in enumerate(results):
            sentence = result['sentence']
            attention = result['attention'][0]  # 形状: [seq_len, seq_len]
            
            print(f"\n句子{i+1}: {' '.join(sentence)}")
            print("'bank' 的注意力分布:")
            for j, word in enumerate(sentence):
                weight = attention[0, j].item()  # bank (位置0) 对各词的注意力
                print(f"  → {word}: {weight:.3f}")
        
        # 计算输出表示的相似度
        bank_repr_1 = results[0]['output'][0, 0]  # 第一个句子中bank的输出表示
        bank_repr_2 = results[1]['output'][0, 0]  # 第二个句子中bank的输出表示
        
        similarity = F.cosine_similarity(bank_repr_1, bank_repr_2, dim=0).item()
        
        print(f"\n📏 两个上下文中'bank'表示的相似度: {similarity:.3f}")
        print("(1.0表示完全相同，0.0表示正交，-1.0表示完全相反)")
        
        if similarity < 0.9:
            print("✅ 上下文成功改变了词的表示！")
        else:
            print("⚠️  表示变化较小，可能需要更多训练或更大差异的上下文")
        
        return results
    
    def test_4_multi_head_specialization(self):
        """测试4: 多头的专门化"""
        print("\n🎭 测试4: 多头注意力的专门化")
        print("=" * 50)
        
        sentence = ["The", "quick", "brown", "fox", "jumps"]
        seq_len = len(sentence)
        
        embeddings = torch.randn(1, seq_len, self.d_model)
        
        with torch.no_grad():
            # 获取所有头的注意力权重
            Q = self.attention.w_q(embeddings)
            K = self.attention.w_k(embeddings)
            
            Q = Q.view(1, seq_len, self.num_heads, -1).transpose(1, 2)
            K = K.view(1, seq_len, self.num_heads, -1).transpose(1, 2)
            
            scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_model // self.num_heads)
            attention_weights = F.softmax(scores, dim=-1)
        
        print(f"句子: {' '.join(sentence)}")
        print(f"分析 {self.num_heads} 个注意力头的行为模式:")
        
        for head in range(self.num_heads):
            print(f"\n🎯 注意力头 {head + 1}:")
            
            head_attention = attention_weights[0, head]
            
            # 计算这个头的特征
            # 1. 对角线强度 (自注意力)
            diag_strength = torch.diag(head_attention).mean().item()
            
            # 2. 局部性 (相邻位置的注意力)
            local_strength = 0
            count = 0
            for i in range(seq_len):
                for j in range(max(0, i-1), min(seq_len, i+2)):
                    if i != j:
                        local_strength += head_attention[i, j].item()
                        count += 1
            local_strength = local_strength / count if count > 0 else 0
            
            # 3. 长距离连接
            long_distance_strength = 0
            count = 0
            for i in range(seq_len):
                for j in range(seq_len):
                    if abs(i - j) > 1:
                        long_distance_strength += head_attention[i, j].item()
                        count += 1
            long_distance_strength = long_distance_strength / count if count > 0 else 0
            
            print(f"  • 自注意力强度: {diag_strength:.3f}")
            print(f"  • 局部关注强度: {local_strength:.3f}")
            print(f"  • 长距离关注强度: {long_distance_strength:.3f}")
            
            # 找到最强的注意力连接
            max_pos = torch.argmax(head_attention).item()
            i, j = max_pos // seq_len, max_pos % seq_len
            max_weight = head_attention[i, j].item()
            
            print(f"  • 最强连接: '{sentence[i]}' → '{sentence[j]}' (权重: {max_weight:.3f})")
        
        return attention_weights
    
    def _print_attention_matrix(self, attention_matrix, words):
        """打印注意力矩阵的辅助函数"""
        seq_len = len(words)
        
        # 打印表头
        print("     ", end="")
        for word in words:
            print(f"{word:>8}", end="")
        print()
        
        # 打印每一行
        for i in range(seq_len):
            print(f"{words[i]:>4} ", end="")
            for j in range(seq_len):
                weight = attention_matrix[i, j].item()
                print(f"{weight:>8.3f}", end="")
            print()
    
    def run_all_tests(self):
        """运行所有测试"""
        print("🧪 Transformer注意力机制简化测试")
        print("=" * 60)
        print("通过4个简单测试理解注意力机制的核心原理\n")
        
        try:
            # 运行所有测试
            self.test_1_attention_weights_interpretation()
            self.test_2_masked_vs_unmasked()
            self.test_3_context_effect()
            self.test_4_multi_head_specialization()
            
            print("\n" + "=" * 60)
            print("🎉 所有测试完成！")
            print("\n📚 核心理解:")
            print("1. 注意力权重 = 查询词对各个词的关注程度")
            print("2. 掩码机制 = 控制信息流向，防止信息泄露")
            print("3. 上下文效应 = 相同词在不同语境中获得不同表示")
            print("4. 多头机制 = 从多个角度并行处理信息")
            print("\n💡 关键洞察:")
            print("• 注意力 = 软性信息选择机制")
            print("• 上下文化 = 动态词表示的核心")
            print("• 并行处理 = Transformer高效的关键")
            
        except Exception as e:
            print(f"❌ 测试过程中出现错误: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    # 运行简化测试
    test = SimpleAttentionTest()
    test.run_all_tests()
