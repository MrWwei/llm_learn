"""
Transformer组件测试
Component Tests for Transformer

这个文件包含了对Transformer各个组件的基本测试，
用于验证实现的正确性。
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn


def test_position_encoding():
    """测试位置编码"""
    print("测试位置编码...")
    
    from transformer.position_encoding import PositionalEncoding
    
    d_model = 512
    max_len = 100
    batch_size = 8
    seq_len = 50
    
    # 创建位置编码层
    pos_encoding = PositionalEncoding(d_model, max_len)
    
    # 创建测试输入
    x = torch.randn(seq_len, batch_size, d_model)
    
    # 应用位置编码
    output = pos_encoding(x)
    
    assert output.shape == x.shape, f"位置编码输出形状错误: {output.shape} vs {x.shape}"
    print("✅ 位置编码测试通过")


def test_attention():
    """测试注意力机制"""
    print("测试多头注意力...")
    
    from transformer.attention import MultiHeadAttention, SelfAttention
    
    d_model = 512
    num_heads = 8
    batch_size = 4
    seq_len = 20
    
    # 测试多头注意力
    mha = MultiHeadAttention(d_model, num_heads)
    
    x = torch.randn(batch_size, seq_len, d_model)
    output = mha(x, x, x)
    
    assert output.shape == x.shape, f"多头注意力输出形状错误: {output.shape} vs {x.shape}"
    
    # 测试自注意力
    self_attn = SelfAttention(d_model, num_heads)
    self_output = self_attn(x)
    
    assert self_output.shape == x.shape, f"自注意力输出形状错误: {self_output.shape} vs {x.shape}"
    
    print("✅ 注意力机制测试通过")


def test_feed_forward():
    """测试前馈网络"""
    print("测试前馈网络...")
    
    from transformer.feed_forward import FeedForward, GLU, SwiGLU
    
    d_model = 512
    batch_size = 4
    seq_len = 20
    
    # 测试标准前馈网络
    ffn = FeedForward(d_model)
    x = torch.randn(batch_size, seq_len, d_model)
    output = ffn(x)
    
    assert output.shape == x.shape, f"前馈网络输出形状错误: {output.shape} vs {x.shape}"
    
    # 测试GLU
    glu = GLU(d_model)
    glu_output = glu(x)
    
    assert glu_output.shape == x.shape, f"GLU输出形状错误: {glu_output.shape} vs {x.shape}"
    
    # 测试SwiGLU
    swiglu = SwiGLU(d_model)
    swiglu_output = swiglu(x)
    
    assert swiglu_output.shape == x.shape, f"SwiGLU输出形状错误: {swiglu_output.shape} vs {x.shape}"
    
    print("✅ 前馈网络测试通过")


def test_encoder():
    """测试编码器"""
    print("测试编码器...")
    
    from transformer.encoder import EncoderLayer, Encoder
    
    d_model = 512
    num_heads = 8
    batch_size = 4
    seq_len = 20
    vocab_size = 1000
    num_layers = 6
    
    # 测试编码器层
    encoder_layer = EncoderLayer(d_model, num_heads)
    x = torch.randn(batch_size, seq_len, d_model)
    layer_output = encoder_layer(x)
    
    assert layer_output.shape == x.shape, f"编码器层输出形状错误: {layer_output.shape} vs {x.shape}"
    
    # 测试完整编码器
    encoder = Encoder(vocab_size, d_model, num_layers, num_heads)
    src = torch.randint(0, vocab_size, (batch_size, seq_len))
    encoder_output = encoder(src)
    
    expected_shape = (batch_size, seq_len, d_model)
    assert encoder_output.shape == expected_shape, f"编码器输出形状错误: {encoder_output.shape} vs {expected_shape}"
    
    print("✅ 编码器测试通过")


def test_decoder():
    """测试解码器"""
    print("测试解码器...")
    
    from transformer.decoder import DecoderLayer, Decoder
    from transformer.attention import create_look_ahead_mask
    
    d_model = 512
    num_heads = 8
    batch_size = 4
    src_len = 25
    tgt_len = 20
    vocab_size = 1000
    num_layers = 6
    
    # 测试解码器层
    decoder_layer = DecoderLayer(d_model, num_heads)
    x = torch.randn(batch_size, tgt_len, d_model)
    encoder_output = torch.randn(batch_size, src_len, d_model)
    tgt_mask = create_look_ahead_mask(tgt_len)
    
    layer_output = decoder_layer(x, encoder_output, tgt_mask=tgt_mask)
    
    assert layer_output.shape == x.shape, f"解码器层输出形状错误: {layer_output.shape} vs {x.shape}"
    
    # 测试完整解码器
    decoder = Decoder(vocab_size, d_model, num_layers, num_heads)
    tgt = torch.randint(0, vocab_size, (batch_size, tgt_len))
    decoder_output = decoder(tgt, encoder_output, tgt_mask=tgt_mask)
    
    expected_shape = (batch_size, tgt_len, vocab_size)
    assert decoder_output.shape == expected_shape, f"解码器输出形状错误: {decoder_output.shape} vs {expected_shape}"
    
    print("✅ 解码器测试通过")


def test_transformer():
    """测试完整Transformer"""
    print("测试完整Transformer模型...")
    
    from transformer.transformer import Transformer, TransformerConfig
    
    config = TransformerConfig(
        src_vocab_size=1000,
        tgt_vocab_size=1000,
        d_model=256,
        num_layers=4,
        num_heads=8,
        d_ff=1024
    )
    
    model = Transformer(**config.to_dict())
    
    batch_size = 4
    src_len = 25
    tgt_len = 20
    
    src = torch.randint(0, config.src_vocab_size, (batch_size, src_len))
    tgt = torch.randint(0, config.tgt_vocab_size, (batch_size, tgt_len))
    
    output = model(src, tgt)
    
    expected_shape = (batch_size, tgt_len, config.tgt_vocab_size)
    assert output.shape == expected_shape, f"Transformer输出形状错误: {output.shape} vs {expected_shape}"
    
    # 测试编码器单独使用
    encoder_output = model.encode(src)
    expected_encoder_shape = (batch_size, src_len, config.d_model)
    assert encoder_output.shape == expected_encoder_shape, f"编码器输出形状错误: {encoder_output.shape} vs {expected_encoder_shape}"
    
    print("✅ 完整Transformer测试通过")


def test_masks():
    """测试掩码功能"""
    print("测试掩码功能...")
    
    from transformer.attention import create_padding_mask, create_look_ahead_mask
    
    batch_size = 4
    seq_len = 10
    
    # 测试填充掩码
    seq = torch.tensor([[1, 2, 3, 0, 0], [1, 2, 0, 0, 0]])
    padding_mask = create_padding_mask(seq)
    
    expected_shape = (2, 1, 1, 5)
    assert padding_mask.shape == expected_shape, f"填充掩码形状错误: {padding_mask.shape} vs {expected_shape}"
    
    # 测试前瞻掩码
    look_ahead_mask = create_look_ahead_mask(seq_len)
    expected_shape = (1, 1, seq_len, seq_len)
    assert look_ahead_mask.shape == expected_shape, f"前瞻掩码形状错误: {look_ahead_mask.shape} vs {expected_shape}"
    
    # 验证前瞻掩码的下三角特性
    mask_matrix = look_ahead_mask.squeeze()
    for i in range(seq_len):
        for j in range(seq_len):
            if j > i:
                assert mask_matrix[i, j] == False, f"前瞻掩码错误: 位置({i},{j})应该为False"
            else:
                assert mask_matrix[i, j] == True, f"前瞻掩码错误: 位置({i},{j})应该为True"
    
    print("✅ 掩码功能测试通过")


def test_gradient_flow():
    """测试梯度流"""
    print("测试梯度流...")
    
    from transformer.transformer import Transformer, TransformerConfig
    
    config = TransformerConfig(
        src_vocab_size=100,
        tgt_vocab_size=100,
        d_model=128,
        num_layers=2,
        num_heads=4,
        d_ff=512
    )
    
    model = Transformer(**config.to_dict())
    
    batch_size = 2
    src_len = 10
    tgt_len = 8
    
    src = torch.randint(0, config.src_vocab_size, (batch_size, src_len))
    tgt_input = torch.randint(0, config.tgt_vocab_size, (batch_size, tgt_len))
    tgt_output = torch.randint(0, config.tgt_vocab_size, (batch_size, tgt_len))
    
    # 前向传播
    output = model(src, tgt_input)
    
    # 计算损失
    criterion = nn.CrossEntropyLoss()
    loss = criterion(output.reshape(-1, config.tgt_vocab_size), tgt_output.reshape(-1))
    
    # 反向传播
    loss.backward()
    
    # 检查梯度
    has_gradient = False
    for name, param in model.named_parameters():
        if param.grad is not None and torch.any(param.grad != 0):
            has_gradient = True
            break
    
    assert has_gradient, "模型参数没有梯度"
    print("✅ 梯度流测试通过")


def run_all_tests():
    """运行所有测试"""
    print("开始运行Transformer组件测试...")
    print("=" * 60)
    
    try:
        test_position_encoding()
        test_attention()
        test_feed_forward()
        test_encoder()
        test_decoder()
        test_masks()
        test_transformer()
        test_gradient_flow()
        
        print("\n" + "=" * 60)
        print("🎉 所有测试通过！Transformer实现正确!")
        print("=" * 60)
        
        # 打印模型信息
        from transformer.transformer import Transformer, TransformerConfig
        
        config = TransformerConfig()
        model = Transformer(**config.to_dict())
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"\n模型统计信息:")
        print(f"总参数量: {total_params:,}")
        print(f"可训练参数量: {trainable_params:,}")
        print(f"模型大小 (MB): {total_params * 4 / 1024 / 1024:.2f}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_all_tests()
    
    if success:
        print("\n✅ Transformer实现验证完成！")
        print("\n下一步建议:")
        print("1. 运行 examples/usage_example.py 查看使用示例")
        print("2. 使用真实数据集进行训练")
        print("3. 添加更多评估指标")
        print("4. 实现更高级的优化技术")
    else:
        print("\n❌ 存在错误，请检查实现")
