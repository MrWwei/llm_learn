"""
快速验证脚本 - 验证项目结构和依赖
"""
import sys
import os

def check_project_structure():
    """检查项目结构是否完整"""
    print("检查项目结构...")
    
    required_files = [
        'README.md',
        'requirements.txt',
        'config.py',
        'train.py',
        'test.py',
        'model/__init__.py',
        'model/attention.py',
        'model/bert.py',
        'model/embedding.py',
        'model/positional_encoding.py',
        'model/transformer.py',
        'data/__init__.py',
        'data/preprocess.py',
        'utils/__init__.py',
        'utils/metrics.py',
        'utils/model_utils.py'
    ]
    
    missing_files = []
    for file_path in required_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)
    
    if missing_files:
        print("❌ 缺少以下文件:")
        for file_path in missing_files:
            print(f"   - {file_path}")
        return False
    else:
        print("✅ 项目结构完整")
        return True

def check_imports():
    """检查模块导入是否正常"""
    print("\n检查模块导入...")
    
    try:
        # 检查模型模块
        from model.attention import MultiHeadAttention, SelfAttention
        from model.bert import BERTModel, BERTForSequenceClassification
        from model.embedding import BERTEmbedding
        from model.transformer import TransformerEncoder
        print("✅ 模型模块导入成功")
        
        # 检查数据模块
        from data.preprocess import SimpleTokenizer, SentimentDataset
        print("✅ 数据模块导入成功")
        
        # 检查工具模块
        from utils.metrics import compute_metrics
        from utils.model_utils import save_model, load_model
        print("✅ 工具模块导入成功")
        
        return True
        
    except ImportError as e:
        print(f"❌ 模块导入失败: {e}")
        return False

def create_simple_test():
    """创建简单的功能测试"""
    print("\n创建简单功能测试...")
    
    try:
        # 导入必要模块（仅测试结构，不执行计算）
        from model.bert import BERTForSequenceClassification
        from data.preprocess import SimpleTokenizer
        
        # 创建简单的分词器测试
        tokenizer = SimpleTokenizer()
        test_text = "This is a test sentence."
        
        # 测试基本分词功能
        tokens = tokenizer.basic_tokenize(test_text)
        print(f"✅ 分词测试通过: '{test_text}' -> {tokens}")
        
        # 测试词汇表构建
        tokenizer.build_vocab([test_text])
        print(f"✅ 词汇表构建测试通过，词汇表大小: {len(tokenizer.token2id)}")
        
        # 测试编码功能
        encoding = tokenizer.encode(test_text, max_length=20)
        print(f"✅ 编码测试通过，input_ids长度: {len(encoding['input_ids'])}")
        
        return True
        
    except Exception as e:
        print(f"❌ 功能测试失败: {e}")
        return False

def print_usage_instructions():
    """打印使用说明"""
    print("\n" + "="*60)
    print("🎉 BERT情感分类项目验证完成！")
    print("="*60)
    print("\n📋 使用说明:")
    print("1. 安装依赖: pip install -r requirements.txt")
    print("2. 训练模型: python train.py")
    print("3. 测试模型: python test.py")
    print("4. 交互测试: python test.py --interactive")
    print("\n📚 项目特点:")
    print("- 完全手动实现的BERT模型")
    print("- 包含多头注意力、Transformer编码器等核心组件")
    print("- 支持情感分类任务")
    print("- 提供完整的训练和测试流程")
    print("\n🔧 自定义数据:")
    print("- 准备CSV格式数据，包含'text'和'label'列")
    print("- 修改train.py中的data_file参数")
    print("- 标签: 0=负面情感, 1=正面情感")

def main():
    """主函数"""
    print("BERT情感分类项目验证")
    print("="*50)
    
    # 检查项目结构
    structure_ok = check_project_structure()
    
    # 检查模块导入
    import_ok = check_imports()
    
    # 简单功能测试
    test_ok = create_simple_test()
    
    # 总结
    print(f"\n{'='*50}")
    print("验证结果总结:")
    print(f"项目结构: {'✅ 通过' if structure_ok else '❌ 失败'}")
    print(f"模块导入: {'✅ 通过' if import_ok else '❌ 失败'}")
    print(f"功能测试: {'✅ 通过' if test_ok else '❌ 失败'}")
    
    if structure_ok and import_ok and test_ok:
        print_usage_instructions()
        return True
    else:
        print("\n⚠️  项目验证失败，请检查并修复问题后重试")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
