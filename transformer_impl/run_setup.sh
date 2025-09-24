#!/bin/bash

# Transformer实现快速安装和测试脚本

echo "=================================="
echo "Transformer 手动实现项目"
echo "=================================="

# 检查Python版本
python_version=$(python3 --version 2>&1)
echo "Python版本: $python_version"

# 安装依赖
echo "正在安装依赖包..."
pip install -r requirements.txt

if [ $? -eq 0 ]; then
    echo "✅ 依赖安装成功"
else
    echo "❌ 依赖安装失败"
    exit 1
fi

# 运行组件测试
echo ""
echo "正在运行组件测试..."
python3 examples/test_components.py

if [ $? -eq 0 ]; then
    echo "✅ 组件测试通过"
else
    echo "❌ 组件测试失败"
    exit 1
fi

# 询问是否运行使用示例
echo ""
echo "是否运行使用示例？(y/n)"
read -r response

if [[ "$response" =~ ^[Yy]$ ]]; then
    echo "正在运行使用示例..."
    python3 examples/usage_example.py
else
    echo "跳过使用示例"
fi

echo ""
echo "=================================="
echo "🎉 Transformer实现完成！"
echo ""
echo "项目结构："
echo "- transformer/: 核心实现模块"
echo "- examples/: 使用示例和测试"
echo "- TUTORIAL.md: 详细教程"
echo "- README.md: 项目说明"
echo ""
echo "下一步："
echo "1. 阅读 TUTORIAL.md 了解实现原理"
echo "2. 运行 examples/usage_example.py 查看使用方法"
echo "3. 修改配置参数进行实验"
echo "=================================="
