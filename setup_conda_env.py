#!/usr/bin/env python3
"""
FedGeo项目conda环境安装脚本
使用conda创建和管理项目环境
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(command, description):
    """运行命令并显示进度"""
    print(f"\n🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} 完成")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} 失败: {e}")
        if e.stderr:
            print(f"错误输出: {e.stderr}")
        return False

def check_conda():
    """检查conda是否可用"""
    print("🔍 检查conda环境...")
    
    try:
        result = subprocess.run("conda --version", shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ {result.stdout.strip()}")
            return True
        else:
            print("❌ conda命令不可用")
            return False
    except Exception as e:
        print(f"❌ conda检查失败: {e}")
        return False

def create_conda_env():
    """创建conda环境"""
    print("\n🚀 创建FedGeo conda环境...")
    
    # 检查环境是否已存在
    result = subprocess.run("conda env list", shell=True, capture_output=True, text=True)
    if "fedgeo" in result.stdout:
        print("⚠️  fedgeo环境已存在")
        choice = input("是否重新创建环境？(y/n): ")
        if choice.lower() == 'y':
            print("🔄 删除现有环境...")
            if not run_command("conda env remove -n fedgeo", "删除现有环境"):
                return False
        else:
            print("✅ 使用现有环境")
            return True
    
    # 创建新环境
    if not run_command("conda env create -f environment.yml", "创建conda环境"):
        return False
    
    return True

def activate_and_test_env():
    """激活并测试环境"""
    print("\n🧪 测试conda环境...")
    
    # 激活环境并测试
    test_commands = [
        "conda activate fedgeo && python -c \"import torch; print(f'PyTorch版本: {torch.__version__}')\"",
        "conda activate fedgeo && python -c \"import torch; print(f'CUDA可用: {torch.cuda.is_available()}')\"",
        "conda activate fedgeo && python -c \"import sklearn; print(f'Scikit-learn版本: {sklearn.__version__}')\"",
        "conda activate fedgeo && python -c \"import matplotlib; print(f'Matplotlib版本: {matplotlib.__version__}')\""
    ]
    
    success_count = 0
    for cmd in test_commands:
        if run_command(cmd, f"测试 {cmd.split('import ')[1].split(';')[0].strip()}"):
            success_count += 1
    
    if success_count >= len(test_commands) * 0.75:  # 75%成功率
        print(f"✅ 环境测试成功: {success_count}/{len(test_commands)}")
        return True
    else:
        print(f"❌ 环境测试失败: {success_count}/{len(test_commands)}")
        return False

def create_project_structure():
    """创建项目目录结构"""
    print("\n📁 创建项目目录结构...")
    
    directories = [
        "data",
        "features", 
        "output",
        "output/cluster_visualizations",
        "logs",
        "models",
        "temp"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ 创建目录: {directory}")
    
    return True

def create_gitignore():
    """创建.gitignore文件"""
    print("\n📝 创建.gitignore文件...")
    
    gitignore_content = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# 虚拟环境
venv/
env/
ENV/

# IDE
.vscode/
.idea/
*.swp
*.swo

# 项目特定
data/
features/
output/
models/
temp/
*.pkl
*.h5
*.pth

# 日志
logs/
*.log

# 系统文件
.DS_Store
Thumbs.db

# 临时文件
*.tmp
*.temp
"""
    
    try:
        with open(".gitignore", "w", encoding="utf-8") as f:
            f.write(gitignore_content)
        print("✅ .gitignore文件创建成功")
        return True
    except Exception as e:
        print(f"❌ 创建.gitignore文件失败: {e}")
        return False

def main():
    """主函数"""
    print("🚀 FedGeo项目conda环境安装脚本")
    print("=" * 60)
    
    # 检查conda
    if not check_conda():
        print("❌ 请先安装conda或Anaconda/Miniconda")
        print("下载地址: https://docs.conda.io/en/latest/miniconda.html")
        sys.exit(1)
    
    # 创建conda环境
    if not create_conda_env():
        print("❌ conda环境创建失败")
        sys.exit(1)
    
    # 测试环境
    if not activate_and_test_env():
        print("❌ 环境测试失败")
        sys.exit(1)
    
    # 创建项目目录结构
    if not create_project_structure():
        print("❌ 创建目录结构失败")
        sys.exit(1)
    
    # 创建.gitignore
    create_gitignore()
    
    print("\n🎉 conda环境安装完成！")
    print("\n📋 使用方法:")
    print("1. 激活环境: conda activate fedgeo")
    print("2. 将数据集放入 data/ 目录")
    print("3. 修改 config.py 中的路径配置")
    print("4. 运行 frozen_dinov2_extractor.py 开始特征提取")
    print("\n📚 环境管理:")
    print("- 激活环境: conda activate fedgeo")
    print("- 退出环境: conda deactivate")
    print("- 删除环境: conda env remove -n fedgeo")
    print("- 查看环境: conda env list")
    
    # 显示环境信息
    try:
        result = subprocess.run("conda env list", shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"\n📦 当前conda环境:")
            for line in result.stdout.split('\n'):
                if 'fedgeo' in line:
                    print(f"  {line.strip()}")
    except Exception as e:
        print(f"⚠️  无法获取环境信息: {e}")

if __name__ == "__main__":
    main()
