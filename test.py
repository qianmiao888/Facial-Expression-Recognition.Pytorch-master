# fix_all.py
import os
import re

def fix_file(filepath):
    """修复单个文件"""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 修复1: num_workers=0 -> num_workers=0
    content = content.replace('num_workers=0', 'num_workers=0')
    
    # 修复2: loss.item() -> loss.item()
    content = re.sub(r'loss\.data\[0\]', 'loss.item()', content)
    
    # 写回文件
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"已修复: {filepath}")
    return True

# 修复所有.py文件
for root, dirs, files in os.walk('.'):
    for file in files:
        if file.endswith('.py'):
            filepath = os.path.join(root, file)
            fix_file(filepath)

print("所有文件已修复完成！")