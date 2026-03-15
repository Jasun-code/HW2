# 为了保证实验结果可复现，固定随机种子相关配置
import numpy as np  # 引入 numpy，用于数值计算和设置随机种子
from model import Classifier  # 从 model 模块中导入分类器模型类 Classifier
import torch.nn as nn  # 引入 torch.nn，用于定义损失函数等神经网络组件
import torch  # 引入 PyTorch 主包，用于张量运算和优化器等
from model import same_seeds, get_device  # 从 model 模块导入固定随机种子函数 same_seeds 和 获取设备函数 get_device

same_seeds(0)  # 调用 same_seeds(0) 固定随机种子，参数 0 表示使用种子值 0

# 获取当前可用的计算设备（CPU 或 GPU）
device = get_device()  # 调用 get_device()，返回 'cuda' 或 'cpu' 字符串，并赋值给 device 变量
print(f'DEVICE: {device}')  # 打印当前使用的设备信息，便于确认是在 CPU 还是 GPU 上训练

# 训练相关的超参数设置
num_epoch = 20               # 训练轮数（epoch）设置为 20，表示完整遍历训练集 20 次
learning_rate = 0.0001       # 学习率设置为 1e-4，控制参数更新的步长大小

# 模型检查点（权重文件）保存路径
model_path = './model.ckpt'  # 训练过程中保存模型参数的文件路径，扩展名 ckpt 表示 checkpoint

# 创建模型、定义损失函数和优化器
model = Classifier().to(device)  # 实例化一个 Classifier 模型，并将其移动到指定设备 device 上
criterion = nn.CrossEntropyLoss()  # 定义交叉熵损失函数，用于多分类任务
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)  # 定义 Adam 优化器，优化目标是 model 的所有参数，学习率为 learning_rate