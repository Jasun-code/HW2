import numpy as np  # 引入 numpy，用于设置随机种子等数值相关操作
import torch  # 引入 PyTorch 主包，用于张量运算、设备控制等
import torch.nn as nn  # 引入 torch.nn，用于定义神经网络模块


class Classifier(nn.Module):  # 定义一个名为 Classifier 的神经网络分类器，继承自 nn.Module
    def __init__(self):  # 构造函数，用于初始化网络结构
        super(Classifier, self).__init__()  # 调用父类 nn.Module 的构造函数，完成基础初始化
        self.layer1 = nn.Linear(429, 1024)  # 第一层全连接层，将输入特征维度 429 映射到隐藏层 1024 维
        self.layer2 = nn.Linear(1024, 512)  # 第二层全连接层，将 1024 维映射到 512 维
        self.layer3 = nn.Linear(512, 128)  # 第三层全连接层，将 512 维映射到 128 维
        self.out = nn.Linear(128, 39)  # 输出层，将 128 维映射到 39 类（39 个音素类别）

        self.act_fn = nn.Sigmoid()  # 定义激活函数为 Sigmoid，用于引入非线性

    def forward(self, x):  # 前向传播函数，定义输入张量 x 如何通过各层得到输出
        x = self.layer1(x)  # 先通过第一层全连接层，线性变换到 1024 维
        x = self.act_fn(x)  # 对第一层输出施加 Sigmoid 激活

        x = self.layer2(x)  # 通过第二层全连接层，映射到 512 维
        x = self.act_fn(x)  # 对第二层输出施加 Sigmoid 激活

        x = self.layer3(x)  # 通过第三层全连接层，映射到 128 维
        x = self.act_fn(x)  # 对第三层输出施加 Sigmoid 激活

        x = self.out(x)  # 通过输出层，全连接映射到 39 维的类别分数（未做 softmax）

        return x  # 返回最终的 logits（每一类的分数）


# 检查当前可用设备的工具函数
def get_device():  # 用于获取当前训练/推理使用的设备
    return 'cuda' if torch.cuda.is_available() else 'cpu'  # 如果检测到 GPU 可用，则返回 'cuda'，否则返回 'cpu'


# 固定随机种子，保证实验可复现的工具函数
def same_seeds(seed):  # 传入一个整数 seed 作为随机种子
    torch.manual_seed(seed)  # 固定 PyTorch 的 CPU 随机种子
    if torch.cuda.is_available():  # 如果存在 GPU
        torch.cuda.manual_seed(seed)  # 固定单块 GPU 的随机种子
        torch.cuda.manual_seed_all(seed)  # 固定所有 GPU 的随机种子（多卡情况）
    np.random.seed(seed)  # 固定 numpy 的随机种子
    torch.backends.cudnn.benchmark = False  # 关闭 cuDNN 的 benchmark，避免不同选择导致结果不确定
    torch.backends.cudnn.deterministic = True  # 开启确定性模式，保证每次运行结果一致