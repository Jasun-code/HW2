import torch  # 引入 PyTorch 主包，用于张量和 GPU 加速等
from torch.utils.data import Dataset  # 引入 Dataset 基类，用于自定义数据集
from torch.utils.data import DataLoader  # 引入 DataLoader，用于批量加载数据
import gc  # 引入垃圾回收模块，用于手动释放内存
import numpy as np  # 引入 numpy，用于数组和数值运算
from preparingdata import train_label, train  # 从 preparingdata 中导入训练特征 train 和标签 train_label


class TIMITDataset(Dataset):  # 自定义数据集类 TIMITDataset，继承自 PyTorch 的 Dataset
    def __init__(self, X, y=None):  # 构造函数，X 为特征矩阵（numpy 数组），y 为标签（可选）
        self.data = torch.from_numpy(X).float()  # 将 numpy 数组 X 转为 float 类型的 Tensor，保存到成员变量 data 中
        if y is not None:  # 如果提供了标签 y
            y = y.astype(int)  # 将标签 y 转为整型（类别标签必须是整数）
            self.label = torch.LongTensor(y)  # 将标签 y 转为 LongTensor，符合交叉熵损失的输入要求
        else:
            self.label = None  # 如果没有标签（如测试集），则 label 置为 None

    def __getitem__(self, idx):  # 根据索引 idx 返回一个样本
        if self.label is not None:  # 如果存在标签
            return self.data[idx], self.label[idx]  # 返回第 idx 个样本的特征和对应标签
        else:
            return self.data[idx]  # 如果没有标签，只返回特征

    def __len__(self):  # 返回数据集大小
        return len(self.data)  # 数据集长度等于特征 Tensor 的第一维大小


VAL_RATIO = 0.2  # 验证集比例设置为 0.2，也就是 20% 的数据作为验证集
percent = int(train.shape[0] * (1 - VAL_RATIO))  # 计算训练集样本数量：总样本数 * (1 - 验证比例)，并取整

# 按照前 80% 作为训练集，后 20% 作为验证集进行划分
train_x, train_y, val_x, val_y = train[:percent], train_label[:percent], train[percent:], train_label[percent:]  # 切片划分训练集和验证集的特征与标签

print('Size of training set: {}'.format(train_x.shape))  # 打印训练集特征矩阵的形状（样本数, 特征维度）
print('Size of validation set: {}'.format(val_x.shape))  # 打印验证集特征矩阵的形状

BATCH_SIZE = 64  # 批大小设置为 64，每次训练使用 64 条样本

train_set = TIMITDataset(train_x, train_y)  # 使用训练集特征和标签创建训练数据集对象 train_set
val_set = TIMITDataset(val_x, val_y)  # 使用验证集特征和标签创建验证数据集对象 val_set

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)  # 创建训练数据加载器，打乱训练集顺序（shuffle=True）
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)  # 创建验证数据加载器，不打乱顺序（shuffle=False）

del train, train_label, train_x, train_y, val_x, val_y  # 显式删除不再需要的中间变量，释放内存
gc.collect()  # 手动触发垃圾回收，进一步回收内存