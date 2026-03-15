from preparingdata import test  # 从 preparingdata 模块导入测试集特征数组 test（numpy 数组）
import torch  # 引入 PyTorch 主包，用于加载模型和张量运算
from dataset import BATCH_SIZE, TIMITDataset  # 从 dataset 模块导入批大小 BATCH_SIZE 和自定义数据集类 TIMITDataset
from config import model_path, device  # 从 config 模块导入模型权重文件路径 model_path 和 设备 device
from torch.utils.data import DataLoader  # 引入 DataLoader，用于批量加载测试数据
from model import Classifier  # 从 model 模块导入分类器模型类 Classifier

# 创建测试数据集对象
test_set = TIMITDataset(test, None)  # 使用测试特征 test 构建数据集，第二个参数 y 为 None，表示没有标签
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)  # 创建测试集 DataLoader，按 BATCH_SIZE 批量读取，不打乱顺序

# 创建模型并从检查点加载训练好的权重
model = Classifier().to(device)  # 实例化 Classifier 模型并移动到指定设备（CPU/GPU）
model.load_state_dict(torch.load(model_path))  # 从 model_path 指定的文件中加载已训练好的模型参数

predict = []  # 用于保存所有测试样本的预测类别结果的列表
model.eval()  # 将模型切换到评估模式（evaluation mode），关闭 Dropout 等训练特性

with torch.no_grad():  # 在测试阶段关闭梯度计算，减少内存占用并加快推理
    for i, data in enumerate(test_loader):  # 遍历测试数据加载器，i 为批次索引，data 为当前批次输入
        inputs = data  # 测试集没有标签，data 只包含输入特征，赋值给 inputs
        inputs = inputs.to(device)  # 将输入张量移动到 device（CPU/GPU）
        outputs = model(inputs)  # 前向传播，计算当前批次的输出 logits
        _, test_pred = torch.max(outputs, 1)  # 在类别维度上取最大值的索引，得到预测的类别编号 test_pred

        for y in test_pred.cpu().numpy():  # 将预测结果移到 CPU，并转换为 numpy 数组后遍历
            predict.append(y)  # 将每个样本的预测类别 y 追加到预测结果列表 predict 中

# 将预测结果写入 CSV 文件 prediction.csv
with open('prediction.csv', 'w') as f:  # 以写模式打开 prediction.csv 文件，如果不存在则创建
    f.write('Id,Class\n')  # 写入 CSV 文件表头，其中 Id 为样本编号，Class 为预测类别
    for i, y in enumerate(predict):  # 遍历所有预测结果，i 为样本索引，y 为预测类别
        f.write('{},{}\n'.format(i, y))  # 按 "索引,预测类别" 的格式写入每一行
