import numpy as np  # 引入 numpy，用于数值运算（本文件中虽然未直接使用，但与整体工程风格保持一致）
import torch  # 引入 PyTorch 主包，用于保存模型等操作
import torch.nn as nn  # 引入 torch.nn，虽然此处未直接用到，但与训练相关的一般会使用该模块
from model import Classifier, get_device  # 从 model 模块导入分类器 Classifier 和 获取设备函数 get_device
from config import model, num_epoch, learning_rate, model_path, optimizer, criterion  # 从 config 中导入已经配置好的模型、训练轮数、学习率、模型路径、优化器和损失函数
from dataset import train_loader, train_set, val_set, val_loader  # 从 dataset 模块导入训练/验证集及其对应的 DataLoader

# 开始训练过程
device = get_device()  # 调用 get_device() 获取当前使用的设备（'cuda' 或 'cpu'），并赋值给 device
best_acc = 0.0  # 初始化最佳验证集准确率 best_acc 为 0，用于记录训练过程中最好的模型表现

for epoch in range(num_epoch):  # 外层循环，遍历每一个训练轮次，总共 num_epoch 轮
    train_acc = 0.0  # 本轮训练集累计正确预测数量（初始化为 0）
    train_loss = 0.0  # 本轮训练集累计损失值（初始化为 0）
    val_acc = 0.0  # 本轮验证集累计正确预测数量（初始化为 0）
    val_loss = 0.0  # 本轮验证集累计损失值（初始化为 0）

    # 训练阶段
    model.train()  # 将模型设置为训练模式（启用 Dropout / BatchNorm 的训练行为）
    for i, data in enumerate(train_loader):  # 遍历训练数据加载器 train_loader，i 为批次索引，data 为一个批次的数据
        inputs, labels = data  # data 是一个 (inputs, labels) 元组，inputs 为输入特征，labels 为对应标签
        inputs, labels = inputs.to(device), labels.to(device)  # 将输入和标签都拷贝到指定 device（CPU 或 GPU）上
        optimizer.zero_grad()  # 清空上一轮迭代中累积的梯度
        outputs = model(inputs)  # 前向传播，得到当前批次的模型输出 outputs（logits）
        batch_loss = criterion(outputs, labels)  # 计算当前批次的损失值 batch_loss（交叉熵损失）
        _, train_pred = torch.max(outputs, 1)  # 在类别维度上取最大值的索引，得到预测类别 train_pred
        batch_loss.backward()  # 反向传播，计算梯度
        optimizer.step()  # 使用优化器根据梯度更新模型参数

        train_acc += (train_pred.cpu() == labels.cpu()).sum().item()  # 将预测正确的样本数量累加到 train_acc 中
        train_loss += batch_loss.item()  # 将当前批次的损失标量累加到 train_loss 中

    # 验证阶段
    if len(val_set) > 0:  # 如果验证集非空，则进行验证
        model.eval()  # 将模型切换到评估模式（关闭 Dropout 等）
        with torch.no_grad():  # 在验证阶段不需要计算梯度，使用 no_grad 提升速度并节省显存
            for i, data in enumerate(val_loader):  # 遍历验证数据加载器 val_loader
                inputs, labels = data  # 取出一个批次的输入和标签
                inputs, labels = inputs.to(device), labels.to(device)  # 将输入和标签移动到指定设备
                outputs = model(inputs)  # 前向传播，得到验证批次的输出
                batch_loss = criterion(outputs, labels)  # 计算当前批次的验证损失
                _,val_pred = torch.max(outputs, 1)  # 取出预测的类别索引 val_pred

                val_acc += (val_pred.cpu() == labels.cpu()).sum().item()  # 累加当前批次预测正确的数量到 val_acc
                val_loss += batch_loss.item()  # 累加当前批次的损失到 val_loss

            # 打印当前 epoch 的训练与验证指标
            print('[{:03d}/{:03d}] Train Acc: {:3.6f} Loss: {:3.6f} | Val Acc: {:3.6f} loss: {:3.6f}'.format(
                epoch + 1,  # 当前是第几轮（从 1 开始计数）
                num_epoch,  # 总训练轮数
                train_acc / len(train_set),  # 训练集平均准确率（正确数 / 训练样本数）
                train_loss / len(train_loader),  # 训练集平均损失（累计损失 / 批次数）
                val_acc / len(val_set),  # 验证集平均准确率
                val_loss / len(val_loader)  # 验证集平均损失
            ))

            # 如果本轮验证集准确率优于历史最佳，则保存当前模型参数
            if val_acc > best_acc:  # 比较当前累计正确数 val_acc 与历史最佳 best_acc
                best_acc = val_acc  # 更新最佳验证正确数
                torch.save(model.state_dict(), model_path)  # 将当前模型的参数字典保存到 model_path 指定的文件
                print('saving model with acc {:.3f}'.format(best_acc / len(val_set)))  # 打印提示信息，显示最佳验证准确率
    else:
        # 如果没有划分验证集（len(val_set) == 0），只打印训练集指标
        print('[{:03d}/{:03d}] Train Acc: {:3.6f} Loss: {:3.6f}'.format(
            epoch + 1,  # 当前轮数
            num_epoch,  # 总轮数
            train_acc / len(train_set),  # 训练集平均准确率
            train_loss / len(train_loader)  # 训练集平均损失
        ))

# 若完全没有验证集，则在训练结束后保存最后一轮模型
if len(val_set) == 0:  # 检查验证集是否为空
    torch.save(model.state_dict(), model_path)  # 保存最后一轮训练得到的模型参数
    print('saving model at last epoch')  # 打印提示，说明保存的是最后一轮模型