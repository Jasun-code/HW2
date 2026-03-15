import numpy as np  # 引入 numpy，用于加载 .npy 格式的数据文件并进行数组运算

print('Loading data ...')  # 打印提示信息，表明开始从磁盘加载数据

data_root = './timit_11/'  # 定义数据所在的根目录，包含 train_11.npy、train_label_11.npy、test_11.npy 三个文件
train = np.load(data_root + 'train_11.npy')  # 加载训练集特征数据文件 train_11.npy，得到训练特征矩阵 train（numpy 数组）
train_label = np.load(data_root + 'train_label_11.npy')  # 加载训练集标签文件 train_label_11.npy，得到训练标签向量 train_label
test = np.load(data_root + 'test_11.npy')  # 加载测试集特征数据文件 test_11.npy，得到测试特征矩阵 test

print('Size of training data: {}'.format(train.shape))  # 打印训练集特征矩阵 train 的形状（样本数, 特征维度）
print('Size of testing data: {}'.format(test.shape))  # 打印测试集特征矩阵 test 的形状