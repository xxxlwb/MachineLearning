# -*- coding: utf-8 -*-
"""
Task 1: 使用Logistic回归估计马疝病的死亡率
================================================
算法原理:
    Logistic回归通过 sigmoid 函数 g(z) = 1 / (1 + exp(-z)) 将线性组合
    z = w·x + b 映射到 (0, 1) 区间, 表示样本属于正类的概率.
    模型参数通过最大化对数似然(等价于最小化交叉熵损失)进行学习:
        L(w) = sum_i [ y_i log h(x_i) + (1 - y_i) log(1 - h(x_i)) ]
    本文采用批量梯度上升/随机梯度上升来更新权重:
        w := w + alpha * x_i * (y_i - h(x_i))

数据集说明:
    horseColicTraining.txt: 训练集, 299 行(实际有效行 298),
        每行 22 列(前 21 列为特征, 第 22 列为类别标签).
    horseColicTest.txt:    测试集, 部分样本特征缺失, 末列为标签.
    缺失值统一以 0 填充(不影响梯度更新, 同时 sigmoid(0)=0.5 对预测无倾向).
"""

import numpy as np
import os

# -------------------------- 基础工具函数 -----------------------------

def sigmoid(z):
    """sigmoid 激活函数, 做数值裁剪防止溢出."""
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def load_dataset(filename):
    """读取 horseColic*.txt 文件, 返回特征矩阵和标签向量."""
    data, labels = [], []
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            # 一些行可能用空格分隔, 做一次兼容处理
            if len(parts) < 22:
                parts = line.split()
            if len(parts) < 22:
                continue
            features = [float(x) for x in parts[:21]]
            label = float(parts[21])
            data.append(features)
            labels.append(label)
    return np.array(data, dtype=np.float64), np.array(labels, dtype=np.float64)


# -------------------------- 训练算法 ---------------------------------

def grad_ascent(data_mat, label_vec, alpha=0.001, num_iter=500):
    """批量梯度上升求解权重."""
    m, n = data_mat.shape
    # 在特征矩阵前面加一列 1, 对应偏置项 b
    X = np.hstack([np.ones((m, 1)), data_mat])
    y = label_vec.reshape(-1, 1)
    weights = np.zeros((n + 1, 1))
    for _ in range(num_iter):
        h = sigmoid(X @ weights)
        error = y - h
        weights += alpha * (X.T @ error) / m   # 取平均, 数值更稳定
    return weights.flatten()


def stoc_grad_ascent(data_mat, label_vec, num_iter=500, seed=None):
    """改进的随机梯度上升: 学习率随迭代下降, 样本随机选择."""
    m, n = data_mat.shape
    X = np.hstack([np.ones((m, 1)), data_mat])
    y = label_vec
    weights = np.zeros(n + 1)
    rng = np.random.default_rng(seed)
    for j in range(num_iter):
        idx_pool = list(range(m))
        for i in range(m):
            # 学习率随着迭代逐步衰减, 但不会衰减到 0
            alpha = 4.0 / (1.0 + j + i) + 0.01
            k = rng.integers(0, len(idx_pool))
            rand_idx = idx_pool[k]
            h = sigmoid(np.dot(X[rand_idx], weights))
            error = y[rand_idx] - h
            weights += alpha * error * X[rand_idx]
            idx_pool.pop(k)
    return weights


# -------------------------- 预测与评估 -------------------------------

def classify(x, weights):
    """根据训练得到的权重对单个样本做二分类预测."""
    x_aug = np.insert(x, 0, 1.0)
    prob = sigmoid(np.dot(x_aug, weights))
    return 1.0 if prob > 0.5 else 0.0


def evaluate(test_X, test_y, weights):
    preds = np.array([classify(x, weights) for x in test_X])
    accuracy = np.mean(preds == test_y)
    return accuracy, preds


# -------------------------- 主流程 -----------------------------------

def main():
    base = os.path.dirname(os.path.abspath(__file__))
    train_X, train_y = load_dataset(os.path.join(base, 'horseColicTraining.txt'))
    test_X,  test_y  = load_dataset(os.path.join(base, 'horseColicTest.txt'))

    print('训练集形状: ', train_X.shape, ' 标签:', train_y.shape)
    print('测试集形状: ', test_X.shape, ' 标签:', test_y.shape)

    # 对特征做 z-score 标准化, 避免量纲差异导致梯度震荡
    mu  = train_X.mean(axis=0)
    std = train_X.std(axis=0)
    std[std == 0] = 1.0
    train_Xn = (train_X - mu) / std
    test_Xn  = (test_X  - mu) / std

    # --- 方法 1: 批量梯度上升 ----------------------------------------
    weights_bgd = grad_ascent(train_Xn, train_y, alpha=0.1, num_iter=5000)
    acc_bgd, _  = evaluate(test_Xn, test_y, weights_bgd)
    print('\n[批量梯度上升] 测试集准确率 = {:.4f}, 错误率 = {:.4f}'
          .format(acc_bgd, 1 - acc_bgd))

    # --- 方法 2: 改进的随机梯度上升 ----------------------------------
    # 对多次随机训练取平均, 让结果更稳定
    n_runs   = 10
    acc_list = []
    for run in range(n_runs):
        w = stoc_grad_ascent(train_Xn, train_y, num_iter=500, seed=run)
        acc, _ = evaluate(test_Xn, test_y, w)
        acc_list.append(acc)
    avg_acc = np.mean(acc_list)
    print('\n[改进随机梯度上升] {} 次平均准确率 = {:.4f}, 平均错误率 = {:.4f}'
          .format(n_runs, avg_acc, 1 - avg_acc))
    print('每次测试准确率: ', ['{:.4f}'.format(a) for a in acc_list])


if __name__ == '__main__':
    main()
