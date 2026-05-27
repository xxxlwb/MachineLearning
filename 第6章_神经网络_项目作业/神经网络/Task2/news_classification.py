# -*- coding: utf-8 -*-
"""
Task 2: 使用神经网络完成新闻分类(20 Newsgroups)
=================================================
数据集:
    train_texts.dat : pickle 格式, 包含 11314 篇训练新闻原文(list[str])
    train_labels.txt: 11314 行, 每行 0~19 之间的整数, 表示主题类别
    test_texts.dat  : pickle 格式, 包含 7532 篇测试新闻原文(无标签)

实验流程:
    1) 读取原始文本和标签
    2) 使用 TfidfVectorizer 提取 TF-IDF 特征 (max_features=10000)
    3) 划分一部分训练集作为验证集, 评估模型性能
    4) 构建 MLPClassifier (多层感知机) 进行训练
    5) 预测测试集类别, 将结果保存到 test_labels.txt

模型结构:
    输入层 : 10000 维 TF-IDF 特征
    隐藏层 : 两层全连接 + ReLU 激活 (512 -> 128)
    输出层 : 20 维, softmax (sklearn 自动处理为多分类)
    优化器 : Adam, 初始学习率 0.001
    损失函数: 交叉熵
    正则项 : L2, alpha = 1e-4
    早停   : 在 10% 验证集上若 10 个 epoch 不再改进则停止训练
"""

import os
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


# -------------------------- 数据读取 ---------------------------------

def load_texts(path):
    """读取 pickle 序列化的文本列表."""
    with open(path, 'rb') as f:
        return pickle.load(f)


def load_labels(path):
    """读取标签 txt 文件, 一行一个整数."""
    with open(path, 'r', encoding='utf-8') as f:
        return np.array([int(line.strip()) for line in f if line.strip()])


# -------------------------- 主流程 -----------------------------------

def main():
    base = os.path.dirname(os.path.abspath(__file__))
    train_texts = load_texts(os.path.join(base, 'train', 'train_texts.dat'))
    test_texts  = load_texts(os.path.join(base, 'test',  'test_texts.dat'))
    train_labels = load_labels(os.path.join(base, 'train', 'train_labels.txt'))

    print('训练集文档数:', len(train_texts))
    print('测试集文档数:', len(test_texts))
    print('训练集标签数:', len(train_labels), '  类别:', sorted(set(train_labels.tolist())))

    # ---------- 1. TF-IDF 特征提取 -----------------------------------
    print('\n[1/3] 提取 TF-IDF 特征 ...')
    vectorizer = TfidfVectorizer(
        max_features=10000,
        stop_words='english',
        sublinear_tf=True,          # 用 1+log(tf) 替代 tf, 抑制高频词
        ngram_range=(1, 1),
    )
    # 用全部文本拟合词表, 让训练/测试共享同一套特征空间
    vectorizer.fit(train_texts + test_texts)
    X_train_full = vectorizer.transform(train_texts)
    X_test       = vectorizer.transform(test_texts)
    print('  训练特征矩阵:', X_train_full.shape)
    print('  测试特征矩阵:', X_test.shape)

    # ---------- 2. 训练/验证集划分 -----------------------------------
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_full, train_labels,
        test_size=0.1, random_state=42, stratify=train_labels
    )
    print('\n[2/3] 训练 MLP 神经网络 (训练: {}, 验证: {}) ...'
          .format(X_tr.shape[0], X_val.shape[0]))

    # ---------- 3. 构建并训练 MLP ------------------------------------
    clf = MLPClassifier(
        hidden_layer_sizes=(512, 128),
        activation='relu',
        solver='adam',
        learning_rate_init=0.001,
        alpha=1e-4,
        batch_size=128,
        max_iter=50,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=42,
        verbose=True,
    )
    clf.fit(X_tr, y_tr)

    val_pred = clf.predict(X_val)
    val_acc  = accuracy_score(y_val, val_pred)
    print('\n验证集准确率 = {:.4f}'.format(val_acc))
    print('\n验证集详细分类报告:')
    print(classification_report(y_val, val_pred, digits=4))

    # ---------- 4. 用全部训练数据重新训练再预测测试集 ----------------
    print('\n[3/3] 用全部训练数据重新训练并预测测试集 ...')
    clf_final = MLPClassifier(
        hidden_layer_sizes=(512, 128),
        activation='relu',
        solver='adam',
        learning_rate_init=0.001,
        alpha=1e-4,
        batch_size=128,
        max_iter=50,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=42,
        verbose=False,
    )
    clf_final.fit(X_train_full, train_labels)
    test_pred = clf_final.predict(X_test)

    # ---------- 5. 保存预测结果 --------------------------------------
    out_path = os.path.join(base, 'test_labels.txt')
    with open(out_path, 'w', encoding='utf-8') as f:
        for label in test_pred:
            f.write('{}\n'.format(int(label)))
    print('\n测试集预测结果已保存到:', out_path)
    print('共写入 {} 行'.format(len(test_pred)))


if __name__ == '__main__':
    main()
