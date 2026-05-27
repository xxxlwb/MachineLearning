# 机器学习课程项目作业

> 2026 年春季 · 机器学习课程项目作业归档

本仓库收录本学期机器学习课程的全部项目作业（含数据集与源代码），按章节顺序组织。

## 目录结构

```
机器学习/
├── 第2章_决策树_项目作业/         # 决策树
├── 第4章_贝叶斯模型_项目作业/     # 贝叶斯模型
├── 第6章_神经网络_项目作业/       # 神经网络
├── 第9章_聚类_项目作业/           # 聚类
└── 机器学习大作业_2026年春季/     # 期末大作业
```

## 项目说明

### 第 2 章 · 决策树
- **Task1** — `lenses.txt`：隐形眼镜数据集决策树构建
- **Task2** — `TrainDT.csv` / `TestDT.csv`：决策树训练与测试
- **Task3** — `train/` `test/`：大规模决策树训练与评估

### 第 4 章 · 贝叶斯模型
- **task1** — 垃圾邮件分类（`ham/` 正常邮件、`spam/` 垃圾邮件，`task1.py`）
- **task2** — 中文新闻文本分类（`NBC.py`，`stopwords_cn.txt`）
- **task3** — 贝叶斯网络（`train/` `test/`）

### 第 6 章 · 神经网络
- **Task1** — Logistic 回归马疝病预测（`logistic_regression.py`，`horseColicTraining.txt` / `horseColicTest.txt`）
- **Task2** — 新闻文本分类（`news_classification.py`，`train/` `test/`）
- 含 `build_report.py` 与实验报告

### 第 9 章 · 聚类
- **Task1** — K-Means 地理位置聚类（`Kmeansch10.py`，`places.txt`，`Portland.png`）
- **Task2** — K-Means 通用数据集（`DataSetKMeans1.csv`，`DataSetKMeans2.csv`）

### 期末大作业（机器学习大作业_2026年春季）
- **评分预测** — 电影评分预测（`demo.py`，`train.txt` / `test.txt`，`movie_genres.txt`）
- **序列推荐** — 序列推荐任务（`data/`）
- 含大作业说明与报告模板

## 运行环境

各任务为相互独立的 Python 脚本，建议使用：

```bash
python >= 3.8
numpy
pandas
scikit-learn
matplotlib
```

进入对应任务目录后直接 `python <脚本名>.py` 运行。

## Git 管理

本仓库已配置 `.gitignore`，自动忽略 `__pycache__/`、`.DS_Store`、Jupyter checkpoints、IDE 配置、Python 字节码及模型产物等非源码文件。
