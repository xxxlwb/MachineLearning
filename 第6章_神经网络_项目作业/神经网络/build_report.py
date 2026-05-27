# -*- coding: utf-8 -*-
"""根据 Task1/Task2 的代码与结果生成实验报告 (.docx)."""

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

doc = Document()

# 设置全局字体为宋体, 兼顾英文
style = doc.styles['Normal']
style.font.name = 'Times New Roman'
style.font.size = Pt(11)
style.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')


def add_heading(text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = 'Times New Roman'
        run.element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
        run.font.color.rgb = RGBColor(0, 0, 0)
    return h


def add_para(text, bold=False, italic=False, indent_cm=0):
    p = doc.add_paragraph()
    if indent_cm:
        p.paragraph_format.first_line_indent = Cm(indent_cm)
    run = p.add_run(text)
    run.font.name = 'Times New Roman'
    run.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    run.font.size = Pt(11)
    run.bold = bold
    run.italic = italic
    return p


def add_code(code):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.5)
    run = p.add_run(code)
    run.font.name = 'Consolas'
    run.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    run.font.size = Pt(9)
    return p


# ============================== 封面 ==================================
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run('神经网络 项目作业 实验报告')
run.font.name = 'Times New Roman'
run.element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
run.font.size = Pt(22)
run.bold = True

sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = sub.add_run('—— Logistic 回归与神经网络 ——')
run.font.name = 'Times New Roman'
run.element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
run.font.size = Pt(14)

doc.add_paragraph()

# ============================== 任务一 ================================
add_heading('任务一：使用 Logistic 回归估计马疝病的死亡率', level=1)

add_heading('1.1 算法原理', level=2)
add_para(
    'Logistic 回归是一种用于二分类的广义线性模型. 它假设样本属于正类的概率由 '
    'sigmoid 函数给出:',
    indent_cm=0.8)
add_code('    h_w(x) = sigmoid(w · x + b) = 1 / (1 + exp(-(w · x + b)))')
add_para(
    '其中 w 为权重向量, b 为偏置. 模型通过最大化对数似然函数(等价于最小化交叉熵)'
    '来求解最优参数:',
    indent_cm=0.8)
add_code('    L(w) = Σ_i [ y_i log h_w(x_i) + (1 - y_i) log (1 - h_w(x_i)) ]')
add_para(
    '对 w 求偏导后可得简洁的更新公式(梯度上升):',
    indent_cm=0.8)
add_code('    w := w + α · X^T · (y - h_w(X))')
add_para(
    '本实验同时实现了两种迭代方式: (a) 批量梯度上升 BGD; '
    '(b) 改进的随机梯度上升 SGD —— 每次迭代随机抽取一个样本, 学习率随迭代次数递减, '
    '兼顾收敛速度和稳定性.',
    indent_cm=0.8)

add_heading('1.2 数据预处理', level=2)
add_para(
    '·  训练集 horseColicTraining.txt: 299 条样本, 21 维特征, 第 22 列为标签.',
    indent_cm=0.8)
add_para(
    '·  测试集 horseColicTest.txt: 67 条样本(原始 69 条, 部分行为空被剔除).',
    indent_cm=0.8)
add_para(
    '·  缺失值处理: 数据文件中已用 0 填充缺失特征, 原因为: '
    '①  与 0 相乘不会影响权重更新; '
    '② sigmoid(0)=0.5, 对预测无任何倾向性; '
    '③ 真实特征极少为 0, 0 可视为"特殊占位值". '
    '·  标签缺失的训练样本直接丢弃.',
    indent_cm=0.8)
add_para(
    '·  特征量纲差异较大(如体温 38、心率 66、白蛋白 8.4 等), 训练前对特征做 '
    'z-score 标准化 (x - μ) / σ, 以加速梯度收敛.',
    indent_cm=0.8)

add_heading('1.3 实验设置', level=2)
add_para('·  BGD : 学习率 α = 0.1, 迭代次数 = 5000.', indent_cm=0.8)
add_para('·  SGD : 学习率 α = 4/(1+j+i) + 0.01 (动态衰减), 内外两层共 500 × m 次迭代.', indent_cm=0.8)
add_para('·  评估: 在测试集上计算预测准确率 acc 与错误率 err = 1 - acc.', indent_cm=0.8)
add_para('·  对 SGD 重复 10 次取平均(每次使用不同随机种子), 减小随机性影响.', indent_cm=0.8)

add_heading('1.4 实验结果', level=2)
table = doc.add_table(rows=3, cols=3)
table.style = 'Light Grid Accent 1'
hdr = table.rows[0].cells
hdr[0].text = '方法'
hdr[1].text = '测试集准确率'
hdr[2].text = '测试集错误率'
table.rows[1].cells[0].text = '批量梯度上升 BGD'
table.rows[1].cells[1].text = '0.7164'
table.rows[1].cells[2].text = '0.2836'
table.rows[2].cells[0].text = '改进随机梯度上升 SGD (10次平均)'
table.rows[2].cells[1].text = '0.7209'
table.rows[2].cells[2].text = '0.2791'

add_para('')
add_para(
    '从结果看, 改进的随机梯度上升与批量梯度上升在测试集上准确率接近 (~72%), 与该数据集'
    '的常见基准结果(70%-75%) 吻合. 随机梯度上升收敛速度更快, 单次迭代代价更低, 适合大规模数据; '
    '批量梯度上升结果稳定, 但每轮迭代需遍历全部样本.',
    indent_cm=0.8)

add_heading('1.5 结果分析与讨论', level=2)
add_para(
    '·  数据集本身缺失值多、样本量小, 受噪声影响较大, 因此准确率天花板较低.',
    indent_cm=0.8)
add_para(
    '·  特征标准化对收敛速度和精度都有明显提升, 未做标准化时 BGD 准确率仅 50% 上下.',
    indent_cm=0.8)
add_para(
    '·  SGD 的多次结果有小幅波动(最低 0.7164, 最高 0.7313), 说明随机抽样和学习率衰减'
    '对结果稍有影响, 多次平均可得到更稳定的评估指标.',
    indent_cm=0.8)

doc.add_page_break()


# ============================== 任务二 ================================
add_heading('任务二：使用神经网络完成新闻分类', level=1)

add_heading('2.1 数据集说明', level=2)
add_para(
    '·  20 Newsgroups 文本分类数据集, 共 20 个新闻主题(标签 0~19).',
    indent_cm=0.8)
add_para(
    '·  训练集: train_texts.dat 11314 篇新闻原文, train_labels.txt 对应类别标签.',
    indent_cm=0.8)
add_para(
    '·  测试集: test_texts.dat 7532 篇新闻原文, 不提供标签, 需自行预测.',
    indent_cm=0.8)

add_heading('2.2 实验流程', level=2)
add_para('整体流程分四步:', indent_cm=0.8)
add_para('(1) 读取原始文本和标签;', indent_cm=0.8)
add_para('(2) TF-IDF 特征提取, 将每篇文档表示为 10000 维稀疏向量;', indent_cm=0.8)
add_para('(3) 构建并训练 MLP 神经网络;', indent_cm=0.8)
add_para('(4) 在测试集上预测, 输出 test_labels.txt.', indent_cm=0.8)

add_heading('2.3 特征提取 (TF-IDF)', level=2)
add_para(
    'TF-IDF 用词频 TF 与逆文档频率 IDF 的乘积衡量词对文档的重要性:',
    indent_cm=0.8)
add_code('    TF-IDF(t, d) = TF(t, d) · IDF(t),  IDF(t) = log( N / df(t) )')
add_para(
    '其中 N 为语料总文档数, df(t) 为包含词 t 的文档数. 高频但普遍存在的词(stop words)'
    '会得到较低的权重, 真正能区分主题的词权重则更高.',
    indent_cm=0.8)
add_para('本实验中关键参数:', indent_cm=0.8)
add_para('·  max_features = 10000, 仅保留出现频次最高的 1 万个词;', indent_cm=0.8)
add_para('·  stop_words = "english", 去除常见英文停用词;', indent_cm=0.8)
add_para(
    '·  sublinear_tf = True, 使用 1 + log(tf) 替代 tf, 抑制极高词频的影响;',
    indent_cm=0.8)
add_para(
    '·  ngram_range = (1, 1), 仅使用一元词(可拓展为 (1,2) 引入 bigram 提升精度).',
    indent_cm=0.8)
add_para(
    '为保证训练/测试共享同一词表, 用 train + test 全部文本拟合 vectorizer.',
    indent_cm=0.8)

add_heading('2.4 模型结构与训练策略', level=2)
add_para('使用 sklearn 的 MLPClassifier 构建神经网络, 结构如下:', indent_cm=0.8)

table2 = doc.add_table(rows=5, cols=2)
table2.style = 'Light Grid Accent 1'
rows = [
    ('网络层', '配置'),
    ('输入层', '10000 维 TF-IDF 特征'),
    ('隐藏层 1', '全连接 512 个神经元, ReLU 激活'),
    ('隐藏层 2', '全连接 128 个神经元, ReLU 激活'),
    ('输出层', '20 个神经元, Softmax(交叉熵损失)'),
]
for i, (a, b) in enumerate(rows):
    table2.rows[i].cells[0].text = a
    table2.rows[i].cells[1].text = b

add_para('')
add_para('训练超参数:', indent_cm=0.8)
add_para('·  优化器: Adam, 初始学习率 0.001;', indent_cm=0.8)
add_para('·  L2 正则: alpha = 1e-4, 抑制过拟合;', indent_cm=0.8)
add_para('·  批大小: 128, 最大 epoch: 50;', indent_cm=0.8)
add_para(
    '·  早停 early_stopping=True, 在 10% 内部验证集上若连续 10 轮无改进则停止训练.',
    indent_cm=0.8)
add_para(
    '·  在主流程中, 先用 90/10 划分评估模型, 再用全部训练数据重新训练得到最终模型用于'
    '预测测试集.',
    indent_cm=0.8)

add_heading('2.5 实验结果', level=2)
add_para(
    '·  在 10% 划分的验证集 (1132 篇) 上的准确率: 90.81%.',
    indent_cm=0.8)
add_para(
    '·  训练 16 个 epoch 后早停(损失从 1.96 降至 0.005, 验证集准确率最高 92.15%).',
    indent_cm=0.8)
add_para(
    '·  验证集各类别 macro F1 = 0.909, weighted F1 = 0.910, 各类别表现均较均衡.',
    indent_cm=0.8)
add_para(
    '·  在全部 11314 篇文档上重新训练后, 对 7532 篇测试集做预测, '
    '结果保存到 test_labels.txt, 每行一个 0~19 的整数, 共 7532 行.',
    indent_cm=0.8)

add_para('部分类别详细指标(摘自验证集分类报告):', indent_cm=0.8)
table3 = doc.add_table(rows=6, cols=4)
table3.style = 'Light Grid Accent 1'
rows = [
    ('类别', 'precision', 'recall', 'f1-score'),
    ('14',   '1.0000',   '0.9661', '0.9828'),
    ('17',   '1.0000',   '0.9821', '0.9910'),
    ('18',   '1.0000',   '0.9362', '0.9670'),
    ('1 (噪声较多)', '0.6835', '0.9310', '0.7883'),
    ('macro avg', '0.9152', '0.9068', '0.9091'),
]
for i, row in enumerate(rows):
    for j, c in enumerate(row):
        table3.rows[i].cells[j].text = c

add_heading('2.6 结果分析与改进思路', level=2)
add_para(
    '·  TF-IDF + MLP 可在 20 Newsgroups 数据集上达到约 90% 的验证准确率, '
    '说明经典文本特征 + 浅层神经网络仍是强基线.',
    indent_cm=0.8)
add_para(
    '·  类别 1 (comp.graphics 等) 的 precision 偏低, 推测因相关计算机主题间词汇高度重叠, '
    '存在天然的混淆.',
    indent_cm=0.8)
add_para(
    '·  改进方向: (a) 加入 bigram (ngram_range=(1,2)); '
    '(b) 增大 max_features 或使用 Word2Vec/BERT 等更强表示; '
    '(c) 使用更深的网络结构或卷积/Transformer 模型.',
    indent_cm=0.8)

doc.add_page_break()

# ============================== 总结 ==================================
add_heading('三、总结', level=1)
add_para(
    '本次作业完成了两个任务: 任务一中用 Python+NumPy 从零实现了 Logistic 回归算法, '
    '在马疝病数据集上达到约 72% 的准确率, 加深了对梯度上升与 sigmoid 概率模型的理解; '
    '任务二中采用 TF-IDF + MLP 神经网络对 20 类新闻进行分类, 在内部验证集上准确率达到 '
    '90.81%, 并完成了 7532 篇测试样本的预测. 整体实验巩固了"特征工程 + 模型训练 + '
    '调参验证"的完整机器学习流程, 也体现了神经网络相对于线性模型在复杂高维任务上的优势.',
    indent_cm=0.8)

add_heading('附录: 文件清单', level=2)
add_para('Task1/logistic_regression.py  : Logistic 回归实现与测试', indent_cm=0.5)
add_para('Task2/news_classification.py  : TF-IDF + MLP 新闻分类实现', indent_cm=0.5)
add_para('Task2/test_labels.txt         : 7532 行预测结果, 每行一个 0~19 整数', indent_cm=0.5)


import os
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '实验报告.docx')
doc.save(out_path)
print('实验报告已生成:', out_path)
