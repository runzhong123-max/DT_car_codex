# DT_car_codex

基于 Car Evaluation 数据集的教学型决策树实验项目。项目从零实现离散属性决策树，使用增益率（Gain Ratio）选择划分属性，并基于验证集进行后剪枝（Post-pruning），最终输出实验指标、对比图和若干可视化结果。

## 项目特点

- 不使用 `sklearn.tree` 决策树本体
- 所有特征按离散类别属性处理
- 严格区分训练集、验证集、测试集
- 支持未剪枝模型与后剪枝模型对比
- 支持最终实验结果导出与可视化

## 数据集

- 数据集名称：Car Evaluation
- 数据文件：`data/car.data`
- 固定列名：
  - `buying`
  - `maint`
  - `doors`
  - `persons`
  - `lug_boot`
  - `safety`
  - `class`
- 目标列：`class`

## 目录结构

```text
DT_car_codex/
├─ data/
│  └─ car.data
├─ results/                      # 运行实验后自动生成
├─ src/
│  ├─ config.py
│  ├─ preprocess.py
│  ├─ tree_metrics.py
│  ├─ tree.py
│  ├─ prune.py
│  ├─ metrics.py
│  ├─ visualization.py
│  ├─ run_phase1.py
│  ├─ run_phase2.py
│  ├─ run_phase3.py
│  ├─ run_phase4.py
│  ├─ run_phase45.py
│  └─ run_experiment.py
└─ README.md
```

## 环境要求

- Python 3.10+
- 推荐使用虚拟环境

项目中实际使用到的主要库：

- `pandas`
- `matplotlib`
- `scikit-learn`

可参考以下方式安装：

```bash
pip install pandas matplotlib scikit-learn
```

## 实验设置

- 随机种子：`42`
- 数据划分：`train / val / test = 60 / 20 / 20`
- 划分方式：分层抽样
- 属性选择标准：增益率 `Gain Ratio`
- 最终保留的后剪枝策略：
  - `metric = "accuracy"`
  - `allow_equal_prune = False`

## 各阶段脚本

### Phase 1：数据读取、统计与划分

```bash
python -m src.run_phase1
```

或：

```bash
python src/run_phase1.py
```

### Phase 2：增益率核心度量与最佳属性选择

```bash
python -m src.run_phase2
```

### Phase 3：未剪枝决策树训练与评估

```bash
python -m src.run_phase3
```

### Phase 4：基于验证集的后剪枝

```bash
python -m src.run_phase4
```

### Phase 4.5：不同剪枝判据与 tie 策略对比

```bash
python -m src.run_phase45
```

### Phase 5：最终实验整合

```bash
python -m src.run_experiment
```

## 最终实验输出

执行 `python -m src.run_experiment` 后，程序会在 `results/` 目录下生成如下文件：

### 指标结果

- `metrics.json`
- `metrics.csv`

### 对比图

- `accuracy_comparison.png`
- `macro_f1_comparison.png`
- `tree_complexity_comparison.png`

### 树结构摘要

- `tree_unpruned.txt`
- `tree_accuracy_strict.txt`

### 测试集可视化

- `confusion_matrix_unpruned.png`
- `confusion_matrix_accuracy_strict.png`
- `classification_report_unpruned.csv`
- `classification_report_accuracy_strict.csv`

### 树层级统计

- `tree_level_summary_unpruned.csv`
- `tree_level_summary_accuracy_strict.csv`
- `tree_level_summary_comparison.png`

## 模型对比对象

最终实验只比较两组模型：

1. `unpruned`
2. `accuracy_strict`

其中 `accuracy_strict` 表示：

- 先在训练集上训练完整未剪枝树
- 再使用验证集进行后剪枝
- 剪枝判据使用 `accuracy`
- 只有当剪枝后分数严格提升时才接受剪枝

## 代码模块说明

- `src/config.py`
  - 项目路径、数据路径、列名、随机种子与划分比例配置
- `src/preprocess.py`
  - 数据读取、基础统计、分层划分、摘要保存
- `src/tree_metrics.py`
  - 熵、条件熵、信息增益、固有值、增益率、最佳划分属性评估
- `src/tree.py`
  - 未剪枝离散决策树的节点类、递归建树、预测与复杂度统计
- `src/prune.py`
  - 基于验证集的后剪枝逻辑
- `src/metrics.py`
  - 实验指标收集与结果导出
- `src/visualization.py`
  - 混淆矩阵、分类报告、树层级统计等可视化与导出
- `src/run_experiment.py`
  - 最终统一实验入口

## 说明

- 本项目优先面向课程实验与教学实现，强调逻辑清晰和结果可复现。
- 当前实现只处理离散属性，不处理连续特征划分。
- 测试集只用于最终评估，不参与剪枝决策。
