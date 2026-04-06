# PUDF-Vision：将 DDS-MAE 课程学习框架迁移到视觉分类任务

> 将 [cl-irt](https://github.com/nd-ball/cl-irt) 仓库中的 PUDF/DDS-MAE NLP 课程学习框架，完整迁移到 **ResNet-18 + ImageNet** 视觉分类任务上。

---

## 目录

- [背景与动机](#背景与动机)
- [核心概念](#核心概念)
- [项目结构](#项目结构)
- [Phase 1：Artificial Crowd + IRT 难度估计](#phase-1artificial-crowd--irt-难度估计)
- [Phase 2：DDS-MAE 训练调度](#phase-2dds-mae-训练调度)
- [Phase 3：评估与可视化](#phase-3评估与可视化)
- [运行指南](#运行指南)
- [配置说明](#配置说明)
- [设计决策与原论文对应关系](#设计决策与原论文对应关系)

---

## 背景与动机

**PUDF（Psychology-based Unified Dynamic Framework）** 是一套基于项目反应理论（IRT）的动态课程学习框架，原论文将其应用于 GLUE benchmark 上的预训练语言模型微调。其核心思想是：

1. **用 IRT 量化每个训练样本的难度**（item difficulty β）
2. **在训练过程中动态估计当前模型的能力**（ability θ）
3. **只让模型学习"刚好比自己难一点"的样本**（DDS-MAE 采样窗口）

本项目将这套 pipeline 从 NLP 场景完整迁移到**视觉分类**任务，目标模型为 ResNet-18，数据集为 ImageNet（1000类，~128万训练图像）。

---

## 核心概念

### IRT（Item Response Theory）

1PL IRT 模型定义一个模型（"考生"）答对某个样本（"题目"）的概率为：

$$P(\text{correct} \mid \theta, \beta) = \sigma(\theta - \beta) = \frac{1}{1 + e^{-(\theta - \beta)}}$$

- **β（difficulty）**：样本难度，越大越难
- **θ（ability）**：模型当前能力，越大能力越强
- 当 θ = β 时，答对概率恰好为 50%，此时**信息量最大**

### DDS-MAE 采样策略

每个 epoch 开始时，选取满足以下条件的训练样本进入当前 batch：

$$\theta + \text{lower\_bound} \leq \beta \leq \theta + \text{upper\_bound}$$

即选择"难度略低于到略高于当前能力"的样本，避免学太简单（低信息量）或太难（无法有效学习）的样本。

---

## 项目结构

```
pudf_vision/
├── config.yaml                     # 全局配置（所有超参数集中管理）
├── utils.py                        # 公用工具（logger、AverageMeter、checkpoint等）
│
├── phase1_difficulty/
│   ├── train_crowd.py              # 训练 artificial crowd（多模型、多seed）
│   ├── collect_responses.py        # 批量推理，收集 0/1 response patterns
│   ├── fit_irt.py                  # 调用 py-irt 拟合，提取 difficulty_map.json
│   └── visualize_difficulty.py     # 难度分布直方图、按类别统计
│
├── phase2_pudf_train/
│   ├── models.py                   # 模型工厂（resnet18/50/vgg16/mobilenet等）
│   ├── dataset.py                  # ImageNetWithDifficulty + CalibrationSubset
│   ├── irt_ability.py              # 在线 θ 估计（MAP 优化，移植自 irt_scoring.py）
│   ├── dds_sampler.py              # DDSSampler / NaiveCLSampler / StandardSampler
│   ├── train_pudf.py               # PUDF 主训练循环（theta / naive_cl 策略）
│   └── train_baseline.py           # Standard baseline 入口
│
└── phase3_eval/
    ├── evaluate.py                 # Top-1 / Top-5 测试集评估 + 结果表格
    └── plot_results.py             # 训练曲线、θ 轨迹、采样数变化、对比图
```

**代码规模**：13 个 Python 文件，共约 2660 行。

---

## Phase 1：Artificial Crowd + IRT 难度估计

### 目标

为 ImageNet 每个训练样本打上 IRT difficulty 标签，保存为 `difficulty_map.json`。

### Step 1：训练 Artificial Crowd（`train_crowd.py`）

构建一组多样化的"考生模型"，多样性来源于：

| 类型 | 模型 | 说明 |
|------|------|------|
| 预训练直接用 | ResNet-18/50, VGG-16, MobileNetV2, EfficientNet-B0 | torchvision 官方权重，不再训练 |
| 末层微调 | ResNet-18 × 2 seeds | 冻结 backbone，只训练 FC，3 epochs |
| 从头训练低精度 | ResNet-18 × 3 seeds | 随机初始化，5 epochs，准确率低但多样 |

共 **10 个 subject**，覆盖高、中、低三种精度区间，使 IRT 能从不同方向拟合难度。

每个 crowd 成员保存为 `crowd_models/<subject_id>.pth`，并生成 `crowd_manifest.json` 索引。

支持参数：
- `--dry-run`：仅保存预训练权重，跳过所有训练（快速测试）
- `--output-dir`：覆盖输出路径

### Step 2：收集 Response Patterns（`collect_responses.py`）

对每个 crowd 成员，在 ImageNet 训练集（默认取 10 万张子集）上批量推理，记录：

```
responses["n01440764/n01440764_10026"] = 1   # 分类正确
responses["n01443537/n01443537_10013"] = 0   # 分类错误
```

输出格式与 py-irt 兼容：

```json
{"subject_id": "resnet18_seed42_ep0", "responses": {"n01440764/n01440764_10026": 1, ...}}
```

- 子集索引固定保存为 `response_subset_indices.json`，Phase 2 可复用同一批样本 ID
- 支持 `--force` 重新推理，或跳过已存在的结果

### Step 3：IRT 拟合（`fit_irt.py`）

三步完成：

1. **合并**：将所有 `responses/<subject_id>.json` 合并为单个 `.jsonlines` 文件
2. **拟合**：调用 `py_irt.training.IrtModelTrainer` 训练 1PL IRT 模型（默认 2000 epochs）
3. **提取**：从 `best_params["item_ids"]` + `best_params["diff"]` 构建难度字典

```python
# 输出格式
{
  "n01440764/n01440764_10026": -1.83,   # 易（几乎所有模型都答对）
  "n02172182/n02172182_4326":   2.41,   # 难（几乎所有模型都答错）
  ...
}
```

同时保存 `subject_abilities.json`（各模型能力排名，可用于验证 crowd 多样性）。

支持 `--skip-merge` / `--skip-fit` 跳过已完成的步骤，便于断点续跑。

### Step 4：可视化（`visualize_difficulty.py`）

输出三张图：

| 图片 | 内容 |
|------|------|
| `difficulty_histogram.png` | 全量难度分布直方图，标注均值/中位数 |
| `difficulty_by_class_bar.png` | 最易/最难各 30 个类别的均值难度条形图 |
| `difficulty_by_class_box.png` | 最易/最难各 20 个类别的难度箱线图 |

同时输出 `difficulty_stats.json` 记录 min/max/mean/std/p25/p75 等统计量。

---

## Phase 2：DDS-MAE 训练调度

### 核心模块

#### `dataset.py`：带难度标注的 Dataset

`ImageNetWithDifficulty` 继承 `torchvision.datasets.ImageFolder`，每条样本返回：

```python
(image_tensor, label, sample_id, difficulty)
# e.g. (Tensor[3,224,224], 0, "n01440764/n01440764_10026", -1.83)
```

`CalibrationSubset` 在初始化时从训练集中固定采样一个子集（默认 5000 张），用于每轮 θ 估计，全程不变。

#### `irt_ability.py`：在线 θ 估计

直接移植自 `PUDF_GLUE/irt_scoring.py`，核心是 MAP 估计：

```python
def calculate_theta(difficulties, response_pattern, num_obs=-1):
    """
    response_pattern: list of ±1 (1=correct, -1=wrong)
    使用 Nelder-Mead 优化求解最大后验概率估计
    """
```

增加了 `MonotonicThetaTracker`，实现单调递增约束（与原代码的 `prev_cap/cur_cap` 逻辑等价）：当本轮估计的 θ 低于上一轮时，强制在上一轮基础上增加 0.1，避免训练窗口"回退"。

在线估计流程：

```
每轮开始 → 在 calibration_loader 上推理 → 收集(difficulty, 正确/错误) → 
转换为 ±1 编码 → calculate_theta() → MonotonicThetaTracker.update() → 
得到本轮有效 θ
```

#### `dds_sampler.py`：三种采样策略

**1. DDSSampler（PUDF 策略）**

```python
# 筛选窗口内的样本
selected = np.where(
    (difficulties >= θ + lower_bound) & (difficulties <= θ + upper_bound)
)[0]
# 若窗口内样本不足 min_samples，自动扩展到难度距离最近的 min_samples 个
```

可选：按 IRT 信息函数 $I(\theta,\beta) = P(1-P)$ 加权采样，让 β≈θ 的样本被优先选中。

**2. NaiveCLSampler（静态课程基线）**

NAACL-19 线性 pacing：按难度升序排列所有样本，第 t 轮使用前 $c(t) \cdot N$ 个：

$$c(t) = \min\left(1,\ t \cdot \frac{1 - c_0}{T_{\text{competency}}} + c_0\right), \quad c_0 = 0.01$$

**3. StandardSampler（标准随机基线）**

等价于 `DataLoader(shuffle=True)`，不做任何难度过滤。

#### `train_pudf.py`：主训练循环

每个 epoch 的执行顺序：

```
1. estimate_ability() → 得到 θ_raw
2. MonotonicThetaTracker.update(θ_raw) → 得到 θ_used
3. sampler.update(epoch, θ_used) → 更新本轮训练集
4. train_epoch() → 在筛选后的数据上训练
5. validate() → 在完整 val 集上评估
6. 保存 checkpoint + training_stats.json
```

每轮记录：`train_loss / val_loss / val_acc / n_train_samples / theta_raw / theta_used / epoch_time`

---

## Phase 3：评估与可视化

### `evaluate.py`

一次性评估三个策略的 best checkpoint：

```bash
python phase3_eval/evaluate.py --config config.yaml --all
```

输出：

```
============================================================
Strategy      Epoch   Top-1   Top-5
------------------------------------------------------------
PUDF          87      69.84%  89.21%
Naive CL      91      68.12%  88.73%
Standard      90      67.45%  88.10%
============================================================
```

结果保存为 `eval/eval_results.json`。

### `plot_results.py`

读取各策略的 `training_stats.json`，生成：

| 图片 | 内容 |
|------|------|
| `loss_curves.png` | 训练/验证 loss 曲线对比 |
| `accuracy_curves.png` | 验证 Top-1 精度曲线对比 |
| `theta_curves.png` | PUDF 策略的 θ 轨迹（原始值 vs 单调平滑值） |
| `sample_count_curves.png` | 每个 epoch 实际参与训练的样本数 |
| `final_comparison.png` | 三策略最终精度柱状图 |
| `eval_table.png` | 评估结果汇总表格图 |

---

## 运行指南

### 环境依赖

```bash
pip install torch torchvision py-irt scipy numpy pyyaml matplotlib
```

### Phase 1（约需 2–4 小时，取决于 GPU）

```bash
cd /home/students/code/pudf_vision

# Step 1: 保存/训练 crowd 模型（--dry-run 快速测试：只保存预训练权重）
python phase1_difficulty/train_crowd.py --config config.yaml [--dry-run]

# Step 2: 批量推理，收集 response patterns
python phase1_difficulty/collect_responses.py --config config.yaml

# Step 3: IRT 拟合，生成 difficulty_map.json
python phase1_difficulty/fit_irt.py --config config.yaml

# Step 4: 可视化难度分布
python phase1_difficulty/visualize_difficulty.py --config config.yaml
```

### Phase 2（ImageNet 标准训练，90 epochs）

```bash
# PUDF/DDS-MAE
python phase2_pudf_train/train_pudf.py --config config.yaml --strategy theta

# Naive CL（静态课程）
python phase2_pudf_train/train_pudf.py --config config.yaml --strategy naive_cl

# Standard baseline（随机采样）
python phase2_pudf_train/train_baseline.py --config config.yaml --only baseline
```

### Phase 3

```bash
# 评估所有三个策略的 best checkpoint
python phase3_eval/evaluate.py --config config.yaml --all

# 生成所有训练曲线和对比图
python phase3_eval/plot_results.py --config config.yaml
```

### 快速单点测试

只想验证 pipeline 跑通，可用小 epoch：

```bash
python phase2_pudf_train/train_pudf.py --config config.yaml --strategy theta --epochs 3
```

---

## 配置说明

所有超参数集中在 `config.yaml`，关键配置项：

```yaml
# Phase 1
crowd:
  response_subset_size: 100000    # 用于 IRT 的训练图像子集大小
irt:
  model_type: 1pl                 # IRT 模型类型（1pl/2pl/3pl）
  epochs: 2000                    # py-irt 训练轮数

# Phase 2
training:
  arch: resnet18
  strategy: theta                 # theta | naive_cl | baseline
  lower_bound: -2.0               # DDS 窗口左偏移（θ + lower_bound）
  upper_bound: 0.5                # DDS 窗口右偏移（θ + upper_bound）
  calibration_size: 5000          # θ 估计用的标定集大小
  min_train_samples: 5000         # 每轮训练样本下限
  competency_epochs: 30           # NaiveCL：从 1% 到 100% 需要的 epoch 数
  ability_update_interval: 1      # 每隔 N 个 epoch 估计一次 θ
```

---

## 设计决策与原论文对应关系

| 原仓库组件 | 本项目对应实现 | 说明 |
|-----------|--------------|------|
| `gen_difficulty/GLUE_difficulty.py` | `phase1_difficulty/train_crowd.py` + `collect_responses.py` | NLP 用 HuggingFace 模型；视觉用 torchvision 模型 |
| `gen_difficulty/merge_json.py` | `phase1_difficulty/fit_irt.py` (merge 部分) | 格式完全相同，jsonlines 逐行 |
| `PUDF_GLUE/irt_scoring.py` | `phase2_pudf_train/irt_ability.py` | 逐行移植 `calculate_theta()`，保留 ±1 编码和 Nelder-Mead |
| `PUDF_GLUE/build_features.py` → `get_epoch_training_data_vision()` | `phase2_pudf_train/dds_sampler.py` | 视觉版本已存在于原仓库，本项目将其重构为 PyTorch Sampler 接口 |
| `pudf_agnews_deberta.py` 主循环 | `phase2_pudf_train/train_pudf.py` | `prev_cap/cur_cap` 逻辑封装为 `MonotonicThetaTracker` |
| strategy `'theta'` 窗口过滤 | `DDSSampler.update()` | `lower_offset / upper_offset` → `lower_bound / upper_bound` |
| strategy `'naacl-linear'` | `NaiveCLSampler` | pacing function 完全一致，$c(t)$ 公式相同 |
| strategy `'baseline'` | `StandardSampler` | 全量随机，无修改 |
