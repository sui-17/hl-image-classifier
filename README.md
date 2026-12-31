# Heuristic Learning 图像二分类器（无神经网络 / 无梯度下降）

一个受 *Beating Neural Nets with Code* 启发的 **Heuristic Learning（HL）** 实验：用纯手工特征 + 闭式核岭回归，在本地 `normal / zentai` 二分类图片数据集上训练并交付单模型分类器。全程不使用神经网络、预训练权重、反向传播或梯度下降。

---

## 1. 项目背景

本项目的目标不是训练一个深度网络，而是验证：

> 在样本量有限（约 2,000 张训练图）的视觉任务上，通过“人工设计特征 + 闭式数值求解 + 严格实验纪律”，能否得到一个可解释、可复现、精度可用的分类器。

方法上借鉴了 *Beating Neural Nets with Code* 的 Heuristic Learning 思路：

- 不用神经网络、不用梯度下降；
- 只使用 Python 标准库、`numpy`、`Pillow`；
- 最终只交付单模型，不做多模型投票集成；
- 所有特征、字典、权重和超参数只在 `data/fit/` 上拟合，`data/dev/` 只用于评测和错例诊断；
- 盲测集 `data/test_sealed/` 在探索阶段永久封存，只在最终冻结后运行一次。

---

## 2. 方法原理

### 2.1 统一视图（防分辨率泄漏）

原始图片的分辨率、文件大小、长宽比差异很大，直接使用会学到“高清 = zentai”之类的伪特征。因此：

- 所有图片先转为固定 `128×128` 的 `letterbox128` 视图：等比缩放后居中填充；
- 模型只读取固定尺寸图像内容，**不使用**原图分辨率、文件大小、长宽比作为特征。

### 2.2 三组特征

最终模型使用三组结构互补的手工特征，共 **1,743 维**：

| 特征组 | 维度 | 内容 |
|---|---:|---|
| Baseline | 166 | 多尺度颜色/亮度/饱和度/色相直方图、2×2 与 3×3 空间颜色矩、全局与 2×2 边缘方向直方图、梯度/拉普拉斯统计 |
| Region VLAD | 1,200 | 8×8 单元局部描述子（24 维）；按上/中/下三个竖直分区分别做 k-means（K=16）词典；每区 VLAD + 分区簇直方图 |
| Struct | 377 | 上/中/下分区 RGB/亮度/饱和度/色相统计；局部 cell 的 std、边缘/拉普拉斯分位数与直方图；旋转不变 LBP；空间 HOG |

### 2.3 分组标准化与分组 L2 归一化

三组特征维度和量纲差异很大，直接拼接会让 1,200 维的 Region VLAD 淹没 166 维 Baseline 和 377 维 Struct。因此：

1. 每组在训练集上独立计算均值和标准差并标准化；
2. 每组独立做 L2 归一化；
3. 再拼接为 1,743 维向量。

这样三组特征在 RBF 核距离中具有相对平等的话语权。

### 2.4 闭式 RBF 核岭回归（KRR）

分类器使用闭式 RBF 核岭回归：

```text
K(x, y) = exp(-γ ||x - y||²)
(K + λI) α = Y
```

- `γ = 1 / median(训练集样本两两平方距离)`，使用训练样本中位数距离启发式；
- `λ` 在 `[1e-4, 1e-3, 1e-2, 1e-1, 1, 10]` 中由 `data/fit/` 内部 5 折分层交叉验证选择；
- 最终选择 `λ = 0.1`；
- 求解使用对称矩阵特征分解，不涉及梯度下降或迭代优化。

最终模型大小约 **14.0 MiB**（`14,695,108` 字节），单图平均推理耗时约 **118 ms**。

---

## 3. 数据划分

源图片目录（只读）：

- `normal`：`C:\ML\垃圾场\zentai\pic\normal`
- `zentai`：`C:\ML\垃圾场\zentai\pic\zentai`

处理流程：

1. 扫描源目录并对文件做 SHA-256 去重，避免同一张图同时进入训练集和验证集；
2. 使用固定随机种子 `seed=42`，按 **70% / 15% / 15%** 分层复制到：
   - `data/fit/`：训练与 5 折 CV；
   - `data/dev/`：开发评测与错例诊断；
   - `data/test_sealed/`：最终盲测，探索阶段严禁读取；
3. 生成 `split_manifest.json` 记录每个文件的 SHA-256、划分、尺寸、mode 和来源路径。

### 3.1 数量统计

| 集合 | normal | zentai | 合计 |
|---|---:|---:|---:|
| 原始文件 | 1,515 | 1,500 | 3,015 |
| SHA-256 去重后 | 1,515 | 1,489 | 3,004 |
| `data/fit/` | 1,060 | 1,042 | 2,102 |
| `data/dev/` | 227 | 223 | 450 |
| `data/test_sealed/` | 228 | 224 | 452 |

说明：`zentai` 有 11 个重复文件被丢弃；未发现跨类同哈希冲突。

### 3.2 数据发布说明

原始图片涉及个人数据且体积较大（约 2.7 GB），**不随本公开仓库发布**。仓库只包含代码、文档和训练好的模型；本地复现时请将数据按上述目录结构放入 `data/`。

---

## 4. 实验结果

### 4.1 最终开发集（`data/dev/`）结果

冻结模型 `models/current.npz` 在 `data/dev/` 上的结果：

| 指标 | 数值 |
|---|---:|
| Accuracy | **0.8489** |
| Precision | **0.8475** |
| Recall | **0.8475** |
| F1 | **0.8475** |
| TP / TN / FP / FN | **189 / 193 / 34 / 34** |
| 模型大小 | 14,695,108 B（约 14.0 MiB） |
| 推理耗时（mean / P95 / median） | 118.462 / 322.470 / 83.273 ms |

### 4.2 最终盲测（`data/test_sealed/`）结果

冻结后在 `data/test_sealed/` 上仅运行一次盲测：

| 指标 | 数值 |
|---|---:|
| Accuracy | **0.831858** |
| Precision | **0.821739** |
| Recall | **0.843750** |
| F1 | **0.832599** |
| TP / TN / FP / FN | **189 / 187 / 41 / 35** |
| 平均单图耗时 | 112.773 ms |

盲测结果低于 dev 约 1.7 个百分点，未据此回调或再训练模型。

### 4.3 迭代过程摘要

| 阶段 | 关键改动 | dev Accuracy |
|---|---|---:|
| Baseline | 颜色/亮度/边缘直方图 + 线性岭回归 | 0.6978 |
| 第一轮 | VLAD（λ=1.0） | 0.6711 |
| 2A | VLAD 正则化（λ=1000） | 0.7422 |
| 2B | 闭式 RBF KRR + 光照/纹理特征 | 0.7600 |
| 3A | `letterbox128` 全视野 + 分组 L2 | 0.7933（CV 最优）/ 0.7978（dev） |
| 3B | 上/中/下分区 + 空间 HOG/LBP/高频纹理 | 0.8378 |
| 自主迭代第 2 轮 | 全局 VLAD 替换为分区 VLAD | **0.8489** |
| 自主迭代第 3 轮 | 多尺度 VLAD（Global + Region） | 0.8422（CV 更高，dev 回退） |

### 4.4 减法验证

从最终 `Baseline + RegionVLAD + Struct` 组合中逐组去掉特征，保持相同 group-L2 + RBF KRR 设置：

| 去掉的组 | 5 折 CV | dev Accuracy |
|---|---:|---:|
| 全保留 | **0.8159** | **0.8489** |
| 去掉 Baseline | 0.8121 | 0.8333 |
| 去掉 RegionVLAD | 0.7988 | 0.8089 |
| 去掉 Struct | 0.7926 | 0.8022 |

三组特征均有贡献，没有发现冗余组。

### 4.5 错误分析摘要

最终剩余错例（FP=34，FN=34）的数值特征显示：

- FP（normal 被误判为 zentai）多出现在“中段偏暗、主导色一致性低、肤色比例较高”的 normal 图上；
- FN（zentai 被误判为 normal）多出现在“中段偏亮、饱和度低、颜色数少、上部纹理强”的 zentai 图上。

后续若继续迭代，应优先研究“主导色空间一致性 + 中心 ROI 亮度/饱和度 + 局部纹理”的组合，而不是直接引入分辨率或文件大小特征。

---

## 5. 目录结构

```text
.
├── AGENTS.md                  # 实验纪律与红线
├── README.md                  # 项目说明
├── next-skill.md              # 可迁移实验选择规则
├── model.py                   # 最终模型：特征拼接 + 分组 L2 + RBF KRR
├── model_baseline.py          # Baseline 166 维特征（model.py 直接依赖）
├── model_vlad.py              # 局部描述子与 k-means 工具（model.py 直接依赖）
├── features_region_vlad.py    # 上/中/下分区 VLAD 特征
├── features_struct.py         # 分区结构 / HOG / LBP / 高频纹理特征
├── eval.py                    # 开发集评测脚本
├── predict.py                 # 极简命令行推理入口
├── models/
│   └── current.npz            # 冻结模型（14,695,108 B）
└── data/                      # 本地数据，不随公开仓库发布
    ├── fit/{normal,zentai}/
    ├── dev/{normal,zentai}/
    └── test_sealed/{normal,zentai}/
```

说明：`model_baseline.py` 与 `model_vlad.py` 虽然命名像旧版本，但被 `model.py` 和 `features_region_vlad.py` 直接 import，是最终模型的运行时依赖，不能删除。

---

## 6. 复现与推理

### 6.1 环境

- Python 3.12
- `numpy`
- `Pillow`

安装依赖：

```bash
pip install numpy Pillow
```

### 6.2 重新训练 + 开发集评测

```bash
python eval.py
```

该命令会：

1. 在 `data/fit/` 上训练模型，并在 `data/fit/` 内做 5 折 CV 选择 `λ`；
2. 写入 `models/current.npz`；
3. 在 `data/dev/` 上评测；
4. 输出 Accuracy、Precision、Recall、F1、混淆矩阵、耗时，并保存 `dev_preds.json`。

### 6.3 仅评测冻结模型

```bash
python eval.py --no-fit
```

用于确认当前 `models/current.npz` 仍能复现 dev 结果（0.8489）。

### 6.4 单图 / 文件夹推理

```bash
python predict.py path/to/image.jpg
python predict.py path/to/folder
```

输出示例：

```text
data/dev/normal/0016_458bcbf4.jpg	zentai	margin=0.5828	confidence=0.6417
```

字段说明：

- `pred_class`：预测类别（`normal` / `zentai`）；
- `margin`：`score(zentai) - score(normal)`，正数偏向 `zentai`；
- `confidence`：对 margin 做 sigmoid 后的预测类置信度（单调变换，未做概率校准）。

### 6.5 数据目录约定

本地复现时，数据应组织为：

```text
data/
├── fit/
│   ├── normal/
│   └── zentai/
├── dev/
│   ├── normal/
│   └── zentai/
└── test_sealed/
    ├── normal/
    └── zentai/
```

`data/test_sealed/` 为最终盲测保留，常规开发流程不应读取或评测。

---

## 7. 设计约束与红线

- 禁止神经网络、预训练权重、反向传播、梯度下降；
- 只使用 Python 标准库、`numpy`、`Pillow`；
- 最终只交付单模型，不做多模型投票集成；
- 严禁修改 `eval.py`；
- 严禁在探索/调参阶段访问 `data/test_sealed/`；
- 严禁使用原图分辨率、文件大小、长宽比作为分类特征；
- 所有超参数、阈值、权重选择必须在 `data/fit/` 内部 5 折 CV 完成，`data/dev/` 只用于评测与错例诊断；
- 刷新最好成绩后必须做减法验证；合用两项改进后若不稳定，必须做 2×2 消融。

---

## 8. 参考

- *Beating Neural Nets with Code*：Heuristic Learning 方法来源。
- 本仓库早期调研与实验纪律记录见 `AGENTS.md`、`next-skill.md`。
