# TRGD Optimization Model

微根管图像的相邻时期同视野匹配、根系与背景分割、根系时序性分类及 TRGD 优化模型。

## 模块与数据流

| 模块 | 实现目录 | 输入 | 输出 |
|---|---|---|---|
| 相邻时期相同视野 | `rootgraph/registration/` | 相邻时期 RGB | 相似变换、同视野 RGB、共有区域掩膜 |
| 根系与背景分割 | `rootgraph/segmentation/` | 同视野 RGB | 根系概率、背景/根系掩膜 |
| 根系时序性分类 | `rootgraph/temporal/` | 相邻 RGB、固定根系概率及掩膜 | 新生根、既有根 |
| TRGD 优化模型 | `rootgraph/optimization/` | 同一 RGB、根系前景及时序证据 | ConvLSTM＋GAT → Axis → Junction 联合解码结果 |

分类与优化阶段使用相同原尺寸 RGB 和相同根系前景。时序标签为 `0=背景、1=既有根、2=新生根`。首个观测时期提供根系基准；缺失时期在输入列表中省略。

## 目录

```text
rootgraph/
  registration/          # RoMa、相似变换估计与共有视野
  segmentation/          # 网络、损失函数、训练及原尺寸滑窗推理
  temporal/              # 25 通道时序特征、分类网络与训练
  optimization/          # 图特征、ConvLSTM/GAT、根轴与交叉连接解码
  evaluation.py          # 二值及两类根时序指标
  figures.py             # ROC、混淆矩阵、根长及时间序列图
  cli.py                 # 算法命令入口
configs/                 # 网络、训练与解码参数
weights/                 # 推理权重、初始化权重、归一化参数及校验值
data/
  registration/          # 相邻时期原始 RGB 示例
  sequence/              # 四时期同视野 RGB、参考标签与训练窗口
  segmentation/          # 250×250 RGB/根系标签及空间分组清单
  graph/                 # 图、根身份、根状态及连接监督张量
expected/                # 示例预测与核心指标的数值参考
figures/                 # 可由脚本重建的图件
scripts/                 # 指标与论文图件复现入口
tests/                   # 标签、前景、张量与数据一致性检查
```

## 环境

- Linux x86_64，Python 3.12，PyTorch 2.8.0，torchvision 0.23.0。
- CPU 运行，推理默认 4 线程，图网络训练默认 2 线程；建议 32 GB 内存及至少 8 GB 可用存储。
- 数值库版本固定在 `requirements.txt`，也提供 `environment.yml` 和 `Dockerfile`。
- 图件使用 Times New Roman。设置 `ROOTGRAPH_FONT_DIR` 为相应 TTF 文件目录；PDF 嵌入字体。

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
export ROOTGRAPH_FONT_DIR=/path/to/times-new-roman-fonts
```

绘图字体目录应包含 Times New Roman 常规及粗体 TTF。未配置字体时，`--skip-figures` 可执行推理与指标复现。

## 权重

`weights/registry.json` 给出文件大小和 SHA-256。

- `segmentation.pt`：根系与背景分割。
- `temporal_classifier.pt`：根系时序性分类。
- `trgd_optimizer.pt`：TRGD 图网络与根臂连接预测头。
- `segmentation_initial.pt`、`classification_initial.pt`、`optimization_initial.pt`：训练入口使用的初始化参数。
- `normalization.npz`、`pair_normalization.npz`：图特征与根臂连接特征的归一化统计。

RoMa 与 DINOv2 参数从固定官方地址下载并核验 SHA-256，合计约 1.66 GB。

```bash
python -m rootgraph.cli download-matching-weights
```

可用 `ROOTGRAPH_WEIGHT_CACHE` 指定其存储目录。

## 数据准备

### 图像序列

所有路径相对于序列 JSON。已经匹配的图像共享像素网格和尺寸。

```json
{
  "position": "sample",
  "aligned": true,
  "frames": [
    {"period": "T1", "image": "images/T1.png"},
    {"period": "T2", "image": "images/T2.png"}
  ]
}
```

时期名称为 T1–T4，至少提供两个实际观测时期。可用 `common_domain` 指定共有区域 PNG 掩膜。示例 `data/sequence/manifest.json` 包含完整四时期图像。

### 分割数据

`data/segmentation/manifest.csv` 中 `image`、`mask` 为配对相对路径；`split`、`group` 定义空间组归属；`loss_weight` 和 `tversky_weight` 定义逐样本损失系数。图像保持 250×250 像素，标签编码为 0 背景、255 根系；128 为可选忽略值。

共有 1240 个相关裁块，其中 1048 个训练、192 个开发监测裁块。监测指标由 `data/segmentation/validation/manifest.csv` 的 48 张父图重建计分；同一父图的重叠推理窗口合并后计分。

### 时序训练与评价

`data/sequence/training_pairs.csv` 定义相邻时期、空间窗口及分区；训练标签位于 `training_targets/`，评价标签位于 `reference/`。语义编码为 0 背景、1 既有根、2 新生根、255 忽略。

分类网络保留辅助证据通道，按 `configs/classification.json` 的决策规则投影到两个语义类别。图网络利用这些证据、骨架和相邻时期对应关系。对外标签始终使用上述两类根编码。

### 图训练张量

`data/graph/training_graph.npz` 包含：

- `frames/x/geometry`：图像上下文、节点及几何特征；
- `pairs/attrs/phase/centers`：候选边、边属性、时期与节点坐标；
- `edge_target/edge_split`：根身份连接监督及分区；
- `arm_nodes/arm_ptr/pair_a/pair_b`：根臂池化与候选连接；
- `root_nodes/root_ptr/root_target`：根组池化与两状态监督；
- `rank_*`：交叉连接候选排序；`temporal_pairs`：根状态的时间约束。

候选连接结构位于 `matching_groups.json`。

## 运行

### 1. 相邻时期相同视野

用几何参数重建示例同视野图像：

```bash
python -m rootgraph.cli align \
  --manifest data/registration/manifest.json \
  --geometry configs/registration_geometry.json \
  --output outputs/alignment
```

用 RoMa 估计相邻时期变换：

```bash
python -m rootgraph.cli align \
  --manifest data/registration/manifest.json \
  --output outputs/alignment_estimated
```

输出包含 `manifest.json`、同视野 RGB、`common_domain.png` 和 `geometry.json`。RGB 使用相似变换；RoMa 对应点用于变换估计。

### 2. 根系与背景分割

```bash
python -m rootgraph.cli segment \
  --manifest data/sequence/manifest.json \
  --output outputs/sequence/segmentation
```

输入采用 250 像素窗口、188 像素步长、Hann 概率拼接和 0.5 阈值。输出保持原图尺寸。

### 3. 根系时序性分类

```bash
python -m rootgraph.cli classify \
  --manifest data/sequence/manifest.json \
  --segmentation outputs/sequence/segmentation \
  --output outputs/sequence/classification
```

### 4. TRGD 优化模型

```bash
python -m rootgraph.cli optimize \
  --manifest data/sequence/manifest.json \
  --segmentation outputs/sequence/segmentation \
  --classification outputs/sequence/classification \
  --output outputs/sequence/optimization
```

TRGD 使用 8 通道降采样帧上下文、28 维节点特征、4 维几何特征及 8 维边属性。骨架链按 12 像素分组，邻域与连接归一化见配置。根轴与交叉约束联合处理分类状态，根系前景保持不变。

也可一次运行后面三个模块：

```bash
python -m rootgraph.cli pipeline \
  --manifest data/sequence/manifest.json \
  --output outputs/sequence
```

## 训练

```bash
python -m rootgraph.cli train-segmentation \
  --output outputs/training/segmentation \
  --curves outputs/root_curves.npz

python -m rootgraph.cli train-classification \
  --segmentation outputs/sequence/segmentation \
  --output outputs/training/classification \
  --curves outputs/classification_curves.npz

python -m rootgraph.cli train-optimization \
  --output outputs/training/optimization \
  --curves outputs/optimization_curves.npz
```

默认预算为 100 轮，可用 `--epochs` 设置。训练输出仅包括参数检查点及显式指定的数值曲线。分类训练采用类别加权交叉熵、Dice、边界、邻域和骨架路径损失；图训练联合连接、候选排序、身份、根状态及时序一致性目标。

```bash
python scripts/plot_training.py outputs/root_curves.npz --output outputs/training_figures
```

## 指标和论文图件复现

```bash
python scripts/reproduce.py --output outputs/reproduction --strict
```

运行内容包括示例几何重建、三个学习模块的实际前向、48 张父图分割评价、同视野时序评价及图件绘制。`--strict` 检查模型预测与 `expected/` 的像素一致性。

单独运行指标：

```bash
python -m rootgraph.cli evaluate-segmentation --output outputs/segmentation_evaluation

python -m rootgraph.cli evaluate-temporal \
  --manifest data/sequence/manifest.json \
  --classification outputs/sequence/classification \
  --optimization outputs/sequence/optimization \
  --output outputs/temporal_evaluation
```

预期指标：

| 任务 | 指标 | 数值 |
|---|---|---:|
| 根系与背景分割 | Dice | 89.8526% |
| 根系与背景分割 | IoU | 81.5749% |
| 根系与背景分割 | ROC AUC | 0.9935195 |
| 根系时序性分类 | Macro Dice | 89.1448% |
| TRGD 优化模型 | Macro Dice | 92.3134% |
| TRGD 优化模型 | 新生根 Dice | 88.0745% |
| TRGD 优化模型 | 既有根 Dice | 96.5524% |

时序指标在 0353-2-B3 的 T2–T4 参考根系像素域上计算，保留两组同样的 17438 个上游漏检参考根像素。背景不参与时序类别计分。评价范围为开发数据一致性，图件及数值不作为跨根管独立测试性能。

图件目录：

- [根系与背景分割](figures/segmentation_evaluation.pdf)：ROC、Precision/Recall/Dice/IoU、骨架长度及混淆矩阵。
- [两类根时序分类与 TRGD](figures/temporal_evaluation.pdf)：两类指标、整体流程消融、新生根性能及四时期局部图像。

绘图直接读取重新计算的指标与预测图像。CPU 支持 BF16 时，时序特征网络使用相应卷积路径；不同硬件的数值差异可通过像素一致性检查量化。

## Docker

```bash
docker build -t rootgraph:1.0 .
docker run --rm \
  -v "$PWD/outputs:/app/outputs" \
  -v "/path/to/times-new-roman-fonts:/fonts:ro" \
  -e ROOTGRAPH_FONT_DIR=/fonts \
  rootgraph:1.0 python scripts/reproduce.py --output outputs/reproduction --strict
```

## 测试

```bash
python -m unittest discover -s tests -v
```

## 许可

项目许可见 [LICENSE](LICENSE)，第三方组件及字体依赖见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
