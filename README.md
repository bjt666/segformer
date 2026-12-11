# GF 假彩色输入的 SegFormer 基线与结构消融

用于四波段 TIFF 的二分类语义分割，包含配置控制的结构消融、训练、按轮次断点续训、独立评估、单图/文件夹预测、曲线和预测图片导出。支持原版基线、完整改进解码器、独立 FreqFusion、MiT/ResNet-50 双编码器及高分辨率恢复、前景／背景判别分支；旧实验保留用于复现。

## 原图密集编码和 F1→F2 池化对照

新实验沿用 `configs/segformer_b0_pyramid.yaml`。三组编码对照均使用原版 MLP 解码头、交叉熵、相同预训练初始化和原标注网格。

| 组名 | 模型输入 | 首层步长 | 四级特征边长 |
| --- | --- | --- | --- |
| `baseline` | 原生 256 | 4 | 64 / 32 / 16 / 8 |
| `image512` | 插值到 512 | 4 | 128 / 64 / 32 / 16 |
| `dense` | 原生 256 | 2 | 128 / 64 / 32 / 16 |

`dense_encoder: true` 只更改 MiT 首层卷积步长，预训练卷积权重的形状和数量相同。
密集编码与 512 插值输入在原图上的采样方式有差异，两个配对控制用来检验这种差异。

新版池化沿用 `occupancy_transfer` 的预测头、辅助监督和双向门控，只修改 F1→F2 的细到粗消息。
`uniform` 使用有效子位置的平均值，`adaptive` 在汇聚前对 2×2 邻域中有效的细位置打分，并在均值上加局部加权修正。
使用存在提示时，细层存在概率越低，修正幅度越小，输出越接近普通均值。
这两组使用相同的参数布局和初始化。`legacy` 保留旧检查点的池化路径。
密集编码与占比传递可以单独开启或搭配，采用对应的原图格子生成辅助目标。
验证诊断始终按原图 16×16 格分层，以便比较不同编码步长的模型。

```bash
RUN_ROOT=outputs/gf16m_dense_s42 bash scripts/run_scale_occupancy.sh baseline image512 dense
RUN_ROOT=outputs/gf16m_dense_s42 bash scripts/run_scale_occupancy.sh dense-uniform dense-adaptive
```

`pool-uniform`、`pool-adaptive` 可在标准 MiT 步长上单独比较池化。
脚本按同一验证集马尾藻 IoU 选择每组权重，并写出各自的 `evaluation/val/metrics.json` 和 `occupancy_diagnostics.json`。

## GF-1 256 平衡数据集

可直接读取 `train/images`、`train/masks`、`val/images` 等目录，并保留同级的 `preview_rgb`。
影像和掩膜仍按同名 TIFF 配对。原有 `images/train`、`masks/train` 布局也可使用。
此数据集标签为 0（背景）、1（马尾藻）、255（忽略），训练时用 `--mask-encoding ignore255`。
此设置随检查点保存，验证和测试自动排除 `255`；旧检查点沿用原掩膜规则。

```bash
DATA_ROOT=/root/datasets/dataset_256_balanced MASK_ENCODING=ignore255 \
  RUN_ROOT=outputs/gf1_256_balanced_s42 \
  bash scripts/run_scale_occupancy.sh baseline dense-uniform-c
```

`dense-uniform-c` 为密集 MiT、均匀占比传递和渐进解码器组合。此脚本训练后评估验证集；测试集用 `evaluate.py --split test` 单独评估。

## GF 16 m 的 A / B / C 四级特征实验

使用 `configs/segformer_b0_pyramid.yaml`，统一原生 256 输入、NIR/R/G、ImageNet MiT-B0 和像素交叉熵。
三个开关相互独立，基线配置默认全部关闭。新 A、B 接在 MiT 的四级输出与解码器之间。

| 模块 | YAML 开关 | 功能 |
| --- | --- | --- |
| A | `native_scale_selection: true` | 各层按原图采样半径选择深度卷积分支。F1、F2 使用完整连通斑块的等效半径软标签 |
| B | `occupancy_transfer: true` | 相邻尺度同步双向残差传递，以存在和条件占比预测引导门控 |
| C | `progressive_decoder: true` | 复用现有渐进融合和两级分类前特征细化。关闭时本配置用原版解码头 |

A 的原图采样半径默认 `[4, 8, 16, 32, 64]`，只保留各层能整数表示的膨胀率。
目标由训练增强后的掩膜生成。触边与低于该层最小半径的连通域不参与尺度辅助监督，主分割损失覆盖全图。
`native_scale_weight: 0` 用于保留同样的 A 结构、关闭尺度辅助损失。
B 训练存在预测和含藻格子的条件占比预测。三种 `occupancy_gate_cues` 模式共享同一结构和辅助损失。
`features` 仅让门控读取特征，`presence` 加入存在提示，`presence_occupancy` 再加入占比提示。
C 开关选择 `progressive / learned` 解码组合，独立于 `freqfusion`。
模型评估与预测从检查点重建结构，旧配置和检查点继续使用既有开关。

```bash
python -m pip install -r requirements.txt
python check_model.py --config configs/segformer_b0_pyramid.yaml \
    --native-scale-selection --occupancy-transfer --progressive-decoder
bash scripts/run_scale_occupancy.sh baseline a b ab
bash scripts/run_scale_occupancy.sh c abc
bash scripts/run_scale_occupancy.sh a-no-scale-loss ab-features ab-presence
```

脚本把各组结果写到 `outputs/gf16m_pyramid_s42/<组名>`，按验证集 IoU 选出的 `best.pt` 评估 `val`。
可通过 `PRETRAINED_MODEL` 指定现有本地 MiT 权重目录，通过 `DATA_ROOT` 指定数据集位置。
若中断，用 `python train.py --resume <实验目录>/checkpoints/last.pt` 恢复同一组。评估时可用
`evaluate.py --occupancy-diagnostics` 同时保存 F3 低占比格的前景召回及无藻格的像元误报率。

## 共享 B0 的双尺度编码与 F2/F3 交互

保留现有渐进解码器、可学习上采样、FreqFusion 和 CE＋0.1 前景 Lovász。
同一张原始图先用原训练集统计归一化：一路保持256，一路双线性插值至512。
两路调用**同一个** MiT-B0 模块、共享全部编码器参数，不复制第二套编码器。
256路径直接使用原始归一化张量，不从512插值图再缩小。两路都参与反向传播，
也都用于评估与预测。只运行一次现有解码器，分类 logits 恢复至原256网格后，
再计算损失、softmax、argmax 和指标；标注与数据划分均不改变。

| 配置项 | 值 | 含义 |
| --- | --- | --- |
| `shared_scale` | `off` / `plain` / `interaction` | 关闭 / 普通残差融合 / 学习式空间交互 |
| `shared_scale_stages` | `[2, 3]` | 对齐并融合 F2、F3；可以只选2或3 |
| `shared_scale_width` | `32` | 新融合分支的瓶颈宽度 |
| `input_scale` | `2.0` | 主路径放大2倍，开启双尺度时固定此值 |

两个编码器前向均完整执行，再将原尺度 F2/F3 对齐至512路径的相应特征尺寸。
交互发生在编码器输出与解码器之间，**不会把融合后的F2再次送入MiT第3阶段**。
F1、F4保留512主路径结果。对256原图，主路径F1/F2/F3/F4尺寸为128/64/32/16，
原尺度路径为64/32/16/8；所有尺度均覆盖同一张图像。

令 `H` 为主路径特征，`L` 为对齐后的原尺度特征：

- 两组共享相同候选设计：`D = Conv1x1(Bottleneck(concat(H,L)))`。
- `plain`：`Y = H + D`，作为普通特征融合对照。
- `interaction`：`G = 2 * sigmoid(Gate(concat(H,L,abs(H-L))))`，`Y = H + G*D`。
- Bottleneck含1×1投影、GN、GELU和3×3深度卷积。Gate输出逐位置单通道权重，广播至通道维。
- Gate末层零初始化，使初始`G=1`；候选输出使用非零初始化。两组初始前向与公共权重相同，
  原尺度分支和共享编码器从第一次更新就能收到梯度。新融合/交互参数使用解码器学习率。

这是受多分辨率分割启发的监督式实验，并非HRDA原论文复现或源码移植。
相关来源：[HRDA及TPAMI扩展](https://github.com/lhoyer/HRDA)。双尺度、门控、Lovász本身均有已有研究；
是否有本任务的额外贡献，应与普通融合及512单分支对照检验，不能提前保证提升。
共享权重可以控制参数增长，但两次编码仍增加计算和显存。无需新增依赖。

参数量实测：已有512单分支5,601,432；普通融合5,623,992（增加22,560，约0.40%）；
学习式交互5,646,394（增加44,962，约0.80%）。本地RTX4060上的batch8合成前向、
CE/Lovász反向和优化器更新均通过；此检查不代表真实数据的精度提升，服务器仍应先做显存检查。

两份新配置只在`shared_scale`模式上不同，其余训练设置与现有512强对照相同：

| 版本 | 配置 | 输出目录 |
| --- | --- | --- |
| 已有512单分支 | `configs/segformer_b0_decoder_freqfusion_lovasz_scale2.yaml` | `outputs/gf16m_decoder_freqfusion_lovasz_scale2_s42` |
| 新普通融合 | `configs/segformer_b0_decoder_freqfusion_lovasz_shared_plain.yaml` | `outputs/gf16m_decoder_freqfusion_lovasz_shared_plain_s42` |
| 新学习式交互 | `configs/segformer_b0_decoder_freqfusion_lovasz_shared_interaction.yaml` | `outputs/gf16m_decoder_freqfusion_lovasz_shared_interaction_s42` |

已有512实验不必重跑。服务器更新代码后执行（使用已有MiT-B0预训练缓存）：

```bash
cd /root/segformer
source /etc/network_turbo
git pull --ff-only
bash scripts/run_shared_scale.sh
```

本地权重目录可通过 `PRETRAINED_MODEL=/root/models/mit-b0 bash scripts/run_shared_scale.sh` 指定。
脚本先检查两种模式的256原图、512主输入、batch8的前向和反向，再依次独立训练两组100轮，
评估val/test，导出全部验证集概率图并打包。不加载旧实验分割权重；两组分别从同一ImageNet编码器初始化。
同一新实验中断后重跑脚本会用本组`last.pt`恢复，训练未完成不会导出成最终结果。
导出时不覆盖已有目录；若上次评估或预测中断留下了不完整目录，先将该目录改名保留，再重跑脚本。
已完成的`analysis_bundle.zip`会跳过；不要将其他实验结果放入这些新目录。

只需下载两组各自的 **`analysis_bundle.zip`** 给我分析，包内是训练记录、val/test指标、
数据/权重指纹和验证集概率图。无需下载原图、逐轮可视化或全部PNG对比图。
服务器继续保留`best.pt`以供预测和复核、`last.pt`以供续训；删除实例前还需单独备份权重或保存完整系统盘镜像，
分析ZIP不包含权重。

启动后核对`model_summary.json`：MiT仍只有一套、`shared_scale_fusion`参数量大于0；
`architecture.json`应显示对应`shared_scale`模式。检查点保存结构，评估/预测自动重建，无需另开开关。
旧配置与旧检查点缺省`shared_scale: off`，原512和原256路径保持不变。

## 输入尺度对照：512 输入、原图网格监督

本轮只验证输入采样密度，不接入完整双尺度网络。参考仍为
`configs/segformer_b0_decoder_freqfusion_lovasz.yaml`，新配置为
`configs/segformer_b0_decoder_freqfusion_lovasz_scale2.yaml`。
两者合并默认值后只差 `input_scale: 1.0` 与 `input_scale: 2.0`，
保留相同 B0、渐进解码器、可学习上采样、FreqFusion、预训练和 `CE + 0.1 * foreground Lovasz`。
旧 A/B、F2 适配、判别、双编码器、光谱修正和错误纠正全部关闭。

统一前向入口在训练增强和原始训练像素归一化之后，将图像按双线性插值放大：
`align_corners=False`、`antialias=False`，尺寸按四舍五入（半数向上）确定。
原始 256×256 图像对应 512×512 模型输入；原 TIFF 和标注文件均不改写。
模型输出的**原始 logits**先双线性缩回标注的原256×256网格，再计算 CE、Lovasz、softmax 或 argmax。
标注不放大、不平滑，所有指标、概率和预测图片保持原像素尺寸。
这是单输入尺度对照，不是测试时多尺度集成，也不会创造额外的卫星观测信息。

| 配置项 | 默认值 | 作用 |
| --- | --- | --- |
| `input_scale` | `1.0` | 正数且不超过4；本轮设为2。默认1直接沿用旧前向路径 |

尺度不增加模型层或参数，总参数仍为 **5,601,432**。新配置沿用100轮、batch size 8、
seed 42、编码器 `6e-5`／解码器 `6e-4`、ImageNet MiT-B0初始化。
首次训练不用旧分割权重续训，不需要重跑已有256输入参考实验。
放大输入增加显存和计算，不能只根据参数量评价开销；`check_model.py` 同时打印原图尺寸和实际模型输入尺寸。

`input_scale` 保存到训练配置、模型配置和检查点，并检查它们的一致性。
评估和预测自动采用检查点尺度；旧检查点缺省为1，恢复训练时禁止修改尺度。
外部自行调用原始 HF `model.forward` 不会自动插值，需使用本项目统一入口
`forward_with_input_scale` 或 `resized_logits`，避免漏缩放或重复放大。

服务器首次运行：

```bash
cd /root/segformer
source /etc/network_turbo
git pull --ff-only
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

RUN=outputs/gf16m_decoder_freqfusion_lovasz_scale2_s42

python check_model.py --config configs/segformer_b0_decoder_freqfusion_lovasz_scale2.yaml

python train.py --config configs/segformer_b0_decoder_freqfusion_lovasz_scale2.yaml \
  --output-dir "$RUN"

for SPLIT in val test; do
  python evaluate.py --data-root dataset --checkpoint "$RUN/checkpoints/best.pt" \
    --split "$SPLIT" --output-dir "$RUN/evaluation/$SPLIT"
done

python predict.py --checkpoint "$RUN/checkpoints/best.pt" \
  --input dataset/images/val --mask-dir dataset/masks/val \
  --save-probabilities --output-dir "$RUN/predictions/val"

python export_analysis.py --run-dir "$RUN"
```

离线训练需要之前实验已有的完整 MiT-B0 缓存；若存放在独立目录，训练命令追加
`--pretrained-model /root/models/mit-b0`（按实际路径替换）。中断后执行：

```bash
python train.py --resume outputs/gf16m_decoder_freqfusion_lovasz_scale2_s42/checkpoints/last.pt
```

固定评估／预测目录用于首次导出，重复运行不能覆盖已有结果。恢复完成后，
请确保评估和预测针对当前 `best.pt`；打包会核查权重指纹、数据指纹和尺度一致性。

分析只需下载本实验目录中的 **`analysis_bundle.zip`**。压缩包按原目录结构保存：

- `metrics.csv`、`config.yaml`、`environment.json`、`dataset_manifest.json`、`preprocessing.json`。
- `evaluation/val/` 下的 `metrics.json` 和 `per_image_metrics.csv`。
- `evaluation/test/` 下的 `metrics.json`、`per_image_metrics.csv` 和 `dataset_manifest.json`。
- `predictions/val/prediction_manifest.json` 和全部验证集 `probabilities/*.tif`。

共11个小文件及87张验证集概率图（按当前GF16m划分）。不打包权重、原始数据集、
逐轮预览、曲线PNG、叠加图或重复预测图片。权重继续保留在服务器，用于续训和后续复核。
分析时以验证集作为结构筛选依据，测试集单独报告；预测和指标均在原256网格上比较。

## 历史实验：显式误报／漏检纠错分支

保留 B0、现有渐进解码器、可学习上采样和 FreqFusion，关闭 F2 适配、旧 A/B、
前景背景判别和双编码器。本分支是待验证的自定义方案，并非 PUGNet 的移植或论文复现。
无需增加环境依赖，也不保证精度收益。

模型先产生初始分割分数；将 F1（浅层细节）、F4（深层语义）各自投影并对齐到输入尺寸，
与停止梯度的初始前景概率拼接，经过轻量卷积预测两张错误风险图。
FP 头只在初始预测为前景的像素上学习误报风险；FN 头只在初始预测为背景的像素上学习漏检风险。
预测域由 `argmax` 决定，相等分数归背景，训练与推理一致。

训练标签由停止梯度的初始预测与已有训练标注自动比较生成，无需新增人工标注。
每个风险头分别对错误／正确像素计算 BCE 均值，再平均实际存在的两组，最后平均有效头；
没有错误、没有某个预测域或忽略像素均有显式处理。风险分数是类别平衡监督后的评分，
**不能视为校准后的错误概率**。前向计算、验证推理和实际预测都不使用标注来生成风险图或修正量。

纠错头输出两个非负幅度：在初始前景中，FP 风险控制降低前景分数；在初始背景中，
FN 风险控制提高前景分数。每个像素的修正限制在正负 4 个 logit 单位，背景分数保持不变。
修正幅度头从很小的输出开始，不依赖“置信度必须接近 0.5”的选点规则。

| 配置项 | 默认值 | 作用 |
| --- | --- | --- |
| `error_refinement` | `false` | 独立总开关；旧配置和旧检查点默认关闭 |
| `error_refinement_mode` | `gated` | `gated` 风险引导；`auxiliary` 只监督风险、不纠错；`plain` 普通残差纠错 |
| `error_refinement_channels` | `32` | 内部通道数，至少 4 且能被 4 整除 |
| `error_max_correction` | `4.0` | 修正幅度上限，单位为 logit |
| `error_risk_weight` | `0.1` | 平衡风险 BCE 的权重 |
| `error_coarse_weight` | `0.2` | 初始 CE 在分割 CE 中的比例 |

主实验目标为 `0.8 * CE(最终) + 0.2 * CE(初始) + 0.1 * Lovasz(最终) + 0.1 * 风险BCE`。
保留初始分割监督，防止其失去意义；总 CE 系数仍为 1。`auxiliary` 模式初始／最终预测完全相同，
两项 CE 合起来等于原 CE。`plain` 与 `gated` 的训练层、参数量和损失一致，
但修正量不读取风险图、不按初始类别门控，用来检验风险引导是否优于普通额外卷积。
新分支使用解码器学习率 `6e-4`；原 MiT 使用 `6e-5`。

实际 B0 实例参数：原轻量组合 5,601,432，加入 `gated` 后 5,616,828；
新增 15,396（约 0.27%）。参数统计不等于 GFLOPs 或推理耗时。

| 实验 | 配置 |
| --- | --- |
| 已有轻量参考，不加纠错 | `configs/segformer_b0_decoder_freqfusion_lovasz.yaml` |
| 完整风险引导纠错，先跑这一组 | `configs/segformer_b0_decoder_freqfusion_error_refinement.yaml` |
| 仅风险辅助监督 | `configs/segformer_b0_decoder_freqfusion_error_auxiliary.yaml` |
| 同参数普通纠错对照 | `configs/segformer_b0_decoder_freqfusion_error_plain.yaml` |

这些配置保持 NIR/R/G、ImageNet MiT-B0、100 轮、batch size 8、seed 42 和原数据划分。
总开关也支持原版 MLP 解码器，与解码器、FreqFusion 开关独立。
首次训练从相同来源的 ImageNet 权重开始，新分支随机初始化；不要用旧实验的 `--resume` 启动新结构。

```bash
cd /root/segformer
source /etc/network_turbo
git pull --ff-only

# Requires the complete MiT-B0 cache already used by earlier experiments.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

RUN=outputs/gf16m_decoder_freqfusion_error_refinement_lovasz_s42

python train.py \
  --config configs/segformer_b0_decoder_freqfusion_error_refinement.yaml \
  --output-dir "$RUN"

python evaluate.py --data-root dataset --checkpoint "$RUN/checkpoints/best.pt" \
  --split val --output-dir "$RUN/evaluation/val"

python evaluate.py --data-root dataset --checkpoint "$RUN/checkpoints/best.pt" \
  --split test --output-dir "$RUN/evaluation/test"

python predict.py --checkpoint "$RUN/checkpoints/best.pt" \
  --input dataset/images/test --mask-dir dataset/masks/test \
  --save-probabilities --save-error-maps --output-dir "$RUN/predictions/test"
```

若权重位于独立本地目录，在训练命令追加 `--pretrained-model /root/models/mit-b0`（按实际路径替换）。
中断后执行 `python train.py --resume outputs/gf16m_decoder_freqfusion_error_refinement_lovasz_s42/checkpoints/last.pt`。
固定评估／预测输出目录只能首次使用；重复导出请省略 `--output-dir` 自动生成时间戳目录。

训练记录新增初始 CE、风险 BCE、FP/FN 监督像素数、验证初始 IoU、风险 AP 和改对／改错像素数。
`error_diagnostics/val_epoch_*.json` 保存各轮验证诊断，`best.pt` 仍按最终预测的验证前景 IoU 选择。
评估 `metrics.json` 是最终分割指标；旁边的 `error_diagnostics.json` 包含初始／最终指标、
改对错误数、改坏正确像素数，以及学习风险与初始熵的定位 AP 对比。
FP AP 仅在初始前景内计算，FN AP 仅在初始背景内计算；AP 使用 2048 桶近似，并非精确排序 AP。
诊断中的“改对”不等于增加相同数量的前景 TP，需结合 IoU、精确率和召回率判断。

预测的 `--save-error-maps` 额外保存 float32 TIFF：`coarse_probabilities/`、`fp_risk_scores/`、
`fn_risk_scores/`、`logit_corrections/`。风险文件保留原始评分，分析时需限制到对应的初始预测域。
提供 `--mask-dir` 才会计算预测诊断；标注不参与模型前向。普通预测图片仍在 `masks/`、
`overlays/`、`comparisons/`，最终前景概率仍在 `probabilities/`。
后续结构选择优先使用验证集，测试集用于固定方案的最终报告。

设计动机参考 [PUGNet（ISPRS JPRS 2026）](https://doi.org/10.1016/j.isprsjprs.2026.01.010)
的上下文不确定性细化、[MedIA 2025 标签细化研究](https://doi.org/10.1016/j.media.2024.103355)
的显式纠错训练，以及 [TIP 2026 一致性不确定性研究](https://doi.org/10.1109/TIP.2026.3732294)
对高置信度错误的讨论。本实现不移植它们的原始模块、医学结构先验、域适应训练或对比损失；
这些论文没有证明本方案对马尾藻有效，也不能替代后续消融及创新性论证。

## 历史实验：F2 编码器轻量适配模块

仅在 MiT **Stage 2 的输出归一化之后**插入一个 UnravelNet 机制适配模块 E。
增强后的 F2 同时送往 Stage 3 和解码器；F1 不变，F3/F4 由新的 F2 继续提取。
模块输入输出均为 `B × 64 × 32 × 32`（B0、256×256 输入），不新增第二编码器或原图分支。

默认内部投影到 128 通道，四组各 32 通道分别执行点特征门控、3×3 局部处理、
横/纵/两条对角方向的中程交互、Gaussian 相关特征与空间/通道交互。
拼接后经轻量混合、投影回 64 通道，以 `F2 + alpha * correction` 反馈。
`alpha` 初始为 0.1，输出投影使用小幅随机初始化；两者均可训练。
模块无前景粗预测、边界头、额外标注或辅助损失。

| 配置项 | 默认值 | 作用 |
| --- | --- | --- |
| `encoder_unravel` | `false` | 独立总开关；打开时固定只作用于 F2 |
| `unravel_channels` | `128` | 模块内部通道数，必须能被 4 整除 |
| `unravel_kernel` | `7` | 中程方向卷积的长度 |
| `unravel_quality_channels` | `64` | 低质量特征路径最大宽度 |
| `unravel_residual_scale` | `0.1` | 可学习残差系数的初值 |

关闭 E 时保留原模型路径、参数名和随机数序列。旧配置缺少这些字段时默认关闭，
已有权重继续支持评估、预测和恢复。首轮 E 实验关闭旧 A/B、判别分支和双编码器。
新增 E 与随机初始化的解码器使用 `decoder_lr=6e-4`，预训练 MiT 使用 `encoder_lr=6e-5`。

四个配置的主损失统一为 `CE + 0.1 * foreground Lovasz`，100 轮、batch size 8、seed 42：

| 实验 | 配置 | E | 改进解码器/FreqFusion |
| --- | --- | --- | --- |
| B0，匹配损失的基线 | `configs/segformer_b0_lovasz.yaml` | 关 | 关 |
| B0 + E | `configs/segformer_b0_unravel_f2.yaml` | 开 | 关 |
| B0 + D | `configs/segformer_b0_decoder_freqfusion_lovasz.yaml` | 关 | 开 |
| B0 + D + E | `configs/segformer_b0_decoder_freqfusion_unravel_f2.yaml` | 开 | 开 |

默认 B0 的实际实例化参数统计（含可学习残差系数，不含固定 Gaussian 缓冲区）：

| 结构 | 总参数 | 新增 E |
| --- | ---: | ---: |
| B0 | 3,714,658 | 0 |
| B0 + E | 3,884,134 | 169,476 |
| B0 + D | 5,601,432 | 0 |
| B0 + D + E | 5,770,908 | 169,476 |

E 使现有组合参数增加约 3.03%；Lovasz 损失不增加推理参数。

首轮直接跑最后一组，与已有 `gf16m_lovasz_s42` 对比，不必重跑这个已有参考实验。
原版 B0 的 CE 结果不能替代同损失的 B0 基线。E 的独立性消融可随后用第二组补充。

```bash
cd /root/segformer
source /etc/network_turbo
git pull --ff-only

# Existing complete MiT cache is required; these variables prevent online HEAD requests.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

python train.py \
  --config configs/segformer_b0_decoder_freqfusion_unravel_f2.yaml \
  --output-dir outputs/gf16m_decoder_freqfusion_unravel_f2_lovasz_s42

python evaluate.py --data-root dataset \
  --checkpoint outputs/gf16m_decoder_freqfusion_unravel_f2_lovasz_s42/checkpoints/best.pt \
  --split test \
  --output-dir outputs/gf16m_decoder_freqfusion_unravel_f2_lovasz_s42/evaluation/test

python predict.py \
  --checkpoint outputs/gf16m_decoder_freqfusion_unravel_f2_lovasz_s42/checkpoints/best.pt \
  --input dataset/images/test --mask-dir dataset/masks/test \
  --save-probabilities \
  --output-dir outputs/gf16m_decoder_freqfusion_unravel_f2_lovasz_s42/predictions/test
```

首次新结构训练仍从相同来源的 ImageNet MiT 权重开始，E 随机初始化。
已有本地 HF 编码器目录时，在训练命令追加 `--pretrained-model /root/models/mit-b0`。
不可通过旧分割模型的 `--resume` 启动新结构。中断后只恢复本次自己的状态：

```bash
python train.py --resume outputs/gf16m_decoder_freqfusion_unravel_f2_lovasz_s42/checkpoints/last.pt
```

评估与预测会根据检查点自动恢复 E，无需再传配置。固定输出目录用于首次评估/预测；
重复运行时换新目录或省略 `--output-dir`，由程序创建时间戳目录。
训练前可用 `python check_model.py --config configs/segformer_b0_decoder_freqfusion_unravel_f2.yaml`
检查单批梯度、参数和显存。正式训练检查 `architecture.json` 的 `encoder_unravel: true`，
以及 `model_summary.json` 的 `parameter_counts.encoder_unravel`；参数增量由实际实例统计，
不能代替 GFLOPs 或延迟测量。

实现参考 [UnravelNet 论文](https://doi.org/10.1016/j.isprsjprs.2025.11.002)
及[作者模块代码](https://github.com/AeroVILab-AHU/LEGNet/blob/main/mmrotate/models/backbones/unravelnet.py)。
本模块属于轻量适配：将作者质量路径固定 256 通道改为 32/64 通道，采用 GroupNorm、
归一化的固定 Gaussian 核、支持矩形/奇数尺寸的方向卷积及 F2 残差接口。
仅依赖现有 PyTorch，不需要新增软件包。它不等同于完整 UnravelNet 或数值复现，
Gaussian 路径也不代表已证明能抑制海面噪声。来源及上游 MIT 许可见 `THIRD_PARTY_NOTICES.md`。

## 基线设置

- 默认模型：SegFormer-B0，Hugging Face Transformers 实现，保留原始 MLP 解码器。
- 编码器：`nvidia/mit-b0` 的 ImageNet-1K 预训练权重；解码器随机初始化；训练时全部参数更新。
- 假定 TIFF 源波段顺序为 `[B, G, R, NIR]`，选择零起始索引 `[3, 2, 1]`，实际输入为 `[NIR, R, G]`。TIFF 本身不改写。
- 首层预训练滤波器：NIR 使用 RGB 滤波器均值；R、G 使用对应的 RGB 滤波器。
- 只用训练集计算各输入波段均值和标准差，验证、评估、预测复用相同统计。
- 增强：水平/垂直翻转、90° 旋转。损失：不加权交叉熵。
- AdamW：编码器学习率 `6e-5`、解码器 `6e-4`、weight decay `0.01`；余弦学习率；默认 100 轮、batch size 8、seed 42。
- 验证集的**前景 IoU**用于选择最佳模型。测试集不参与训练或选模。

这些是初始基线设置，不代表已通过实验确认最优。模型改进的消融应保持输入、预训练、划分和训练设置一致。

## 前景 Lovász 损失对照

在改进解码器＋FreqFusion 配置上使用 `--loss cross_entropy_lovasz`。从第 1 轮开始使用交叉熵与前景 Lovász-Softmax 的加权和，默认 `lovasz_weight: 0.1`。Lovász 项按批次汇总像素，纯背景批次使用交叉熵。有前景的批次中，背景像素参与前景误报的惩罚。验证仍用交叉熵记录损失，以验证集前景 IoU 选 `best.pt`。

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python train.py \
  --config configs/segformer_b0_decoder_freqfusion.yaml \
  --loss cross_entropy_lovasz \
  --output-dir outputs/gf16m_lovasz_s42
```

训练输出的 `metrics.csv` 分别记录 `train_main_loss`、`train_lovasz_loss`、`train_lovasz_weight` 和 `train_lovasz_batches`。损失依据 Berman 等人的 [Lovász-Softmax 论文](https://openaccess.thecvf.com/content_cvpr_2018/html/Berman_The_LovaSz-Softmax_Loss_CVPR_2018_paper.html)。

## 马尾藻难例对比训练

在改进解码器＋FreqFusion 配置上使用 `--loss cross_entropy_contrastive` 开启实验。前 5 轮使用交叉熵，随后添加权重为 0.1 的对比损失。训练批次内，以标注的背景像素在 31×31 邻域中的平均 NIR 为参照，将可估计局部背景的马尾藻像素按绝对差值排序。低对比度四分位提供弱藻带查询，高对比度四分位提供同类参照，模型给出高前景分数的标注背景提供难负样本。每组每批最多取 128 个像素；缺少合适样本的批次继续计算交叉熵。

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python train.py \
  --config configs/segformer_b0_decoder_freqfusion.yaml \
  --loss cross_entropy_contrastive \
  --output-dir outputs/gf16m_hard_algae_contrastive_s42
```

对比损失使用分类前的解码特征，部署沿用轻量版的参数量和前向路径。训练输出的 `metrics.csv` 记录 `train_main_loss`、`train_contrastive_loss`、`train_contrastive_weight` 和 `train_contrastive_batches`，仍用验证集前景 IoU 选 `best.pt`。

## 完整双编码器：MiT-B0＋ResNet-50

本轮主配置为 `configs/segformer_b0_dual_full.yaml`。同一幅 NIR/R/G 图像进入 MiT-B0 与完整 ResNet-50。两路各输出 1/4、1/8、1/16、1/32 尺度特征，在每一级进行交互；ResNet 输入层另分出 1/2 尺度特征，经过三个空间残差卷积块持续处理，在解码恢复到半尺寸时参与最终融合。旧 A/B 和前景／背景判别分支均关闭，训练只有最终分割头的交叉熵。

**逐级交互的实际顺序：**同一级原始 MiT/CNN 特征先投影、生成位置与通道相关门控，分别计算两路修正量，再同时残差更新。修正后的两路进入各自下一阶段。每一级另将更新后的 CNN 特征投影到 MiT 通道数，与更新后的 MiT 特征融合，交给现有渐进解码器和 FreqFusion；因此四个 CNN 阶段都有实际输出用途，包括最后一级。这是无循环的前向计算。残差缩放系数可学习，初值为 `0.1`，不是零初始化的旧原型分支。

**半尺寸通路：**从 ResNet stem 分出真实的 1/2 尺度特征，经持续卷积处理；解码器先恢复到实际输入的半尺寸，再通过语义引导门控、拼接和卷积与此通路融合，最后继续原全尺寸恢复与分类。没有对输入做超分辨率，也不引入额外波段。

默认宽度下完整参数量 **33,736,920**：MiT 3,319,392、ResNet-50 23,508,032、逐级交互/融合 4,314,880、半尺寸卷积分支 226,176、半尺寸融合 86,400、原解码改造 1,967,970、FreqFusion 314,070。完整版本约为原组合 5,601,432 参数的 6.02 倍；参数增加不等于已经证明指标提升或方法创新。

ResNet-50 使用标准 `[3,4,6,3]` bottleneck，遵循 TorchVision v1.5 的 stride 位置，移除分类 FC，支持官方 ImageNet-1K V2 state-dict；实现只依赖 PyTorch，不需要新增 torchvision/MMCV。两路都使用 ImageNet 预训练，首层均按当前 NIR/R/G 规则适配。两个预训练主干使用 `encoder_lr`，交互层、高分辨率通路和解码器使用 `decoder_lr`。`--no-pretrained` 会将两路都随机初始化。新增 CNN 也带来额外预训练表示，不能把全部收益直接归因于交互机制。

| 配置 | 四级编码反馈 | 半尺寸通路 | 用途 |
| --- | --- | --- | --- |
| `segformer_b0_decoder_freqfusion.yaml` | 无 CNN | 无 | 已有直接对照 |
| `segformer_b0_dual_fusion.yaml` | 关闭 | 关闭 | 两个独立编码器的四尺度融合对照 |
| `segformer_b0_dual_interaction.yaml` | 开启 | 关闭 | 检验逐级反馈作用 |
| `segformer_b0_dual_full.yaml` | 开启 | 开启 | 本轮完整主实验 |

开关分别为 `dual_encoder`、`dual_interaction`、`dual_highres`。只有关闭 `dual_encoder` 才恢复单编码器；其余两个字段只控制双编码器内部组件。`dual_highres_channels: 64`、`dual_highres_blocks: 3` 决定高分辨率分支宽度与块数，`dual_residual_scale: 0.1` 是交互/融合的可学习残差缩放初值。双编码器要求 `decoder_fusion: progressive`、`decoder_upsampling: learned`；FreqFusion 仍可单独开关。所有结构设置随检查点保存，已有检查点不能通过修改配置改变结构后续训。

### AutoDL 更新、准备权重与训练

```bash
cd /root/segformer
source /etc/network_turbo
git pull --ff-only
```

项目依赖没有增加，沿用原来的 PyTorch 2.1.2 / CUDA 11.8 镜像即可。MiT 权重通常已在之前训练时缓存；ResNet-50 权重是新增下载。先联网保存到系统盘：

```bash
python download_pretrained.py --cnn-only --output-dir /root/models
```

下载脚本使用官方 `download.pytorch.org` URL 并校验 SHA256，生成 `/root/models/resnet50_imagenet1k_v2.pth` 与来源记录。如果也需要保存完整本地 MiT，去掉 `--cnn-only`，会额外生成 `/root/models/mit-b0/`。若服务器下载失败，也可在本地运行脚本的 CNN-only 模式，再上传同名权重文件。

先检查服务器上 batch size 8 的单批训练显存；此命令默认随机初始化、不下载权重、不写训练结果，也不验证分割精度：

```bash
python check_model.py --config configs/segformer_b0_dual_full.yaml
```

检查包含前向、反向和 AdamW 第一步，打印参数量、损失和 CUDA 峰值显存。这里不会冻结任一主干。不同 GPU、CUDA/cuDNN 环境的峰值可能不同；如果显存不足，先用 `--batch-size 4` 检查，并对对应对照实验采用相同 batch 设置，不能把不同训练设置的变化都归为结构收益。

已有完整 MiT 缓存后，使用本地 CNN 文件开始新的独立实验：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python train.py \
  --config configs/segformer_b0_dual_full.yaml \
  --cnn-pretrained-model /root/models/resnet50_imagenet1k_v2.pth \
  --output-dir outputs/gf16m_dual_full_s42
```

保持 100 轮、batch size 8、seed 42、NIR/R/G、现有学习率与数据划分。离线变量不会补齐缺失的 MiT 文件；已有本地 MiT 时追加 `--pretrained-model /root/models/mit-b0`。输出目录必须是新目录，不加载此前分割模型的 `best.pt` 来启动新结构。若需要 `batch_size 4`，在新训练命令追加 `--batch-size 4` 并使用体现该设置的新输出名。

两组结构消融分别替换配置与输出目录独立训练，均保留相同的双 ImageNet 初始化：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python train.py --config configs/segformer_b0_dual_fusion.yaml --cnn-pretrained-model /root/models/resnet50_imagenet1k_v2.pth --output-dir outputs/gf16m_dual_fusion_s42
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python train.py --config configs/segformer_b0_dual_interaction.yaml --cnn-pretrained-model /root/models/resnet50_imagenet1k_v2.pth --output-dir outputs/gf16m_dual_interaction_s42
```

中断后恢复完整实验自身的状态，不重新下载任一预训练编码器：

```bash
python train.py --resume outputs/gf16m_dual_full_s42/checkpoints/last.pt
```

训练期间用验证集选模。确定方案后，用保存的 `best.pt` 评估整个测试集和导出所有预测：

```bash
python evaluate.py --data-root dataset --checkpoint outputs/gf16m_dual_full_s42/checkpoints/best.pt --split test
python predict.py --checkpoint outputs/gf16m_dual_full_s42/checkpoints/best.pt --input dataset/images/test --mask-dir dataset/masks/test
```

测试指标默认在 `outputs/gf16m_dual_full_s42/evaluation/test-时间戳/metrics.json`，全部预测在 `outputs/gf16m_dual_full_s42/predictions/时间戳/`。训练目录中的 `architecture.json` 和 `model_summary.json` 分别保存全部开关和分项参数量。数据集、权重和输出仍由 `.gitignore` 排除。

双路表示与高分辨率分工可参考 [BiSeNet V2](https://link.springer.com/article/10.1007/s11263-021-01515-2)、[HRNet](https://arxiv.org/abs/1908.07919)；本实现属于研究性组合与适配，不声称复现原文、保证增益或已证实创新。实验有效后仍需补充同容量/同预训练条件的对照及多种子结果。

## 编码器前景／背景判别分支

新分支在 **MiT 第 2 阶段的 F2 后**运行：先将 F2 投影到较小通道数，生成粗略的前景／背景概率；使用软概率在每张图内分别汇聚两类代表特征，再通过余弦相似度比较各位置与两类代表，结合类别上下文生成残差修正量。修正后的 **F2′ 同时输入第 3 阶段编码器和解码器**，F3、F4 因此也受到反馈影响。它不是只在四层编码结束后修改解码器输入。

原编码器的预训练参数保留；新分支随机初始化，最后的残差投影为全零初始化，使初始修正量为零。保留原特征的残差通路，避免用粗预测硬删除弱目标。模型训练后修正量才可能逐渐产生作用，是否提高指标需要实验验证。

这是借鉴前景／背景分离和类别代表特征思路的实验性适配，可参考 [CamoFormer](https://mftp.mmcheng.net/Papers/24PAMI-CamoFormer.pdf) 与 [Prototype-Based Semantic Segmentation](https://pure.bit.edu.cn/en/publications/prototype-based-semantic-segmentation/)。本实现不声称复现这些论文的完整结构或结果，代码适配本身也不代表已经证明方法创新。

| 字段 | 默认值／本轮值 | 含义 |
| --- | --- | --- |
| `encoder_discrimination` | 默认 `false`，本轮 `true` | 新分支独立开关；旧配置省略时关闭 |
| `discrimination_mode` | `feedback` | `feedback` 修正 F2；`auxiliary` 只训练粗分割头，不将修正反馈给编码器 |
| `discrimination_channels` | `32` | 分支内部特征通道数 |
| `discrimination_temperature` | `0.2` | 类别相似度转换为权重时的温度 |
| `discrimination_aux_weight` | `0.2` | 粗分割辅助交叉熵的权重 |

开启分支时，训练总损失为 **主分割交叉熵 + `discrimination_aux_weight` × 粗分割交叉熵**。粗预测只使用当前图像的特征，训练真值用于计算辅助监督；验证、测试和预测不读取真值来生成类别代表。辅助监督是新增训练条件，应与特征反馈作用分别消融。

新分支采用 `decoder_lr`（本轮 `6e-4`），原编码器采用 `encoder_lr`（`6e-5`）。虽然新分支作用在编码器内部，但它没有 ImageNet 预训练，因此与随机初始化的解码器使用相同学习率。旧配置的优化设置保持原样；本模块不增加依赖库。

### 配置与独立消融

这里用 D 表示现有“渐进解码＋可学习上采样＋FreqFusion”，E 表示新增编码器判别分支：

| 实验 | 配置文件 | 判别分支模式 |
| --- | --- | --- |
| 原版 B0 | `configs/segformer_b0.yaml` | 关闭 |
| B0＋D | `configs/segformer_b0_decoder_freqfusion.yaml` | 关闭 |
| B0＋E | `configs/segformer_b0_discrimination.yaml` | `feedback`，原版 MLP 解码器，FreqFusion 关闭 |
| B0＋D＋E（本轮主实验） | `configs/segformer_b0_decoder_freqfusion_discrimination.yaml` | `feedback` |
| B0＋D＋粗分割辅助监督 | `configs/segformer_b0_decoder_freqfusion_auxiliary.yaml` | `auxiliary`，F2 不修正 |

所有新配置均关闭旧 A/B，保留 NIR/R/G、ImageNet 编码器初始化、100 轮、batch size 8、seed 42 等设置。已有 B0 与 B0＋D 结果在数据划分和训练设置一致时可沿用。每个新版本都从相同来源的 ImageNet 编码器独立训练；**不要通过 `--resume` 加载旧基线或旧组合实验的分割检查点来启动新结构**。

服务器更新代码后，先运行本轮主实验，输出目录必须是新目录：

```bash
cd /root/segformer
python train.py --config configs/segformer_b0_decoder_freqfusion_discrimination.yaml --output-dir outputs/gf16m_decoder_freqfusion_discrimination_s42
```

如果要分别验证新分支是否能独立起作用、增益是否主要来自辅助监督，再独立运行：

```bash
python train.py --config configs/segformer_b0_discrimination.yaml --output-dir outputs/gf16m_discrimination_s42
python train.py --config configs/segformer_b0_decoder_freqfusion_auxiliary.yaml --output-dir outputs/gf16m_decoder_freqfusion_auxiliary_s42
```

已有完整 Hugging Face 编码器缓存时，可在新训练命令前加 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`；离线模式不会补齐缺失文件。也可以追加 `--pretrained-model /root/models/mit-b0`，指定已保存的本地分类编码器目录。

启动后检查 `architecture.json` 和 `model_summary.json`，确认 `encoder_discrimination: true`、`discrimination_mode: feedback`，以及本轮的解码器与 FreqFusion 开关。训练记录包含主分割、辅助和总训练损失，避免把总训练损失直接当成与旧基线完全相同的单一交叉熵。验证损失和验证指标仍针对最终分割预测，使用验证集前景 IoU 选出 `best.pt`。

主实验中断后，从它自身的检查点恢复：

```bash
python train.py --resume outputs/gf16m_decoder_freqfusion_discrimination_s42/checkpoints/last.pt
```

新分支开关、模式和结构参数随检查点保存，续训、评估和预测会自动离线重建结构。修改 YAML 开关只影响下一次独立训练，不能用它改变已有检查点结构；旧实验仍按保存的原结构加载。

确定方案后，使用验证集选出的最佳检查点评估**全部测试集**：

```bash
python evaluate.py --data-root dataset --checkpoint outputs/gf16m_decoder_freqfusion_discrimination_s42/checkpoints/best.pt --split test
```

指标保存在 `outputs/gf16m_decoder_freqfusion_discrimination_s42/evaluation/test-时间戳/metrics.json`，默认的 8 张预览不影响全测试集指标。导出测试集每张图的预测掩膜、叠加图和对比图：

```bash
python predict.py --checkpoint outputs/gf16m_decoder_freqfusion_discrimination_s42/checkpoints/best.pt --input dataset/images/test --mask-dir dataset/masks/test
```

预测图片保存在 `outputs/gf16m_decoder_freqfusion_discrimination_s42/predictions/时间戳/` 的 `masks/`、`overlays/`、`comparisons/`。另外两个新实验的续训、评估、预测只需替换各自的输出目录。

## FreqFusion：原版基线加新模块

使用 `configs/segformer_b0_freqfusion.yaml`，独立训练 **Baseline + FreqFusion**：

- `freqfusion: true`：启用 FreqFusion。原版基线配置为 `false`；旧 YAML 未写此字段时也默认关闭。
- `decoder_fusion: mlp`、`decoder_upsampling: bilinear`：关闭此前改造的渐进融合和可学习上采样。
- `module_a: false`、`module_b: false`：关闭旧 A/B。本轮不支持 FreqFusion 与旧 A/B 组合。
- 编码器、NIR/R/G 输入、ImageNet 初始化、损失、学习率、100 轮和 seed 42 等沿用基线设置；新增模块随机初始化，训练时全部参数更新。

**网络中发生的变化：**保留四层特征的原线性投影。FreqFusion 按 F4 → F3 → F2 → F1 逐级对齐、处理特征；聚合特征的通道数依次为 D、2D、3D、4D，其中 D=256。最后仍使用原版解码器的四层特征拼接顺序和原融合层、BN、ReLU、dropout、分类层，在 F1 尺度分类后双线性恢复 logits 到输入尺寸。这里没有加入此前 `progressive` 解码器的三个 `3×3 Conv → BN → ReLU` 融合块。

FreqFusion 根据两路特征生成低通／高通核，并通过局部相似度引导的重采样调整上采样特征；目标是检验内容相关的跨尺度融合是否有效，不能预设提高指标。该实现是依据 [FreqFusion 论文](https://arxiv.org/abs/2408.12879)（TPAMI 2024，DOI：10.1109/TPAMI.2024.3449959）与[作者源码](https://github.com/Linwei-Chen/FreqFusion)机制进行的独立实现和本工程适配，不是逐字复制作者代码，也不声称数值复现原论文结果。

| 字段 | 本轮配置值 | 含义 |
| --- | --- | --- |
| `freqfusion` | `true` | 模块总开关，默认 `false` |
| `freqfusion_compressed_channels` | `64` | 核预测和特征相似度计算所用压缩通道数 |
| `freqfusion_lowpass_kernel` | `5` | 自适应低通核边长 |
| `freqfusion_highpass_kernel` | `3` | 自适应高通核边长 |
| `freqfusion_resample_groups` | `4` | 局部相似度引导的重采样分组数 |
| `freqfusion_checkpoint` | `true` | 训练时重计算部分中间量以节省显存，可能增加耗时 |
| `freqfusion_chunk_size` | `32` | 内容相关重组按通道分块计算的块大小，用于控制峰值显存 |

模块采用纯 PyTorch 运算，不新增 MMCV、自定义 CUDA 扩展或其他依赖。它仍会增加计算和显存开销。组合实验使用下节的独立配置 `configs/segformer_b0_decoder_freqfusion.yaml`；本节的 FreqFusion 单开配置保持 `mlp + bilinear`。

适配细节：动态重组采用低分辨率邻域展开和通道分块；边缘使用 `replicate` 填充；奇数尺寸的相邻特征通过补齐、计算和裁剪处理；保留 Hugging Face 的四路通道拼接顺序。这些实现选择应在复现实验时记录。

### 训练、续训与测试

在 AutoDL 项目根目录开始新的独立训练，输出目录必须尚未使用：

```bash
cd /root/segformer
python train.py --config configs/segformer_b0_freqfusion.yaml --output-dir outputs/gf16m_freqfusion_s42
```

启动日志和 `architecture.json` 应显示 `freqfusion: true`、`decoder_fusion: mlp`、`decoder_upsampling: bilinear`，且 A/B 均为 `false`。`model_summary.json` 单独记录 FreqFusion 参数数量；本轮 `decoder_redesign` 为 0，表示没有实例化此前的解码器改造部分。

首次下载预训练编码器超时，可在同一个终端执行 `source /etc/network_turbo` 后重试。若编码器已经完整缓存，可强制本次新训练离线加载：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python train.py --config configs/segformer_b0_freqfusion.yaml --output-dir outputs/gf16m_freqfusion_s42
```

离线变量不会下载缺失文件。已有本地 Hugging Face 编码器目录时，可在训练命令追加 `--pretrained-model /root/models/mit-b0`。新实验仍从 ImageNet 编码器初始化，不能使用旧基线或改进解码器的 `--resume` 来启动。

中断后恢复 FreqFusion 实验自身的完整状态：

```bash
python train.py --resume outputs/gf16m_freqfusion_s42/checkpoints/last.pt
```

结构与模块配置随检查点保存，恢复、评估和预测会自动重建。将 YAML 中的 `freqfusion` 改为 `false`，只对下一次独立新训练生效；不能用它改变已有检查点的结构。在本轮其他开关保持不变时，关闭 FreqFusion 就是原版基线。

验证集用于选择方案；确定本轮结果后，用验证集选出的最佳检查点评估测试集：

```bash
python evaluate.py --data-root dataset --checkpoint outputs/gf16m_freqfusion_s42/checkpoints/best.pt --split test
```

指标默认保存在 `outputs/gf16m_freqfusion_s42/evaluation/test-时间戳/metrics.json`，默认只导出 8 张预览，但指标覆盖全部测试图像。导出测试集每张图的预测掩膜、叠加图和有真值的对比图：

```bash
python predict.py --checkpoint outputs/gf16m_freqfusion_s42/checkpoints/best.pt --input dataset/images/test --mask-dir dataset/masks/test
```

预测默认保存在 `outputs/gf16m_freqfusion_s42/predictions/时间戳/` 的 `masks/`、`overlays/`、`comparisons/`。原始实验目录保留不动；比较时使用相同数据划分、初始化来源和训练设置。

## 完整改进解码器 + FreqFusion：组合实验

使用 `configs/segformer_b0_decoder_freqfusion.yaml`，同时开启 `decoder_fusion: progressive`、`decoder_upsampling: learned` 和 `freqfusion: true`。旧 `module_a`、`module_b` 均关闭。四组主实验对应关系如下：

| 实验 | 配置文件 | `decoder_fusion` | `decoder_upsampling` | `freqfusion` |
| --- | --- | --- | --- | --- |
| 原版基线 | `configs/segformer_b0.yaml` | `mlp` | `bilinear` | `false` |
| 基线 + 完整改进解码器 | `configs/segformer_b0_decoder_full.yaml` | `progressive` | `learned` | `false` |
| 基线 + FreqFusion | `configs/segformer_b0_freqfusion.yaml` | `mlp` | `bilinear` | `true` |
| 基线 + 完整改进解码器 + FreqFusion | `configs/segformer_b0_decoder_freqfusion.yaml` | `progressive` | `learned` | `true` |

**组合路径：**四层编码特征先各自投影到 256 通道，从 F4 开始依次与 F3、F2、F1 交互。每一级先由 FreqFusion 处理浅层特征并对齐深层特征，再将两路相加，经过 `3×3 Conv → BN → ReLU`；融合特征始终为 256 通道。最后使用两级可学习上采样恢复至输入尺寸，经 dropout 和分类层输出预测。FreqFusion 作用在逐级融合内部，不是串接在最终预测图之后。

组合版本与 FreqFusion 单开版本使用相同机制和超参数，但单开 MLP 路径会逐级拼接通道，组合路径采用相加融合，因此模块输入通道和参数量不同。实际参数量以各实验的 `model_summary.json` 为准，不能直接将两个单开实验的参数增量相加。

保持与前三组一致的数据划分、NIR/R/G、ImageNet 编码器初始化、交叉熵、学习率、batch size 8、100 轮和 seed 42，独立开始新训练：

```bash
cd /root/segformer
python train.py --config configs/segformer_b0_decoder_freqfusion.yaml --output-dir outputs/gf16m_decoder_freqfusion_s42
```

若完整编码器已经缓存，可在同一训练命令前加 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`。本地编码器目录也可通过 `--pretrained-model /root/models/mit-b0` 指定。新实验的解码器和 FreqFusion 随机初始化，不使用前三组的检查点续训；输出目录必须尚未使用。

启动后核对 `architecture.json`：`decoder_fusion` 为 `progressive`、`decoder_upsampling` 为 `learned`、`freqfusion` 为 `true`，A/B 均为 `false`。`model_summary.json` 中 `decoder_redesign` 与 `freqfusion` 参数量均应大于 0。配置和结构随检查点保存，评估与预测会自动恢复。

仅在组合实验自身中断时恢复其状态：

```bash
python train.py --resume outputs/gf16m_decoder_freqfusion_s42/checkpoints/last.pt
```

验证集用于选择最佳检查点。训练完成后评估测试集：

```bash
python evaluate.py --data-root dataset --checkpoint outputs/gf16m_decoder_freqfusion_s42/checkpoints/best.pt --split test
```

测试指标保存在 `outputs/gf16m_decoder_freqfusion_s42/evaluation/test-时间戳/metrics.json`。默认评估预览为 8 张，指标覆盖全部测试图像。导出测试集全部预测图片：

```bash
python predict.py --checkpoint outputs/gf16m_decoder_freqfusion_s42/checkpoints/best.pt --input dataset/images/test --mask-dir dataset/masks/test
```

预测文件默认保存在 `outputs/gf16m_decoder_freqfusion_s42/predictions/时间戳/`。已有前三组在设置一致时可沿用，本轮补充组合实验即可；是否互补及是否稳定提升，需要根据实验结果判断。

## 新解码器：保留独立消融

以下配置保留此前只改解码器的路线：编码器及 F1、F2、F3、F4 四层输出保持原结构，不增加原图分支，三个配置的 `module_a`、`module_b` 均为 `false`，默认关闭 FreqFusion。是否存在稳定收益仍需通过相同设置下的独立实验和多个 seed 判断。

### 融合与上采样

四层特征均先经过各自的线性投影，统一到 256 通道。融合可选：

- `decoder_fusion: mlp`：精确复用原版四层并行 MLP 融合，包括对齐到 F1、拼接、原融合卷积、BN 和 ReLU。
- `decoder_fusion: progressive`：从投影后的 F4 开始，依次双线性对齐到 F3、F2、F1 的实际空间尺寸；每次与对应投影特征相加，再经过 `3×3 Conv → BN → ReLU`。三次融合后停在 F1，标称为输入的 1/4 尺度。

融合后的特征采用以下一种输出方式：

- `decoder_upsampling: bilinear`：在 F1 尺度经过 dropout 和 `1×1` 分类层输出 logits，再由现有训练、评估和预测流程双线性插值到输入尺寸。
- `decoder_upsampling: learned`：先用 `1×1` 卷积降到 64 通道，双线性上采样到原输入的半尺寸，再用 `3×3 Conv → BN → ReLU` 细化；随后用 `1×1` 卷积降到 32 通道，双线性上采样到精确原输入尺寸，再用 `3×3 Conv → BN → ReLU` 细化；最后经过 dropout 和 `1×1` 分类层输出 logits。各级目标尺寸由实际输入尺寸确定，不依赖连续两次固定倍率来推算最终尺寸。

这里的可学习上采样是在插值后的特征上学习细化，内部仍使用双线性插值；它不是超分辨率，也不保证补回编码或降采样中丢失的信息。

### 配置与解码器内部四组消融

新增的完整配置字段如下，YAML 未写这些字段时自动采用默认值：

| 字段 | 默认值 | 可选值与含义 |
| --- | --- | --- |
| `decoder_fusion` | `mlp` | `mlp`：原版并行融合；`progressive`：F4 → F3 → F2 → F1 渐进融合 |
| `decoder_upsampling` | `bilinear` | `bilinear`：F1 分类后插值 logits；`learned`：逐级上采样并细化特征，在原尺寸分类 |
| `upsample_channels` | `[64, 32]` | 两级可学习上采样的通道数，仅 `learned` 使用 |

当 A/B 和 FreqFusion 均关闭且采用默认 `mlp + bilinear` 时，使用原始 Hugging Face SegFormer 模型；旧 baseline YAML 不包含新字段时行为保持一致。各新配置完整保留 baseline 的预训练来源、NIR/R/G 波段、数据路径、seed 42、100 轮、batch size 8、优化器和损失等设置。

| 版本 | 完整配置文件 | 融合 | 输出方式 | 用途 |
| --- | --- | --- | --- | --- |
| 原版基线 | `configs/segformer_b0.yaml` | `mlp` | `bilinear` | 当前路线的对照 |
| 仅渐进融合 | `configs/segformer_b0_decoder_progressive.yaml` | `progressive` | `bilinear` | 检查逐级融合的作用 |
| 仅可学习上采样 | `configs/segformer_b0_decoder_upsample.yaml` | `mlp` | `learned` | 检查原尺寸分类前的特征细化 |
| 完整解码器 | `configs/segformer_b0_decoder_full.yaml` | `progressive` | `learned` | 首轮方向验证 |

全部解码器参数（包括投影、融合、上采样和分类层）使用 `decoder_lr: 0.0006` 参数组；编码器使用 `encoder_lr: 0.00006`。ImageNet 预训练只加载编码器，解码器随机初始化，训练时全部参数更新。各版本必须独立开始新训练，不能用旧 `best.pt` 或前一版本的 `--resume` 启动新结构。

首轮可先训练完整解码器，与已有、设置一致的原版基线比较；不要求立即跑满四组。若需要区分融合与上采样各自的作用，再独立运行两组单项消融。一次 seed 的结果仅用于判断下一步方向，不能据此确认稳定增益。

## 旧 A/B 结构与配置开关（保留复现）

本节是之前的局部补充与门控路线，保留其配置和诊断流程用于复现。旧配置采用默认 `mlp + bilinear` 且关闭 FreqFusion；其中 `configs/segformer_b0.yaml` 的 A/B 均关闭，使用原版 SegFormer。旧 A/B 处理发生在编码器输出与原版 MLP 解码器之间，编码器结构和原版解码器计算保留：

- **A：多感受野局部补充。** 默认分别处理 F1、F2。每个局部分支采用深度卷积、GELU 和逐点卷积，生成新增信息；A-only 将分支结果取平均后加回原特征。
- **B：深浅联合门控。** 由原浅层特征、A 的局部候选和对齐后的 F3/F4 上下文生成每个分支的空间 sigmoid 权重，再将加权补充加回原特征。门控只作用于新增信息，不直接过滤原浅层路径。各分支权重独立，不使用必须总和为 1 的 softmax，因此可同时减小。
- **浅层门控对照。** `gate_mode: shallow` 取消门控生成中的 F3/F4 上下文；最终原版解码器仍使用 F3、F4，避免把移除深层特征误当成取消引导。

B 用于选择 A 的候选信息，因此不提供 B 开启而 A 关闭的版本。局部增强和门控是否改善识别、是否减少误检，均由实验检验，不预设结果。

所有结构设置在 YAML 中配置：

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `module_a` | `false` | 开启旧局部残差分支；关闭时跳过该模块，解码器仍由新字段决定 |
| `module_b` | `false` | 开启分支门控，要求 A 已开启 |
| `local_kernels` | `[3, 5, 7]` | 局部分支卷积核；奇数 3–31，可重复 |
| `refinement_stages` | `[1, 2]` | 处理 F1/F2，编号从 1 开始；可选 `[1]` 或 `[2]` |
| `gate_mode` | `deep_shallow` | 深浅联合门控；`shallow` 为浅层门控对照，仅 B 开启时使用 |
| `gate_reduction` | `4` | 门控中间通道约为当前浅层通道的 1/4，最少 1 通道 |
| `gate_init_probability` | `0.3333333333333333` | 各 sigmoid 门控的初始值，必须严格介于 0 和 1 之间 |
| `residual_init_std` | `0.001` | 局部分支末尾逐点卷积权重的初始化标准差 |

默认三个分支的门控初值为 1/3，与 A-only 的平均权重一致；局部分支以小幅残差开始。配置值不会按分支数量静默改写。修改分支数量且启用 B 时，需明确选择门控初值：两条及以上分支可用 `1/分支数`；单分支不能设为 1，可设合法值如 0.5，并记录初始增强幅度的差异。多种配置之间不保证全部随机初始化参数逐位相同。

提供以下完整配置，训练设置均为 NIR/R/G、ImageNet 编码器预训练、不加权交叉熵和 100 轮：

| 配置文件 | A | B | 用途 |
| --- | --- | --- | --- |
| `segformer_b0.yaml` | 关闭 | 关闭 | 原版基线 |
| `segformer_b0_a.yaml` | 开启 | 关闭 | 多感受野、固定平均融合 |
| `segformer_b0_ab.yaml` | 开启 | 深浅联合 | 旧 A/B 完整结构 |
| `segformer_b0_a_shallow_gate.yaml` | 开启 | 浅层门控 | 检验深层引导的作用 |
| `segformer_b0_single_scale.yaml` | `[3, 3, 3]` | 关闭 | A 的单感受野对照，保留三个独立分支 |
| `segformer_b0_ab_single_scale.yaml` | `[3, 3, 3]` | 深浅联合 | 完整结构中的单感受野对照 |

单感受野配置保留三个独立分支及 1/3 的门控初值，其深度卷积参数量仍与 `[3, 5, 7]` 不完全一致，需要记录实际模型规模。`[3]` 可作为更少参数的工程选择，但不能用来排除参数量影响；若同时启用 B，其门控初值必须小于 1，例如 0.5。

结构配置随检查点保存；续训、评估和预测按检查点重建结构，不需要另传 A/B 配置。更改结构应开启新的独立训练，不能将基线的训练后权重当作改进版本的续训起点来与独立训练基线比较。

## 目录结构

```text
configs/
  segformer_b0.yaml
  segformer_b0_freqfusion.yaml
  segformer_b0_decoder_freqfusion.yaml
  segformer_b0_decoder_progressive.yaml
  segformer_b0_decoder_upsample.yaml
  segformer_b0_decoder_full.yaml
  segformer_b0_a.yaml
  segformer_b0_ab.yaml
  segformer_b0_a_shallow_gate.yaml
  segformer_b0_single_scale.yaml
  segformer_b0_ab_single_scale.yaml
segformer_baseline/
  config.py          配置读取和校验
  dataset.py         TIFF 读取、增强、归一化、数据指纹
  model.py           模型构建和预训练适配
  refinement.py      旧 A 局部补充、B 分支门控和原版解码器包装
  decoder.py         渐进融合、可学习上采样和解码器包装
  freqfusion.py      自适应滤波、局部相似度重采样和内容相关重组
  engine.py          训练与评估循环
  metrics.py         二分类指标
  checkpoint.py      检查点和随机状态恢复
  visualization.py   训练曲线、预测图片
  utils.py           日志、环境记录、文件导出
train.py
evaluate.py
predict.py
diagnose.py          已训练 A/B 模型的残差、门控与临时旁路诊断
requirements.txt
dataset/             不参与 Git 管理
outputs/             不参与 Git 管理
```

数据集必须按文件名配对：

```text
dataset/
  images/{train,val,test}/*.tif
  masks/{train,val,test}/*.tif
```

当前数据是 `256×256×4` HWC 图像、`256×256` 掩膜，训练/验证/测试分别为 700/87/89 对。支持 `.tif`、`.tiff`；图像需有限数值；掩膜接受 0、1、255（1/255 都视为目标）。其他标签值会报错。训练/评估批次内的空间尺寸需一致。

当前切片来自同一张原始大图，缺少原图位置记录；现有划分尚未证实空间独立，跨划分重叠和空间相关性也未完全排除。首轮保留现有 dataset，不删除其中的全零背景切片，各版本使用同一划分。结果应限定为当前单场景切片划分下的比较，不能直接解释为跨日期或跨海域泛化；后续若获得独立场景，可增加外部评估。

GF 的 B-G-R-NIR 存储顺序来自数据描述，元数据没有波段名称；需要保证实际导出没有重新排列波段。

## AutoDL 环境

推荐使用已选定的 PyTorch 2.1.2 / Python 3.10 / CUDA 11.8 基础镜像。`requirements.txt` 不安装或升级 PyTorch，补装项目库即可：

```bash
cd /root/segformer
python -m pip install -r requirements.txt
```

检查 Python 和 GPU：

```bash
python -c "import sys, torch; print(sys.executable); print(torch.__version__); print(torch.cuda.is_available())"
```

默认要求 CUDA，GPU 不可用会明确报错；需要 CPU 时显式传 `--device cpu`。从新 Conda 环境开始时，必须在该环境单独安装 GPU 版 PyTorch。

GitHub / Hugging Face 连接超时时，可在**同一个服务器终端**启用 AutoDL 官方学术加速，再重试：

```bash
source /etc/network_turbo
```

官方说明：<https://www.autodl.com/docs/network_turbo/>。安装普通软件包时若代理影响访问，可以按官方说明关闭：

```bash
unset http_proxy
unset https_proxy
```

首次新训练会下载编码器。可用 `--pretrained-model /root/models/mit-b0` 指定本地、由 Hugging Face `save_pretrained` 保存的分类编码器目录。续训、评估和预测直接从检查点重建模型，不需要重新下载预训练权重。

按当前保存镜像的方案，代码、dataset、outputs 放在 `/root/segformer/`，使用系统盘中的 Python 环境。标准实例的 `/root/autodl-tmp` 属于数据盘，不包含在系统盘镜像里。运行结束后关机，再保存镜像；镜像保留保存时的状态。

## 训练

所有命令在项目根目录执行；相对路径以终端当前目录为准。

前台训练（终端有动态进度条）：

```bash
python train.py --config configs/segformer_b0.yaml --output-dir outputs/segformer-b0-seed42-run1
```

命令行可以覆盖 YAML 中的常用参数，例如 `--epochs 100 --batch-size 8 --seed 42`。配置文件不写 `output_dir` 时，自动创建带时间戳的实验目录。新训练拒绝覆盖已有实验；重复实验请换新目录。

后台运行（SSH 断开后继续）：

```bash
mkdir -p outputs/segformer-b0-seed42-run1
nohup python -u train.py \
  --config configs/segformer_b0.yaml \
  --output-dir outputs/segformer-b0-seed42-run1 \
  > outputs/segformer-b0-seed42-run1/console.log 2>&1 &
```

查看后台日志：

```bash
tail -f outputs/segformer-b0-seed42-run1/console.log
```

`Ctrl+C` 退出 `tail` 不会停止训练。每 20 个 batch 输出一次摘要，避免动态进度条刷满后台日志；可用 `--log-every` 修改频率。不要同时在同一个实验目录启动多个训练进程。

从头随机初始化的独立实验用 `--no-pretrained`，输出到新目录。

### 首轮 GF 16 m 解码器实验（保留复现）

先独立训练完整解码器，使用新实验目录：

```bash
python train.py --config configs/segformer_b0_decoder_full.yaml --output-dir outputs/gf16m_decoder_full_s42
```

若服务器首次下载 Hugging Face 权重超时，在同一个终端执行 `source /etc/network_turbo` 后重试；已有本地编码器目录时，在上述命令追加 `--pretrained-model /root/models/mit-b0`。已有的完整训练检查点在续训、评估和预测时会自动离线重建保存的结构，不另传 `--config`，也不需要下载编码器。

训练后先评估验证集：

```bash
python evaluate.py \
  --data-root dataset \
  --checkpoint outputs/gf16m_decoder_full_s42/checkpoints/best.pt \
  --split val
```

对比已有原版基线时，核对其数据划分、波段、预训练、损失、训练设置和 seed 是否一致。优先比较前景 IoU、F1、Precision、Recall、固定样本预测及模型规模和耗时；这轮先验证方向，尚无增益或创新结论。只有需要定位两部分作用时，再按四组表补跑独立实验，例如：

```bash
python train.py --config configs/segformer_b0.yaml --output-dir outputs/gf16m_decoder_baseline_s42
python train.py --config configs/segformer_b0_decoder_progressive.yaml --output-dir outputs/gf16m_decoder_progressive_s42
python train.py --config configs/segformer_b0_decoder_upsample.yaml --output-dir outputs/gf16m_decoder_upsample_s42
```

以上输出路径都应是新目录；已存在时换新名称，避免覆盖旧结果。所有版本独立加载 ImageNet 编码器并随机初始化解码器，不能将旧基线 `best.pt` 当成新结构的续训起点。需要恢复完整解码器自身的中断训练时，直接使用它的 `last.pt`：

```bash
python train.py --resume outputs/gf16m_decoder_full_s42/checkpoints/last.pt
```

预测同样直接指定检查点，结构和归一化统计由检查点恢复：

```bash
python predict.py \
  --checkpoint outputs/gf16m_decoder_full_s42/checkpoints/best.pt \
  --input dataset/images/val \
  --mask-dir dataset/masks/val
```

有初步收益后，再对主要版本运行相同的多个 seed 并报告均值与标准差；按验证集选择结构后，才进行最终测试集评估。

### 旧 GF 16 m A/B 结构实验（保留复现）

如需复现旧路线，按顺序独立训练 **Baseline → A 固定融合 → A+B 深浅联合门控**。不要使用 `--resume` 从前一版本启动后一版本。以下实验目录仅为示例，已存在时请换新名称：

```bash
python train.py --config configs/segformer_b0.yaml --output-dir outputs/gf16m-b0-baseline-seed42
python train.py --config configs/segformer_b0_a.yaml --output-dir outputs/gf16m-b0-a-seed42
python train.py --config configs/segformer_b0_ab.yaml --output-dir outputs/gf16m-b0-ab-seed42
```

先比较三个版本的验证集最佳前景 IoU、F1、Precision、Recall 和固定样本预测图，检查新增分支是否有收益、门控是否改变误检与漏检。数据划分、输入、预训练来源、损失、训练轮次与 batch size 保持一致。按验证集结果选择结构，不使用测试集反复调参。

有初步收益后，再运行浅层门控和单感受野对照：

```bash
python train.py --config configs/segformer_b0_a_shallow_gate.yaml --output-dir outputs/gf16m-b0-shallow-gate-seed42
python train.py --config configs/segformer_b0_single_scale.yaml --output-dir outputs/gf16m-b0-single-scale-seed42
python train.py --config configs/segformer_b0_ab_single_scale.yaml --output-dir outputs/gf16m-b0-ab-single-scale-seed42
```

最终对主要版本至少运行三个相同的 seed 集合，例如 42、43、44，分别使用新输出目录并报告均值与标准差。每组仍独立加载 ImageNet 编码器，解码器和新增模块随机初始化。模型规模和运行开销应一并比较；一次 seed 的提升不足以确认稳定收益。

确定结构后，使用各版本验证集选出的 `best.pt` 做测试评估和相同测试样本的预测，命令与下文一致，只需替换检查点路径。旧基线检查点继续用于原版模型的评估/预测，旧完整训练状态继续按原结构恢复。

### 训练产物

```text
outputs/实验名称/
  config.yaml                  实际训练配置
  run_config.json              同一配置的 JSON 版本
  preprocessing.json           输入波段和训练集归一化统计
  architecture.json            编码器判别分支、FreqFusion、解码器及旧 A/B 结构设置
  model_summary.json           模型参数量及模型结构记录
  environment.json             原始环境、GPU、Git 提交号和工作区状态
  sessions.json                每次启动/恢复的环境和参数
  requirements-lock.txt        初次运行的 pip freeze
  requirements-lock-resume-*.txt  恢复时的 pip freeze
  dataset_manifest.json        train/val 文件名、大小和 SHA256
  train.log                    持久训练日志
  console.log                  使用上述 nohup 命令时生成
  metrics.csv                  每轮损失、验证指标、学习率和耗时
  metrics.jsonl                同一历史记录的 JSONL 版本
  summary.json                 最近完成轮次、最佳轮次、完成状态
  checkpoints/
    last.pt                    最近完成的一轮，完整续训状态
    best.pt                    验证集前景 IoU 最优的一轮
  curves/
    loss.png
    metrics.png
    learning_rate.png
  visualizations/epoch_0001/comparisons/*.png
```

每轮保存排序固定的前 8 张验证图对比，可用 `--visualization-samples 0` 关闭。图像包含原图、真值、预测和误差；没有人为挑选展示样本。曲线每轮更新。学习率字段记录该轮实际使用的学习率，`next_*` 记录下一轮学习率。

## 断点续训

```bash
python train.py --resume outputs/segformer-b0-seed42-run1/checkpoints/last.pt
```

- 从最近**完成**轮次的下一轮恢复。第 31 轮中途断电，最近检查点是第 30 轮，则第 31 轮重跑。
- 恢复模型、AdamW、学习率调度器、最佳指标、历史记录、Python/NumPy/PyTorch/CUDA 随机状态和 DataLoader 生成器状态。
- 用临时文件写入再替换检查点；`last.pt` 先保存，恢复时可修复中断造成的未更新 `best.pt`。
- 恢复复用检查点的归一化统计，并验证 train/val 内容指纹；数据变化会拒绝恢复。
- 保存的是完整原计划，例如共 100 轮，中断后依然完成到 100 轮。续训禁止更改总轮次、学习率、batch size、seed、输入波段等设置，避免悄悄改变实验。新设置请开始新实验。
- 可更改 `--data-root`、`--output-dir`、`--device`、`--num-workers` 和日志/预览数量。更改 workers、硬件或软件可能改变数值结果；随机状态恢复不保证跨环境逐位一致。
- 迁移服务器时复制**完整实验目录**，保留 `last.pt` 和 `best.pt`。指纹与绝对数据路径无关，目录移动后可以恢复。
- 第一轮尚未完成时还没有检查点。当前不支持在一轮中途精确恢复 batch 位置。
- 旧简版的三/四通道 `best.pt` 可评估/预测；缺少通道字段时按已知旧版的输入顺序恢复。它没有优化器状态，不能完整续训。

恢复到新目录的例子：

```bash
python train.py \
  --resume outputs/原实验/checkpoints/last.pt \
  --data-root /root/segformer/dataset \
  --output-dir outputs/恢复实验
```

## 独立评估

用验证集选出的 `best.pt` 对测试集评估：

```bash
python evaluate.py \
  --data-root dataset \
  --checkpoint outputs/segformer-b0-seed42-run1/checkpoints/best.pt \
  --split test
```

默认输出到 `outputs/实验名称/evaluation/test-时间戳/`。支持 `--split val`、`--output-dir`、`--batch-size`、`--num-workers`、`--device` 和 `--visualization-samples`。

结果包含 `metrics.json`、`per_image_metrics.csv`、混淆矩阵 CSV/PNG、固定样本可视化、数据清单和环境记录。`metrics.json` 记录检查点 SHA256、轮次、输入波段和指标。

### 指标定义

混淆矩阵按**行是真值、列是预测**排列：`[[TN, FP], [FN, TP]]`。

- `foreground_iou`：前景交并比；用于选模。
- `background_iou`：背景交并比。
- `miou`：前景与背景 IoU 的均值。
- `dice` / `foreground_f1`：前景 Dice 和 F1，二分类分割时数值相同。
- `precision`、`recall`：前景精确率、召回率。
- `pixel_accuracy`：所有像素的准确率。

总体指标由整个数据集**累计像素混淆矩阵**计算，不是逐图指标均值。分母为 0 的指标记为 JSON `null` / CSV 空值；mIoU 只平均已定义的类别 IoU。真值和预测都无前景时，该图前景 IoU/Dice 为未定义，不计成满分；误检时对应前景 IoU 为 0。逐图结果用于诊断，报告时应说明统计方式。

## 模块作用诊断

当 A、A+B 的结果接近原版时，用已经训练完成的 `best.pt` 检查模块实际改变了多少特征、已训练模型是否依赖这些改动。默认使用验证集，无需重新训练或下载预训练权重：

```bash
python diagnose.py \
  --checkpoint outputs/gf16m_a_s42/checkpoints/best.pt \
  --data-root dataset \
  --split val

python diagnose.py \
  --checkpoint outputs/gf16m_ab_s42/checkpoints/best.pt \
  --data-root dataset \
  --split val
```

检查点目录应与实际训练结果一致。支持 `--output-dir`、`--batch-size`、`--num-workers`、`--device` 和 `--log-every`，默认输出到 `outputs/实验名称/diagnostics/val-时间戳/`。诊断针对带 A 的模型；原版检查点仍使用 `evaluate.py` 评估。

在同一份已训练权重上比较以下推理模式：

| 模式 | 临时操作 | 检查什么 |
| --- | --- | --- |
| `normal` | 使用检查点保存的完整结构 | 当前模型的正常表现 |
| `no_residual` | 所有配置选中的浅层均直接传入原特征 F，新增补充为 0 | 模型对新增补充的依赖 |
| `uniform_gates` | 仅 A+B 提供，浅层输出改为 F + 三支补充的平均；一般 K 支时等价于各支权重固定为 1/K | 学习到的门控是否影响输出 |

正常模式记录 F1/F2 原特征、各局部分支、未加权平均补充及最终新增量的 RMS，以及新增量/原特征的 RMS 比值。每图统计汇总为均值、标准差和分位数；原特征 RMS 为 0 时比值记为未定义并单独计数。A+B 还记录每支门控的均值、空间变化、分位数、相对初始化概率的变化，以及门控最后一层权重是否离开全零初值。全体门控的分位数使用有误差界说明的直方图近似，均值、标准差和初值偏差直接从实际门控计算。

各模式比较全验证集累计像素指标、交叉熵、相对正常模式的 IoU/F1 百分点差，以及前景概率平均绝对变化和预测像素变化。另报告真值或任一预测前景并集区域内的变化比例，避免大量背景掩盖前景改动。

判断时需要结合内部统计与输出对照：

- 新增量和临时旁路后的输出变化都很小，支持当前模型对补充依赖较弱的判断；不能仅凭一个任意百分比断言模块失效。
- 门控空间变化很小，仍可能学到了有用的全局分支权重；应同时看它与初值的差异，以及固定均匀权重后的预测变化。
- 独立 sigmoid 门控的权重和不固定。改为均匀权重同时改变分支分配和补充总幅度，单靠这一对照不能证明空间选择有效或深层语义引导有效。
- 临时旁路或固定门控使指标变差，表示该已训练模型依赖模块；这不自动说明它优于独立训练的原版。
- 门控或补充有明显变化，但正常模式没有更好的验证表现，提示当前变化未带来净收益；不能仅凭这一次诊断定位所有训练原因。

这些是**训练后的作用与敏感性检查**，不替代之前各版本独立训练的正式消融。临时关闭补充的模型仍保留该检查点训练后的编码器和解码器，不能当作重新训练的原版；固定门控也不能当作独立训练的 A。进一步调整方案使用验证集结果。

诊断结果文件：

```text
diagnostic_report.json             模式对照、残差/门控汇总、训练配置和权重来源
interventions.csv                  各模式指标和相对正常模式的变化
stage_statistics.csv               各浅层的逐图统计汇总
per_image_stage_statistics.csv     每张图的残差和门控统计
per_image_interventions.csv        每张图在各模式下的指标及输出变化
dataset_manifest.json              本次验证/测试数据的文件指纹
environment.json                  本次诊断的环境记录
diagnose.log                       诊断日志
```

将 A、A+B 各自的 `diagnostic_report.json` 保存到本地结果目录，就可以结合现有训练与预测记录判断下一步调整方向。报告还保留检查点的训练配置、训练数据指纹和归一化参数，便于核对实验控制变量。

## 预测和图片导出

单张图像无需标签：

```bash
python predict.py \
  --checkpoint outputs/segformer-b0-seed42-run1/checkpoints/best.pt \
  --input dataset/images/test/000001.tif
```

上面的文件名只是示例，请换成真实文件名。整个文件夹预测（标签可选）：

```bash
python predict.py \
  --checkpoint outputs/segformer-b0-seed42-run1/checkpoints/best.pt \
  --input dataset/images/test \
  --mask-dir dataset/masks/test \
  --save-probabilities
```

默认输出到 `outputs/实验名称/predictions/时间戳/`：

```text
masks/*.tif.png                单通道二值预测，背景 0、目标 255
overlays/*.tif.png             原图与黄色预测区域叠加
comparisons/*.tif.png          无标签时原图/预测/叠加，有标签时原图/真值/预测/误差
probabilities/*.tif            可选 float32 前景 softmax 概率，范围 [0,1]
per_image_metrics.csv          提供 mask-dir 时生成
prediction_manifest.json      模型和输入指纹、设置、可选总体指标
environment.json
predict.log
```

保留原文件名后再加 `.png`，例如 `000001.tif.png`，避免不同 TIFF 扩展名的同名文件互相覆盖。误差图：绿色 TP、红色 FP、蓝色 FN、黑色 TN。假彩色显示固定 NIR-R-G，各波段做 2%/98% 百分位拉伸；这只用于显示，模型仍使用训练集统计归一化。

预测与评估统一采用 logits 的 argmax，不额外调整阈值。按单张图推理并恢复到原像素尺寸；主要面向当前切片，不包含大幅遥感影像的滑窗拼接。导出的 PNG 和概率 TIFF **不复制 GeoTIFF 坐标元数据**。

## Git 管理与服务器更新

`dataset/`、`outputs/`、权重、虚拟环境等由 `.gitignore` 排除。代码提交使用当前 Git 用户身份。

已用 Git 克隆的服务器更新：

```bash
cd /root/segformer
source /etc/network_turbo
git pull --ff-only
python -m pip install -r requirements.txt
```

如果服务器只上传了代码且没有 `.git`，重新上传源码、`configs/`、`segformer_baseline/`、`requirements.txt` 和 README，保留已有 dataset/outputs。更新正在训练的代码应在该进程结束或停止后进行，避免下一次启动 worker 时导入不同版本。

实验结果可从系统盘保存到私有镜像；Git 忽略不影响镜像内容。论文记录应包括代码提交、依赖版本、数据指纹、输入波段、预训练来源、训练设置和随机种子。一次运行只能给出一个 seed 的结果；后续需要按论文实验设计汇总多个 seed。

## 整景 GeoTIFF 滑窗预测

输入一张原始 B/G/R/NIR 四波段 TIFF，输出同宽高的马尾藻掩膜。读取检查点保存的波段索引、归一化统计量和输入放大倍率。整景预测单独安装 Rasterio，使用平时运行训练与预测的同一个 Python 环境。

```bash
cd /root/segformer
python -m pip install --only-binary=:all: -r /root/segformer/requirements-mosaic.txt

python /root/segformer/predict_mosaic.py \
  --checkpoint /root/segformer/outputs/gf16m_decoder_freqfusion_lovasz_scale2_s42/checkpoints/best.pt \
  --input /root/segformer/data/gf_scene.tif \
  --output /root/segformer/outputs/gf_scene_mask.tif \
  --save-probabilities
```

默认窗口为 `256×256`，步长 `192`，重叠 `64` 像元。窗口中心权重更高，先融合前景概率再按 `0.5` 阈值分类。可用 `--stride 128` 增大重叠，通过 `--batch-size` 调整每批窗口数。脚本分窗读取，逐条带写出。掩膜为 `0=背景、255=马尾藻、127=无数据`，概率图文件名附加 `_probability`。输出继承原图的空间参考和像元网格。若原图没有空间参考，输出保留像元网格。已有输出请使用新的文件名。
