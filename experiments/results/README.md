# 首轮机制实验实测记录

[实验协议](../README.md) · [首页](../../README.md)

记录日期：2026-10-28（Asia/Shanghai）。这些是本仓库实际运行结果，不是原论文基准指标。

- Python：3.9.6
- 平台：`macOS-27.0.1-arm64-arm-64bit`
- 依赖：仅 Python 标准库；CPU；未使用外部数据。
- 脚本 SHA-256：`8d130aff2172759c00c1379dad62412bcff5c0f11854e5cb79af59f2cc8485d3`
- 语义测试：16 项通过；包括手算值、有限差分、未来信息干预与三个随机种子。

## 运行命令

```bash
python3 experiments/run.py --experiment all --seed 7 --output experiments/results/baseline-seed-7.json
python3 experiments/run.py --experiment all --seed 42 --output experiments/results/baseline-seed-42.json
python3 experiments/run.py --experiment all --seed 2026 --output experiments/results/baseline-seed-2026.json
python3 -m unittest discover -s experiments -p 'test_*.py' -v
```

## 确定性实验（与种子无关）

| 实验 | 观测 | 结论范围 |
|---|---|---|
| residual，深度 20 | 普通输入导数 9.60665e-21；残差输入导数 4.23064 | 小分支配置中直接路径改变梯度传播；不是准确率比较 |
| normalization | BN 第一行变化 1.94357；LN 变化 0 | 训练态统计轴与批次依赖 |
| adam | 初始损失 120.5；最终损失 2.51769e-17 | 已知二次目标上的收敛检查 |
| attention | 因果前缀变化 0；无掩码对照变化 104.407 | 干预未来 K/V 时的信息可见性 |

## 随机实验：独立测试集噪声 MSE

| 种子 | 线性预测 | 零预测基线 | 全部实验检查 | 原始输出 |
|---|---:|---:|---|---|
| 7 | 0.855435 | 1.004107 | 通过 | [JSON](baseline-seed-7.json) |
| 42 | 0.856173 | 1.005330 | 通过 | [JSON](baseline-seed-42.json) |
| 2026 | 0.854786 | 0.994631 | 通过 | [JSON](baseline-seed-2026.json) |

该高斯配置的最优期望噪声 MSE 为 0.857143。有限样本测试值在它附近波动，不能把偶然更低的值解释为超过理论最优。

## 后续专题记录

- [2026-10-28：加性注意力、非线性消融与 padding](additive-attention.md)
- [2026-10-29：VAE 下界、重参数化与生成评价](vae-objectives.md)
- [2026-10-30：AdamW 与 L2 正则的更新差异](adamw-decay.md)
- [2026-11-01：LoRA 的初始化、梯度与合并](lora-mechanics.md)
- [2026-11-02：ViT 图像块与位置排列](vit-patches.md)

- [2026-11-03：BERT MLM 的监督位置与权重](bert-mlm.md)

- [2026-11-04：CLIP 双向损失与候选概率](clip-objective.md)

- [2026-11-05 GAN 最优判别器与生成器梯度](gan-objective.md)

- [2026-11-06 WGAN 一维运输与 critic 约束](wasserstein-geometry.md)

- [2026-11-07 EBGAN 能量间隔与 PT 几何](ebgan-energy.md)

- [2026-11-08 EBGAN PT 维数下界补充](ebgan-dimension.md)

- [2026-11-11 DualCast 区域监督](dualcast-regions.md)

- [2026-11-12 Flow Matching 条件速度、边缘场与时间方向](flow-matching.md)

- [2026-11-13 Flow Matching 双峰表达能力补充](flow-mixture.md)

- [2026-11-14 Robust Flow Matching 残差与比较评分](robust-flow.md)

- [2026-11-15 TRS 样本评分缓冲区](trs-buffer.md)

- [2026-11-16 LipsFlower 输入敏感性与积分反例](restoration-stability.md)

- [2026-11-17 Euler 主误差与传播项](euler-error.md)

- [2026-11-18 二维高斯势流与旋度补充](potential-gaussian.md)

- [2026-11-19 ResNet 激活、抵消与深度累乘](residual-gate.md)

- [2026-11-20 BatchNorm 统计量求导与冻结对照](bn-jacobian.md)

- [排列语言模型与片段去噪的穷举结果](pretraining-layouts.md)

## 局限

没有运行 ImageNet、机器翻译或图像扩散训练；没有 GPU 性能测量。归一化、注意力与残差只做前向/导数机制检查。Adam 的对照学习率并非搜索后的最佳配置，不能排名算法。diffusion 仅单时刻线性回归；没有完整逆向采样。

CI 的实际运行状态以 GitHub Checks 为准，本地通过不等于远程 CI 已通过。

## Dropout 与 VGG

运行 `python3 experiments/early_mechanisms.py` 检查掩码期望和卷积脉冲响应。[协议、实测及边界](early-mechanisms.md)

[MobileNet v1 核分解与 FPN 选层](vision-operators.md) 包含三个种子的卷积误差、固定 P4 对照与等面积细长框。

视觉自监督的两组实测分别记录 [SimCLR 候选集与分母](view-candidates.md) 和 [MAE 位置恢复与损失](masked-patches.md)。

[SSD 递推与 LLaDA 掩码权重实测](ssd-and-mask.md)

[Pointer Networks 位置读出](pointer-readout.json)记录候选排列、扩展和相同均值下的两组位置损失。[输入、基线与边界](../../topics/08-memory/notes/pointer-networks.md)

[C-COT 连续定位实测](ccot-localization.json)记录三个中心位置的定位误差与五点采样的混叠反例。[配置与验收条件](../../topics/11-tracking/notes/c-cot.md)

[Dueling 输出头实测](dueling-head.json)记录相同观测误差下，未采样动作在两种目标方向上的均方误差。[输入与边界](../../topics/09-rl-robotics/notes/dueling-networks.md)

[蒸馏软目标实测](distillation-temperature.json)记录四个温度下的梯度和高温近似误差。[配置与边界](../../topics/10-transfer/notes/knowledge-distillation.md)

[策略蒸馏决策对照](policy-distillation.json)记录三种目标的动作一致率、一步回报与两档温度。[输入与边界](../../topics/10-transfer/notes/policy-distillation.md)

[CTC 对齐实测](ctc-alignment.json)记录空串、单个及重复音素的路径概率与贪心输出。[输入与边界](../../topics/04-language/notes/deep-rnn-speech.md)

[期望词错率实测](ctc-word-risk.json)记录三种词边界概率下，末帧字符的似然与词错率梯度。[推导与验收条件](../../topics/04-language/notes/character-ctc-speech.md)

[BPE 合并实测](subword-merges.json)记录固定训练词频、四组预算及留出词切分。[协议与边界](../../topics/04-language/notes/subword-nmt.md)

[前瞻卷积实测](lookahead-convolution.json)记录三种块长的输出时刻和块边界误差。[输入与阈值](../../topics/04-language/notes/deep-speech-2.md)

[两跳记忆读取实测](memory-hops.json)记录四组值向量、更新后的查询和两跳概率。[实验协议](../../topics/08-memory/notes/end-to-end-memory-networks.md)

[软写入实测](ntm-write.json)记录两种地址分配与三个检查点的记忆矩阵。[输入与边界](../../topics/08-memory/notes/neural-turing-machines.md)

[少样本标签概率实测](matching-labels.json)记录三组单位向量、余弦和预测类别。[推导与边界](../../topics/10-transfer/notes/matching-networks.md)

[渐进网络实测](progressive-columns.json)记录固定四点输入、单步权重、目标误差和旧列输出变化。[实验协议](../../topics/10-transfer/notes/progressive-networks.md)

[跟踪分支切换实测](fcnt-switch.json)记录三种热图、分支和框位置误差。[输入与边界](../../topics/11-tracking/notes/fcnt.md)

[线性去噪实测](dlt-denoising.json)记录两档信号的最优增益、均方误差及符号正确数。[输入与推导](../../topics/11-tracking/notes/dlt.md)

[奖励裁剪实测](atari-reward-clipping.json)记录四档中奖概率下两种奖励定义的最优动作。[输入与边界](../../topics/09-rl-robotics/notes/playing-atari.md)

[目标网络实测](dqn-target.json)记录逐步复制、每三步复制与终止转移的标签和预测。[推导与验收](../../topics/09-rl-robotics/notes/nature-dqn.md)

[R-CNN 标签实测](rcnn-labels.json)记录相同几何输入在两个阶段的标签。[输入与边界](../../topics/06-detection-segmentation/notes/r-cnn.md)

[图文局部打分实测](region-word-scores.json)记录区域复制前后的得分和全负边界。[输入与推导](../../topics/07-multimodal/notes/visual-semantic-alignments.md)

[FCN 逐窗对照](fcn-windows.json)记录两条路径的输出和特征求值次数。[输入与边界](../../topics/06-detection-segmentation/notes/fcn.md)

[空洞卷积实测](deeplab-atrous.json)记录单点变化前后两组抽样与稠密输出。[输入与边界](../../topics/06-detection-segmentation/notes/deeplab-v2.md)

[一维编码实测](autoencoder-bottleneck.json)记录训练点、拟合系数与四个测试点的平方重构误差。[输入与局限](../../topics/01-foundations/notes/deep-autoencoder.md)

[先验更新实测](dbn-prior.json)记录两种识别分布下更新前后的平均对数似然与下界。[输入与推导](../../topics/01-foundations/notes/deep-belief-nets.md)

[动量前瞻实测](momentum-lookahead.json)记录三种曲率下两种方法的八步位置。[输入与推导](../../topics/02-training/notes/initialization-momentum.md)

[Net2Net 扩宽实测](net2wider.json)记录五个输入上的输出误差，以及固定学习率和分组调整学习率时的一步预测。[输入与推导](../../topics/02-training/notes/net2net.md)

[Network Morphism 实测](network-morphism.json)记录两种矩阵分解在 25 个输入上的最大输出误差和相互差异。[输入与推导](../../topics/02-training/notes/network-morphism.md)

[TRPO 实测](trpo-occupancy.json)记录四组候选策略的代理变化、精确折扣回报变化、交互项和 KL 散度。[输入与推导](../../topics/09-rl-robotics/notes/trpo.md)

[A3C 实测](a3c-rollout.json)记录三组回报目标、优势与局部梯度，以及两种末端条件下的目标差。[输入与推导](../../topics/09-rl-robotics/notes/a3c.md)

[记忆网络实测](memnn-support.json)记录四组两跳问答的检索路径、答案与三项排序损失。[输入与推导](../../topics/08-memory/notes/memory-networks.md)

[RL-NTM 实测](rlntm-gradient.json)记录每条路径的动作、位置、奖励、四组梯度及其精确均值和方差。[输入与推导](../../topics/08-memory/notes/rl-ntm.md)

[DRAW 窗口实测](draw-window.json)记录归一化高斯权重、写回矩阵和两张图在窗口移动前后的读数。分数以字符串保存。[输入与推导](../../topics/05-generative/notes/draw.md)

[Actor-Mimic 实测](actor-mimic.json)记录训练和测试点、两组冻结特征的线性读出权重、预测与误差。[输入与推导](../../topics/10-transfer/notes/actor-mimic.md)

[共享权重实测](shared-centroids.json)记录各连接的梯度贡献、中心差分、更新后的码本与损失。[输入与推导](../../topics/02-training/notes/deep-compression.md)

[神经风格迁移实测](style-gram.json)记录两组各 24 种排列的通道内积、内容损失与风格损失。[推导与反例](../../topics/05-generative/notes/neural-style.md)

[SqueezeNet 计数](fire-budget.json)记录未剪枝参数、卷积乘加次数与直接连接两支时的基线。[输入与边界](../../topics/02-training/notes/squeezenet.md)

[初代 YOLO 计数](yolo-cell.json)记录同格共享和逐框独立时的全部首选类别组合及出现次数。[输入与边界](../../topics/06-detection-segmentation/notes/yolo-v1.md)

[DDPG 实测](ddpg-slope.json)记录三组动作梯度、一步收益与加入一个回放点后的误差。[输入与推导](../../topics/09-rl-robotics/notes/ddpg.md)

[PixelRNN 掩码实测](pixelrnn-masks.json)列出各输出依赖的输入序号、遗漏的历史连接、自身泄漏及 4,096 张图的分数之和。[手算与边界](../../topics/05-generative/notes/pixelrnn.md)

[DCGAN 实测](dcgan-overlap.json)记录三组卷积核、输出尺寸、内部奇偶位置的响应与左上角边界值。[输入与推导](../../topics/05-generative/notes/dcgan.md)

[NAF 实测](naf-box.json)记录峰心合法、越界无耦合、越界有耦合三组动作和估值。只检验固定二次型，未运行控制模拟器。[输入与推导](../../topics/09-rl-robotics/notes/naf.md)
