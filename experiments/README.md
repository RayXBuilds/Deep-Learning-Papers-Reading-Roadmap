# 可验证的机制实验

[首页](../README.md) · [实测报告](results/README.md)

环境：Python 3.10+、CPU、仅标准库。无需安装依赖或下载数据。核心 `run.py` 默认固定 seed=7；核心五项中只有 diffusion 使用随机数，其余输入确定。独立专题的种子另见下文。运行目录为仓库根目录。

```bash
python3 experiments/run.py --experiment all --seed 7 --output /tmp/roadmap-results.json
python3 experiments/run.py --experiment attention
python3 -m unittest discover -s experiments -p 'test_*.py' -v
```

## 实验协议

| 实验 | 假设/对照 | 关键验收 | 不验证什么 |
|---|---|---|---|
| residual | 相同小 tanh 分支，有/无恒等捷径 | 深度 1/5/20 的解析与差分导数相对误差 < 1e-6；默认深度 20 普通导数 < 1e-18、残差导数 > 1 | 不训练权重，不比较图像准确率 |
| normalization | 固定第一行，仅修改同批另一行 | LN 第一行变化 < 1e-12，训练态 BN 变化 > 0.1；对应统计轴均值接近零 | 没有推理态滑动统计、反向传播或训练速度结论 |
| adam | 二维二次函数，三种更新规则 | 全部终值有限；默认 Adam 最终损失 < 1e-8；第一步另有手算测试 | 没有调参排名、随机噪声或泛化比较 |
| attention | 修改未来 K、V，有/无因果掩码 | 权重行和为 1、未来权重为 0、因果前缀不变、无掩码对照改变 | 没有多头、位置编码、完整模型或翻译训练 |
| diffusion | 一维高斯、固定时刻，独立抽样训练/测试 | 均值误差 < 0.08、方差误差 < 0.15、线性系数误差 < 0.03、测试 MSE 比零预测低至少 0.05 | 没有神经网络、完整逆向链或图像生成 |

随机容忍值是此教学配置的验收界限，不是显著性检验或对所有随机种子的保证。测试额外覆盖 7、42、2026 三个种子。

## 输出与失败诊断

JSON 含配置、数值、逐项检查、总状态、种子、Python/平台及脚本 SHA-256。失败返回退出码 1；参数错误返回 argparse 错误。不要只看退出状态，还应阅读指标是否支持所写结论。

- residual 失败：检查有限差分步长、链式法则和分支尺度。极小导数用相对误差核验。
- normalization 失败：先查统计轴，再确认比较的是训练态 BN。
- attention 失败：检查是否在 softmax 之前屏蔽未来，且 softmax 沿 key 轴归一化。
- adam 失败：检查 step 是否从 1 开始，是否对 m、v 都作偏差校正。
- diffusion 失败：先查训练/测试是否重用数据，再查 α_bar、方差与噪声定义；更改参数后重新解释容忍值。

## 扩展实验

参数位于 [run.py](run.py) 各实验函数中。改代码后用新文件名保存报告，记录假设和变化，不覆盖基线冒充原结果。新增训练实验需要采用 [报告模板](../templates/experiment-report.md)，固定数据版本、划分和预算。

## 加性注意力专题

[中文精读](../topics/04-language/notes/bahdanau-attention.md) · [协议与实测](results/additive-attention.md)

```bash
python3 experiments/additive_attention.py --output /tmp/additive-attention.json
```

这是第六项独立机制实验，不包含在 `run.py --experiment all` 的核心五项中。固定人工输入，检查 query 依赖、去掉非线性的消融、padding 干预及变长序列一致性。无随机采样或训练；输出单独携带脚本哈希，语义测试由统一 discover 命令运行。没有修改或重生成原有基线。

## VAE 目标与生成评价专题

[经典精读](../topics/05-generative/notes/vae.md) · [输入跳跃精读](../topics/05-generative/notes/vae-input-skip.md) · [协议与实测](results/vae-objectives.md)

```bash
python3 experiments/vae_objectives.py --output /tmp/vae-objectives.json
```

第七项独立机制实验，两个精读共享，不包含在核心 `run.py --experiment all` 中。标准库 CPU：固定线性高斯模型，种子 7 / 42 / 2026 各抽样 100,000 次，检查 ELBO、路径梯度、归一化密度与重构坐标。它也使用随机数，但不训练参数；不验证图像生成或 DART 数据表现。验收条件和负对照见实测协议。

## AdamW 权重衰减专题

[中文精读](../topics/02-training/notes/adamw.md) · [协议与实测](results/adamw-decay.md)

```bash
python3 experiments/adamw_decay.py --output /tmp/adamw-decay.json
```

第八项独立机制实验，不包含在 `run.py --experiment all` 中。固定输入、无随机数和第三方依赖；比较首步手算、梯度历史、衰减系数约定与同预算二次目标轨迹。完整逐步记录写入 `--output` 指定的 JSON；终端只输出检查与终值。没有图像训练或泛化排名。

## LoRA 初始化与合并专题

[中文精读](../topics/10-transfer/notes/lora.md) · [协议与实测](results/lora-mechanics.md)

```bash
python3 experiments/lora_mechanics.py --output /tmp/lora-mechanics.json
```

第九项独立机制实验，不包含在 `run.py --experiment all` 中。CPU 标准库：手工矩阵、有限差分与种子 7 / 42 / 2026 的初始化，两步 SGD 追踪梯度；含双零初始化、固定 dropout 和重复增量负对照。没有语言模型、数据集或显存测量；小矩阵主配置不用于证明参数效率。

## ViT 图像块与位置专题

[中文精读](../topics/03-vision/notes/vit.md) · [协议与实测](results/vit-patches.md)

```bash
python3 experiments/vit_patches.py --output /tmp/vit-patches.json
```

第十项独立机制实验，不包含在核心 `run.py --experiment all` 中。固定人工图像、无随机数，以独立卷积循环与手算验证块投影，并比较有/无位置标签时的 token 排列干预。CPU 标准库，无训练、权重下载或图像分类指标。

## BERT MLM 损失专题

[精读](../topics/04-language/notes/bert.md) · [协议与实测](results/bert-mlm.md)

```bash
python3 experiments/bert_mlm.py --output /tmp/bert-mlm.json
```

第十一项独立机制实验，不包含在核心 `run.py --experiment all` 中。固定 logits、标签与权重，验证选中未替换位置和 padding 的损失语义；CPU 标准库，无随机数、输入扰动采样或预训练。

## CLIP 配对目标专题

[精读](../topics/07-multimodal/notes/clip.md) · [协议与实测](results/clip-objective.md)

```bash
python3 experiments/clip_objective.py --output /tmp/clip-objective.json
```

第十二项独立机制实验，不包含在核心 `run.py --experiment all` 中。固定二维向量、CPU 标准库、无随机数；检查双向损失、配对置换、重复表示、归一化与候选概率。没有编码器训练、官方权重下载或零样本准确率。

## GAN 目标专题

运行 `python3 experiments/gan_objective.py --output /tmp/gan-objective.json`，检查有限概率表上的最优判别器、JS 等式与两种生成器损失的梯度。CPU 标准库，输入确定，seed=null。该专题单独运行，神经网络训练待实现。[精读](../topics/05-generative/notes/gan.md) · [协议与实测](results/gan-objective.md)

## WGAN 距离专题

运行 `python3 experiments/wasserstein_geometry.py --output /tmp/wasserstein-geometry.json`，检查一维等权经验分布的运输代价、JS 和 critic 约束。CPU 标准库，输入确定，seed=null。该专题单独运行，神经网络训练待实现。[精读](../topics/05-generative/notes/wgan.md) · [实测](results/wasserstein-geometry.md)

## EBGAN 能量专题

[精读](../topics/05-generative/notes/ebgan.md) · [实测](results/ebgan-energy.md)

```bash
python3 experiments/ebgan_energy.py --output /tmp/ebgan-energy.json
```

第十五项机制实验，独立于核心五项。CPU 标准库、人工输入、seed=null，检查有限能量表的最优响应、间隔导数与 pulling-away 几何。自编码器及生成器训练未运行。

2026-11-08 增加同一专题的维数补充，运行 `python3 experiments/ebgan_dimension.py`，检查 PT 下界与达到下界的重复表示。[配置与结果](results/ebgan-dimension.md)

## DualCast 区域监督专题

[精读](../topics/05-generative/notes/dualcast.md) · [实测](results/dualcast-regions.md)

运行 `python3 experiments/dualcast_regions.py`。第十六项机制实验，CPU 标准库，固定掩码和残差，检查重叠权重、条件丢弃与损失归一化。

## Flow Matching 速度场专题

[精读](../topics/05-generative/notes/flow-matching.md) · [实测](results/flow-matching.md)

运行 `python3 experiments/flow_matching.py`。第十七项机制实验，独立于核心五项。CPU 标准库，三个种子的高斯端点回归与确定性解析流对照，检查总体损失常数差、积分误差和时间反转符号。没有神经网络训练或图像基准。

2026-11-13 补充同一 Flow Matching 专题的双峰对照：`python3 experiments/flow_mixture.py`。独立训练/测试数据、三个种子、解析场及总体线性场同预算积分；[协议与结果](results/flow-mixture.md)。专题总数仍为 17。

## Robust Flow Matching 监督可靠性专题

运行 `python3 experiments/robust_flow.py`。第十八项机制实验，固定仿射场与三类损失表，CPU 标准库，无随机数。检查残差分解、抵消反例、CCS 运算顺序及时间采样；未训练鲁棒生成器。[精读](../topics/05-generative/notes/robust-flow-matching.md) · [实测](results/robust-flow.md)

2026-11-15 补充同一 Robust Flow Matching 专题：`python3 experiments/trs_buffer.py` 验证样本索引、EMA、暖启动与已访问分数的分位数。[实测](results/trs-buffer.md)。专题数量不变。

## LipsFlower 输入敏感性专题

运行 `python3 experiments/restoration_stability.py`。第十九项机制实验，CPU 标准库、确定性标量 ODE、seed=null；验证初值与条件增益、配对随机性及积分误差，不含神经网络训练。[精读](../topics/05-generative/notes/lipsflower.md) · [协议与实测](results/restoration-stability.md)

## Euler 主误差专题

第二十项机制实验：`python3 experiments/euler_error.py`。确定性 CPU 标量场，检查主系数、误差阶和传播项负对照。[精读](../topics/05-generative/notes/flow-straightness.md) · [实测](results/euler-error.md)。未构造匹配直线性的 FM 耦合。

2026-11-18 补充同一 Flow 直线性专题：`python3 experiments/potential_gaussian.py` 比较二维高斯场的旋度、环流和对称化负对照。[实测](results/potential-gaussian.md)。专题总数仍为 20。

## ResNet 激活与分支抵消补充

`python3 experiments/residual_gate.py`：固定仿射分支、输入和深度，验证加法后 ReLU、分支抵消及深度累乘。[精读](../topics/03-vision/notes/resnet.md) · [实测](results/residual-gate.md)。属于已有 residual 专题，专题总数仍为 20，不是网络训练。

## BatchNorm 反向传播补充

`python3 experiments/bn_jacobian.py`：单特征批的解析导数对照有限差分，检查公共平移、有限 ε 的径向导数和冻结统计量。[精读](../topics/02-training/notes/batch-normalization.md) · [实测](results/bn-jacobian.md)。属于既有 normalization 专题，仍为 20 个机制专题；没有网络训练或滑动统计估计。

## Dropout 与 VGG

运行 `python3 experiments/early_mechanisms.py` 检查掩码期望和卷积脉冲响应。[协议、实测及边界](results/early-mechanisms.md)

## MobileNet v1 与 FPN

运行 `python3 experiments/vision_operators.py`，比较分解卷积的两条线性计算路径，再将不同尺度的框分到 P2–P5，与固定 P4 对照。[配置、阈值与实测结果](results/vision-operators.md)

## 排列可见性与片段标签

运行 `python3 experiments/pretraining_layouts.py` 穷举 XLNet 的四位置查询和 T5 的六词缺段，比较内容流自读及全文重建基线。[配置、结果与边界](results/pretraining-layouts.md)

## 视觉自监督目标

- `python3 experiments/view_candidates.py` 比较 SimCLR 正确分母、误含自身和重复方向负例。[协议与结果](results/view-candidates.md)
- `python3 experiments/masked_patches.py` 比较 MAE 遮挡误差和全图误差，核对解码器的块顺序。[协议与结果](results/masked-patches.md)

## 分块注意力与偏好概率

| 运行命令（标准库，CPU） | 输入与基线 | 验收与解释范围 |
|---|---|---|
| `python3 experiments/attention_tiles.py` | 17 个带 +1000 偏移的分数及标量值，种子 7、42、2026，块宽 1、4、8、17，对照整行稳定 softmax | 最大绝对误差 < 1e-12；在两块质量悬殊的反例上，等权平均局部输出误差 > 0.49。只验证逐行前向，不测 GPU。[记录](results/attention-tiles.json) |
| `python3 experiments/preference_odds.py` | 三回答、非均匀参考分布，枚举 β=0.25、1、4 及三对候选。确定性，无随机种子 | 由策略还原的偏好概率与奖励差基线的最大误差 < 1e-12；遗漏参考项的最大误差 > 0.5。未训练语言模型。[记录](results/preference-odds.json) |

[SSD 递推与 LLaDA 掩码权重](results/ssd-and-mask.md) 给出两项 CPU 实验的输入、独立参照、命令及验收阈值。

## 指针网络的位置读出

运行 `python3 experiments/pointer_readout.py`。六种顺序与扩展到四个候选后的概率须符合整数比，两组权重的读出均值须相同，目标位置损失分别为 ln(4/3)、ln(4)。绝对误差容限 1e−12。[精读与输入](../topics/08-memory/notes/pointer-networks.md) · [CPU 实测与脚本哈希](results/pointer-readout.json)

## 多分辨率响应的连续定位

运行 `python3 experiments/ccot_localization.py`。用解析峰位检查网格定位误差与牛顿细化误差，并核对混叠信号在网格内外的差别。[输入、阈值与边界](../topics/11-tracking/notes/c-cot.md) · [实测数据](results/ccot-localization.json)

## Dueling 输出头

运行 `python3 experiments/dueling_head.py`。四个动作中只监督一个，将两个输出头在所选动作上都拟合到 1，再检查其余动作的误差怎样随真值方向改变。[推导与验收条件](../topics/09-rl-robotics/notes/dueling-networks.md) · [实测记录](results/dueling-head.json)

## 蒸馏温度与软目标梯度

运行 `python3 experiments/distillation_temperature.py`，比较首选相同但非首选类排序相反的教师，并与中心化得分差的高温极限核对。[推导与阈值](../topics/10-transfer/notes/knowledge-distillation.md) · [实测](results/distillation-temperature.json)

## 策略蒸馏中的动作一致率与回报

运行 `python3 experiments/policy_distillation.py`。固定两种状态、两种动作与出现频率，对照三种蒸馏目标在共享输出上的最优解。[推导与验收条件](../topics/10-transfer/notes/policy-distillation.md) · [CPU 实测](results/policy-distillation.json)

## CTC 路径求和

运行 `python3 experiments/ctc_alignment.py`。固定帧概率、枚举路径，再用前向递推检查每个转录的总概率。[推导与阈值](../topics/04-language/notes/deep-rnn-speech.md) · [CPU 实测](results/ctc-alignment.json)

## 字符 CTC 的期望词错率

运行 `python3 experiments/ctc_word_risk.py`。固定末帧的字符概率，改变中间帧的空格概率，对照参考串似然与词级编辑损失的梯度。[输入与阈值](../topics/04-language/notes/character-ctc-speech.md) · [实测](results/ctc-word-risk.json)

## 稀有词的 BPE 切分

运行 `python3 experiments/subword_merges.py`。在训练词表上学习合并，再比较留出词的长度与片段覆盖。[精读与验收](../topics/04-language/notes/subword-nmt.md) · [CPU 实测](results/subword-merges.json)

## Deep Speech 2 的前瞻卷积

运行 `python3 experiments/lookahead_convolution.py`。分块送入固定隐藏状态，对照跨块缓存、每块补零与整句计算。[精读与验收](../topics/04-language/notes/deep-speech-2.md) · [CPU 实测](results/lookahead-convolution.json)

## 端到端记忆网络的两跳读取

运行 `python3 experiments/memory_hops.py`。改变第一跳读出的线索强度，用解析赔率检查第二跳何时转向另一槽。[输入与推导](../topics/08-memory/notes/end-to-end-memory-networks.md) · [实测](results/memory-hops.json)

## 神经图灵机的软写入

运行 `python3 experiments/ntm_write.py`。反复向同一地址擦除并新增，测量目标误差和邻槽偏移。[精读与验收](../topics/08-memory/notes/neural-turing-machines.md) · [实测](results/ntm-write.json)

## 少样本分类中的标签概率

运行 `python3 experiments/matching_labels.py`。在两类各两个支持样本上比较最近邻与按类汇总的预测。[输入与阈值](../topics/10-transfer/notes/matching-networks.md) · [实测](results/matching-labels.json)

## 冻结旧列与横向连接

运行 `python3 experiments/progressive_columns.py`。在两个回归目标上比较开放横向特征前后的误差。[推导与条件](../topics/10-transfer/notes/progressive-networks.md) · [CPU 实测](results/progressive-columns.json)

## FCNT 的干扰物判定

运行 `python3 experiments/fcnt_switch.py`。保持候选框固定，检查响应集中与背景累积时的定位误差。[推导与协议](../topics/11-tracking/notes/fcnt.md) · [实测](results/fcnt-switch.json)

## DLT 的去噪预训练目标

运行 `python3 experiments/dlt_denoising.py`。枚举两档信号与等幅噪声，比较重建误差和符号判断。[实验协议](../topics/11-tracking/notes/dlt.md) · [实测](results/dlt-denoising.json)

## Atari 奖励裁剪与动作排序

运行 `python3 experiments/atari_reward_clipping.py`，对照即时随机高分和延迟确定得分的原始与裁剪回报。[推导与验收](../topics/09-rl-robotics/notes/playing-atari.md) · [实测](results/atari-reward-clipping.json)

## DQN 目标网络更新周期

运行 `python3 experiments/dqn_target.py`，在相同六次更新中比较标签变化次数与最终估值。[精读与验收](../topics/09-rl-robotics/notes/nature-dqn.md) · [实测](results/dqn-target.json)

## R-CNN 候选框的训练标签

运行 `python3 experiments/rcnn_labels.py`，对十个框逐行比较两套标签并检查阈值端点。[推导与验收](../topics/06-detection-segmentation/notes/r-cnn.md) · [实测](results/rcnn-labels.json)

## 图文局部对齐的重复区域对照

运行 `python3 experiments/region_word_scores.py`。固定区域与词的点积，对照两种求和规则是否改变检索顺序。[推导与验收](../topics/07-multimodal/notes/visual-semantic-alignments.md) · [实测](results/region-word-scores.json)

## FCN 整图与逐窗计算

运行 `python3 experiments/fcn_windows.py`，比较五个位置的预测与共享特征的求值次数。[推导与验收](../topics/06-detection-segmentation/notes/fcn.md) · [实测](results/fcn-windows.json)

## DeepLab 空洞卷积的取样位置

运行 `python3 experiments/deeplab_atrous.py`，只改变奇数下标的一个值，比较二倍抽样与空洞卷积的响应。[推导与验收](../topics/06-detection-segmentation/notes/deeplab-v2.md) · [实测](results/deeplab-atrous.json)

## 深度自编码器与一维 PCA

运行 `python3 experiments/autoencoder_bottleneck.py`，固定一维编码，比较 PCA 和分段线性解码器在四个留出点的重构误差。[手算与验收](../topics/01-foundations/notes/deep-autoencoder.md) · [实测](results/autoencoder-bottleneck.json)

## 深度信念网络的先验更新

运行 `python3 experiments/dbn_prior.py`，枚举二值观测与隐状态，对照两种识别分布下的似然和变分下界。[推导与验收](../topics/01-foundations/notes/deep-belief-nets.md) · [实测](results/dbn-prior.json)

## 经典动量与 Nesterov 前瞻

运行 `python3 experiments/momentum_lookahead.py`，在三种曲率下比较两种方法经过最低点时的轨迹。[推导与验收](../topics/02-training/notes/initialization-momentum.md) · [实测](results/momentum-lookahead.json)

## Net2Net 的扩宽与一步更新

运行 `python3 experiments/net2wider.py`，比较直接复制和分摊出边权重，再冻结隐藏层检查一步 SGD 对各组总权重的影响。[推导与验收](../topics/02-training/notes/net2net.md) · [实测](results/net2wider.json)

## Network Morphism 的中间激活

运行 `python3 experiments/network_morphism.py`，比较两组乘积相同的矩阵在三种激活参数下的输出。[推导与验收](../topics/02-training/notes/network-morphism.md) · [实测](results/network-morphism.json)

## TRPO 的代理目标与状态访问频率

运行 `python3 experiments/trpo_occupancy.py`，在两步循环中分别改变进入岔路的概率和岔路上的动作分布，比较平均 KL、最大 KL、代理目标与真实回报。[推导与验收](../topics/09-rl-robotics/notes/trpo.md) · [实测](results/trpo-occupancy.json)

## A3C 的多步优势和终止条件

运行 `python3 experiments/a3c_rollout.py`，在同一段奖励上比较一步自举、多步自举和终止时的回算，检查每步策略梯度的符号。[推导与验收](../topics/09-rl-robotics/notes/a3c.md) · [实测](results/a3c-rollout.json)

## Memory Networks 的支持句监督

运行 `python3 experiments/memnn_support.py`，改变一条无关事实，比较两跳检索路径、最终答案和标注前缀下的排序损失。[手算与验收](../topics/08-memory/notes/memory-networks.md) · [实测](results/memnn-support.json)

## RL-NTM 的离散读头与梯度基线

运行 `python3 experiments/rlntm_gradient.py`，枚举两次移动的全部路径，对照总回报、未来回报和两种基线，比较梯度偏差与方差。[推导与验收](../topics/08-memory/notes/rl-ntm.md) · [实测](results/rlntm-gradient.json)

## DRAW 的高斯注意力窗口

运行 `python3 experiments/draw_window.py`，用全 1 图检查转置写入，再移动采样中心，观察两种笔画何时能区分。[手算与验收](../topics/05-generative/notes/draw.md) · [实测](results/draw-window.json)

## Actor-Mimic 的动作概率与特征迁移

运行 `python3 experiments/actor_mimic.py`，在动作分布相同的条件下拟合两组线性映射，再检查留出样本的特征恢复误差。[推导与验收](../topics/10-transfer/notes/actor-mimic.md) · [实测](results/actor-mimic.json)

## Deep Compression 的共享权重微调

运行 `python3 experiments/shared_centroids.py`，固定稀疏连接和码本编号，用中心差分对照梯度求和与取平均，观察同组梯度何时抵消。[推导与验收](../topics/02-training/notes/deep-compression.md) · [实测](results/shared-centroids.json)

## 神经风格迁移的通道共现

运行 `python3 experiments/style_gram.py`，穷举四个位置的排列，比较同步移动和单通道移动对内容损失、Gram 风格损失的影响。[手算与边界](../topics/05-generative/notes/neural-style.md) · [实测](results/style-gram.json)

## SqueezeNet 的参数预算

运行 `python3 experiments/fire_budget.py` 核对表 1，改变 fire2 的投影宽度和空间边长，比较参数与乘加次数。[推导与验收](../topics/02-training/notes/squeezenet.md) · [实测](results/fire-budget.json)

## 初代 YOLO 的单格分类输出

运行 `python3 experiments/yolo_cell.py`，比较每格两框和三框的首选类别组合，控制类别向量的共享方式。[手算与验收](../topics/06-detection-segmentation/notes/yolo-v1.md) · [实测](results/yolo-cell.json)

## DDPG 的动作斜率

运行 `python3 experiments/ddpg_slope.py`，比较三个回放点上完全吻合的价值函数，检查策略更新前后的预测与真实收益。[推导与验收](../topics/09-rl-robotics/notes/ddpg.md) · [实测](results/ddpg-slope.json)

## PixelRNN 的 RGB 掩码

运行 `python3 experiments/pixelrnn_masks.py`，逐项跟踪输入到输出的连接，再枚举二值 RGB 小图，比较 AB、AA、BB 三组分数总和。[推导与验收](../topics/05-generative/notes/pixelrnn.md) · [实测](results/pixelrnn-masks.json)

## DCGAN 转置卷积的覆盖与响应

运行 `python3 experiments/dcgan_overlap.py`，固定全 1 输入，比较两种核宽以及权重总和相同的两组卷积核。[手算与验收](../topics/05-generative/notes/dcgan.md) · [实测](results/dcgan-overlap.json)

## NAF 的连续动作与关节限幅

运行 `python3 experiments/naf_box.py`，用每组 1089 个二维动作对照逐维截断与解析解，检查越界和交叉项各自的作用。[推导与验收](../topics/09-rl-robotics/notes/naf.md) · [实测](results/naf-box.json)
