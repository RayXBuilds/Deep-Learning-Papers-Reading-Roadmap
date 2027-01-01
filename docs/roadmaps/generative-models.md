# 生成模型

[路线入口](README.md) · [论文索引与原文](../papers.md)

先修：条件概率、正态分布、期望、KL 散度与最大似然。VAE、GAN、DDPM 是不同建模选择，不是先后替代的版本。

| 方法 | 阅读问题 | 状态 |
|---|---|---|
| VAE | 为什么用近似后验和变分下界？重参数化把随机性放在哪里？ | [精读](../../topics/05-generative/notes/vae.md) 与高斯目标机制实验 |
| DRAW | 一次读取丢失的笔画，换个窗口能区分吗？ | [精读](../../topics/05-generative/notes/draw.md) 与 [高斯滤波窗口实验](../../experiments/results/draw-window.json) |
| PixelRNN | 为什么首层与后续层使用不同掩码？ | [精读](../../topics/05-generative/notes/pixelrnn.md) 与 [4,096 张二值 RGB 图的穷举](../../experiments/results/pixelrnn-masks.json) |
| VAE 输入跳跃（评价专题） | 重构误差为什么不等于生成质量？ | [精读](../../topics/05-generative/notes/vae-input-skip.md) 与共享密度对照实验 |
| GAN | 判别器提供什么信号？如何评价训练平衡和样本覆盖？ | [精读](../../topics/05-generative/notes/gan.md) 与有限概率表、生成器梯度实验 |
| 神经风格迁移 | 为什么移动纹理后仍能匹配画作的统计量？ | [精读](../../topics/05-generative/notes/neural-style.md) 与 [Gram 矩阵排列实验](../../experiments/results/style-gram.json) |
| DCGAN | 生成器如何上采样？判别器的特征能否迁移？ | [精读](../../topics/05-generative/notes/dcgan.md) 与 [转置卷积覆盖实验](../../experiments/results/dcgan-overlap.json) |
| StyleGAN | 风格、噪声与各尺度的合成层怎样连接？ | [精读](../../topics/05-generative/notes/stylegan.md)，FFHQ 结果见原文，未本地训练 |
| WGAN | 分布靠近时距离如何变化？critic 容量与尺度怎样影响估计？ | [精读](../../topics/05-generative/notes/wgan.md) 与一维运输机制实验 |
| EBGAN | 能量、间隔和表示方向分别提供什么约束？ | [精读](../../topics/05-generative/notes/ebgan.md) 与有限分布、PT 机制实验 |
| DDPM | 固定加噪如何产生监督？预测噪声如何用于逆向生成？ | [精读](../../topics/05-generative/notes/ddpm.md) 与一维机制实验 |
| Flow Matching | 条件速度标签为什么能训练边缘场？时间反转时怎样改符号？ | [精读](../../topics/05-generative/notes/flow-matching.md) 与高斯回归、ODE 机制实验 |

从[深度自编码器](../../topics/01-foundations/notes/deep-autoencoder.md)的一维重构实验出发，用[深度信念网络](../../topics/01-foundations/notes/deep-belief-nets.md)的二值例子检查下界何时取等，再读 [VAE 的潜变量与目标](../../topics/05-generative/notes/vae.md)，再用[输入跳跃专题](../../topics/05-generative/notes/vae-input-skip.md)检查评价指标；用 GAN 的对抗训练作对照，再读 DDPM 第 2、3 节。无需先完整复现 VAE 和 GAN 才开始 DDPM。

DDPM 之后先读 [Flow Matching](../../topics/05-generative/notes/flow-matching.md)，比较噪声目标与条件速度，再读近期应用专题 [DualCast](../../topics/05-generative/notes/dualcast.md)，结合 VAE 和 CLIP 检查角色条件与区域监督。两篇的时间轴方向相反，需要同步变换速度符号。

Flow Matching 后可读 [Robust Flow Matching](../../topics/05-generative/notes/robust-flow-matching.md)，逐项检查位置、速度标签与条件。先运行固定残差实验，再考虑评分缓冲区和真实训练。

## 实验验收

运行 `python3 experiments/flow_matching.py`，比较三个种子的高斯回归与解析边缘场，检查 Euler 收敛及时间反转负对照。[实测](../../experiments/results/flow-matching.md)；神经网络训练未实现。

EBGAN 的 PT 专题继续检查批大小与表示维数的关系，并手算重复表示达到下界的构造。[推导与实验](../../topics/05-generative/notes/ebgan.md)

GAN 之后也可读 EBGAN，运行 `python3 experiments/ebgan_energy.py`，检查单方最优与联合均衡的条件，以及间隔和表示方向的几何对照。[实测](../../experiments/results/ebgan-energy.md)

GAN 之后可读 WGAN，并运行 `python3 experiments/wasserstein_geometry.py`，检查排序运输、JS 和线性 critic 的负对照。[实测](../../experiments/results/wasserstein-geometry.md)

运行 `python3 experiments/gan_objective.py`，核对最优判别器与 JS 等式，并对两种生成器损失做有限差分。进一步训练仍待实现。[实测报告](../../experiments/results/gan-objective.md)

运行 `python3 experiments/vae_objectives.py`，比较解析 ELBO、三个种子的采样估计与固定噪声差分梯度，再检查重构缩放与密度不变性。[实测与边界](../../experiments/results/vae-objectives.md)已记录；未训练二维 VAE。

运行 diffusion，比较经验均值/方差和理论值，在独立测试样本上比较线性噪声预测器与零预测基线。训练、测试为同分布独立抽样。

解释边界：一维高斯不是自然图像；单时刻去噪不是完整扩散采样；用真实噪声反解数据只能检查公式。

下一阶段（尚未实现）：二维混合分布、时间条件小网络、完整逆向链；报告分布覆盖、多个种子和采样预算。

Flow Matching 双峰补充：运行 `python3 experiments/flow_mixture.py`，比较线性回归和解析条件均值，分别检查独立测试误差、CDF 与两个峰区间的质量。[实测](../../experiments/results/flow-mixture.md)；属于已有专题的补全。

Robust Flow Matching 的评分实现补充：运行 `python3 experiments/trs_buffer.py`，追踪样本身份、未访问项和分位数变化。[实测](../../experiments/results/trs-buffer.md)；不含优化器训练。

输入敏感性分支：[LipsFlower](../../topics/05-generative/notes/lipsflower.md) 比较观测进入初值或持续进入速度场的区别。它与 Robust Flow Matching 的训练污染处理是问题对照。运行 `python3 experiments/restoration_stability.py` 检查闭式界、条件注入和离散积分反例；[实测](../../experiments/results/restoration-stability.md)。

数值求解分支：[Flow 直线性与 Euler 误差](../../topics/05-generative/notes/flow-straightness.md) 区分回归损失、耦合统计量和同场积分误差。运行 `python3 experiments/euler_error.py`，检查主项及二阶余量；[实测](../../experiments/results/euler-error.md)。匹配耦合实验未复现。

势流补充：阅读[二维高斯反例](../../topics/05-generative/notes/flow-straightness.md)，先区分独立耦合、各向同性和协方差可交换条件，再运行 `python3 experiments/potential_gaussian.py`。[实测](../../experiments/results/potential-gaussian.md)。

读完 DDPM 后，用 [Latent Diffusion](../../topics/05-generative/notes/latent-diffusion.md) 对照像素与潜变量上的同一加噪方程，再看压缩倍率为何同时影响训练时间与细节保真。

## 离散序列的两种生成顺序

读 [LLaDA](../../topics/05-generative/notes/llada.md) 时固定三个词位，手算从全掩码到两个已知词的条件变化。再读 [Janus-Pro](../../topics/07-multimodal/notes/janus-pro.md)，把图像网格展平为离散码，画出从前缀到下一个码的预测路径。比较两者在哪些步骤能同时更新多个未知位置。
