# 专题阅读总览

每个专题将中文精读、原始资料和待补环节放在同一入口。编号用于导航，不表示必须依次通读。

[首页](../README.md) · [逐篇索引](../docs/papers.md) · [年份索引](../docs/roadmaps/timeline.md) · [实验](../experiments/README.md)

| 专题 | 中文精读 | 原始 PDF | 阅读重点 |
|---|---:|---:|---|
| [基础与综述](01-foundations/README.md) | 2 | 4 | 从自编码器的重构读到深度信念网络的逐层训练，再比较 VAE 的下界。 |
| [训练、归一化与优化](02-training/README.md) | 11 | 13 | 先读 Dropout、BN 和 LN，再比较初始化、动量与自适应优化。用 Net2Net 和 Network Morphism 理解结构变换，用 Deep Compression、SqueezeNet 和 FlashAttention 区分存储、计算与访存成本。 |
| [视觉骨干与自监督](03-vision/README.md) | 12 | 4 | AlexNet → VGG / GoogLeNet → ResNet / DenseNet / MobileNet → ViT / Swin；自监督分支比较 MoCo、SimCLR、BYOL 与 MAE。 |
| [语言、序列与大模型](04-language/README.md) | 22 | 25 | word2vec → Seq2Seq → Attention → Transformer；再比较 ELMo、GPT、BERT、XLNet、T5，接续规模化、对齐与新架构。 |
| [生成模型与图像合成](05-generative/README.md) | 18 | 16 | 对照 DRAW 的画布与 PixelRNN 的逐项采样。从 GAN 读到 DCGAN、WGAN、EBGAN 和 StyleGAN。扩散分支从 DDPM 读到潜空间扩散与 Flow Matching，艺术分支从神经风格迁移读起。 |
| [目标检测与图像分割](06-detection-segmentation/README.md) | 8 | 9 | 先区分框与像素监督，再比较 Faster R-CNN、初代 YOLO、SSD、FPN 与 U-Net；返回视觉骨干理解特征来源。 |
| [图文理解与多模态](07-multimodal/README.md) | 3 | 3 | 从旧图像描述任务看视觉与语言如何连接，再对照 CLIP 的配对目标与 Janus-Pro 的理解/生成组织。 |
| [外部记忆与可微计算](08-memory/README.md) | 5 | 5 | 从位置监督读到两跳检索，再比较神经图灵机的软寻址与 RL-NTM 的离散读头。 |
| [强化学习与机器人](09-rl-robotics/README.md) | 7 | 17 | 从 DQN 的价值估计读到 TRPO 的策略更新和 A3C 的多步优势，再对照 DDPG 与 NAF 的连续动作选择，进入抓取、导航及仿真迁移。 |
| [迁移、少样本与参数适配](10-transfer/README.md) | 7 | 8 | 从知识蒸馏读到 Actor-Mimic 的特征迁移，再对照少样本、持续学习与参数适配。 |
| [视觉跟踪](11-tracking/README.md) | 3 | 3 | 先区分逐帧检测与跨帧目标关联，再阅读相关滤波、紧凑表示与全卷积跟踪资料。 |
| [框架实践与历史教程](12-practice/README.md) | 0 | 5 | 将旧框架教材和课件作为时代资料；动手验证以 experiments 的当前命令为准。 |

共 98 篇精读初版、112 个原始 PDF；两者不是同一计数口径。保留资料不等于完成精读，专题页分别标明覆盖与缺口。
