# 论文索引与阅读状态

[首页](../README.md) · [路线](roadmaps/README.md) · [历史清单](archive/reading-list-2018.md)

“精读初版”表示已有中文问题分析、方法、原文证据位置、局限和关联；实验是否已验证另行标注，不表示完整复现。“原文入口”表示只完成选题和来源整理，精读与实验尚未完成。年份以首次预印本为主，必要时另列会议年份。此表是新路线的精选索引，不替代历史全部条目。

| 论文 / 年份 | 学习问题 | 一手来源 | 本仓库状态 |
|---|---|---|---|
| MoCo / 2019，CVPR 2020 | 跨批负例还能用同一把尺子比较吗？ | [原文](https://openaccess.thecvf.com/content_CVPR_2020/html/He_Momentum_Contrast_for_Unsupervised_Visual_Representation_Learning_CVPR_2020_paper.html) | [精读初版](../topics/03-vision/notes/moco.md)，本地实验未运行 |
| SimCLR / 2020，ICML 2020 | 为什么训练时用投影头，评估时读它的输入？ | [原文](https://proceedings.mlr.press/v119/chen20j.html) | [精读初版](../topics/03-vision/notes/simclr.md)，候选集机制已验证 |
| BYOL / 2020，NeurIPS 2020 | 没有负例时，在线网络在追谁？ | [原文](https://proceedings.neurips.cc/paper_files/paper/2020/hash/f3ada80d5c4ee70142b17b8192b2958e-Abstract.html) | [精读初版](../topics/03-vision/notes/byol.md)，本地实验未运行 |
| GPT-3 / 2020，NeurIPS 2020 | 示例怎样在参数固定时改变回答？ | [原文](https://proceedings.neurips.cc/paper/2020/hash/1457c0d6bfcb4967418bfb8ac142f64a-Abstract.html) | [精读初版](../topics/04-language/notes/gpt-3.md)，本地实验未运行 |
| Swin Transformer / 2021，ICCV 2021 | 移动半个窗口后，哪些图像块第一次能交流？ | [原文](https://openaccess.thecvf.com/content/ICCV2021/html/Liu_Swin_Transformer_Hierarchical_Vision_Transformer_Using_Shifted_Windows_ICCV_2021_paper.html) | [精读初版](../topics/03-vision/notes/swin.md)，本地实验未运行 |
| Masked Autoencoders（MAE） / 2021，CVPR 2022 | 解码器为什么要拿回原始块位置？ | [原文](https://openaccess.thecvf.com/content/CVPR2022/html/He_Masked_Autoencoders_Are_Scalable_Vision_Learners_CVPR_2022_paper.html) | [精读初版](../topics/03-vision/notes/mae.md)，掩码重建机制已验证 |
| AlexNet / 2012 | 局部共享与整图分类 | [原文](https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf) | [精读初版](../topics/03-vision/notes/alexnet.md)，专项实验未运行 |
| word2vec（CBOW / Skip-gram） / 2013，ICLR Workshop | 上下文与中心词互换后，监督如何改变？ | [原文](https://arxiv.org/abs/1301.3781) | [精读初版](../topics/04-language/notes/word2vec.md)，专项实验未运行 |
| Dropout / 2014，JMLR | 哪些输出可以用期望缩放？ | [原文](https://jmlr.org/papers/v15/srivastava14a.html) | [精读初版](../topics/02-training/notes/dropout.md)，掩码枚举已验证 |
| VGG / 2014，ICLR 2015 | 小核如何组合空间证据？ | [原文](https://arxiv.org/abs/1409.1556) | [精读初版](../topics/03-vision/notes/vgg.md)，脉冲响应已验证 |
| GoogLeNet / 2014，CVPR 2015 | 通道投影怎样控制多尺度分支成本？ | [原文](https://arxiv.org/abs/1409.4842) | [精读初版](../topics/03-vision/notes/googlenet.md)，专项实验未运行 |
| 子词与稀有词翻译 / 2015，ACL 2016 | 学到的合并规则如何切分新词？ | [会议原文](https://aclanthology.org/P16-1162/) | [精读](../topics/04-language/notes/subword-nmt.md)，BPE 与训练词表覆盖已验证 |
| Deep Speech 2 / 2015，ICML 2016 | 逐帧计算何时能与整句计算一致？ | [会议原文](https://proceedings.mlr.press/v48/amodei16.pdf) | [精读](../topics/04-language/notes/deep-speech-2.md)，前瞻卷积已验证 |
| 字符级端到端语音识别 / 2014，ICML | 何时正确字符的概率上升却使期望词错率变差？ | [会议原文](https://proceedings.mlr.press/v32/graves14.pdf) | [精读](../topics/04-language/notes/character-ctc-speech.md)，词错率梯度已验证 |
| 深层循环网络语音识别 / 2013，ICASSP | 无逐帧标签如何计算音素串概率？ | [原文](https://arxiv.org/abs/1303.5778) | [精读](../topics/04-language/notes/deep-rnn-speech.md)，CTC 路径求和已验证 |
| Progressive Neural Networks / 2016，预印本 | 冻结旧列何时有助于新任务？ | [原文](https://arxiv.org/abs/1606.04671) | [精读](../topics/10-transfer/notes/progressive-networks.md)，横向连接的线性对照已验证 |
| Matching Networks / 2016，NIPS | 最近邻与类别预测何时不同？ | [原文](https://arxiv.org/abs/1606.04080) | [精读](../topics/10-transfer/notes/matching-networks.md)，标签概率汇总已验证 |
| Actor-Mimic / 2015，ICLR 2016 | 动作分布相同时，专家特征还能恢复吗？ | [原文](https://arxiv.org/abs/1511.06342) | [精读](../topics/10-transfer/notes/actor-mimic.md)，冻结特征的线性读出已验证 |
| Policy Distillation / 2015，ICLR 2016 | 更常选中教师动作时，回报会怎样？ | [原文](https://arxiv.org/abs/1511.06295) | [精读](../topics/10-transfer/notes/policy-distillation.md)，单步决策对照已验证 |
| Knowledge Distillation / 2014 workshop，2015 预印本 | 同一首选类如何产生不同训练信号？ | [原文](https://arxiv.org/abs/1503.02531) | [精读](../topics/10-transfer/notes/knowledge-distillation.md)，温度梯度与高温极限已验证 |
| Nature DQN / 2015，Nature | 同一转移的训练目标何时改变？ | [原文](https://doi.org/10.1038/nature14236) | [精读](../topics/09-rl-robotics/notes/nature-dqn.md)，快照更新周期已验证 |
| Playing Atari / 2013，NIPS Deep Learning Workshop | 奖励裁剪何时改变最优动作？ | [原文](https://arxiv.org/abs/1312.5602) | [精读](../topics/09-rl-robotics/notes/playing-atari.md)，期望回报排序已验证 |
| TRPO / 2015，ICML | 平均 KL 很小时，回报为何仍可能下降？ | [会议原文](https://proceedings.mlr.press/v37/schulman15.pdf) | [精读](../topics/09-rl-robotics/notes/trpo.md)，访问分布改变的反例已验证 |
| DDPG / 2015，ICLR 2016 | 回放误差为零能保证动作更新正确吗？ | [原文](https://arxiv.org/abs/1509.02971) | [精读初版](../topics/09-rl-robotics/notes/ddpg.md)，动作斜率反例已验证，未训练控制器 |
| NAF / 2016，ICML 2016 | 连续动作的峰心越界时，逐维截断能否取到最大值？ | [会议版](https://proceedings.mlr.press/v48/gu16.html) · [预印本](https://arxiv.org/abs/1603.00748) | [精读初版](../topics/09-rl-robotics/notes/naf.md)，已验证二维限幅反例，未复现模型加速 |
| A3C / 2016，ICML | 收集满一段轨迹时，末端价值能清零吗？ | [会议原文](https://proceedings.mlr.press/v48/mniha16.pdf) | [精读](../topics/09-rl-robotics/notes/a3c.md)，多步目标与局部梯度已验证 |
| Dueling Networks / 2015，ICML 2016 | 单个动作的监督如何改变其他估值？ | [会议原文](https://proceedings.mlr.press/v48/wangf16.pdf) | [精读](../topics/09-rl-robotics/notes/dueling-networks.md)，跨动作更新与反例已验证 |
| DLT / 2013，NIPS | 学习还原图像怎样帮助跟踪？ | [会议原文](https://proceedings.neurips.cc/paper_files/paper/2013/file/dc6a6489640ca02b0d42dabeb8e46bb7-Paper.pdf) | [精读](../topics/11-tracking/notes/dlt.md)，线性去噪对照已验证 |
| FCNT / 2015，ICCV | 什么时候应改用实例热图定位？ | [会议原文](https://openaccess.thecvf.com/content_iccv_2015/papers/Wang_Visual_Tracking_With_ICCV_2015_paper.pdf) | [精读](../topics/11-tracking/notes/fcnt.md)，分支切换已验证 |
| C-COT / 2016，ECCV | 如何在不同网格上定位同一目标？ | [原文](https://arxiv.org/abs/1608.03773) | [精读](../topics/11-tracking/notes/c-cot.md)，频域峰值细化已验证 |
| Neural Turing Machines / 2014，预印本 | 反复软写入如何影响邻槽？ | [原文](https://arxiv.org/abs/1410.5401v2) | [精读](../topics/08-memory/notes/neural-turing-machines.md)，擦除与新增已验证 |
| RL-NTM / 2015，2016 修订预印本 | 基线提前知道当前动作会怎样改变梯度？ | [原文](https://arxiv.org/abs/1505.00521) | [精读](../topics/08-memory/notes/rl-ntm.md)，四路径枚举与梯度偏差已验证 |
| Memory Networks / 2014，ICLR 2015 | 答案正确时，支持句也选对了吗？ | [原文](https://arxiv.org/abs/1410.3916) | [精读](../topics/08-memory/notes/memory-networks.md)，两跳路径与排序损失已验证 |
| End-To-End Memory Networks / 2015，NIPS | 读出的线索如何改变下一跳？ | [原文](https://arxiv.org/abs/1503.08895) | [精读](../topics/08-memory/notes/end-to-end-memory-networks.md)，两跳寻址已验证 |
| Pointer Networks / 2015，NIPS | 如何让输出类别随输入点数改变？ | [原文](https://arxiv.org/abs/1506.03134) | [精读](../topics/08-memory/notes/pointer-networks.md)，位置概率与损失已验证 |
| Seq2Seq / 2014，NIPS | 固定摘要与源句反转改变哪些依赖？ | [原文](https://arxiv.org/abs/1409.3215) | [精读初版](../topics/04-language/notes/seq2seq.md)，专项实验未运行 |
| FCN / 2014，CVPR 2015 | 整图如何共享重叠窗口的计算？ | [原文](https://arxiv.org/abs/1411.4038) | [精读](../topics/06-detection-segmentation/notes/fcn.md)，位置分数等价已验证 |
| DeepLab / 2016，TPAMI 2018 | 空洞卷积怎样保留旧采样点并补齐中间位置？ | [原文](https://arxiv.org/abs/1606.00915) | [精读](../topics/06-detection-segmentation/notes/deeplab-v2.md)，奇偶采样对照已验证 |
| U-Net / 2015，MICCAI 2015 | 跳接裁剪与相邻细胞边界 | [原文](https://arxiv.org/abs/1505.04597) | [精读初版](../topics/06-detection-segmentation/notes/u-net.md)，分割实验未运行 |
| R-CNN / 2013，CVPR 2014 | 一个框怎样在微调和 SVM 训练中得到不同标签？ | [原文](https://arxiv.org/abs/1311.2524) | [精读](../topics/06-detection-segmentation/notes/r-cnn.md)，标签边界已验证 |
| Faster R-CNN / 2015，NIPS 2015 | 共享特征上的候选框生成 | [原文](https://arxiv.org/abs/1506.01497) | [精读初版](../topics/06-detection-segmentation/notes/faster-rcnn.md)，RPN 未验证 |
| You Only Look Once / 2015，CVPR 2016 | 同格多框能分别选择不同类别吗？ | [原文](https://arxiv.org/abs/1506.02640) · [会议版](https://doi.org/10.1109/CVPR.2016.91) | [精读初版](../topics/06-detection-segmentation/notes/yolo-v1.md)，单格分数已验证，未训练检测器 |
| SSD / 2015，ECCV 2016 | 直接分类、多层铺框与难负例 | [原文](https://arxiv.org/abs/1512.02325) | [精读初版](../topics/06-detection-segmentation/notes/ssd.md)，检测实验未运行 |
| DenseNet / 2016，CVPR 2017 | 块内拼接、增长率与特征复用 | [原文](https://arxiv.org/abs/1608.06993) | [精读初版](../topics/03-vision/notes/densenet.md)，通道消融未运行 |
| FPN / 2016，CVPR 2017 | 金字塔融合与区域选层 | [原文](https://arxiv.org/abs/1612.03144) | [精读初版](../topics/06-detection-segmentation/notes/fpn.md)，RoI 路由已验证 |
| SqueezeNet / 2016，预印本 | 投影层多宽时不再节省参数？ | [原文 v4](https://arxiv.org/abs/1602.07360v4) | [精读初版](../topics/02-training/notes/squeezenet.md)，已验证参数和卷积乘加计数，未测硬件延迟 |
| MobileNet v1 / 2017，arXiv 技术报告 | 空间滤波与逐点混合 | [原文](https://arxiv.org/abs/1704.04861) | [精读初版](../topics/03-vision/notes/mobilenet-v1.md)，线性卷积核分解已验证 |
| ResNet / 2015，CVPR 2016 | 深度增加后的训练退化 | [原文](https://arxiv.org/abs/1512.03385) | [精读初版](../topics/03-vision/notes/resnet.md)；residual 与 residual_gate.py（加法后激活/抵消补充） |
| BatchNorm / 2015 | 跨样本统计与训练/推理 | [原文](https://arxiv.org/abs/1502.03167) | [精读初版](../topics/02-training/notes/batch-normalization.md)；normalization 与 bn_jacobian.py（统计量求导/冻结对照） |
| LayerNorm / 2016 | 单样本内部统计 | [原文](https://arxiv.org/abs/1607.06450) | [精读初版](../topics/02-training/notes/layer-normalization.md)；normalization；含统计轴/仿射输出手算对照 |
| 初始化与动量 / 2013，ICML | 前瞻位置的梯度怎样改变惯性？ | [原文](https://proceedings.mlr.press/v28/sutskever13.pdf) | [精读](../topics/02-training/notes/initialization-momentum.md)，三种曲率的轨迹已验证 |
| Net2Net / 2015，ICLR 2016 | 扩宽时如何保持初始输出？ | [原文](https://arxiv.org/abs/1511.05641) | [精读](../topics/02-training/notes/net2net.md)，输出等价与一步更新差异已验证 |
| Network Morphism / 2016，ICML | 怎样在加深 tanh 网络时保留输出？ | [原文](https://proceedings.mlr.press/v48/wei16.pdf) | [精读](../topics/02-training/notes/network-morphism.md)，已验证两种矩阵分解与参数化激活的作用 |
| Adam / 2014，ICLR 2015 | 自适应矩估计与偏差校正 | [原文](https://arxiv.org/abs/1412.6980) | [精读初版](../topics/02-training/notes/adam.md)；adam |
| Bahdanau Attention / 2014，ICLR 2015 | 动态读取源序列 | [原文](https://arxiv.org/abs/1409.0473) | [精读初版](../topics/04-language/notes/bahdanau-attention.md)；additive_attention.py |
| Transformer / 2017 | 用注意力组织序列计算 | [原文](https://arxiv.org/abs/1706.03762) | [精读初版](../topics/04-language/notes/transformer.md)；attention |
| 深度信念网络 / 2006，Neural Computation | 改善隐层先验何时能提高数据似然？ | [原文](https://www.cs.toronto.edu/~hinton/absps/fastnc.pdf) | [精读](../topics/01-foundations/notes/deep-belief-nets.md)，二值先验与下界已验证 |
| 深度自编码器 / 2006，Science | 一维编码如何还原弯曲的数据？ | [原文](https://www.cs.toronto.edu/~hinton/absps/science.pdf) | [精读](../topics/01-foundations/notes/deep-autoencoder.md)，一维 PCA 与非线性解码对照已验证 |
| VAE / 2013，ICLR 2014 | 近似后验、变分目标与重参数化 | [原文](https://arxiv.org/abs/1312.6114) | [精读初版](../topics/05-generative/notes/vae.md)；vae_objectives.py |
| DRAW / 2015，ICML | 写回读取的局部块能恢复原图吗？ | [会议原文](https://proceedings.mlr.press/v37/gregor15.pdf) · [版本](https://arxiv.org/abs/1502.04623) | [精读初版](../topics/05-generative/notes/draw.md)，已验证固定窗口读写，未训练生成模型 |
| Pixel Recurrent Neural Networks / 2016，ICML | 怎样避免在预测 RGB 分量时看见答案？ | [会议原文](https://proceedings.mlr.press/v48/oord16.pdf) · [版本](https://arxiv.org/abs/1601.06759) | [精读初版](../topics/05-generative/notes/pixelrnn.md)，已验证掩码与联合归一化，未训练网络 |
| VAE 输入跳跃 / 2026 | 重构坐标与生成评价 | [原文](https://arxiv.org/abs/2610.37456) | [精读初版](../topics/05-generative/notes/vae-input-skip.md)；共享 VAE 机制实验；预印本评审状态未独立核实 |
| GAN / 2014，NIPS 2014 | 对抗式生成目标与梯度 | [原文](https://arxiv.org/abs/1406.2661) | [精读初版](../topics/05-generative/notes/gan.md)，gan_objective.py，神经网络训练待实现 |
| DCGAN / 2015，ICLR 2016 | 转置卷积覆盖次数相同，输出一定均匀吗？ | [原文](https://arxiv.org/abs/1511.06434) · [作者代码](https://github.com/soumith/dcgan.torch) | [精读初版](../topics/05-generative/notes/dcgan.md)，已验证上采样覆盖与加权响应，未训练网络 |
| WGAN / 2017，ICML 2017 | 运输距离与 critic 约束 | [原文](https://arxiv.org/abs/1701.07875) | [精读初版](../topics/05-generative/notes/wgan.md)，wasserstein_geometry.py，神经网络训练待实现 |
| EBGAN / 2016，ICLR 2017 | 自编码能量、间隔与表示方向 | [原文](https://arxiv.org/abs/1609.03126) | [精读初版](../topics/05-generative/notes/ebgan.md)，ebgan_energy.py 与 ebgan_dimension.py，含 PT 维数下界，神经网络训练待实现 |
| DDPM / 2020 | 加噪与噪声预测 | [原文](https://arxiv.org/abs/2006.11239) | [精读初版](../topics/05-generative/notes/ddpm.md)；diffusion |
| Flow Matching / 2022，ICLR 2023 | 条件速度、边缘场与时间方向 | [原文](https://arxiv.org/abs/2210.02747) | [精读初版](../topics/05-generative/notes/flow-matching.md)，flow_matching.py 与 flow_mixture.py，高斯/双峰机制已验证，图像训练未复现 |
| Robust Flow Matching / 2026 | 端点污染与条件标签噪声 | [原文](https://arxiv.org/abs/2611.13324) | [精读初版](../topics/05-generative/notes/robust-flow-matching.md)，robust_flow.py 与 trs_buffer.py（评分缓冲区）；作者标注 NeurIPS 已接收，会议记录未独立核对；训练未复现 |
| LipsFlower / 2026 | 初值与条件扰动的传播 | [原文](https://arxiv.org/abs/2611.13995v1) | [精读初版](../topics/05-generative/notes/lipsflower.md)，restoration_stability.py；未同行评审预印本，官方代码未核实，图像训练未复现 |
| Flow 直线性与 Euler 误差 / 2026 | 耦合统计与数值终点误差 | [原文](https://arxiv.org/abs/2611.18343v1) | [精读初版](../topics/05-generative/notes/flow-straightness.md)，euler_error.py 与 potential_gaussian.py（势流补充）；未同行评审，官方代码未核实，匹配耦合未复现 |
| DualCast / 2026 | 双参考条件与区域监督 | [原文](https://arxiv.org/abs/2611.05825) | [精读初版](../topics/05-generative/notes/dualcast.md)，预印本，dualcast_regions.py，视频训练未复现 |
| AdamW / 2017，ICLR 2019 | 解耦权重衰减 | [原文](https://arxiv.org/abs/1711.05101) | [精读初版](../topics/02-training/notes/adamw.md)；adamw_decay.py |
| BERT / 2018，NAACL 2019 | 双向 Transformer 预训练 | [原文](https://arxiv.org/abs/1810.04805) | [精读初版](../topics/04-language/notes/bert.md)；attention 与 bert_mlm.py；输入扰动和 MLM/NSP 训练未运行 |
| ViT / 2020，ICLR 2021 | 图像块序列的 Transformer | [原文](https://arxiv.org/abs/2010.11929) | [精读初版](../topics/03-vision/notes/vit.md)；vit_patches.py；分类训练未复现 |
| 图文局部对齐 / 2014，CVPR 2015 | 区域重复是否改变整句检索排名？ | [原文](https://arxiv.org/abs/1412.2306) | [精读](../topics/07-multimodal/notes/visual-semantic-alignments.md)，重复区域对照已验证 |
| CLIP / 2021，ICML 2021 | 图文配对监督与对比学习 | [原文](https://arxiv.org/abs/2103.00020) | [精读初版](../topics/07-multimodal/notes/clip.md)；clip_objective.py；预训练及零样本分类未复现 |
| LoRA / 2021，ICLR 2022 | 冻结权重与低秩适配 | [原文](https://arxiv.org/abs/2106.09685) | [精读初版](../topics/10-transfer/notes/lora.md)；lora_mechanics.py；任务微调未复现 |
| ELMo / 2018，NAACL-HLT | 同一个词怎样获得随句子变化的表示？ | [原文](https://aclanthology.org/N18-1202.pdf) | [精读初版](../topics/04-language/notes/elmo.md)，未运行 biLM |
| GPT-1 / 2018，OpenAI 技术报告 | 只读左侧的模型怎样完成句对分类？ | [原文](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) | [精读初版](../topics/04-language/notes/gpt-1.md)，未运行微调 |
| Transformer-XL / 2019，ACL | 分段计算怎样保留上段的语言线索？ | [原文](https://aclanthology.org/P19-1285.pdf) | [精读初版](../topics/04-language/notes/transformer-xl.md)，未运行段级递归实验 |
| XLNet / 2019，NeurIPS | 打乱预测顺序，怎样保留词序又防止偷看答案？ | [原文](https://papers.neurips.cc/paper/8812-xlnet-generalized-autoregressive-pretraining-for-language-understanding.pdf) | [精读初版](../topics/04-language/notes/xlnet.md)，已验证排列可见性 |
| T5 / 2019，JMLR 2020 | 一段缺失文本如何变成可生成的标签？ | [原文](https://www.jmlr.org/papers/volume21/20-074/20-074.pdf) | [精读初版](../topics/04-language/notes/t5.md)，已验证片段去噪序列 |
| A Neural Algorithm of Artistic Style / 2015，CVPR 2016 改题发表 | 特征换了位置，Gram 矩阵还看得出吗？ | [预印本](https://arxiv.org/abs/1508.06576) · [会议版](https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/Gatys_Image_Style_Transfer_CVPR_2016_paper.html) | [精读初版](../topics/05-generative/notes/neural-style.md)，已验证单层特征排列，未合成图像 |
| StyleGAN / 2018，CVPR 2019 | 姿态与发丝为何能从不同入口控制？ | [原文](https://arxiv.org/html/1812.04948) | [精读初版](../topics/05-generative/notes/stylegan.md)，未运行生成器 |
| Latent Diffusion / 2021，CVPR 2022 | 压缩倍率与潜空间去噪 | [原文](https://arxiv.org/abs/2112.10752) | [精读](../topics/05-generative/notes/latent-diffusion.md)，模型未运行 |
| Chinchilla / 2022 | 等 FLOPs 预算中的参数与 token | [原文](https://arxiv.org/abs/2203.15556) | [精读](../topics/04-language/notes/chinchilla.md)，预训练未运行 |
| Deep Compression / 2015，ICLR 2016 | 多个连接共享一个值时怎样更新？ | [原文](https://arxiv.org/abs/1510.00149) | [精读](../topics/02-training/notes/deep-compression.md)，共享梯度求和与抵消已验证 |
| FlashAttention / 2022 | 跨块 softmax 与精确注意力 | [原文](https://arxiv.org/abs/2205.14135) | [精读](../topics/02-training/notes/flashattention.md)，行归约已验证 |
| InstructGPT / 2022 | 示范、成对奖励与 KL 正则 | [原文](https://arxiv.org/abs/2203.02155) | [精读](../topics/04-language/notes/instructgpt.md)，PPO 未运行 |
| DPO / 2023 | 由策略相对参考分布的赔率还原偏好 | [原文](https://arxiv.org/abs/2305.18290) | [精读](../topics/04-language/notes/dpo.md)，概率恒等式已验证 |
| QLoRA / 2023 | 块量化基座与低秩适配梯度 | [原文](https://arxiv.org/abs/2305.14314) | [精读](../topics/10-transfer/notes/qlora.md)，量化微调未运行 |
| Mamba-2 / 2024 | 如何用两种运算读取同一段历史？ | [原文](https://arxiv.org/abs/2405.21060v1) | [Mamba-2](../topics/04-language/notes/mamba-2.md) 精读初版，SSD 递推与显式核已验 |
| DeepSeek-V3 / 2024 | 路由器怎样兼顾专家分工和设备负载？ | [原文](https://arxiv.org/abs/2412.19437v2) | [DeepSeek-V3](../topics/04-language/notes/deepseek-v3.md) 精读初版，未运行模型实验 |
| DeepSeek-R1 / 2025 | 只评价最终答案，哪些采样轨迹会受到鼓励？ | [原文](https://arxiv.org/abs/2501.12948v2) | [DeepSeek-R1](../topics/04-language/notes/deepseek-r1.md) 精读初版，未运行模型实验 |
| Qwen3 / 2025 | 同一组权重怎样学会长思考与直接回答？ | [原文](https://arxiv.org/abs/2505.09388v1) | [Qwen3](../topics/04-language/notes/qwen3.md) 精读初版，未运行模型实验 |
| LLaDA / 2025 | 从整段空白怎样得到一条有依赖的文本序列？ | [原文](https://arxiv.org/abs/2502.09992v3) | [LLaDA](../topics/05-generative/notes/llada.md) 精读初版，掩码逆概率已验 |
| Janus-Pro / 2025 | 为什么看图答题和按文字画图需要不同的图像表示？ | [原文](https://arxiv.org/abs/2501.17811v1) | [Janus-Pro](../topics/07-multimodal/notes/janus-pro.md) 精读初版，未运行模型实验 |

本表最近维护于 2027-01-01。各论文的来源核对日期见精读元数据。新增内容优先引用公开一手来源，不新增论文 PDF 镜像。按首次公开年份浏览[精读时间线](roadmaps/timeline.md)。
