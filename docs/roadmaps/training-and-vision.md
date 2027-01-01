# 训练与视觉

[路线入口](README.md) · [论文索引与原文](../papers.md)

AlexNet → VGG / GoogLeNet（并列设计路线）→ ResNet → ViT（架构对照）。BN、LN、Adam 是穿插阅读的训练组件。

| 阶段 | 核心问题 | 状态与验收 |
|---|---|---|
| AlexNet | 卷积、非线性、正则化和计算资源怎样组成系统？ | [AlexNet](../../topics/03-vision/notes/alexnet.md) 与 [Dropout](../../topics/02-training/notes/dropout.md)；画出输入输出，区分结构与训练技巧 |
| VGG / GoogLeNet | 小卷积堆叠与多分支分别权衡什么？ | [VGG](../../topics/03-vision/notes/vgg.md) 与 [GoogLeNet](../../topics/03-vision/notes/googlenet.md)；比较感受野、参数量和计算量 |
| SqueezeNet | 小模型在哪些层仍需大量乘加？ | [精读](../../topics/02-training/notes/squeezenet.md) 与 [逐层计数](../../experiments/results/fire-budget.json)，手算 fire2 加入投影后开始节省参数的条件 |
| ResNet | 加深后训练误差恶化，能否改变参数化？ | [精读](../../topics/03-vision/notes/resnet.md)；解释输入导数不是准确率 |
| BN / LN | 统计对象和推理方式怎样不同？ | [BN](../../topics/02-training/notes/batch-normalization.md)、[LN](../../topics/02-training/notes/layer-normalization.md)；改变同批其他样本；用 bn_jacobian.py 检查统计量求导与冻结对照 |
| 初始化与动量 | 走到最低点后为什么会离开？ | [精读](../../topics/02-training/notes/initialization-momentum.md)，手算经典动量与 NAG 的第二步，标明求梯度的位置 |
| Net2Net | 扩宽后预测相同，更新也相同吗？ | [精读](../../topics/02-training/notes/net2net.md)，把一个单元复制成三份，手算组内出边权重之和如何变化 |
| Network Morphism | 加深 tanh 网络时如何保留原输出？ | [精读](../../topics/02-training/notes/network-morphism.md)，对照乘积相同的两组矩阵，检查中间激活的作用 |
| Adam | 梯度历史怎样影响步长？ | [精读](../../topics/02-training/notes/adam.md)；记录不同学习率与停止条件 |
| AdamW | L2 正则进入矩估计后，和参数直接衰减有何区别？ | [精读](../../topics/02-training/notes/adamw.md)；核对首步、矩状态与学习率约定 |
| ViT | 图像块成为 token 后，先验和数据需求怎样变化？ | [精读](../../topics/03-vision/notes/vit.md)；块投影/卷积等价、位置排列实验；分类训练未复现 |

跨模态延伸：从 [R-CNN](../../topics/06-detection-segmentation/notes/r-cnn.md) 进入[图文局部对齐](../../topics/07-multimodal/notes/visual-semantic-alignments.md)，观察同一句话中的词分别选中哪些区域，再读 [CLIP 精读](../../topics/07-multimodal/notes/clip.md)。在 ViT/ResNet 编码器之外，单独分析图文配对监督与文本类别接口；固定向量实验不代表分类准确率。

## 下一阶段实验（尚未实现）

同一图像数据集、相同深度和宽度，对比普通网络与残差网络。固定划分、增强、训练预算，运行至少三个种子；记录训练损失、验证指标、参数量和耗时。若同时更换结构与学习率，不能把差异全部归因于残差。

当前标量导数实验不满足上述完整复现条件。

2026-11-19 增加 [ResNet 激活与抵消补充](../../topics/03-vision/notes/resnet.md)：运行 `python3 experiments/residual_gate.py`，对照 D(I+J_F) 与仅有 I+J_F 的差别。[实测](../../experiments/results/residual-gate.md)。数据集训练计划仍未完成。

## 从分类骨干走向空间预测

| 任务 | 阅读顺序 | 自查问题 |
|---|---|---|
| 分类骨干 | [ResNet](../../topics/03-vision/notes/resnet.md) → [DenseNet](../../topics/03-vision/notes/densenet.md)，再读 [MobileNet v1](../../topics/03-vision/notes/mobilenet-v1.md) | 相加或拼接之后还能否单独读取旧通道？逐通道滤波之后哪一步交换通道信息？ |
| 检测 | [R-CNN](../../topics/06-detection-segmentation/notes/r-cnn.md) → [Faster R-CNN](../../topics/06-detection-segmentation/notes/faster-rcnn.md) → [初代 YOLO](../../topics/06-detection-segmentation/notes/yolo-v1.md) 与 [SSD](../../topics/06-detection-segmentation/notes/ssd.md)（按格与按框分类对照）→ [FPN](../../topics/06-detection-segmentation/notes/fpn.md)（多尺度特征） | 分别指出候选框、类别预测和尺度分配发生的位置。 |
| 像素分割 | [FCN](../../topics/06-detection-segmentation/notes/fcn.md) → [DeepLab](../../topics/06-detection-segmentation/notes/deeplab-v2.md)（采样间距）→ [U-Net](../../topics/06-detection-segmentation/notes/u-net.md)，再与 FPN 图 3 对读 | 编码特征为什么要裁剪？哪一级输出像素类别，哪几级提供区域特征？ |

## 视图、窗口与遮挡

先给一张图做两次增强，分别画出 [SimCLR](../../topics/03-vision/notes/simclr.md) 的批内候选、[MoCo](../../topics/03-vision/notes/moco.md) 的队列和 [BYOL](../../topics/03-vision/notes/byol.md) 的回归目标，再把正例换成配对文本，比较 [CLIP](../../topics/07-multimodal/notes/clip.md) 的候选矩阵。

沿 [ViT](../../topics/03-vision/notes/vit.md) 读两种计算预算：[Swin](../../topics/03-vision/notes/swin.md) 限制每个查询的邻居并交替分窗，[MAE](../../topics/03-vision/notes/mae.md) 预训练时从编码器输入中移除被遮块。画出两者在同一张图上保留的位置与连接。

## 从图像检测到视频跟踪

读完 FPN，再读 [C-COT](../../topics/11-tracking/notes/c-cot.md)。用五点与九点网格画出同一搜索区域，在格点上找峰，再细化到格点之间。比较两种方案分别在哪一步融合多层信息。接着用 [FCNT](../../topics/11-tracking/notes/fcnt.md) 的六格热图计算框外与框内响应之比，判断何时切换定位分支。回看 [DLT](../../topics/11-tracking/notes/dlt.md)，追踪从离线图像重建到首帧目标分类的监督变化。

## 从训练分类器到训练小模型

读完 Dropout 后读 [知识蒸馏](../../topics/10-transfer/notes/knowledge-distillation.md)。固定首选类别并交换其他两个类别的教师分数，比较用硬标签和软目标训练时学生收到的梯度。

再读 [Deep Compression](../../topics/02-training/notes/deep-compression.md)，分开计算存活连接、码本与索引占用，手算三条连接的梯度怎样合并到一个共享参数。

## 用支持集识别新类别

读 [Matching Networks](../../topics/10-transfer/notes/matching-networks.md)，比较每类一个和每类多个支持样本时，最近图片与最大概率类别的关系。

## 换任务后如何保留旧特征

读[渐进式神经网络](../../topics/10-transfer/notes/progressive-networks.md)，分别记录旧列输出与新任务误差，再对照只冻结权重和额外接入旧激活的效果。
