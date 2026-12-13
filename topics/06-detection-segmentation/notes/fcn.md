# FCN 如何把一个分类器变成一张位置分数图？

[所属专题与原始资料](../README.md) · [馆藏 PDF](<../papers/segmentation/Fully%20Convolutional%20Networks%20for%20Semantic%20Segmentation.pdf>)

Jonathan Long、Evan Shelhamer、Trevor Darrell，*Fully Convolutional Networks for Semantic Segmentation*。2014 年 11 月首次公开，2015 年发表于同行评审会议 CVPR。以下表号和配置依据会议版。先修为卷积的感受野、步幅和类别分数。本篇补上从分类骨干到像素分割的一步。2026-12-13 核对。[会议论文](https://www.cv-foundation.org/openaccess/content_cvpr_2015/papers/Long_Fully_Convolutional_Networks_2015_CVPR_paper.pdf) · [版本记录](https://arxiv.org/abs/1411.4038) · [作者参考实现](https://github.com/shelhamer/fcn.berkeleyvision.org)

## 问题

分类器看一个固定尺寸的裁块，输出一组类别分数。在大图上移动裁块，可以得到许多位置的分数，但相邻裁块会反复处理同一片图像。哪些中间计算可以共享？把裁块改成整图之后，为什么预测边界仍可能很粗？

## 方法与关键推导

设分类头给一块高 H、宽 W、通道数 C 的特征打分。展平后的每个权重仍对应一个确定的行、列和通道，因此可以把第 k 类的权重排列成 H×W×C 的核。在整图特征 F 上，位置 (i,j) 的分数为 $b_k+\sum_{u,v,c}W_{k,u,v,c}F_{i+u,j+v,c}$。当窗口看到相同的特征值时，这就是原全连接层的点积。整图只需生成一次 F，多个输出位置可以读取重叠部分。这个等式要求采样网格和边缘处理一致，逐裁块独立补零会改变靠近裁块边缘的特征。

共享计算解决了重复工作，深层的总步幅仍决定分数图有多密。FCN-32s 在相隔 32 个输入像素的位置产生类别分数，再上采样。FCN-16s 将深层分数上采样两倍，与 pool4 经 1×1 卷积给出的同类别分数对齐后逐项相加。FCN-8s 再接入 pool3。两次融合都为粗尺度分数提供了来自更细位置的观测。[原文 §3.1、§4.1–4.2 与图 3](https://www.cv-foundation.org/openaccess/content_cvpr_2015/papers/Long_Fully_Convolutional_Networks_2015_CVPR_paper.pdf)

## 原论文证据

表 2 使用 PASCAL VOC 2011 验证集中与训练资料无重叠的 736 张图。按类计算交并比再平均，FCN-32s、16s、8s 分别为 59.4%、62.4%、62.7%。前一次融合增加 3.0 个百分点，后一次增加 0.3 个百分点。§4.2 还报告了仅降低学习率的对照，改善很小。图 4 可以观察边缘细节，表 2 衡量的则是整张掩码的重叠程度。表 3 另列 VOC 2012 测试集上 FCN-8s 的 62.2%，读数时需区分数据划分。[原文图 4、表 2–3 与脚注 7](https://www.cv-foundation.org/openaccess/content_cvpr_2015/papers/Long_Fully_Convolutional_Networks_2015_CVPR_paper.pdf)

## 与其他论文的关系

[VGG](../../03-vision/notes/vgg.md) 给出了可复用的分类骨干。FCN 改写分类头并用像素标签微调，从而保留类别预测的位置。[R-CNN](r-cnn.md) 逐个裁剪并缩放候选区域，区域缩放会改变采样位置，不能直接套用相同窗口的等价条件。[U-Net](u-net.md) 同样从编码器取回高分辨率信息，但将对齐后的特征按通道拼接，再通过卷积学习组合。读两种跳接时，可以先问融合点上流过的是类别分数还是中间特征。

## 可验证实验

从根目录运行 `python3 experiments/fcn_windows.py`。CPU、Python 3.11 标准库。输入为固定序列 (2,0,3,1,4,4,2,5)，无随机种子。取宽 4 的窗口，步幅为 1，不补零。第一层计算 hᵢ=max(0,1+xᵢ₊₁−xᵢ)，分类头对连续三个 h 计算 hᵢ−2hᵢ₊₁+3hᵢ₊₂−1。基线在五个窗口各自计算第一层，对照组先在整个序列算一次第一层，再滑动分类头。

第一层手算得到 (0,4,0,4,1,0,4)。验收要求两条路径在五个位置均与手算分数一致，整数误差容忍为零。两条路径实测都输出 **(−9,15,−6,1,12)**。基线计算第一层特征 5×3=15 次，共享路径只需 7 次。输入缩短到一个完整窗口时，两者都需 3 次。计数只覆盖第一层的特征求值，不能据此换算端到端运行时间。[逐位置结果与脚本哈希](../../../experiments/results/fcn-windows.json) · [独立语义检查](../../../experiments/test_fcn_windows.py)

## 局限与思考

实验验证了位置共享和分类头改写，没有训练分割网络。把第一层步幅改为 2 后，起点相差一个输入像素的两个窗口会落在不同采样网格上。可以固定权重，分别记录偶数和奇数起点的逐窗分数，再检查单次整图前向覆盖了哪些起点。要检验细尺度跳接对真实边缘的作用，还需要像素标注和边界指标。
