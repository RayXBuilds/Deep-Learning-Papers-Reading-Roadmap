# 视觉跟踪

[全部专题](../README.md) · [首页](../../README.md) · [年份索引](../../docs/roadmaps/timeline.md)

先区分逐帧检测与跨帧目标关联，再阅读相关滤波、紧凑表示与全卷积跟踪资料。

## 中文精读与阅读顺序

从 [C-COT](notes/c-cot.md) 开始，画出不同分辨率下同一位移的位置，再运行笔记中的峰值细化实验。对照 [FPN](../06-detection-segmentation/notes/fpn.md) 理解多层特征在跟踪和检测中的不同用途。

再读 [FCNT](notes/fcnt.md)，比较整合多层响应与在两张定位热图之间切换。

补读更早的 [DLT](notes/dlt.md)，对照其候选分类器与 FCNT 的热图定位，区分离线去噪目标与在线身份判别。

## 原始资料

以下按历史文件名列出全部资料，文件字节保持不变。文件名可能缩写，不能据此推定版本或精读状态；同主题新笔记在上方，逐篇书目校订仍需核对原文。

- [Beyond Correlation Filters Learning Continuous Convolution Operators for Visual Tracking](<papers/tracking/Beyond%20Correlation%20Filters%20Learning%20Continuous%20Convolution%20Operators%20for%20Visual%20Tracking.pdf>)
- [Learning a deep compact image representation for visual tracking](<papers/tracking/Learning%20a%20deep%20compact%20image%20representation%20for%20visual%20tracking.pdf>)
- [Visual tracking with fully convolutional networks](<papers/tracking/Visual%20tracking%20with%20fully%20convolutional%20networks.pdf>)

## 状态与下一步

已完成 C-COT 精读与一维定位实验。FCNT 已补充框内外响应与分支切换实验。DLT 已补去噪重建与符号判别实验。三篇馆藏均有精读，视频序列基准仍待复现。

[实验指南与实测边界](../../experiments/README.md) · [迁移对照](../../docs/archive/path-migration.md)
