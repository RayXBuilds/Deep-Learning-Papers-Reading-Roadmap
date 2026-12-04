# 迁移、少样本与参数适配

[全部专题](../README.md) · [首页](../../README.md) · [年份索引](../../docs/roadmaps/timeline.md)

旧资料讨论蒸馏、持续学习和少样本；LoRA / QLoRA 是参数适配分支，阅读时区分目标。

## 中文精读与阅读顺序

- [知识蒸馏：同一首选类别能给出哪些不同的梯度？](notes/knowledge-distillation.md) 先看教师如何构造目标。
- [Policy Distillation：从动作估值到学生策略](notes/policy-distillation.md) 比较三种教师目标，再沿 LoRA / QLoRA 分支看哪些参数参与更新。
- [Matching Networks：最近样本与类别预测](notes/matching-networks.md) 从支持集读取标签，理解新类别怎样进入分类器。
- [渐进式神经网络：保留旧策略与复用旧特征](notes/progressive-networks.md) 对照冻结旧列和开放横向连接各自改变什么。
- [LoRA：少训练哪些参数，梯度又怎样流动？](notes/lora.md)
- [QLoRA：冻结的四位权重怎样传回梯度？](notes/qlora.md)

## 原始资料

以下按历史文件名列出全部资料，文件字节保持不变。文件名可能缩写，不能据此推定版本或精读状态；同主题新笔记在上方，逐篇书目校订仍需核对原文。

- [Human-level concept learning through probabilistic program induction](<papers/few-shot/Human-level%20concept%20learning%20through%20probabilistic%20program%20induction.pdf>)
- [Matching Networks for One Shot Learning](<papers/few-shot/Matching%20Networks%20for%20One%20Shot%20Learning.pdf>)
- [ACTOR-MIMIC DEEP MULTITASK AND TRANSFER REINFORCEMENT LEARNING](<papers/transfer/ACTOR-MIMIC%20DEEP%20MULTITASK%20AND%20TRANSFER%20REINFORCEMENT%20LEARNING.pdf>)
- [Deep Learning of Representations for Unsupervised and](<papers/transfer/Deep%20Learning%20of%20Representations%20for%20Unsupervised%20and.pdf>)
- [Distilling the Knowledge in a Neural Network](<papers/transfer/Distilling%20the%20Knowledge%20in%20a%20Neural%20Network.pdf>)
- [Lifelong Machine Learning Systems Beyond Learning Algorithms](<papers/transfer/Lifelong%20Machine%20Learning%20Systems%20Beyond%20Learning%20Algorithms.pdf>)
- [POLICY DISTILLATION](<papers/transfer/POLICY%20DISTILLATION.pdf>)
- [Progressive Neural Networks](<papers/transfer/Progressive%20Neural%20Networks.pdf>)

## 状态与下一步

已补知识蒸馏与策略蒸馏的目标对照。少样本分支已补 Matching Networks 的标签读出，持续学习分支已补渐进式神经网络，终身学习系统综述仍待补读。

[实验指南与实测边界](../../experiments/README.md) · [迁移对照](../../docs/archive/path-migration.md)
