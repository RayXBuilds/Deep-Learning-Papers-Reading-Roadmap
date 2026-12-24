# 外部记忆与可微计算

[全部专题](../README.md) · [首页](../../README.md) · [年份索引](../../docs/roadmaps/timeline.md)

从位置监督读到两跳检索，再比较神经图灵机的软寻址与 RL-NTM 的离散读头。

## 中文精读与阅读顺序

先读 [Bahdanau Attention](../04-language/notes/bahdanau-attention.md) 理解位置打分，再读 [Pointer Networks](notes/pointer-networks.md)，比较读取加权均值与输出行号所接收的监督。

读[原始记忆网络](notes/memory-networks.md)，检查答案正确时是否也选对了支持句。接着读[端到端记忆网络](notes/end-to-end-memory-networks.md)，追踪第一次读取怎样改变下一次查找。

再读[神经图灵机](notes/neural-turing-machines.md)，检查同样的地址权重用于写入时会怎样改变邻槽。

最后读 [RL-NTM](notes/rl-ntm.md)，枚举四条读头路径，检查 REINFORCE 的基线可以使用哪些信息。

## 原始资料

以下按历史文件名列出全部资料，文件字节保持不变。文件名可能缩写，不能据此推定版本或精读状态；同主题新笔记在上方，逐篇书目校订仍需核对原文。

- [End-To-End Memory Networks](<papers/memory/End-To-End%20Memory%20Networks.pdf>) · [同题精读](notes/end-to-end-memory-networks.md)
- [MEMORY NETWORKS](<papers/memory/MEMORY%20NETWORKS.pdf>) · [同题精读](notes/memory-networks.md)
- [Neural Turing Machines](<papers/memory/Neural%20Turing%20Machines.pdf>) · [同题精读](notes/neural-turing-machines.md)
- [Pointer Networks](<papers/memory/Pointer%20Networks.pdf>) · [同题精读](notes/pointer-networks.md)
- [Reinforcement Learning Neural Turing Machines](<papers/memory/Reinforcement%20Learning%20Neural%20Turing%20Machines.pdf>) · [同题精读](notes/rl-ntm.md)

## 状态与下一步

5 份馆藏均已配有精读初版和机制实验。RL-NTM 只验证了离散动作梯度，控制器训练与跨长度泛化仍待验证。

[实验指南与实测边界](../../experiments/README.md) · [迁移对照](../../docs/archive/path-migration.md)
