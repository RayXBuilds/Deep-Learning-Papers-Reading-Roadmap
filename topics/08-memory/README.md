# 外部记忆与可微计算

[全部专题](../README.md) · [首页](../../README.md) · [年份索引](../../docs/roadmaps/timeline.md)

从位置监督读到记忆网络的两跳检索，再比较端到端读取与神经图灵机的写入。

## 中文精读与阅读顺序

先读 [Bahdanau Attention](../04-language/notes/bahdanau-attention.md) 理解位置打分，再读 [Pointer Networks](notes/pointer-networks.md)，比较读取加权均值与输出行号所接收的监督。

读[原始记忆网络](notes/memory-networks.md)，检查答案正确时是否也选对了支持句。接着读[端到端记忆网络](notes/end-to-end-memory-networks.md)，追踪第一次读取怎样改变下一次查找。

再读[神经图灵机](notes/neural-turing-machines.md)，检查同样的地址权重用于写入时会怎样改变邻槽。

## 原始资料

以下按历史文件名列出全部资料，文件字节保持不变。文件名可能缩写，不能据此推定版本或精读状态；同主题新笔记在上方，逐篇书目校订仍需核对原文。

- [End-To-End Memory Networks](<papers/memory/End-To-End%20Memory%20Networks.pdf>)
- [MEMORY NETWORKS](<papers/memory/MEMORY%20NETWORKS.pdf>) · [同题精读](notes/memory-networks.md)
- [Neural Turing Machines](<papers/memory/Neural%20Turing%20Machines.pdf>)
- [Pointer Networks](<papers/memory/Pointer%20Networks.pdf>)
- [Reinforcement Learning Neural Turing Machines](<papers/memory/Reinforcement%20Learning%20Neural%20Turing%20Machines.pdf>)

## 状态与下一步

已有 4 篇精读，原始记忆网络已补支持句监督对照。Reinforcement Learning Neural Turing Machines 仍待补读。

[实验指南与实测边界](../../experiments/README.md) · [迁移对照](../../docs/archive/path-migration.md)
