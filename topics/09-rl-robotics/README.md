# 强化学习与机器人

[全部专题](../README.md) · [首页](../../README.md) · [年份索引](../../docs/roadmaps/timeline.md)

从 DQN 的价值估计读到 TRPO 的策略更新和 A3C 的多步优势，再对照 DDPG 与 NAF 的连续动作选择，进入抓取、导航及仿真迁移。

## 中文精读与阅读顺序

先读 [Playing Atari](notes/playing-atari.md)，用奖励裁剪的反例理解动作价值，接着读 [Nature DQN](notes/nature-dqn.md)，手算同一转移的标签何时改变，再读 [Dueling Networks](notes/dueling-networks.md)。先手算只更新一个动作后整行估值的变化，再看图 3 的策略评估对照。

接着读 [TRPO](notes/trpo.md)，对照平均 KL 和最大 KL，检查策略改变后哪些状态会更常出现。再读 [A3C](notes/a3c.md)，手算同一段奖励在任务终止和采样达到步数上限时的优势。沿连续动作分支读 [DDPG](notes/ddpg.md)，检查价值网络在动作方向的斜率。再读 [NAF](notes/naf.md)，比较峰心可行和越界时的最优动作。随后可读迁移专题的 [Policy Distillation](../10-transfer/notes/policy-distillation.md)，将动作价值转成学生的监督目标。

## 原始资料

以下按历史文件名列出全部资料，文件字节保持不变。文件名可能缩写，不能据此推定版本或精读状态；同主题新笔记在上方，逐篇书目校订仍需核对原文。

- [Asynchronous Methods for Deep Reinforcement Learning](<papers/reinforcement-learning/Asynchronous%20Methods%20for%20Deep%20Reinforcement%20Learning.pdf>) · [同题精读](notes/a3c.md)
- [CONTINUOUS CONTROL WITH DEEP REINFORCEMENT](<papers/reinforcement-learning/CONTINUOUS%20CONTROL%20WITH%20DEEP%20REINFORCEMENT.pdf>) · [同题精读](notes/ddpg.md)
- [Continuous Deep Q-Learning with Model-based Acceleration](<papers/reinforcement-learning/Continuous%20Deep%20Q-Learning%20with%20Model-based%20Acceleration.pdf>) · [同题精读](notes/naf.md)
- [DeepMindNature14236Paper](<papers/reinforcement-learning/DeepMindNature14236Paper.pdf>)
- [Dueling Network Architectures for Deep Reinforcement Learning](<papers/reinforcement-learning/Dueling%20Network%20Architectures%20for%20Deep%20Reinforcement%20Learning.pdf>)
- [Mastering the game of Go with deep](<papers/reinforcement-learning/Mastering%20the%20game%20of%20Go%20with%20deep.pdf>)
- [Playing Atari with Deep Reinforcement Learning](<papers/reinforcement-learning/Playing%20Atari%20with%20Deep%20Reinforcement%20Learning.pdf>)
- [Trust Region Policy Optimization](<papers/reinforcement-learning/Trust%20Region%20Policy%20Optimization.pdf>) · [同题精读](notes/trpo.md)
- [Collective Robot Reinforcement Learning with Distributed Asynchronous Guided Policy Search](<papers/robotics/Collective%20Robot%20Reinforcement%20Learning%20with%20Distributed%20Asynchronous%20Guided%20Policy%20Search.pdf>)
- [Deep Reinforcement Learning for Robotic Manipulation with Asynchronous Off-Policy Updates](<papers/robotics/Deep%20Reinforcement%20Learning%20for%20Robotic%20Manipulation%20with%20Asynchronous%20Off-Policy%20Updates.pdf>)
- [End-to-End Training of Deep Visuomotor Policies](<papers/robotics/End-to-End%20Training%20of%20Deep%20Visuomotor%20Policies.pdf>)
- [Evolving Large-Scale Neural Networks for Vision-Based Reinforcement Learning](<papers/robotics/Evolving%20Large-Scale%20Neural%20Networks%20for%20Vision-Based%20Reinforcement%20Learning.pdf>)
- [LEARNING TO NAVIGATE IN COMPLEX ENVIRONMENTS](<papers/robotics/LEARNING%20TO%20NAVIGATE%20IN%20COMPLEX%20ENVIRONMENTS.pdf>)
- [Learning Hand-Eye Coordination for Robotic Grasping with Deep Learning and Large-Scale Data Collection](<papers/robotics/Learning%20Hand-Eye%20Coordination%20for%20Robotic%20Grasping%20with%20Deep%20Learning%20and%20Large-Scale%20Data%20Collection.pdf>)
- [Sim-to-Real Robot Learning from Pixels with Progressive Nets](<papers/robotics/Sim-to-Real%20Robot%20Learning%20from%20Pixels%20with%20Progressive%20Nets.pdf>)
- [Supersizing Self-supervision Learning to Grasp from 50K Tries and 700 Robot Hours](<papers/robotics/Supersizing%20Self-supervision%20Learning%20to%20Grasp%20from%2050K%20Tries%20and%20700%20Robot%20Hours.pdf>)
- [Target-driven Visual Navigation in Indoor Scenes using Deep Reinforcement Learning](<papers/robotics/Target-driven%20Visual%20Navigation%20in%20Indoor%20Scenes%20using%20Deep%20Reinforcement%20Learning.pdf>)

## 状态与下一步

已补 Dueling Networks 的精读与输出头验证。2013 年 Playing Atari 已补奖励裁剪对照。2015 年 Nature DQN 已补目标网络更新周期对照。TRPO 已补代理目标与真实回报的对照。A3C 已验证单线程内的多步目标和局部策略梯度，未复现异步训练。DDPG 已补确定性策略的局部梯度对照。NAF 已验证动作限幅反例，动力学模型加速尚未复现。机器人抓取和导航仍待精读。

[实验指南与实测边界](../../experiments/README.md) · [迁移对照](../../docs/archive/path-migration.md)
