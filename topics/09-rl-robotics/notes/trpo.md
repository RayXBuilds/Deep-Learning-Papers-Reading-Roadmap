# TRPO 的平均 KL 很小，为什么回报还可能下降？

[所属专题与原始资料](../README.md) · [馆藏 PDF](<../papers/reinforcement-learning/Trust%20Region%20Policy%20Optimization.pdf>) · [历史阅读清单](../../../docs/archive/reading-list-2018.md)

*Trust Region Policy Optimization*，按会议 PDF 署名顺序为 John Schulman、Sergey Levine、Philipp Moritz、Michael Jordan、Pieter Abbeel。2015 年 2 月 19 日首次公开，[arXiv v5](https://arxiv.org/abs/1502.05477) 更新于 2017 年 4 月 20 日。发表于同行评审会议 [ICML 2015，PMLR 37，1889–1897 页](https://proceedings.mlr.press/v37/schulman15.html)。2026-12-20 按[会议全文](https://proceedings.mlr.press/v37/schulman15.pdf)核对。第一作者的 [modular_rl](https://github.com/joschu/modular_rl) 提供使用 GAE 的 TRPO 实现，未核实其配置与会议论文实验逐项一致。

先修为折扣回报、动作价值与离散分布的 KL 散度。读过 [Nature DQN](nature-dqn.md) 后，可以从估计动作价值转向直接更新策略，看看旧策略收集的数据能支持多大幅度的改变。

## 问题

一条岔路过去只有千分之一的机会走到。在旧数据上，走进岔路后的决策即使变差很多，对平均指标的影响也很小。假如这次更新还把进入岔路的概率提高了十倍，旧数据会把损失低估多少？

## 方法与关键推导

会议版以最小化成本表述，下文将成本取负，统一为最大化回报。记旧策略为 $\pi$，候选策略为 $\pi'$，旧策略优势为 $A_\pi(s,a)=Q_\pi(s,a)-V_\pi(s)$。令 $\rho_\pi(s)=\sum_{t\ge0}\gamma^t P_\pi(s_t=s)$ 为未归一化的折扣访问次数，$b(s)=\sum_a\pi'(a|s)A_\pi(s,a)$ 为在该状态改用候选动作分布的平均优势。

按论文式 (2) 和 (3)，真实回报变化与代理目标变化只差一组权重。

$$
\Delta J=\sum_s\rho_{\pi'}(s)b(s),\qquad
\Delta L=\sum_s\rho_\pi(s)b(s).
$$

用旧访问次数可以复用已有轨迹。在旧策略覆盖候选动作的前提下，用旧策略抽到的动作估计 $b(s)$ 时，乘上概率比 $\pi'(a|s)/\pi(a|s)$ 即可修正该状态内的动作分布。这个比值没有修正到达该状态的概率。

**信赖域限制什么？** 记 $D_s=D_{\mathrm{KL}}(\pi(\cdot|s)\Vert\pi'(\cdot|s))$。定理 1 与式 (10) 用最坏状态的变化控制代理误差，给出形如 $\Delta J\ge\Delta L-C\max_s D_s$ 的下界。算法 1 在精确评估等假设下优化带惩罚的界。只检查 $\Delta L>0$ 并不能保证右端为正。

式 (12) 把最大 KL 作为约束，式 (13) 再改用按旧策略访问频率加权的平均 KL。局部求解时，将目标作一阶展开、KL 作二阶展开。若梯度为 $g$、KL 的 Hessian 为 $F$，则在 $\tfrac12 d^\top Fd\le\delta$ 下最大化 $g^\top d$。当 $F$ 正定且 $g$ 非零时，方向为 $F^{-1}g$。论文用共轭梯度近似求解，再沿该方向做线搜索。平均约束让采样估计更方便，也弱化了罕见状态的影响。

## 原论文证据

- [第 2–4 节，式 (2)、(3)、(10)、(12)、(13)](https://proceedings.mlr.press/v37/schulman15.pdf#page=2)分别给出访问分布替换、理论界和实用近似。论文明确将平均 KL 作为启发式近似。
- [第 8 节图 4](https://proceedings.mlr.press/v37/schulman15.pdf#page=7)展示五次运行的平均学习曲线。最大 KL 的对照只在倒立摆小车任务上可行，作者观察到两种约束效果相近。这一观察不能推出两个约束的可行集合相同。
- [表 1](https://proceedings.mlr.press/v37/schulman15.pdf#page=8)中，Breakout 上 single path 与 vine 分别得到 10.8 和 34.2，Seaquest 上分别为 1908.6 和 788.4。两种采样方法在这两个游戏上的排序相反。表注说明每项只跑一次，缺少误差统计。

## 与其他论文的关系

- **概念对照**　[Dueling Networks](dueling-networks.md) 的均值聚合按动作等权中心化。TRPO 的优势减去旧策略加权的动作价值均值，只有在旧策略下取期望才保证为零。非均匀策略下直接套用前一种中心化会改变基线。
- **方法对照**　[Policy Distillation](../../10-transfer/notes/policy-distillation.md) 让学生拟合教师给出的目标分布。TRPO 中旧策略提供采样分布和更新距离的参照，改善方向则来自优势。

## 可验证实验

**本项目构造。** 每两步一个循环。起点以概率 $p$ 进入岔路，否则走安全路，第一步奖励为零。安全路奖励为零，岔路以概率 $q$ 选中奖励为 $+1$ 的动作，否则得到 $-1$。第二步结束后一定回到起点。取 $\gamma=0.9$，旧策略 $(p,q)=(0.001,0.9)$，候选策略 $(p',q')=(0.01,0.2)$。

令 $K=\gamma/(1-\gamma^2)$。每个循环从第二步获得奖励，求几何级数得 $J=Kp(2q-1)$。只改起点时沿用岔路的旧成功率，只改岔路时沿用旧进入概率。把这两项相加就是代理变化。展开真实回报还多出一个乘积项。

$$
\Delta L=K[(p'-p)(2q-1)+2p(q'-q)],\qquad
\Delta J-\Delta L=2K(p'-p)(q'-q).
$$

安全路只有一个动作，所以其 KL 为零。按归一化的旧折扣访问次数，平均 KL 为 $(D_{\rm start}+\gamma pD_{\rm rare})/(1+\gamma)$。用自然对数计算，以下为 CPU 实测，保留六位小数。

| 候选策略 | 代理变化 | 真实回报变化 | 平均 KL | 最大 KL |
|---|---:|---:|---:|---:|
| 保持原样 | 0 | 0 | 0 | 0 |
| 只改起点 | +0.034105 | +0.034105 | 0.003546 | 0.006738 |
| 只改岔路 | −0.006632 | −0.006632 | 0.000543 | 1.145726 |
| 两处都改 | +0.027474 | −0.032211 | 0.004089 | 1.145726 |

最后一行中，岔路变差带来的损失被低估了约 0.059684。这恰好是同时改变两处策略才出现的交互项的绝对值。

2026-12-20 在仓库根目录用 Python 3.11.15 运行 `python3 experiments/trpo_occupancy.py`。仅用标准库，固定概率精确求期望，无随机抽样、数据下载或训练，种子为空。验收要求前三行两种变化相差至多 $10^{-12}$，所有行的交互项等式误差不超过该值。最后一行要求平均 KL 低于 0.01、最大 KL 高于 0.01，代理变化为正且真实变化为负。脚本在舍入前判定，失败时以非零状态退出。

[脚本](../../../experiments/trpo_occupancy.py) · [实测与源码哈希](../../../experiments/results/trpo-occupancy.json) · [200 个循环求和及方向测试](../../../experiments/test_trpo_occupancy.py)

## 局限与思考

这里手工指定候选策略，只证明平均 KL 达标且代理目标改善这两个条件合起来仍不足以保证回报上升。没有证明 TRPO 求解器会选出这一步，也未运行神经网络训练或复现 Atari 分数。若把 $p'$ 固定为 $p$，岔路上的 KL 仍可很大。此时为什么代理误差恰好消失？可从访问次数是否改变入手。
