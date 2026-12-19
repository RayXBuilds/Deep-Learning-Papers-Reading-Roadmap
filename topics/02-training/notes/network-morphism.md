# Network Morphism 怎样给 tanh 网络加一层，同时保留原输出？

[所属专题与原始资料](../README.md) · [馆藏 PDF](<../papers/model-components/Network%20Morphism.pdf>) · [2018 年阅读清单](../../../docs/archive/reading-list-2018.md)

Tao Wei、Changhu Wang、Yong Rui、Chang Wen Chen，*Network Morphism*。2016 年 3 月 5 日首次公开，[arXiv v2](https://arxiv.org/abs/1603.01670) 于 3 月 8 日更新。发表于同行评审会议 [ICML 2016，PMLR 48，564–572 页](https://proceedings.mlr.press/v48/wei16.html)。本文于 2026-12-19 按[会议全文](https://proceedings.mlr.press/v48/wei16.pdf)核对。[微软研究院项目页](https://www.microsoft.com/en-us/research/project/network-morphism-2/)介绍了研究范围，未核实对应论文实验的官方训练代码。

先修为矩阵乘法、逐元素激活与 [Net2Net](net2net.md)。补读这篇是为了弄清楚，为什么在两个线性层之间加一个激活函数，会让原本等价的矩阵分解产生不同预测。

## 问题

假设一个已经训练好的单元输出 $\tanh(1)\approx0.7616$。在它后面接单位矩阵，再加一次 tanh，输出变成约 0.6420。即使权重没有缩放信号，第二次激活也压低了它。能否让新层在插入的一刻传递原值，以后还可以学出非线性？

## 方法与关键推导

**先拆权重。** 忽略偏置，原层为 $y=\phi(Gx)$，输入、输出维数分别是 $n,m$。选中间宽度 $k$，寻找 $A\in\mathbb R^{k\times n}$ 和 $B\in\mathbb R^{m\times k}$，使 $BA=G$。这就是论文式 (3) 的全连接情形。由乘积的秩至多为 $k$ 可知，如果中间宽度小于 $G$ 的秩，这一步就做不到。对卷积层，式 (6) 要求经过中间通道合成的卷积核与目标核相符。算法 1 交替固定一层、求解另一层，文中另给出了受约束的算法 2。

**再处理新增的激活。** 保留输出端的 $\phi$。只在两层之间引入论文式 (9) 的参数化激活，得到

$$
\phi_a(t)=(1-a)\phi(t)+at,\qquad
y_a=\phi\bigl(B\phi_a(Ax)\bigr),\qquad 0\le a\le1.
$$

初始化取 $a=1$，于是 $\phi_1(Ax)=Ax$，继而 $y_1=\phi(BAx)=\phi(Gx)$。这里没有要求 $\phi$ 连用两次仍给出原值。继续训练时允许学习 $a$，取到 0 时中间层才完全使用原激活。

**本项目推导。** 把 $A$ 换成 $sA$、把 $B$ 换成 $B/s$，其中 $s>0$。矩阵乘积保持不变，但输出层激活前的量变成

$$
aGx+(1-a)B\,\frac{\tanh(sAx)}{s}.
$$

因此 $a=1$ 时缩放因子消失。只要中间的 tanh 开始起作用，放大输入再缩小输出就可能无法抵消。下面用同一对矩阵验证这个推论。

## 原论文证据

- [式 (8)–(11) 与图 4](https://proceedings.mlr.press/v48/wei16.pdf#page=5)区分了依赖激活幂等性的恒等插层与可学习的中间激活。等式说明的是变形完成时的函数值。
- [第 4.2 节图 8(a)(b)](https://proceedings.mlr.press/v48/wei16.pdf#page=7)在 CIFAR-10 上从准确率 78.15% 的 `cifar_111` 出发。经过 `211`、`222` 两次变形和继续训练，NetMorph 的准确率依次为 82.06%、82.43%，Net2Net 为 81.21%、81.99%。这些实验使用新增的 1×1 卷积层，比较的是两种变形方案的训练结果，无法单独估计参数 $a$ 的贡献。

## 与其他论文的关系

- **问题延续**　[Net2Net](net2net.md) 的 Net2DeeperNet 可以利用 ReLU 的幂等性。Network Morphism 把恒等条件移到新增激活上，也允许两层权重都不同于单位矩阵。
- **方法对照**　[ResNet](../../03-vision/notes/resnet.md) 的同形残差块在残差分支输出为零时，加法节点会传递输入。这里要保留的是一个已训练的映射 $\phi(Gx)$，由两个因子的乘积和中间激活共同保证。

## 可验证实验

2026-12-19 使用 CPU、Python 3.11.15 和标准库，在仓库根目录运行 `python3 experiments/network_morphism.py`。固定输入，无随机抽样，种子为空，无下载和训练。以 $\tanh(Gx)$ 为基线，设

$$
A=\begin{pmatrix}1&1\\1&-1\end{pmatrix},\quad
B=\begin{pmatrix}1&2\\2&-1\end{pmatrix},\quad
G=BA=\begin{pmatrix}3&-1\\1&3\end{pmatrix}.
$$

取 $x=(1,0)^\top$ 即可手算。此时 $Ax=(1,1)^\top$，原输出的第二维为 $\tanh(1)$。当 $a=0$ 时，新输出的第二维为 $\tanh(\tanh(s)/s)$，在 $s=1,2$ 时分别约为 0.6420 和 0.4479。若只试零向量，所有方案都会得到零，无法识别差异。

让两个输入坐标独立遍历 $-1,-0.5,0,0.5,1$，共 25 个探针。每列取所有输入和输出坐标上的最大绝对差。验收要求 $a=1$ 时三列都不超过 $10^{-12}$，另外两行每列都超过该值。脚本在舍入前判定，失败时退出码非零。

| 中间激活参数 $a$ | $s=1$ 与原层 | $s=2$ 与原层 | 两种分解之间 |
|---|---:|---:|---:|
| 1 | 0 | 0 | 0 |
| 0.5 | 0.226190 | 0.344695 | 0.118505 |
| 0 | 0.481201 | 0.720213 | 0.326506 |

[实验脚本](../../../experiments/network_morphism.py) · [原始记录与源码哈希](../../../experiments/results/network-morphism.json) · [基向量与反例测试](../../../experiments/test_network_morphism.py)

## 局限与思考

实验只验证给定全连接分解下的前向输出。三个 $a$ 值由手工指定，未运行卷积核求解、参数学习或 CIFAR-10 训练。若把 tanh 换成 ReLU，正缩放满足 $\mathrm{ReLU}(st)=s\,\mathrm{ReLU}(t)$。此时表格最后一列应该全为零，前两列是否也会清零？可用含负分量的 $Ax$ 检查这两个命题。
