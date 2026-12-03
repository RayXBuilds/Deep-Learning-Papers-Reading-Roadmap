# Matching Networks：最近的样本属于 A，为什么会预测 B？

[所属专题与原始资料](../README.md) · [馆藏 PDF](../papers/few-shot/Matching%20Networks%20for%20One%20Shot%20Learning.pdf)

Oriol Vinyals、Charles Blundell、Timothy Lillicrap、Koray Kavukcuoglu、Daan Wierstra，*Matching Networks for One Shot Learning*。预印本首发于 2016-06-13，v2 更新于 2017-12-29。下文采用经同行评审的 NIPS 2016 会议版。本次未核实能重跑论文表 2 的作者训练代码。核对日期为 2026-12-03。[会议记录](https://proceedings.neurips.cc/paper/2016/hash/90e1357833654983612fb05e3ec9148c-Abstract.html) · [预印本版本记录](https://arxiv.org/abs/1606.04080)

## 问题

给分类器两种从未训练过的鸟，每种只附几张带标签的照片。遇到一张新照片，它要在这两种鸟里做选择。常规分类头的一行权重对应一个训练类别，新鸟没有对应的行。Matching Networks 把每次任务的类别来源放到一小组带标签的示例中，这组示例称为支持集。先修是余弦相似度、softmax 和[注意力的加权读取](../../04-language/notes/bahdanau-attention.md)。

## 方法与关键推导

把查询图片编码为 $f(x)$，把第 $i$ 个支持样本编码为 $g(x_i)$，令两向量的余弦为 $s_i$。在支持样本之间做 softmax 得到 $a_i=\exp(s_i)/\sum_j\exp(s_j)$。将每个样本的独热标签按 $a_i$ 加权求和，于是类别 $c$ 的概率为 $P(c)=\sum_{i:y_i=c}a_i$。当每类只有一个样本时，选最大概率类别等价于选最近样本的标签；每类有多个样本时，同类样本的权重会汇合。[会议版 §2、公式 1](https://proceedings.neurips.cc/paper_files/paper/2016/file/90e1357833654983612fb05e3ec9148c-Paper.pdf)

训练按任务采样：先抽一组训练类别，从每类取出带标签的支持样本，再用同类的其他查询样本计算负对数似然。这样训练出的编码器可以带到新类别，预测标签由当次支持集提供。论文的完整上下文嵌入（FCE）还允许同一图片随支持集改变表示：支持端用双向 LSTM 编码，查询端反复读取支持集。这一步改变用于匹配的向量；匹配之后仍按标签汇总权重。[会议版 §2.1–2.2](https://proceedings.neurips.cc/paper_files/paper/2016/file/90e1357833654983612fb05e3ec9148c-Paper.pdf)

## 原论文证据

表 2 在 miniImageNet 上固定为五选一，并只比较不微调的两行。每类给一张图时，普通余弦匹配的准确率为 41.2%，加入 FCE 后为 44.2%。每类给五张图时，相应结果是 56.2% 和 57.0%。前一对相差 3.0 个百分点，后一对相差 0.8 个百分点。这个对照衡量让嵌入依赖上下文的影响，两行都已使用按标签汇总的读出方式。[会议版表 2](https://proceedings.neurips.cc/paper_files/paper/2016/file/90e1357833654983612fb05e3ec9148c-Paper.pdf)

## 与其他论文的关系

[Pointer Networks](../../08-memory/notes/pointer-networks.md) 可以直接输出一个输入位置，Matching Networks 则把指向不同位置的概率按标签相加。只要几个位置同属一类，定位最相似的单张图片和预测最可能的类别就成了两件事。与[端到端记忆网络](../../08-memory/notes/end-to-end-memory-networks.md)作组件对照：后者读出的向量可以加进下一次查询，这里的最终一次读出直接产生标签分布。

## 可验证实验

本项目固定查询为 $(1,0)$，A 类的两个单位向量为 $(1,0)$ 和 $(-1,0)$。B 类两向量关于横轴对称，横坐标同为 $b$，纵坐标分别为正负 $\sqrt{1-b^2}$。每类样本数始终相同。最近邻基线一直选 A，因为它有一张与查询完全重合的样本。按标签相加时，A 的未归一化总权重为 $e+e^{-1}$，B 为 $2e^b$。两边共用分母，所以当 $b>\log(\cosh 1)\approx0.434$ 时，预测转为 B。

| B 类每个样本与查询的余弦 | CPU 实测 B 类概率 | 按标签汇总的预测 |
|---:|---:|---|
| 0.25 | 0.4542 | A |
| 0.50 | 0.5165 | B |
| 0.75 | 0.5784 | B |

从仓库根目录运行 `python3 experiments/matching_labels.py`。Python 3.11 标准库在 CPU 上直接计算二维余弦，复用指针实验的 softmax。输入为固定向量，无训练或随机种子。验收要求概率与手算值相差不超过 1e−12，三次预测都与阈值判断一致。另查支持样本倒序及类别改名后的概率对应关系。[脚本](../../../experiments/matching_labels.py) · [语义测试](../../../experiments/test_matching_labels.py) · [实测向量、概率与脚本哈希](../../../experiments/results/matching-labels.json)

## 局限与思考

这组三点对照只验证固定嵌入的读出。它没有训练视觉编码器，也没有复现表 2。更换支持集时，带 FCE 的模型连原有样本的分数也可能改变。要区分两种影响，可先缓存原有嵌入，加入同类支持样本后只重算读出，再允许编码器重新处理整个集合，比较两次得到的类别概率。
