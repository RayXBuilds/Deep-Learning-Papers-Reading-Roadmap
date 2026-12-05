# 全卷积视觉跟踪：画面中有两张相似的脸，该相信哪张热图？

[所属专题与原始资料](../README.md) · [馆藏 PDF](../papers/tracking/Visual%20tracking%20with%20fully%20convolutional%20networks.pdf)

Lijun Wang、Wanli Ouyang、Xiaogang Wang、Huchuan Lu，*Visual Tracking with Fully Convolutional Networks*。本文依据经同行评审的 ICCV 2015 会议版，DOI 为 10.1109/ICCV.2015.357。作者项目页提供代码入口。来源核对于 2026-12-05。[会议记录](https://openaccess.thecvf.com/content_iccv_2015/html/Wang_Visual_Tracking_With_ICCV_2015_paper.html) · [作者项目与代码](https://scott89.github.io/FCNT/)

## 问题

首帧框出一名运动员，下一帧另一名穿相似球衣的运动员进入搜索区域。深层分类特征能指出两人都像要找的目标，但跟踪器还得保持身份一致。反过来，若只有原来那个人、只是转过身，过分依赖衣服纹理也可能丢掉目标。这篇馆藏论文用两张不同深度的热图来应对这两种情况。先修为 [VGG](../../03-vision/notes/vgg.md) 的分层特征和候选框定位。

## 方法与关键推导

FCNT 在首帧按目标选择特征通道，再用高斯目标热图训练两个定位分支。GNet 使用 VGG 的 conv5-3，倾向于响应同类物体；SNet 使用 conv4-3，保留更多区分实例的局部细节。每个新帧的搜索区域以上一帧位置为中心。先对每个候选框累加 GNet 框内的热图值，取总和最大的框 $R_G$。论文的选择依据是区域总响应，单个像素的峰值不能决定胜者。[原文 §3–4、图 5](https://openaccess.thecvf.com/content_iccv_2015/papers/Wang_Visual_Tracking_With_ICCV_2015_paper.pdf)

令 $I$ 和 $O$ 分别为 GNet 在 $R_G$ 内、外的响应总和。公式 9 定义 $P_d=O/I$。当比值小于 0.2 时采用 GNet 的位置；达到或超过 0.2 时，改在 SNet 热图上按候选框总响应定位。对非负响应且 $I>0$ 的情况，本项目可推出 $O/I\ge 0.2$ 等价于 $O/(I+O)\ge 1/6$。分母用的是框内响应，因此“背景占整图的 20%”会给出不同的切换点。这个比值本身不标记响应来自另一个实例还是分散的背景纹理。[原文公式 8–9](https://openaccess.thecvf.com/content_iccv_2015/papers/Wang_Visual_Tracking_With_ICCV_2015_paper.pdf)

## 原论文证据

表 2 在 50 段序列的一次通过评测中，按中心误差 20 像素阈值报告精度。完整 FCNT 为 0.856，仅用 GNet 为 0.794，仅用 SNet 为 0.801。对照说明两种信息在这组序列上可以互补。图 6 还报告了完整模型的成功率曲线面积 0.599，它按框重叠度评价，同一中心点仍可能对应大小不同的框。上述数字都是作者的视频实验结果。[原文 §5、图 6、表 2](https://openaccess.thecvf.com/content_iccv_2015/papers/Wang_Visual_Tracking_With_ICCV_2015_paper.pdf)

## 与其他论文的关系

[C-COT](c-cot.md) 将不同网格的通道响应映射到连续坐标后合成一个评分函数。FCNT 也要利用多层特征，但两层先各自输出完整的定位热图，框外与框内的响应比再决定本帧用哪一张。阅读时可以分别标出“特征被合并”和“选择定位结果”发生在哪一步。

## 可验证实验

运行 `python3 experiments/fcnt_switch.py`。CPU、Python 3.11 标准库，直接给出两张各六格的非负热图，用三个等宽、不重叠的候选框覆盖全图，真实目标在第一框。以总是使用 GNet 为基线，同时记录 SNet 单独预测的位置。输入固定，无抽样或随机种子。误差按预测框与真实框的左端点距离计，单位为格。[脚本](../../../experiments/fcnt_switch.py) · [完整输入、实测与哈希](../../../experiments/results/fcnt-switch.json)

| 输入场景 | 框外 / 框内 | 所选分支 | GNet 单独误差 | 切换后误差 |
|---|---:|---|---:|---:|
| 单一突出目标 | 1/10 | G | 0 | 0 |
| 相邻候选框也有强响应 | 9/10 | S | 2 | 0 |
| 微弱背景恰好累积到阈值 | 2/10 | S | 0 | 2 |

最后一行的 GNet 热图是 6、4、0.5、0.5、0.5、0.5。第一框内总和 10，四个背景格各自很弱，总和却达到 2。切换依照论文规则发生，SNet 在这个反例中选错了人。验收要求三次选择依次为 G、S、S，误差精确等于表值；再把整张 GNet 热图同乘 4，选择应保持一致。实验在框内总和为零时明确报错，此时原比值无定义。[语义测试](../../../experiments/test_fcnt_switch.py)

## 局限与思考

实验隔离了分支切换，未训练 VGG、抽样尺度或复现视频基准。相同的框外总响应可以集中在第二张脸上，也可以散布在大片背景里。可在录制的视频上固定候选框和两张热图，按框外响应的集中程度分组，再统计每组中切换纠正和引入错误的帧数，检验总量比在哪些场景会误报干扰物。
