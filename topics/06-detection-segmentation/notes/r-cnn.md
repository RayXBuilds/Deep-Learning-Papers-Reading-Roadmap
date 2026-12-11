# R-CNN：同一个候选框，为什么微调时是正例，训练 SVM 时却被跳过？

[所属专题与原始资料](../README.md) · [馆藏原文](<../papers/detection/Rich%20feature%20hierarchies%20for%20accurate%20object%20detection%20and%20semantic%20segmentation.pdf>)

Ross Girshick、Jeff Donahue、Trevor Darrell、Jitendra Malik，*Rich Feature Hierarchies for Accurate Object Detection and Semantic Segmentation*。2013 年 11 月首次公开，2014 年发表于同行评审会议 CVPR，以下节次和表号依会议版。先修为交并比（IoU）、线性分类器和卷积特征。本篇补齐从图像分类到区域检测的前置环节，范围为检测分支。2026-12-11 核对。[会议原文](https://www.cv-foundation.org/openaccess/content_cvpr_2014/papers/Girshick_Rich_Feature_Hierarchies_2014_CVPR_paper.pdf) · [版本记录](https://arxiv.org/abs/1311.2524) · [第一作者代码](https://github.com/rbgirshick/rcnn)

## 问题

一幅街景里可能同时出现行人和汽车。整图分类训练给网络的是图像标签，检测器却要给每个框评分。假设候选框只圈住半辆汽车：它提供了有用的汽车外观，但它的位置又不够完整。训练流水线里的哪一步应该用它？

## 方法与关键推导

图 1 中，Selective Search 先给出约两千个候选区域。每个区域分别变换为固定大小的输入，通过 CNN 得到特征向量 φ。类别 c 的线性 SVM 计算分数 w_c·φ+b_c，再按类抑制高度重叠的检测。作者还训练回归器修正框的位置。候选框已经限制了后续阶段能看到哪些对象。

卷积网络先在图像分类上预训练，再用检测数据微调。看只有一辆车的情形，设 u 为候选框与标注框交集面积除以并集面积。微调时 u≥0.5 就用汽车标签，其余用背景。之后固定区域特征训练汽车 SVM：标注框是正例，u<0.3 的候选框进入负例池，剩余候选框跳过。难负例挖掘再从负例池找出容易误判的区域。候选框能进负例池，并不意味着它一定参与最终的参数更新。

于是覆盖恰好半辆车的框可以参与微调，给共享特征提供额外的外观样本。到 SVM 阶段，它既不能作为精确定位的正例，也没有被当成背景去压低分数。只记一个“正负分界线”会丢失这个区别。[原文 §2.1–2.3](https://www.cv-foundation.org/openaccess/content_cvpr_2014/papers/Girshick_Rich_Feature_Hierarchies_2014_CVPR_paper.pdf)

## 原论文证据

§2.3 报告了直接涉及标签规则的对照：负例阈值从 0.3 改到 0.5，验证时 mAP 下降 5 个点。阈值放宽后，更多包含部分物体的框可以被用来训练背景判别。这个对照支持阈值选择会影响结果，单凭分数还不能确定是哪一类负例导致下降。表 1 回答另一个问题：VOC 2010 测试集上，R-CNN 的 mAP 为 50.2%，加入边界框回归后为 53.7%。这两行的差值衡量定位修正的贡献。[会议原文 §2.3、表 1](https://www.cv-foundation.org/openaccess/content_cvpr_2014/papers/Girshick_Rich_Feature_Hierarchies_2014_CVPR_paper.pdf)

## 与其他论文的关系

[AlexNet](../../03-vision/notes/alexnet.md) 学到的分类特征构成这条路线的起点。R-CNN 把卷积应用到各个候选裁块，框重叠时会重复处理同一片像素。沿 Fast R-CNN 的共享整图特征路线，[Faster R-CNN](faster-rcnn.md) 进一步让候选生成网络也读取整图特征。两篇都会给框打训练标签，但 Faster R-CNN 的 RPN 还要处理锚框与真框的匹配，不能直接沿用这里的 SVM 负例规则。

## 可验证实验

运行 `python3 experiments/rcnn_labels.py`。CPU、Python 3.11 标准库，穷举输入，无随机种子。构造一个 10×10 的标注框和九个与它左上角对齐、同高、宽从 1 到 9 的候选框。对任意宽度 w，交集为 10w，并集为 100，所以 u=w/10。把标注框也放入输入，共十行。固定几何输入，以微调规则为对照，只替换标签规则，逐行核对标签，并统计能提供正监督的框数。

| 宽度 | 微调标签 | 汽车 SVM 标签 |
|---|---|---|
| 1–2 | 背景 | 负例池 |
| 3–4 | 背景 | 跳过 |
| 5–9 | 汽车 | 跳过 |
| 10（标注） | 汽车 | 正例 |

实测微调有 6 个前景框，SVM 有 1 个正例、2 个负例候选和 7 个跳过项。通过条件是十行与手算完全一致，尤其是 0.3 落在跳过区，0.5 已进入微调前景区。用有理数比较端点，容忍错误数为零。[逐框实测与脚本哈希](../../../experiments/results/rcnn-labels.json) · [语义测试](../../../experiments/test_rcnn_labels.py)

## 局限与思考

十个框来自单个物体，没有模拟真实候选的分布、难负例挖掘或分类器训练。若要判断阈值放宽为何降低精度，可以固定特征、候选框和负例预算，仅改变可选负例的 IoU 区间，再按物体被截断程度统计漏检率。本次没有运行 VOC 训练或检测评测。
