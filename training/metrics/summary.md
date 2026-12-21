# 时尚图片数据集模型训练与评估结果

> 口径说明：数据集没有人工标注，训练与测试都以 COCO/VOC 预训练模型生成的伪标签为监督信号，
> 指标衡量的是微调后的学生模型对教师伪标签的复现度（fidelity），不是相对人工标注的真实精度。

## 1. 数据划分

- 总图片 3000 张，沿用采集阶段 seed=42 的 8:2 划分：训练集 2400 张，测试集 600 张（data/dataset.csv 的“划分”列）

## 2. 检测模型（Faster R-CNN ResNet50-FPN，COCO 预训练 → 7 类头微调）

- mAP@0.5 = **0.9217**，mAP@0.5:0.95 = **0.7472**（相对教师伪标签，教师上界为 1.000）
- score≥0.5 时：Precision=0.7434，Recall=0.9742，F1=0.8433
- 平均每张图输出框数 9.79，平均置信度 0.4468
- 推理速度 89.7 ms/张（RTX 4060 Laptop，batch=4）

| 类别 | 测试集伪标注框数 | 学生输出框数 | AP@0.5 | AP@0.5:0.95 |
| --- | --- | --- | --- | --- |
| person | 1392 | 3443 | 0.9787 | 0.8528 |
| backpack | 45 | 341 | 0.8941 | 0.7010 |
| umbrella | 48 | 302 | 0.9581 | 0.7979 |
| handbag | 187 | 1120 | 0.9390 | 0.7348 |
| tie | 60 | 529 | 0.9131 | 0.7011 |
| suitcase | 11 | 137 | 0.8470 | 0.6956 |

## 3. 分割模型（DeepLabV3 ResNet50，21 类预训练 → 背景/person 两类微调）

- pixel accuracy = **0.9718**，person IoU = **0.8768**，Dice = **0.9343**
- Precision = 0.9402，Recall = 0.9285
- 逐图 IoU 均值 0.8742 ± 0.1574（590 张含 person 的测试图）
- 推理速度 21.3 ms/张（384×384，batch=8）

## 4. 图表文件

- outputs/figures/det_loss_curves.png：检测器微调损失曲线
- outputs/figures/seg_loss_curves.png：分割模型微调损失曲线与每轮 person IoU
- outputs/figures/det_per_class_ap.png：微调后检测器各类 AP@0.5
- outputs/figures/seg_metrics.png：微调后分割指标
- outputs/figures/samples_compare.png：教师伪标签与微调学生的样例对比