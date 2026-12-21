# 伪标签微调与评估

本目录保留课程作业的完整训练/评估脚本：

- `01_make_pseudo_labels.py`：用 COCO Faster R-CNN 和 COCO+VOC DeepLabV3 生成伪框、person 伪掩码；
- `02_train_fasterrcnn.py`：训练 7 类 Faster R-CNN（冻结主干，只训 RPN/RoI 头）；
- `03_train_deeplab.py`：训练 2 类 DeepLabV3；
- `04_evaluate.py`：在 600 张测试图上评估，生成指标与图表；
- `common.py`：路径、类别、数据划分与 letterbox 工具。

## 数据准备

训练使用 3000 张 Pexels 时尚图片，训练集 2400 张、测试集 600 张（随机种子 42）：

```text
data/
├─ dataset.csv        # 至少包含“文件名”和“划分”两列（train/test）
├─ train/             # 2400 张训练图片
└─ test/              # 600 张测试图片
```

完整元数据见 `../docs/dataset.csv`，示例图片见 `../examples/`。

## 训练命令

在仓库根目录执行：

```bash
python training/01_make_pseudo_labels.py
python training/02_train_fasterrcnn.py --epochs 2 --batch-size 2 --workers 2
python training/03_train_deeplab.py --epochs 3 --batch-size 4 --workers 2
python training/03_train_deeplab.py --resume --epochs 2 --epoch-offset 3 --lr 6e-5
python training/04_evaluate.py
```

训练得到的权重位于 `training/outputs/`，可复制到 `weights/` 供演示系统使用。

## 评估口径

测试集“真值”来自教师伪标签，因此指标衡量的是学生模型对教师的复现度，
不是相对人工标注的真实精度。教师对自身伪标签的 mAP / IoU 恒为 1.000。

本目录的 `metrics/` 保留了论文引用的评估结果：检测 mAP@0.5 = 0.9217、
mAP@0.5:0.95 = 0.7472；分割 person IoU = 0.8768、Dice = 0.9343。
