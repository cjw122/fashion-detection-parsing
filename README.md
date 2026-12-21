# 基于预训练模型的时尚图像服装检测与解析演示系统

> 《时尚智能：理论、技术及应用》课程作业  
> 对应课程 PPT 第 3 章：3.1 服装检测 / 3.2 服装解析

输入一张时尚图片，输出**带检测框、类别置信度和 person 语义掩码的可视化图片**。
检测使用课程 PPT 中的 Faster R-CNN（ResNet50-FPN），解析使用 DeepLabV3（ResNet50），
并额外完成了“教师伪标签—学生微调”的扩展实验。

![检测与解析结果](docs/figures/demo_grid_4.png)

## 功能概览

- 输入单张图片或目录，输出带框与掩码的图片，同时保存 JSON 结果；
- 提供命令行 `demo_system.py` 与 Tkinter 桌面端 `demo_gui.py`；
- 支持两种权重模式：课程预训练权重（零样本）与自训练微调权重；
- 支持 6 类时尚相关目标：person、backpack、umbrella、handbag、tie、suitcase；
- 提供预处理、letterbox、掩码逆变换、阈值过滤、标签避让等完整后处理；
- 保留数据划分、伪标签生成、微调与评估脚本，及论文引用的全部指标与图表。

## 系统流程

![系统流程](docs/figures/system_pipeline.png)

## 与作业要求的对应

| 课程要求 | 本仓库对应内容 |
| --- | --- |
| README：项目说明、环境、安装、使用步骤、结果截图 | 本文件与 `docs/figures/` |
| 可运行 Python 代码 | `demo_system.py`、`demo_gui.py` |
| requirements.txt | `requirements.txt` |
| 若干测试图片 | `examples/`（4 张） |
| 输出结果图片 | `results/`（4 张结果 + JSON） |
| 输入一张时尚图片 → 输出带检测框和分割结果的图片 | `python demo_system.py --image ...` |
| 公开 GitHub 仓库 | 本仓库（Public） |

## 快速开始

### 1. 环境

- Windows 11 / Linux / macOS
- Python 3.10+（本实验使用 Python 3.13）
- PyTorch 2.7+、torchvision 0.22+（本实验使用 2.7.1+cu118 / 0.22.1+cu118）
- 有 NVIDIA GPU 时自动使用 CUDA；没有 GPU 也可用 CPU 运行演示，但速度会慢一些

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 运行演示

```bash
# 单张图片
python demo_system.py --image examples/b01_0002.jpg --out-dir results

# 批量处理整个 examples 目录
python demo_system.py --image examples --out-dir results

# 桌面界面
python demo_gui.py
```

首次运行会下载 COCO Faster R-CNN 与 COCO+VOC DeepLabV3 预训练权重。
输出图片位于 `results/`，默认文件名为 `<原文件名>_result.jpg`，并同时保存 JSON 摘要。

常用参数：

```bash
python demo_system.py --image examples --out-dir results \
  --weights auto --score-thr 0.5 --device cuda
```

`--weights` 可选 `auto` / `pretrained` / `finetuned`：

- `pretrained`：只用课程预训练权重，适合验证课程要求；
- `finetuned`：使用 `weights/` 下的 7 类检测头和 2 类分割头；
- `auto`（默认）：找到微调权重就用微调权重，否则自动回退到预训练权重。

### 3. 微调权重说明

微调权重约 334 MB，因体积原因未直接放入仓库。可将两个 `.pth` 放到 `weights/` 后使用，
或按 `training/README.md` 重新训练。没有微调权重时，演示流程仍可完整运行。

## 结果

论文报告的结果（600 张测试图，真值为教师伪标签）：

| 模型 | 指标 |
| --- | --- |
| Faster R-CNN（7 类） | mAP@0.5 = 0.9217；mAP@0.5:0.95 = 0.7472；P / R / F1 = 0.7434 / 0.9742 / 0.8433 |
| DeepLabV3（2 类） | person IoU = 0.8768；Dice = 0.9343；像素准确率 = 0.9718 |

**口径提醒**：训练与测试的“真值”都由教师伪标签生成，教师自身相对伪标签的 mAP / IoU 为 1.000。
因此上述数字衡量的是学生模型对教师的复现度，不等同于相对人工标注的真实精度。

更多图表见 `docs/figures/`；逐类 AP、损失曲线与样例对比见 `docs/`。

## 项目结构

```text
fashion-detection-parsing/
├─ demo_system.py        # 命令行推理、后处理与可视化
├─ demo_gui.py           # Tkinter 桌面界面
├─ requirements.txt
├─ examples/             # 4 张示例时尚图片
├─ results/              # 示例输出图片与 JSON
├─ training/             # 伪标签生成、微调、评估脚本与指标
├─ weights/              # 微调权重放置位置（权重文件不入库）
├─ docs/                 # 论文、PPT、图表、评估结果与数据元数据
├─ README.md
└─ .gitignore
```

## 限制

- 本系统的“服装解析”是 **person 级语义掩码 + 配饰检测**，不是上衣/裤子/裙子等细粒度部件解析；
  COCO/VOC 预训练权重本身不包含这些服装部件类别，细粒度解析需要 ModaNet、DeepFashion 等数据；
- 伪标签既是训练监督也是测试真值，指标仅代表复现度；
- suitcase、backpack 等小类样本少，AP 波动较大；
- 检测在密集场景中可能输出重复 person 框，精确率仍有提升空间。

## 数据与致谢

- 课程讲义：杨凯. 时尚智能：理论、技术及应用.
- 图片来自 [Pexels](https://www.pexels.com/)，遵循 Pexels License，仅用于课程实验与演示。
- 示例图片来源与 3000 张图片元数据见 `examples/README.md`、`docs/dataset.csv`。
