# -*- coding: utf-8 -*-
"""公共配置与工具：路径、类别、数据划分、letterbox 预处理。"""

import csv
from pathlib import Path

from PIL import Image
from torchvision.transforms import functional as F

ROOT = Path(__file__).resolve().parent          # model_training/
DATA_DIR = ROOT.parent / "data"                 # 数据集目录（与采集脚本同级的 data/）
TRAIN_DIR = DATA_DIR / "train"                  # 2400 张训练图片
TEST_DIR = DATA_DIR / "test"                    # 600 张测试图片
CSV_PATH = DATA_DIR / "dataset.csv"
ANN_DIR = ROOT / "annotations"                  # 伪标签（COCO json / 统计）
MASK_DIR = ROOT / "masks"                       # 分割伪掩码（PNG）
OUT_DIR = ROOT / "outputs"                      # 训练权重、指标、图表
LOG_DIR = ROOT / "logs"
for _d in (ANN_DIR, MASK_DIR, OUT_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# 与 PPT 第 3 章对应的 6 个服装相关 COCO 类别（PPT 中第 7 个索引 44 实为 bottle，已剔除）
FASHION_CLASSES = ["person", "backpack", "umbrella", "handbag", "tie", "suitcase"]
NUM_DET_CLASSES = 1 + len(FASHION_CLASSES)      # 背景 + 6 类 = 7

SEG_SIZE = 384                                  # 分割网络输入尺寸（letterbox 到 384×384）
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_split():
    """读取 dataset.csv 的“划分”列，返回 {'train': [...], 'test': [...]}（seed=42 的 8:2 划分）。"""
    split = {"train": [], "test": []}
    with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            part = row.get("划分", "")
            if part in split:
                split[part].append(row["文件名"])
    return split


def split_dir(part):
    """划分名 -> 图片目录。"""
    return TRAIN_DIR if part == "train" else TEST_DIR


def letterbox_pil(img, size=SEG_SIZE):
    """等比缩放后贴到 size×size 黑色画布左上角，避免直接拉伸使长图/宽图变形。"""
    w, h = img.size
    s = size / max(w, h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), (0, 0))
    return canvas


def to_normalized_tensor(pil_img):
    """PIL RGB 图 -> ImageNet 归一化的 CHW 浮点张量。"""
    t = F.to_tensor(pil_img)
    return F.normalize(t, IMAGENET_MEAN, IMAGENET_STD)