# -*- coding: utf-8 -*-
"""第 1 步：用 PPT 第 3 章的预训练模型为 3000 张时尚图片自动生成伪标签。

检测伪标签：Faster R-CNN (ResNet50-FPN, COCO 预训练) 只保留 6 类时尚相关目标
           （person/backpack/umbrella/handbag/tie/suitcase，置信度 >= 0.5），
           按 COCO 格式写入 annotations/det_{split}_pseudo.json。
分割伪掩码：DeepLabV3 (ResNet50, COCO+VOC 21 类预训练) 取 argmax == person 的像素，
           在 384×384 letterbox 空间保存为 0/255 灰度 PNG（masks/{split}/xxx.png）。

用法：
    python 01_make_pseudo_labels.py              # 检测 + 分割都做
    python 01_make_pseudo_labels.py --task det   # 只做检测
    python 01_make_pseudo_labels.py --task seg   # 只做分割
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as F

import common


def make_det_labels(score_thr=0.5, batch_size=4):
    """用预训练 Faster R-CNN 生成 6 类时尚目标的伪框标注（COCO json）。"""
    from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights

    weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
    cats = weights.meta["categories"]
    name2new = {name: i + 1 for i, name in enumerate(common.FASHION_CLASSES)}
    coco2new = {old: name2new[name] for old, name in enumerate(cats) if name in name2new}
    assert len(coco2new) == len(common.FASHION_CLASSES), coco2new

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = fasterrcnn_resnet50_fpn(weights=weights).to(device).eval()
    split = common.load_split()
    categories = [
        {"id": i + 1, "name": name, "supercategory": "fashion"}
        for i, name in enumerate(common.FASHION_CLASSES)
    ]

    for part in ("train", "test"):
        files = split[part]
        img_dir = common.split_dir(part)
        images, anns = [], []
        ann_id = 1
        cls_counter = Counter()
        score_sum = {"all": 0.0, "person": 0.0}
        t0 = time.time()
        for start in range(0, len(files), batch_size):
            chunk = files[start:start + batch_size]
            tensors, infos = [], []
            for fname in chunk:
                img = Image.open(img_dir / fname).convert("RGB")
                infos.append((fname, img.width, img.height))
                tensors.append(F.to_tensor(img))
            with torch.inference_mode():
                outs = model([t.to(device) for t in tensors])
            for (fname, w, h), out in zip(infos, outs):
                img_id = len(images) + 1
                images.append({"id": img_id, "file_name": fname, "width": w, "height": h})
                boxes = out["boxes"].cpu().numpy()
                labels = out["labels"].cpu().numpy()
                scores = out["scores"].cpu().numpy()
                for b, l, s in zip(boxes, labels, scores):
                    nid = coco2new.get(int(l))
                    if nid is None or float(s) < score_thr:
                        continue
                    x1 = max(0.0, float(b[0]))
                    y1 = max(0.0, float(b[1]))
                    x2 = min(float(w), float(b[2]))
                    y2 = min(float(h), float(b[3]))
                    if x2 - x1 < 2 or y2 - y1 < 2:
                        continue
                    anns.append({
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": nid,
                        "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                        "area": round((x2 - x1) * (y2 - y1), 2),
                        "iscrowd": 0,
                        "score": round(float(s), 4),
                    })
                    ann_id += 1
                    cls_counter[int(nid)] += 1
                    score_sum["all"] += float(s)
                    if int(nid) == name2new["person"]:
                        score_sum["person"] += float(s)
            if (start // batch_size) % 25 == 0:
                el = time.time() - t0
                print(f"[det/{part}] {min(start + batch_size, len(files))}/{len(files)} 张，"
                      f"已用 {el:.0f}s（{el / max(1, start + batch_size) * 1000:.0f} ms/张），"
                      f"累计框 {len(anns)}", flush=True)

        out_path = common.ANN_DIR / f"det_{part}_pseudo.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"info": {"description": "pseudo labels from COCO-pretrained Faster R-CNN",
                                "score_thr": score_thr, "split": part},
                       "categories": categories, "images": images, "annotations": anns},
                      f, ensure_ascii=False)
        with_box = len({a["image_id"] for a in anns})
        total = len(anns)
        stats = {
            "split": part, "images": len(images), "images_with_box": with_box,
            "boxes": total, "avg_boxes_per_image": round(total / max(1, len(images)), 2),
            "score_mean": round(score_sum["all"] / max(1, total), 4),
            "per_class": {common.FASHION_CLASSES[k - 1]: v for k, v in sorted(cls_counter.items())},
        }
        with open(common.ANN_DIR / f"det_{part}_pseudo_stats.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print(f"[det/{part}] 完成：{stats}", flush=True)


def make_seg_masks(batch_size=8):
    """用预训练 DeepLabV3 生成 person 二值伪掩码（384×384 letterbox 空间）。"""
    from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights

    weights = DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
    person_idx = weights.meta["categories"].index("person")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = deeplabv3_resnet50(weights=weights).to(device).eval()
    split = common.load_split()

    for part in ("train", "test"):
        files = split[part]
        img_dir = common.split_dir(part)
        out_dir = common.MASK_DIR / part
        out_dir.mkdir(parents=True, exist_ok=True)
        with_person, ratio_sum = 0, 0.0
        t0 = time.time()
        for start in range(0, len(files), batch_size):
            chunk = files[start:start + batch_size]
            imgs = []
            for fname in chunk:
                img = Image.open(img_dir / fname).convert("RGB")
                imgs.append(common.letterbox_pil(img, common.SEG_SIZE))
            x = torch.stack([common.to_normalized_tensor(im) for im in imgs]).to(device)
            with torch.inference_mode():
                out = model(x)["out"]                # [B, 21, 384, 384]
            pred = out.argmax(1).cpu().numpy()       # [B, 384, 384]
            for fname, p in zip(chunk, pred):
                mask = (p == person_idx).astype(np.uint8) * 255
                ratio = float(mask.mean()) / 255.0
                if ratio > 0:
                    with_person += 1
                ratio_sum += ratio
                Image.fromarray(mask, mode="L").save(out_dir / (Path(fname).stem + ".png"))
            if (start // batch_size) % 40 == 0:
                el = time.time() - t0
                print(f"[seg/{part}] {min(start + batch_size, len(files))}/{len(files)} 张，"
                      f"已用 {el:.0f}s", flush=True)

        stats = {"split": part, "images": len(files), "with_person": with_person,
                 "fg_ratio_mean": round(ratio_sum / max(1, len(files)), 4), "size": common.SEG_SIZE}
        with open(common.ANN_DIR / f"seg_{part}_pseudo_stats.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print(f"[seg/{part}] 完成：{stats}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["all", "det", "seg"], default="all")
    ap.add_argument("--score-thr", type=float, default=0.5)
    args = ap.parse_args()
    if args.task in ("all", "det"):
        make_det_labels(score_thr=args.score_thr)
    if args.task in ("all", "seg"):
        make_seg_masks()


if __name__ == "__main__":
    main()