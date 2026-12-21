# -*- coding: utf-8 -*-
"""第 4 步：在 600 张测试集上评估微调后的检测器与分割模型，并生成图表与结果汇总。

口径说明（重要）：
- 3000 张图片没有人工标注，测试集“真值”是预训练教师模型生成的伪标签，
  因此本脚本的指标衡量的是“学生模型对教师伪标签的复现度（fidelity）”，
  不代表相对人工标注的真实精度；
- 教师模型对其自身伪标签的 AP / IoU 恒为 1.000，仅作为上界参考。

输出：
- outputs/metrics_det.json、outputs/metrics_seg.json、outputs/metrics_all.json
- outputs/figures/*.png（损失曲线、AP 柱状图、指标柱状图、样例对比图）
- outputs/summary.md（结果汇总表）
"""

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms import functional as F

import common

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIG_DIR = common.OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
CLASS_NAMES = common.FASHION_CLASSES


# ----------------------------------------------------------------------------
# 通用：IoU、AP 计算
# ----------------------------------------------------------------------------

def box_iou_np(a, b):
    """a:(4,) b:(M,4) xyxy -> (M,) IoU"""
    a = np.asarray(a, dtype=np.float32).reshape(1, 4)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    x1 = np.maximum(a[:, 0], b[:, 0])
    y1 = np.maximum(a[:, 1], b[:, 1])
    x2 = np.minimum(a[:, 2], b[:, 2])
    y2 = np.minimum(a[:, 3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a + area_b - inter + 1e-9)


def voc_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_class_ap(gts, dets, iou_thr):
    """gts: {img_id: (n,4)}  dets: [(score, img_id, box)] -> AP or None（该类无真值）"""
    n_gt = sum(len(v) for v in gts.values())
    if n_gt == 0:
        return None
    if not dets:
        return 0.0
    dets = sorted(dets, key=lambda d: -d[0])
    matched = {k: np.zeros(len(v), dtype=bool) for k, v in gts.items()}
    tp = np.zeros(len(dets))
    fp = np.zeros(len(dets))
    for i, (_, img_id, box) in enumerate(dets):
        g = gts.get(img_id)
        if g is None or len(g) == 0:
            fp[i] = 1
            continue
        ious = box_iou_np(box, g)
        j = int(np.argmax(ious))
        if ious[j] >= iou_thr and not matched[img_id][j]:
            tp[i] = 1
            matched[img_id][j] = True
        else:
            fp[i] = 1
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    rec = cum_tp / n_gt
    prec = cum_tp / (cum_tp + cum_fp + 1e-12)
    return voc_ap(rec, prec)


def micro_prf(gts_by_class, dets_by_class, score_thr=0.5, iou_thr=0.5):
    """按置信度阈值过滤后，统计全部类的 TP/FP/FN（匹配用贪心 IoU）。"""
    tp = fp = fn = 0
    for cname in CLASS_NAMES:
        gts = gts_by_class.get(cname, {})
        n_gt = sum(len(v) for v in gts.values())
        if n_gt == 0:
            continue
        dets = sorted([d for d in dets_by_class.get(cname, []) if d[0] >= score_thr], key=lambda d: -d[0])
        matched = {k: np.zeros(len(v), dtype=bool) for k, v in gts.items()}
        for _, img_id, box in dets:
            g = gts.get(img_id)
            if g is None or len(g) == 0:
                fp += 1
                continue
            ious = box_iou_np(box, g)
            j = int(np.argmax(ious))
            if ious[j] >= iou_thr and not matched[img_id][j]:
                matched[img_id][j] = True
                tp += 1
            else:
                fp += 1
        fn += n_gt - sum(int(m.sum()) for m in matched.values())
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = 2 * p * r / max(1e-9, p + r)
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
            "tp": int(tp), "fp": int(fp), "fn": int(fn)}


# ----------------------------------------------------------------------------
# 检测评估
# ----------------------------------------------------------------------------

def load_det_gt(part="test"):
    with open(common.ANN_DIR / f"det_{part}_pseudo.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    cats = {c["id"]: c["name"] for c in data["categories"]}
    gt = {c: defaultdict(list) for c in cats.values()}
    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        gt[cats[a["category_id"]]][a["image_id"]].append([x, y, x + w, y + h])
    gt = {c: {k: np.array(v, dtype=np.float32) for k, v in d.items()} for c, d in gt.items()}
    images = sorted(data["images"], key=lambda d: d["id"])
    return images, gt


def eval_detection(batch_size=4):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, gt = load_det_gt("test")
    model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=common.NUM_DET_CLASSES)
    model.load_state_dict(torch.load(common.OUT_DIR / "fasterrcnn_fashion.pth", map_location=device))
    model.to(device).eval()

    dets_by_class = defaultdict(list)
    infer_time = 0.0
    boxes_per_image = []
    score_sum, score_cnt = 0.0, 0
    t_all = time.time()
    for start in range(0, len(images), batch_size):
        chunk = images[start:start + batch_size]
        tensors = [F.to_tensor(Image.open(common.TEST_DIR / im["file_name"]).convert("RGB")) for im in chunk]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.inference_mode():
            outs = model([t.to(device) for t in tensors])
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_time += time.time() - t0
        for im, out in zip(chunk, outs):
            boxes = out["boxes"].cpu().numpy()
            labels = out["labels"].cpu().numpy()
            scores = out["scores"].cpu().numpy()
            keep = scores >= 0.05
            boxes_per_image.append(int(keep.sum()))
            for b, l, s in zip(boxes[keep], labels[keep], scores[keep]):
                dets_by_class[CLASS_NAMES[int(l) - 1]].append((float(s), int(im["id"]), b.tolist()))
                score_sum += float(s)
                score_cnt += 1
        if start // batch_size % 25 == 0:
            print(f"[eval-det] {min(start + batch_size, len(images))}/{len(images)} 张", flush=True)

    iou_ths = np.arange(0.5, 1.0, 0.05)
    per_class = {}
    aps50 = []
    aps_all = []
    for cname in CLASS_NAMES:
        n_gt = sum(len(v) for v in gt[cname].values())
        dets = dets_by_class.get(cname, [])
        ap_list = [compute_class_ap(gt[cname], dets, float(t)) for t in iou_ths]
        if ap_list[0] is None:                   # 测试集该类别无真值框，不参与 mAP 平均
            per_class[cname] = {"gt_boxes": 0, "det_boxes": len(dets), "ap50": None, "ap5095": None}
            continue
        ap50 = ap_list[0]
        ap5095 = float(np.mean(ap_list))
        aps50.append(ap50)
        aps_all.append(ap5095)
        per_class[cname] = {
            "gt_boxes": int(n_gt), "det_boxes": int(len(dets)),
            "ap50": round(float(ap50), 4), "ap75": round(float(ap_list[5]), 4),
            "ap5095": round(ap5095, 4),
        }

    prf = micro_prf(gt, dets_by_class, score_thr=0.5, iou_thr=0.5)
    metrics = {
        "model": "fasterrcnn_resnet50_fpn（COCO 预训练 → 6 类时尚头微调）",
        "test_images": len(images),
        "mAP@0.5": round(float(np.mean(aps50)), 4),
        "mAP@0.5:0.95": round(float(np.mean(aps_all)), 4),
        "prf@score0.5": prf,
        "per_class": per_class,
        "avg_dets_per_image(score>=0.05)": round(float(np.mean(boxes_per_image)), 2),
        "mean_score(score>=0.05)": round(score_sum / max(1, score_cnt), 4),
        "inference_ms_per_image(batch4,GPU)": round(infer_time / len(images) * 1000, 1),
        "eval_wall_seconds": round(time.time() - t_all, 1),
        "note": "真值为教师模型伪标签；教师自身的 mAP 恒为 1.000（上界参考）",
    }
    with open(common.OUT_DIR / "metrics_det.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("[eval-det] 结果：", json.dumps({k: v for k, v in metrics.items() if k != "per_class"}, ensure_ascii=False), flush=True)
    print("[eval-det] 各类：", json.dumps(per_class, ensure_ascii=False), flush=True)
    return metrics, dets_by_class


# ----------------------------------------------------------------------------
# 分割评估
# ----------------------------------------------------------------------------

def eval_segmentation(batch_size=8):
    from torchvision.models.segmentation import deeplabv3_resnet50

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=2, aux_loss=True)
    model.load_state_dict(torch.load(common.OUT_DIR / "deeplabv3_person.pth", map_location=device))
    model.to(device).eval()

    files = common.load_split()["test"]
    inter = union = tp = fp = fn = correct = total = 0
    per_img_iou = []
    infer_time = 0.0
    for start in range(0, len(files), batch_size):
        chunk = files[start:start + batch_size]
        xs = []
        for fname in chunk:
            img = Image.open(common.TEST_DIR / fname).convert("RGB")
            xs.append(common.to_normalized_tensor(common.letterbox_pil(img, common.SEG_SIZE)))
        x = torch.stack(xs).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.inference_mode():
            out = model(x)["out"]
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_time += time.time() - t0
        pred = out.argmax(1).cpu().numpy().astype(np.uint8)
        for fname, p in zip(chunk, pred):
            gt = (np.array(Image.open(common.MASK_DIR / "test" / (fname.rsplit(".", 1)[0] + ".png")).convert("L")) > 127)
            pm = p == 1
            i_ = int(np.logical_and(pm, gt).sum())
            u_ = int(np.logical_or(pm, gt).sum())
            inter += i_
            union += u_
            tp += i_
            fp += int(np.logical_and(pm, ~gt).sum())
            fn += int(np.logical_and(~pm, gt).sum())
            correct += int((p == gt).sum())
            total += gt.size
            if gt.any():
                per_img_iou.append(i_ / max(1, u_))
        if start // batch_size % 25 == 0:
            print(f"[eval-seg] {min(start + batch_size, len(files))}/{len(files)} 张", flush=True)

    pixel_acc = correct / total
    iou = inter / max(1, union)
    dice = 2 * inter / max(1, 2 * inter + fp + fn)
    metrics = {
        "model": "deeplabv3_resnet50（COCO+VOC 21 类预训练 → 背景/person 两类微调）",
        "test_images": len(files),
        "input_size": [common.SEG_SIZE, common.SEG_SIZE],
        "pixel_accuracy": round(float(pixel_acc), 4),
        "person_iou": round(float(iou), 4),
        "person_dice": round(float(dice), 4),
        "person_precision": round(tp / max(1, tp + fp), 4),
        "person_recall": round(tp / max(1, tp + fn), 4),
        "images_with_person_gt": len(per_img_iou),
        "per_image_iou_mean": round(float(np.mean(per_img_iou)), 4) if per_img_iou else None,
        "per_image_iou_std": round(float(np.std(per_img_iou)), 4) if per_img_iou else None,
        "inference_ms_per_image(batch8,GPU)": round(infer_time / len(files) * 1000, 1),
        "note": "真值为教师模型伪掩码；教师自身 IoU 恒为 1.000（上界参考）",
    }
    with open(common.OUT_DIR / "metrics_seg.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("[eval-seg] 结果：", json.dumps(metrics, ensure_ascii=False), flush=True)
    return metrics


# ----------------------------------------------------------------------------
# 图表
# ----------------------------------------------------------------------------

def _rolling(x, k):
    x = np.asarray(x, dtype=np.float64)
    if len(x) < k:
        return x
    c = np.convolve(x, np.ones(k) / k, mode="same")
    return c


def plot_training_curves():
    # 检测
    hp = common.OUT_DIR / "det_train_history.json"
    if hp.exists():
        h = json.load(open(hp, "r", encoding="utf-8"))
        steps = [r["step"] for r in h]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
        ax[0].plot(steps, _rolling([r["total"] for r in h], 30), label="total", color="#d62728")
        for k, c in (("loss_classifier", "#1f77b4"), ("loss_box_reg", "#2ca02c")):
            ax[0].plot(steps, _rolling([r.get(k, 0) for r in h], 30), label=k, color=c)
        ax[0].set_title("Faster R-CNN 微调损失")
        ax[0].set_xlabel("迭代步数")
        ax[0].set_ylabel("损失")
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.3)
        ax[1].plot(steps, _rolling([r.get("loss_objectness", 0) for r in h], 30), label="loss_objectness", color="#9467bd")
        ax[1].plot(steps, _rolling([r.get("loss_rpn_box_reg", 0) for r in h], 30), label="loss_rpn_box_reg", color="#ff7f0e")
        ax[1].set_title("RPN 损失分量")
        ax[1].set_xlabel("迭代步数")
        ax[1].legend(fontsize=8)
        ax[1].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "det_loss_curves.png", dpi=150)
        plt.close(fig)

    # 分割
    hp = common.OUT_DIR / "seg_train_history.json"
    if hp.exists():
        h = json.load(open(hp, "r", encoding="utf-8"))
        it = [r for r in h if "loss" in r]
        ep = [r for r in h if "epoch_end" in r]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
        ax[0].plot([r["step"] for r in it], _rolling([r["loss"] for r in it], 20), color="#1f77b4")
        ax[0].set_title("DeepLabV3 微调损失")
        ax[0].set_xlabel("迭代步数")
        ax[0].set_ylabel("交叉熵损失")
        ax[0].grid(alpha=0.3)
        if ep:
            ax[1].plot([r["epoch_end"] for r in ep], [r["monitor_person_iou"] for r in ep],
                       marker="o", color="#d62728")
            ax[1].set_title("每轮结束：100 张测试图 person IoU")
            ax[1].set_xlabel("epoch")
            ax[1].set_ylabel("IoU")
            ax[1].grid(alpha=0.3)
            ax[1].set_ylim(0, 1)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "seg_loss_curves.png", dpi=150)
        plt.close(fig)


def plot_metrics(det_metrics, seg_metrics):
    # 各类 AP@0.5
    pc = det_metrics["per_class"]
    names = [c for c in CLASS_NAMES if pc[c]["ap50"] is not None]
    vals = [pc[c]["ap50"] for c in names]
    counts = [pc[c]["gt_boxes"] for c in names]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    bars = ax.bar(names, vals, color="#4c72b0")
    for b, v, n in zip(bars, vals, counts):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}\n(n={n})", ha="center", va="bottom", fontsize=9)
    ax.axhline(1.0, ls="--", color="gray", lw=1)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("AP@0.5（相对教师伪标签）")
    ax.set_title("微调后 Faster R-CNN 各类 AP@0.5")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "det_per_class_ap.png", dpi=150)
    plt.close(fig)

    # 分割指标
    keys = ["pixel_accuracy", "person_iou", "person_dice", "person_precision", "person_recall"]
    labels = ["像素准确率", "person IoU", "Dice", "Precision", "Recall"]
    vals = [seg_metrics[k] for k in keys]
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    bars = ax.bar(labels, vals, color="#55a868")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_title("微调后 DeepLabV3 分割指标（600 张测试图，相对教师伪掩码）")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "seg_metrics.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 样例可视化：教师伪标签 vs 微调学生输出
# ----------------------------------------------------------------------------

COLORS = {"person": (0, 200, 0), "backpack": (255, 140, 0), "umbrella": (0, 128, 255),
          "handbag": (255, 0, 200), "tie": (160, 32, 240), "suitcase": (220, 20, 60)}
MASK_RGB = (0, 200, 255)


def _font(size=22):
    for p in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _overlay_mask(pil_img, mask_bool, color=MASK_RGB, alpha=0.35):
    arr = np.array(pil_img).astype(np.float32)
    col = np.array(color, dtype=np.float32)
    m = mask_bool[..., None]
    arr = np.where(m, arr * (1 - alpha) + col * alpha, arr)
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


def _draw_boxes(pil_img, boxes, labels, scores=None, width=4):
    draw = ImageDraw.Draw(pil_img)
    font = _font(20)
    for i, (b, l) in enumerate(zip(boxes, labels)):
        c = COLORS.get(l, (255, 255, 0))
        draw.rectangle([b[0], b[1], b[2], b[3]], outline=c, width=width)
        txt = l if scores is None else f"{l} {scores[i]:.2f}"
        tw = draw.textlength(txt, font=font)
        ty = max(0, b[1] - 26)
        draw.rectangle([b[0], ty, b[0] + tw + 8, ty + 26], fill=c)
        draw.text((b[0] + 4, ty + 1), txt, fill=(0, 0, 0), font=font)
    return pil_img


def _letterbox_mask_to_orig(mask384, w, h):
    """把 384×384 letterbox 掩码裁出有效区域并缩放回原图尺寸。"""
    s = common.SEG_SIZE / max(w, h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    m = Image.fromarray((mask384.astype(np.uint8)) * 255).crop((0, 0, nw, nh)).resize((w, h), Image.NEAREST)
    return np.array(m) > 127


def make_samples(n=6):
    """挑选含配饰的测试图，生成 教师伪标签 | 微调学生 的对比图。"""
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.models.segmentation import deeplabv3_resnet50

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, gt = load_det_gt("test")
    det_model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=common.NUM_DET_CLASSES)
    det_model.load_state_dict(torch.load(common.OUT_DIR / "fasterrcnn_fashion.pth", map_location=device))
    det_model.to(device).eval()
    seg_model = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=2, aux_loss=True)
    seg_model.load_state_dict(torch.load(common.OUT_DIR / "deeplabv3_person.pth", map_location=device))
    seg_model.to(device).eval()

    # 优先挑含配饰类（handbag/backpack/tie/suitcase）且含 person 的图
    cand = []
    for im in images:
        iid = im["id"]
        names = [c for c in CLASS_NAMES if iid in gt[c]]
        if "person" in names and len(names) >= 2:
            cand.append(im)
    if len(cand) < n:
        cand = images[:n]
    step = max(1, len(cand) // n)
    picked = [cand[i * step] for i in range(min(n, len(cand)))]

    panels = []
    for k, im in enumerate(picked, 1):
        fname = im["file_name"]
        img = Image.open(common.TEST_DIR / fname).convert("RGB")
        w, h = img.size

        # 教师侧（伪标签）
        t_img = img.copy()
        t_boxes = [b for c in CLASS_NAMES for b in gt[c].get(im["id"], [])]
        t_labels = [c for c in CLASS_NAMES for _ in gt[c].get(im["id"], [])]
        _draw_boxes(t_img, t_boxes, t_labels)
        t_mask = np.array(Image.open(common.MASK_DIR / "test" / (fname.rsplit(".", 1)[0] + ".png")).convert("L")) > 127
        t_img = _overlay_mask(t_img, _letterbox_mask_to_orig(t_mask, w, h))

        # 学生侧
        x = F.to_tensor(img)
        with torch.inference_mode():
            out = det_model([x.to(device)])[0]
            lx = common.to_normalized_tensor(common.letterbox_pil(img, common.SEG_SIZE)).unsqueeze(0).to(device)
            pmask = seg_model(lx)["out"].argmax(1)[0].cpu().numpy() == 1
        sel = out["scores"].cpu().numpy() >= 0.5
        s_boxes = out["boxes"].cpu().numpy()[sel]
        s_labels = [CLASS_NAMES[int(l) - 1] for l in out["labels"].cpu().numpy()[sel]]
        s_scores = out["scores"].cpu().numpy()[sel]
        s_img = img.copy()
        _draw_boxes(s_img, s_boxes, s_labels, s_scores)
        s_img = _overlay_mask(s_img, _letterbox_mask_to_orig(pmask, w, h))

        # 缩放到高 640 后并排拼接
        def _fit(im_):
            sc = 640 / im_.height
            return im_.resize((int(im_.width * sc), 640))

        a, b = _fit(t_img), _fit(s_img)
        canvas = Image.new("RGB", (a.width + b.width + 12, 640 + 44), (255, 255, 255))
        canvas.paste(a, (0, 44))
        canvas.paste(b, (a.width + 12, 44))
        d = ImageDraw.Draw(canvas)
        f = _font(24)
        d.text((8, 8), f"教师伪标签：{fname}", fill=(0, 0, 0), font=f)
        d.text((a.width + 20, 8), "微调后学生模型（score≥0.5）", fill=(200, 0, 0), font=f)
        out_path = FIG_DIR / f"sample_{k:02d}.png"
        canvas.save(out_path)
        panels.append(str(out_path))
        print(f"[samples] 保存 {out_path.name}", flush=True)

    # 拼成 2 列缩略总图
    if panels:
        ims = [Image.open(p) for p in panels]
        wmax = max(im_.width for im_ in ims)
        hmax = max(im_.height for im_ in ims)
        cols = 2
        rows = (len(ims) + 1) // 2
        sheet = Image.new("RGB", (cols * wmax + 10, rows * hmax + 10), (255, 255, 255))
        for i, im_ in enumerate(ims):
            r, c = divmod(i, cols)
            sheet.paste(im_, (c * (wmax + 10), r * (hmax + 10)))
        sheet = sheet.resize((sheet.width // 2, sheet.height // 2))
        sheet.save(FIG_DIR / "samples_compare.png")
        print("[samples] 总图 samples_compare.png", flush=True)


# ----------------------------------------------------------------------------
# 汇总 markdown
# ----------------------------------------------------------------------------

def write_summary(det, seg):
    pc = det["per_class"]
    rows = []
    for c in CLASS_NAMES:
        if pc[c]["ap50"] is None:
            rows.append(f"| {c} | {pc[c]['gt_boxes']} | {pc[c]['det_boxes']} | - | - |")
        else:
            rows.append(f"| {c} | {pc[c]['gt_boxes']} | {pc[c]['det_boxes']} | {pc[c]['ap50']:.4f} | {pc[c]['ap5095']:.4f} |")
    prf = det["prf@score0.5"]
    lines = [
        "# 时尚图片数据集模型训练与评估结果",
        "",
        "> 口径说明：数据集没有人工标注，训练与测试都以 COCO/VOC 预训练模型生成的伪标签为监督信号，",
        "> 指标衡量的是微调后的学生模型对教师伪标签的复现度（fidelity），不是相对人工标注的真实精度。",
        "",
        "## 1. 数据划分",
        "",
        "- 总图片 3000 张，沿用采集阶段 seed=42 的 8:2 划分：训练集 2400 张，测试集 600 张（data/dataset.csv 的“划分”列）",
        "",
        "## 2. 检测模型（Faster R-CNN ResNet50-FPN，COCO 预训练 → 7 类头微调）",
        "",
        f"- mAP@0.5 = **{det['mAP@0.5']}**，mAP@0.5:0.95 = **{det['mAP@0.5:0.95']}**（相对教师伪标签，教师上界为 1.000）",
        f"- score≥0.5 时：Precision={prf['precision']}，Recall={prf['recall']}，F1={prf['f1']}",
        f"- 平均每张图输出框数 {det['avg_dets_per_image(score>=0.05)']}，平均置信度 {det['mean_score(score>=0.05)']}",
        f"- 推理速度 {det['inference_ms_per_image(batch4,GPU)']} ms/张（RTX 4060 Laptop，batch=4）",
        "",
        "| 类别 | 测试集伪标注框数 | 学生输出框数 | AP@0.5 | AP@0.5:0.95 |",
        "| --- | --- | --- | --- | --- |",
        *rows,
        "",
        "## 3. 分割模型（DeepLabV3 ResNet50，21 类预训练 → 背景/person 两类微调）",
        "",
        f"- pixel accuracy = **{seg['pixel_accuracy']}**，person IoU = **{seg['person_iou']}**，Dice = **{seg['person_dice']}**",
        f"- Precision = {seg['person_precision']}，Recall = {seg['person_recall']}",
        f"- 逐图 IoU 均值 {seg['per_image_iou_mean']} ± {seg['per_image_iou_std']}（{seg['images_with_person_gt']} 张含 person 的测试图）",
        f"- 推理速度 {seg['inference_ms_per_image(batch8,GPU)']} ms/张（384×384，batch=8）",
        "",
        "## 4. 图表文件",
        "",
        "- outputs/figures/det_loss_curves.png：检测器微调损失曲线",
        "- outputs/figures/seg_loss_curves.png：分割模型微调损失曲线与每轮 person IoU",
        "- outputs/figures/det_per_class_ap.png：微调后检测器各类 AP@0.5",
        "- outputs/figures/seg_metrics.png：微调后分割指标",
        "- outputs/figures/samples_compare.png：教师伪标签与微调学生的样例对比",
    ]
    (common.OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("[summary] 已写入 outputs/summary.md", flush=True)


def main():
    det_metrics, _ = eval_detection()
    seg_metrics = eval_segmentation()
    with open(common.OUT_DIR / "metrics_all.json", "w", encoding="utf-8") as f:
        json.dump({"detection": det_metrics, "segmentation": seg_metrics}, f, ensure_ascii=False, indent=2)
    plot_training_curves()
    plot_metrics(det_metrics, seg_metrics)
    make_samples()
    write_summary(det_metrics, seg_metrics)
    print("评估完成。", flush=True)


if __name__ == "__main__":
    main()