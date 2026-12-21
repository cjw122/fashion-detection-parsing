# -*- coding: utf-8 -*-
"""时尚图像服装检测与解析演示系统。

输入一张时尚图片，输出带检测框和 person 分割掩码的可视化图片。
支持两种权重：
  - pretrained：课程 PPT 中的 COCO / COCO+VOC 预训练权重；
  - finetuned：本项目用“教师伪标签—学生微调”得到的 7 类检测头与 2 类分割头。

用法示例：
    python demo_system.py --image examples/b01_0002.jpg --out-dir results
    python demo_system.py --image examples --weights finetuned --out-dir results
    python demo_system.py --image examples --weights pretrained --score-thr 0.5 --device cpu
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.segmentation import (
    DeepLabV3_ResNet50_Weights,
    deeplabv3_resnet50,
)
from torchvision.transforms import functional as F

FASHION_CLASSES = ["person", "backpack", "umbrella", "handbag", "tie", "suitcase"]
NUM_DET_CLASSES = 1 + len(FASHION_CLASSES)
SEG_SIZE = 384
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

COLORS = {
    "person": (0, 200, 0),
    "backpack": (255, 140, 0),
    "umbrella": (0, 128, 255),
    "handbag": (255, 0, 200),
    "tie": (160, 32, 240),
    "suitcase": (220, 20, 60),
}
MASK_RGB = (0, 200, 255)


def letterbox_pil(img: Image.Image, size: int = SEG_SIZE) -> Image.Image:
    """等比缩放后贴到 size×size 黑色画布左上角，避免直接拉伸导致长图变形。"""
    w, h = img.size
    s = size / max(w, h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), (0, 0))
    return canvas


def mask_to_original(mask384: np.ndarray, width: int, height: int) -> np.ndarray:
    """将 384×384 letterbox 空间中的掩码裁出有效区域并缩放回原图。"""
    s = SEG_SIZE / max(width, height)
    nw, nh = max(1, int(round(width * s))), max(1, int(round(height * s)))
    m = Image.fromarray((mask384.astype(np.uint8)) * 255).crop((0, 0, nw, nh))
    return np.array(m.resize((width, height), Image.NEAREST)) > 127


def _default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _find_weights(weights_dir: str | Path | None) -> Tuple[Path, Path]:
    root = Path(__file__).resolve().parent
    candidates = []
    if weights_dir:
        candidates.append(Path(weights_dir))
    candidates.extend([root / "weights", root / "model_training" / "outputs", root / "outputs"])
    for d in candidates:
        p1 = d / "fasterrcnn_fashion.pth"
        p2 = d / "deeplabv3_person.pth"
        if p1.exists() and p2.exists():
            return p1, p2
    return root / "weights" / "fasterrcnn_fashion.pth", root / "weights" / "deeplabv3_person.pth"


def load_models(weights: str = "auto", weights_dir: str | Path | None = None,
                device: str | torch.device | None = None) -> Dict:
    """载入检测与分割模型。weights 取 auto / finetuned / pretrained。"""
    if weights not in {"auto", "finetuned", "pretrained"}:
        raise ValueError("weights 只能是 auto / finetuned / pretrained")
    dev = torch.device(device) if device else _default_device()
    det_path, seg_path = _find_weights(weights_dir)

    use_finetuned = weights == "finetuned" or (weights == "auto" and det_path.exists() and seg_path.exists())
    if weights == "finetuned" and not (det_path.exists() and seg_path.exists()):
        raise FileNotFoundError(
            f"未找到微调权重：{det_path} 和 {seg_path}。请先运行训练脚本，或改用 --weights pretrained。"
        )

    if use_finetuned:
        det = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=NUM_DET_CLASSES)
        det.load_state_dict(torch.load(det_path, map_location=dev, weights_only=True))
        seg = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=2, aux_loss=True)
        seg.load_state_dict(torch.load(seg_path, map_location=dev, weights_only=True))
        det_names = ["__background__"] + FASHION_CLASSES
        seg_person_idx = 1
        mode = "finetuned"
        if weights == "auto":
            print(f"[demo] 已加载微调权重：{det_path.parent}")
    else:
        det_weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
        det = fasterrcnn_resnet50_fpn(weights=det_weights)
        det_names = list(det_weights.meta["categories"])
        seg_weights = DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
        seg = deeplabv3_resnet50(weights=seg_weights)
        seg_person_idx = int(seg_weights.meta["categories"].index("person"))
        mode = "pretrained"

    det.to(dev).eval()
    seg.to(dev).eval()
    return {
        "det": det, "seg": seg, "device": dev, "mode": mode,
        "det_names": det_names, "seg_person_idx": seg_person_idx,
    }


@torch.inference_mode()
def infer_image(bundle: Dict, img: Image.Image, score_thr: float = 0.5) -> Tuple[List[Dict], np.ndarray]:
    """单张图片推理，返回检测列表与原图尺寸的 person 布尔掩码。"""
    device = bundle["device"]
    img = img.convert("RGB")

    x = F.to_tensor(img).to(device)
    out = bundle["det"]([x])[0]
    keep = out["scores"].cpu().numpy() >= score_thr
    boxes = out["boxes"].cpu().numpy()[keep]
    labels = out["labels"].cpu().numpy()[keep]
    scores = out["scores"].cpu().numpy()[keep]

    dets: List[Dict] = []
    for box, label, score in zip(boxes, labels, scores):
        name = bundle["det_names"][int(label)]
        if name not in FASHION_CLASSES:      # 预训练模式下只保留 6 个时尚相关类
            continue
        dets.append({
            "label": name,
            "score": round(float(score), 4),
            "box": [round(float(v), 1) for v in box],
        })

    seg_in = F.normalize(F.to_tensor(letterbox_pil(img)), MEAN, STD).unsqueeze(0).to(device)
    pred = bundle["seg"](seg_in)["out"].argmax(1)[0].cpu().numpy()
    mask = pred == bundle["seg_person_idx"]
    mask = mask_to_original(mask, img.width, img.height)
    return dets, mask


def _font(size: int = 28) -> ImageFont.FreeTypeFont:
    for p in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
              "C:/Windows/Fonts/simsun.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_result(img: Image.Image, dets: List[Dict], mask: np.ndarray,
                alpha: float = 0.35) -> Image.Image:
    """绘制半透明 person 掩码与彩色检测框。"""
    arr = np.array(img).astype(np.float32)
    col = np.array(MASK_RGB, dtype=np.float32)
    m = mask[..., None]
    arr = np.where(m, arr * (1 - alpha) + col * alpha, arr)
    vis = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(vis)
    font = _font(28)
    order = sorted(dets, key=lambda d: -(d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]))
    occupied = []
    for d in order:
        x1, y1, x2, y2 = d["box"]
        c = COLORS.get(d["label"], (255, 255, 0))
        draw.rectangle([x1, y1, x2, y2], outline=c, width=5)
        txt = f"{d['label']} {d['score']:.2f}"
        bb = draw.textbbox((0, 0), txt, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        ty = y1 - th - 8
        if ty < 4:
            ty = y1 + 4
        while any(not (x1 + tw + 10 < ox0 or x1 > ox1 or ty + th + 6 < oy0 or ty > oy1)
                  for (ox0, oy0, ox1, oy1) in occupied):
            ty -= th + 6
            if ty < 0:
                ty = 0
                break
        tx = max(0, min(x1, vis.width - tw - 10))
        draw.rectangle([tx, ty, tx + tw + 10, ty + th + 6], fill=c)
        draw.text((tx + 5, ty + 1), txt, fill=(0, 0, 0), font=font)
        occupied.append((tx, ty, tx + tw + 10, ty + th + 6))
    return vis


def run_one(bundle: Dict, image_path: str | Path, out_dir: str | Path,
            score_thr: float = 0.5, write_json: bool = True) -> Path:
    image_path = Path(image_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img = Image.open(image_path).convert("RGB")
    dets, mask = infer_image(bundle, img, score_thr=score_thr)
    vis = draw_result(img, dets, mask)
    out_path = out_dir / f"{image_path.stem}_result.jpg"
    vis.save(out_path, quality=95)
    if write_json:
        meta = {
            "image": str(image_path), "mode": bundle["mode"], "score_thr": score_thr,
            "detections": dets,
            "mask_area_ratio": round(float(mask.mean()), 4),
            "width": img.width, "height": img.height,
        }
        (out_dir / f"{image_path.stem}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return out_path


def collect_images(paths: Iterable[str | Path]) -> List[Path]:
    images: List[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            images.extend(sorted(x for x in p.iterdir() if x.suffix.lower() in IMAGE_EXTS))
        elif p.suffix.lower() in IMAGE_EXTS:
            images.append(p)
        else:
            raise ValueError(f"不支持的输入：{p}")
    return images


def main() -> None:
    ap = argparse.ArgumentParser(description="时尚图像服装检测与解析演示系统")
    ap.add_argument("--image", "-i", nargs="+", required=True, help="图片路径或目录，可传多个")
    ap.add_argument("--out-dir", "-o", default="results", help="输出目录，默认 results")
    ap.add_argument("--weights", choices=["auto", "finetuned", "pretrained"], default="auto",
                    help="auto：找到微调权重则用微调模型，否则用预训练模型")
    ap.add_argument("--weights-dir", default=None, help="微调权重所在目录")
    ap.add_argument("--score-thr", type=float, default=0.5, help="检测置信度阈值，默认 0.5")
    ap.add_argument("--device", default=None, help="cuda / cpu，默认自动选择")
    ap.add_argument("--no-json", action="store_true", help="不保存 JSON 结果")
    args = ap.parse_args()

    images = collect_images(args.image)
    if not images:
        raise SystemExit("没有找到图片")
    bundle = load_models(args.weights, args.weights_dir, args.device)
    print(f"[demo] 权重模式：{bundle['mode']}，设备：{bundle['device']}，阈值：{args.score_thr}")
    for p in images:
        out = run_one(bundle, p, args.out_dir, args.score_thr, not args.no_json)
        print(f"[demo] {p.name} -> {out}")
    print(f"[demo] 完成，共处理 {len(images)} 张，输出目录：{Path(args.out_dir).resolve()}")


if __name__ == "__main__":
    main()
