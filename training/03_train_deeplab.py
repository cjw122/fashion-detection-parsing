# -*- coding: utf-8 -*-
"""第 3 步：用 person 伪掩码微调 DeepLabV3 分割模型（背景 + person 两类）。

微调策略：
- 加载 COCO+VOC 21 类预训练的 deeplabv3_resnet50；
- 把 ASPP 后的分类卷积与辅助头改成 2 类输出（背景 / person）；
- 输入统一 letterbox 到 384×384，训练时做随机水平翻转；
- 在 2400 张训练图片的伪掩码上微调，保存 outputs/deeplabv3_person.pth 与损失历史。

用法：
    python 03_train_deeplab.py --epochs 3 --batch-size 4
"""

import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

import common


class PseudoSegDataset(Dataset):
    """返回 (归一化 CHW 图, 0/1 掩码)；训练集带随机水平翻转。"""

    def __init__(self, part="train", augment=True):
        files = common.load_split()[part]
        self.img_dir = common.split_dir(part)
        self.mask_dir = common.MASK_DIR / part
        self.files = [f for f in files if (self.mask_dir / (f.rsplit(".", 1)[0] + ".png")).exists()]
        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        img = Image.open(self.img_dir / fname).convert("RGB")
        img = common.letterbox_pil(img, common.SEG_SIZE)
        mask = Image.open(self.mask_dir / (fname.rsplit(".", 1)[0] + ".png")).convert("L")
        if self.augment and random.random() < 0.5:
            img = TF.hflip(img)
            mask = TF.hflip(mask)
        x = common.to_normalized_tensor(img)
        y = torch.from_numpy((np.array(mask) > 127).astype(np.int64))
        return x, y


def build_model():
    from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights

    model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1)
    model.classifier[4] = nn.Conv2d(256, 2, kernel_size=1)
    if model.aux_classifier is not None:
        model.aux_classifier[4] = nn.Conv2d(256, 2, kernel_size=1)
    return model


@torch.inference_mode()
def quick_eval(model, xs, ys, device):
    """在一小批测试图上快速算 person IoU，用于每个 epoch 后的监控。"""
    model.eval()
    x = torch.stack(xs).to(device)
    y = torch.stack(ys).to(device)
    out = model(x)["out"]
    pred = out.argmax(1)
    inter = ((pred == 1) & (y == 1)).sum().item()
    union = ((pred == 1) | (y == 1)).sum().item()
    return inter / max(1, union)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--epoch-offset", type=int, default=0, help="续训时用于日志/记录接着上一个轮次编号")
    ap.add_argument("--max-iters", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(42)
    random.seed(42)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = PseudoSegDataset("train", augment=True)
    eval_ds = PseudoSegDataset("test", augment=False)
    print(f"分割训练集：{len(train_ds)} 张，测试集：{len(eval_ds)} 张", flush=True)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, drop_last=True, persistent_workers=args.workers > 0)

    # 固定 100 张测试图作为每个 epoch 后的监控子集
    monitor = [eval_ds[i] for i in range(0, min(len(eval_ds), 100))]

    model = build_model().to(device)
    if args.resume:
        model.load_state_dict(torch.load(common.OUT_DIR / "deeplabv3_person.pth", map_location=device))
        print("已加载上次保存的权重继续训练", flush=True)

    # 主干用较小学习率，新分类头用主学习率
    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        (backbone_params if name.startswith("backbone") else head_params).append(p)
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr * 0.3},
        {"params": head_params, "lr": args.lr},
    ], weight_decay=1e-4)
    total_steps = args.epochs * len(train_dl)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * 0.05)
    criterion = nn.CrossEntropyLoss()

    hist_path = common.OUT_DIR / "seg_train_history.json"
    history = json.load(open(hist_path, "r", encoding="utf-8")) if args.resume and hist_path.exists() else []
    step_global = max([r["step"] for r in history if "step" in r], default=0)

    for epoch in range(1, args.epochs + 1):
        epoch_no = epoch + args.epoch_offset
        model.train()
        t0 = time.time()
        loss_sum, n = 0.0, 0
        for step, (x, y) in enumerate(train_dl):
            if args.max_iters and step >= args.max_iters:
                break
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out["out"], y)
            if out.get("aux") is not None:
                loss = loss + 0.4 * criterion(out["aux"], y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            step_global += 1
            loss_sum += float(loss)
            n += 1
            history.append({"step": step_global, "epoch": epoch_no, "loss": float(loss),
                            "lr": optimizer.param_groups[1]["lr"]})
            if step % 50 == 0 or step == len(train_dl) - 1:
                print(f"[seg][epoch {epoch_no}/{args.epochs + args.epoch_offset}] step {step}/{len(train_dl)} "
                      f"loss={loss_sum / n:.4f} lr={optimizer.param_groups[1]['lr']:.2e} "
                      f"用时{time.time() - t0:.0f}s", flush=True)

        miou = quick_eval(model, [m[0] for m in monitor], [m[1] for m in monitor], device)
        history.append({"epoch_end": epoch_no, "monitor_person_iou": round(miou, 4)})
        torch.save(model.state_dict(), common.OUT_DIR / "deeplabv3_person.pth")
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False)
        print(f"[seg][epoch {epoch_no}] 平均损失 {loss_sum / max(1, n):.4f}，"
              f"100 张测试图 person IoU={miou:.4f}，用时 {time.time() - t0:.0f}s", flush=True)

    print("分割模型微调完成。", flush=True)


if __name__ == "__main__":
    main()