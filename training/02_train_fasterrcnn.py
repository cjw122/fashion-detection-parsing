# -*- coding: utf-8 -*-
"""第 2 步：用伪框标签微调 Faster R-CNN 检测器（背景 + 6 类时尚目标）。

微调策略：
- 加载 COCO 预训练的 fasterrcnn_resnet50_fpn；
- 把 91 类检测头裁剪成 7 类（背景 + person/backpack/umbrella/handbag/tie/suitcase），
  对应类别的分类/回归权重直接复制自 COCO 预训练头，让 6 类“继承”教师的知识；
- 默认冻结 ResNet-50 + FPN 主干（BN 保持 eval），只训练 RPN 与 RoI 头，8GB 显存可跑；
- 在 2400 张训练图片的伪框标签上微调，保存 outputs/fasterrcnn_fashion.pth 与损失历史。

用法：
    python 02_train_fasterrcnn.py --epochs 2 --batch-size 2
"""

import argparse
import json
import random
import time
from collections import defaultdict

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as F

import common


def collate_fn(batch):
    return tuple(zip(*batch))


class PseudoDetDataset(Dataset):
    """读取 COCO 格式伪标签：返回 (归一化前的 [0,1] 张量图, {'boxes','labels'})。"""

    def __init__(self, ann_path, img_dir):
        with open(ann_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        by_img = {}
        for a in data["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        self.img_dir = img_dir
        self.items = []
        for im in data["images"]:
            anns = by_img.get(im["id"], [])
            if not anns:                      # 没有伪框的图片当纯背景图处理会干扰收敛，直接跳过
                continue
            boxes = [[a["bbox"][0], a["bbox"][1],
                      a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in anns]
            labels = [int(a["category_id"]) for a in anns]
            self.items.append((im["file_name"], boxes, labels))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        fname, boxes, labels = self.items[idx]
        img = Image.open(self.img_dir / fname).convert("RGB")
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
        return F.to_tensor(img), target


def build_model(unfreeze_layer4=False):
    """构建 7 类 Faster R-CNN，头权重从 COCO 预训练头对应类别复制。"""
    from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
    model = fasterrcnn_resnet50_fpn(weights=weights)
    cats = weights.meta["categories"]
    coco_ids = [cats.index(n) for n in common.FASHION_CLASSES]

    old = model.roi_heads.box_predictor
    new = FastRCNNPredictor(old.cls_score.in_features, common.NUM_DET_CLASSES)
    with torch.no_grad():
        # 背景行
        new.cls_score.weight[0].copy_(old.cls_score.weight[0])
        new.cls_score.bias[0].copy_(old.cls_score.bias[0])
        new.bbox_pred.weight[0:4].copy_(old.bbox_pred.weight[0:4])
        new.bbox_pred.bias[0:4].copy_(old.bbox_pred.bias[0:4])
        # 6 个时尚类，逐类复制
        for j, cid in enumerate(coco_ids, start=1):
            new.cls_score.weight[j].copy_(old.cls_score.weight[cid])
            new.cls_score.bias[j].copy_(old.cls_score.bias[cid])
            new.bbox_pred.weight[j * 4:(j + 1) * 4].copy_(old.bbox_pred.weight[cid * 4:(cid + 1) * 4])
            new.bbox_pred.bias[j * 4:(j + 1) * 4].copy_(old.bbox_pred.bias[cid * 4:(cid + 1) * 4])
    model.roi_heads.box_predictor = new

    # 冻结主干（ResNet 卷积层 + FPN）；可选解冻 layer4
    for p in model.backbone.parameters():
        p.requires_grad = False
    if unfreeze_layer4:
        for p in model.backbone.body.layer4.parameters():
            p.requires_grad = True
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--unfreeze-layer4", action="store_true")
    ap.add_argument("--resume", action="store_true", help="从 outputs/fasterrcnn_fashion.pth 继续训练")
    ap.add_argument("--max-iters", type=int, default=0, help="调试用：只跑前 N 个迭代")
    args = ap.parse_args()

    torch.manual_seed(42)
    random.seed(42)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = PseudoDetDataset(common.ANN_DIR / "det_train_pseudo.json", common.TRAIN_DIR)
    print(f"训练集：{len(ds)} 张（有伪框的图片）", flush=True)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                    collate_fn=collate_fn, drop_last=True)

    model = build_model(args.unfreeze_layer4).to(device)
    if args.resume:
        state = torch.load(common.OUT_DIR / "fasterrcnn_fashion.pth", map_location=device)
        model.load_state_dict(state)
        print("已加载上次保存的权重继续训练", flush=True)
    n_train = sum(p.requires_grad for p in model.parameters())
    print(f"可训练参数张量数：{n_train}，设备：{device}", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=5e-4)
    total_steps = args.epochs * len(dl)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * 0.05)

    hist_path = common.OUT_DIR / "det_train_history.json"
    history = json.load(open(hist_path, "r", encoding="utf-8")) if args.resume and hist_path.exists() else []
    step_global = history[-1]["step"] if history else 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        model.backbone.eval()                 # 冻结主干 BN 统计量不更新
        t0 = time.time()
        running = defaultdict(float)
        n = 0
        for step, (images, targets) in enumerate(dl):
            if args.max_iters and step >= args.max_iters:
                break
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            losses = sum(loss_dict.values())
            optimizer.zero_grad(set_to_none=True)
            losses.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            optimizer.step()
            scheduler.step()
            step_global += 1

            rec = {k: float(v) for k, v in loss_dict.items()}
            rec.update({"step": step_global, "epoch": epoch, "total": float(losses),
                        "lr": optimizer.param_groups[0]["lr"]})
            history.append(rec)
            for k in ("total", "loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"):
                running[k] += rec.get(k, 0.0)
            n += 1
            if step % 25 == 0 or step == len(dl) - 1:
                print(f"[det][epoch {epoch}/{args.epochs}] step {step}/{len(dl)} lr={rec['lr']:.5f} "
                      + " ".join(f"{k}={running[k] / n:.3f}" for k in
                                 ("total", "loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"))
                      + f" 用时{time.time() - t0:.0f}s", flush=True)

        torch.save(model.state_dict(), common.OUT_DIR / "fasterrcnn_fashion.pth")
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False)
        print(f"[det][epoch {epoch}] 保存权重，epoch 平均损失 "
              f"{ {k: round(running[k] / max(1, n), 3) for k in ('total', 'loss_classifier', 'loss_box_reg')} }，"
              f"用时 {time.time() - t0:.0f}s", flush=True)

    print("检测器微调完成。", flush=True)


if __name__ == "__main__":
    main()