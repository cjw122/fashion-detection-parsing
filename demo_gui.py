# -*- coding: utf-8 -*-
"""时尚图像服装检测与解析演示系统的桌面界面（Tkinter）。

运行：
    python demo_gui.py
    python demo_gui.py --weights pretrained
"""

from __future__ import annotations

import argparse
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

import demo_system


class DemoApp:
    def __init__(self, root: tk.Tk, weights: str = "auto", weights_dir: str | None = None):
        self.root = root
        self.root.title("时尚图像服装检测与解析演示系统")
        self.root.geometry("1080x780")
        self.weights = weights
        self.weights_dir = weights_dir
        self.bundle = None
        self.current_result = None
        self.current_path = None
        self.current_dets = None
        self.current_mask = None

        top = ttk.Frame(root, padding=(12, 10))
        top.pack(fill="x")
        ttk.Label(top, text="权重模式：").pack(side="left")
        self.mode_var = tk.StringVar(value=weights)
        self.mode_box = ttk.Combobox(top, textvariable=self.mode_var,
                                     values=("auto", "finetuned", "pretrained"),
                                     width=12, state="readonly")
        self.mode_box.pack(side="left", padx=(0, 12))
        ttk.Label(top, text="置信度阈值：").pack(side="left")
        self.thr_var = tk.StringVar(value="0.50")
        ttk.Entry(top, textvariable=self.thr_var, width=6).pack(side="left", padx=(0, 12))
        self.btn_open = ttk.Button(top, text="选择图片并运行", command=self.open_image)
        self.btn_open.pack(side="left", padx=(0, 8))
        self.btn_save = ttk.Button(top, text="保存结果", command=self.save_result, state="disabled")
        self.btn_save.pack(side="left")

        self.status_var = tk.StringVar(value="请选择一张时尚图片。")
        ttk.Label(root, textvariable=self.status_var, padding=(12, 0)).pack(fill="x")
        self.canvas = tk.Label(root, bg="#111827")
        self.canvas.pack(fill="both", expand=True, padx=12, pady=10)

    def ensure_model(self):
        if self.bundle is None:
            self.status_var.set("正在加载模型，首次运行可能需要下载预训练权重……")
            self.root.update_idletasks()
            self.bundle = demo_system.load_models(self.mode_var.get(), self.weights_dir)

    def open_image(self):
        path = filedialog.askopenfilename(
            title="选择时尚图片",
            filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp *.webp"), ("所有文件", "*.*")],
        )
        if not path:
            return
        try:
            self.ensure_model()
            thr = float(self.thr_var.get())
            if not 0 < thr <= 1:
                raise ValueError("置信度阈值应在 0~1 之间")
            img = Image.open(path).convert("RGB")
            dets, mask = demo_system.infer_image(self.bundle, img, score_thr=thr)
            vis = demo_system.draw_result(img, dets, mask)
            self.current_result = vis
            self.current_path = Path(path)
            self.current_dets = dets
            self.current_mask = mask
            self._show(vis)
            self.btn_save.configure(state="normal")
            self.status_var.set(
                f"模型：{self.bundle['mode']}｜检测框：{len(dets)} 个｜"
                f"person 掩码占比：{mask.mean():.1%}｜{Path(path).name}"
            )
        except Exception as exc:
            messagebox.showerror("运行失败", str(exc))
            self.status_var.set(f"运行失败：{exc}")

    def _show(self, img: Image.Image):
        # 按窗口大小缩放，保持比例。
        self.root.update_idletasks()
        max_w = max(320, self.canvas.winfo_width() - 24)
        max_h = max(240, self.canvas.winfo_height() - 24)
        scale = min(max_w / img.width, max_h / img.height, 1.0)
        shown = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(shown)
        self.canvas.configure(image=self.tk_img)

    def save_result(self):
        if self.current_result is None:
            return
        default = f"{self.current_path.stem}_result.jpg" if self.current_path else "result.jpg"
        path = filedialog.asksaveasfilename(
            title="保存结果", initialfile=default,
            defaultextension=".jpg",
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")],
        )
        if not path:
            return
        if Path(path).suffix.lower() == ".png":
            self.current_result.save(path)
        else:
            self.current_result.save(path, quality=95)
        self.status_var.set(f"已保存：{path}")


def main():
    ap = argparse.ArgumentParser(description="时尚图像检测与解析桌面演示")
    ap.add_argument("--weights", choices=["auto", "finetuned", "pretrained"], default="auto")
    ap.add_argument("--weights-dir", default=None)
    args = ap.parse_args()
    root = tk.Tk()
    DemoApp(root, args.weights, args.weights_dir)
    root.mainloop()


if __name__ == "__main__":
    main()
