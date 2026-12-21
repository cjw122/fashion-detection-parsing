# 结果文件说明

`*_result.jpg` 与同名 JSON 为 `demo_system.py` 在 4 张示例图片上的输出，
使用微调权重（`--weights finetuned`）生成，检测阈值 0.5。

在仓库根目录执行以下命令可重新生成：

```bash
python demo_system.py --image examples --out-dir results --weights pretrained
```

将两个微调权重放入 `weights/` 后，可改为：

```bash
python demo_system.py --image examples --out-dir results --weights finetuned
```

注意：不使用微调权重时，`auto` 会回退到课程 PPT 中的预训练教师权重，输出位置和掩码会略有差异。
