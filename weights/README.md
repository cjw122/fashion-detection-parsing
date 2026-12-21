# 权重放置说明

仓库不直接提交约 334 MB 的微调权重。演示系统默认使用课程 PPT 中的预训练权重，
在联网环境下首次运行会自动下载；因此**只运行演示不需要本目录中的文件**。

如果需要复现论文中的微调结果，请把以下两个文件放到本目录：

| 文件 | 大小（约） | 说明 |
| --- | --- | --- |
| fasterrcnn_fashion.pth | 165.8 MB | 7 类 Faster R-CNN 微调权重 |
| deeplabv3_person.pth | 168.3 MB | 2 类 DeepLabV3 微调权重 |

获取方式：

1. 按 `training/README.md` 重新训练；
2. 或从课程提交包 `fashion_trained_models.zip` 中复制 `models/` 下的两个文件到本目录。

`demo_system.py` 的 `--weights auto` 会优先使用本目录的微调权重，否则回退到预训练权重。
