# FlightLens：航拍小目标检测与推理加速

FlightLens 用于从大批无人机航拍照片中检测行人和车辆。高空视角下，一个行人在原图里可能只占十几个像素。整图缩小后容易漏检，逐张放大又会增加计算量。项目围绕这两个问题，提供高分辨率整图检测和 GPU 批量推理两条运行路径。

**[检测评测报告](https://github.com/caosiyan908-bot/FlightLens/raw/refs/heads/main/v4/FlightLens.html)**　·　**[推理性能报告](https://github.com/caosiyan908-bot/FlightLens/raw/refs/heads/main/v3/FlightLens.html)**　·　[CUDA 源码](v3/src/vision.cu)　·　[C++ 推理](v2/src/main.cpp)　·　[运行指南](#运行与复现)

## 检测与推理性能

| 任务 | 运行配置 | 实测结果 |
| --- | --- | --- |
| 航拍小目标检测 | YOLO11n · PyTorch FP16 · 1600 × 1600 | **F1 54.04%**，小目标召回率 **35.89%** |
| 批量整图初筛 | TensorRT FP16 · 640 × 640 · 双线程预取 | **313.9 张/秒**，同一引擎下为顺序读图的 **2.29 倍** |
| 单张串行推理 | TensorRT FP16 · 640 × 640 · batch 1 | 从读图到输出的延迟中位数 **6.75 ms** |
| 固定预算局部补检 | 1,610 张中选 322 张，每张加检两个区域 | 相比等预算随机抽图的期望值，少漏约 **1,847** 个目标，增加约 **817** 个误报 |

以上结果来自不同配置。检测指标按 VisDrone2019-DET test-dev 的人车两类统计。速度在 RTX 4060 Laptop 上测得，整图初筛吞吐不含局部补检、风险排序和写盘。

## 航拍小目标检测

在 1,280 张航拍图上微调 YOLO11n，将目标归为行人和车辆两类。V4 使用 1600 × 1600 的整图输入，等比例缩放并补边，经过非极大值抑制（NMS）后按类别筛选候选框。

| V4 检测模式 | 行人 / 车辆阈值 | 精确率 | 召回率 | F1 | 小目标召回率 |
| --- | --- | ---: | ---: | ---: | ---: |
| 标准 | 0.25 / 0.25 | 60.76% | **48.66%** | **54.04%** | **35.89%** |
| 低误报 | 0.56 / 0.52 | **84.73%** | 35.40% | 49.94% | 21.68% |

评测覆盖 1,610 张照片、66,826 个标注目标。同类预测框与标注框按 IoU ≥ 0.50 一对一匹配，原图标注面积小于 1,024 像素²的目标计入小目标。低误报模式的行人召回率仅为 10.06%，不适合直接清点人数。

[模型训练](v2/tools/train.py) · [整图推理](v4/tools/predict.py) · [逐图结果](v4/results/test.csv) · [评测协议与额外 795 张留出图](v4/README.md)

## 推理加速

批处理路径将模型导出为 ONNX。CPU 使用 C++ 和 ONNX Runtime，GPU 使用 CUDA 预处理和 TensorRT 引擎。两条路径共享图像解码与 C++ 后处理。

| 性能指标 | 对照配置 | 加速配置 |
| --- | --- | --- |
| 单张串行延迟中位数 | CPU · ONNX Runtime，31.65 ms | GPU · TensorRT FP16，**6.75 ms** |
| 整图初筛吞吐量 | GPU 顺序读图，136.8 张/秒 | 同一 GPU 双线程预取，**313.9 张/秒** |

- **CUDA 预处理**　将双线性采样、补边、通道重排和归一化合并到一次核函数调用中，减少中间数据读写。[查看实现](v3/src/vision.cu)
- **读图与推理并行**　两个线程预取图片，三个页锁定缓冲区轮换使用。GPU 计算当前图片时，CPU 可以准备后续输入。[查看流水线](v3/tools/pipeline.py)
- **后端一致性**　在相同的 640 输入和分类阈值下，CPU 与 GPU 的 F1 分别为 38.764% 和 38.784%。单张延迟对照同时更换了硬件和运行库，双线程预取的吞吐对照固定了 GPU 和引擎。[性能记录](v3/results/throughput.json) · [部署与测试说明](v3/README.md)

## 算力有限时，哪些照片值得再检测一次？

先对每张照片做一次整图检测，再用 ExtraTrees 根据候选框的分数、大小和分布估计错漏数量。按风险选出 20% 的照片，在每张入选照片上选两个区域放大检测，最后将结果映射回原图并去重。

在 1,610 张照片上，这套策略共调用检测器 2,254 次。相同推理次数下，风险排序的小目标召回率为 **15.58%**，随机抽图的期望值为 **12.34%**。该对照采用 CPU 参考输出。

[风险特征](v2/tools/risk.py) · [区域选择与框合并](v2/tools/scheduler.py) · [预算对照](v2/README.md)

## 运行与复现

**查看结果**　下载页首的两份 HTML 报告，用浏览器离线打开。只想核对统计结果时，在仓库根目录用 Python 3.11 执行以下命令，无需显卡和原始影像。

```bash
python -I v4/tools/check.py
python -I v3/tools/check.py
python -I v2/tools/check_report.py
```

**运行检测**　仓库不附带原始影像、模型权重或设备专用引擎。根据任务选择对应的环境配置与入口。

| 任务 | 准备工作 | 运行命令 |
| --- | --- | --- |
| 高分辨率整图检测 | [准备权重与阈值策略](v4/README.md) | `python v4/tools/review_hd.py ./photos --profile standard` |
| 批量推理与局部补检 | [构建 C++ 后端及 TensorRT 引擎](v3/README.md) | `python v3/tools/run_batch.py ./photos --backend auto --method risk --percent 20` |

检测结果可在本地页面查看，支持补框、删除误报、纠正类别和导出 JSON。[离线操作示例](v4/Demo.html)使用合成场景和预设框，仅演示结果处理。

本项目为 AI 辅助开发的研究原型，采用 [AGPL-3.0](LICENSE)。数据和模型的使用条件见 [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) 与 [Ultralytics](https://www.ultralytics.com/license)。
