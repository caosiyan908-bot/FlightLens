# v4 · 整图尺度与复核阈值

[首页结果](../README.md) · [验证记录](results/policy.json) · [逐图 test-dev](results/test.csv) · [逐图留出](results/reserve.csv) · [计时](results/timing.json)

## 实验先后顺序

1. 从官方 train 中按 [固定清单](../v2/train_ids.txt)选 1,280 张图，用 YOLO11n 预训练权重微调两个类别，沿用 v2 的最佳检查点。在 v4 实验中没有再次训练。检查点 SHA-256 见验证记录。
2. 在 val 全部 548 张上比较四个尺寸。方形输入、等比缩放填充、无测试时增强，NMS IoU 0.50，候选置信度下限 0.05，单图至多保留 1,000 个候选。行人和车辆均取 ≥ 0.25，以汇总 F1 选优，同分优先小尺寸。
3. 在胜出的尺寸上，逐类扫描 0.05 至 0.95，步长 0.01。要求该类在验证集上至少命中 200 个目标且精确率 ≥ 92%，先取命中数最高的阈值，再按精确率和阈值破同分。得出人 0.56、车 0.52。92% 是验证约束，test-dev 总精确率实际为 84.73%，需在新场景重新标定。
4. 固定策略后计算 test-dev 全部 1,610 张和[额外 795 张](../v3/results/reserve.json)。后者来自 train 中没参加训练的 26 组便利样本。同一数据源，两个集合均在旧实验中用过。检测运行时只读图，评测脚本才读取标注。图像摘要用于核查完全相同的文件，不能排除相似画面。
5. 使用同一组已解码的 128 张 test-dev 图像，每批 4 张，两档交替运行六轮，每轮预热三批，GPU 同步计时。包含缩放、网络、NMS 和结果回传，未计 JPEG 解码与页面生成。公开的 runs.seconds 还混入读盘、哈希和缓存写入，不能用它推算纯推理速度。每图均摊耗时也不等于单张交互延迟。

## 指标如何算

[匹配代码](../v2/tools/matching.py) 将标签 1、2 合并为人，4、5、6、9 合并为车。有效的其他常规类别不计入目标数。按分数从高到低，同类框和未匹配标注最大 IoU ≥ 0.50 记为命中。未命中且与无效区域或类别 0、11 区域相交面积达到预测框一半时忽略。其余未匹配框计误报。没有任何检出框的照片也进入分母。

先跨图片求和，再计算精确率 TP/(TP+FP)、召回率 TP/GT、F1 = 2TP/(GT+TP+FP)。小目标召回率按原图面积严格小于 32×32 的真实标注单独计算。逐图 CSV 存三个模式的计数，未附原图或预测坐标，因此可以复算指标，不能仅靠 CSV 重新判断匹配关系。

## 从零复现

建议用新的仓库副本，全部命令在仓库根目录运行。参考环境为 Windows x64、Python 3.11、PyTorch 2.7.1+cu126、Ultralytics 8.3.168、RTX 4060 Laptop 8 GB。先准备兼容 NVIDIA 驱动和 CUDA 的 PyTorch 环境。训练脚本固定用 GPU 0，v4 无需编译 C++ 或安装 TensorRT。

```powershell
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m unittest discover -s v4/tests
```

从 [VisDrone 官方项目](https://github.com/VisDrone/VisDrone-Dataset)自行获取 DET train、val、test-dev。将三份数据分别放在 `data/VisDrone2019-DET-train`、`data/VisDrone2019-DET-val` 和 `data/VisDrone2019-DET-test-dev`，各自包含原始 images 和 annotations。接着执行下列步骤，确认每一步成功再继续。

```powershell
python tools/export.py
python v2/tools/train.py
python v4/tools/predict.py val
python v4/tools/evaluate.py val
python v4/tools/predict.py test
python v4/tools/evaluate.py test
python v4/tools/predict.py reserve
python v4/tools/evaluate.py reserve
python v4/tools/time_batch.py
```

第一步从 Ultralytics 下载原始权重并检查摘要。第二步生成 `v2/models/aerial.pt`，同时会更新 v2 的本地训练记录。仅加载自己训练或已验证来源的权重。v4 新实验写入 `.work/v4/`，发布快照保留在 `v4/results/`。已有完整预测缓存时程序停止，避免混用不同实验。再次训练或更换批量请使用新副本。

不同环境下重新训练的权重、最优尺寸和阈值可能变化。验证集达不到约束时，脚本会停止，不能直接拿测试集调参。显存不足可在所有 predict 命令加同一个 `--batch 1`。计时脚本仅用于能运行 batch 4 的 GPU。发布报告使用固定实验的标签与数据，`python v4/tools/report.py` 只从发布快照重新生成页面和图表。

## 给自己的照片做初筛

准备好本地微调权重和与之匹配的验证策略后，将 JPG 或 PNG 放在同一目录下，文件主名不要重复。程序按文件原始像素方向处理照片。

```powershell
python v4/tools/review_hd.py ./photos --profile standard
python v4/tools/review_hd.py ./photos --profile precise
```

任选一种。每次命令都会重新推理，评测时两档才共用缓存。无 GPU 的推理机可加 `--device cpu --batch 1`，使用 FP32，结果可能略有不同。程序先找本机验证策略，缺失时检查权重是否与发布记录完全一致。

打开终端打印的 HTML 文件，每 24 张一页。无框照片优先，可手工标记行人或车辆、删除误报、撤回。逐张点“完成复核”，每页单独导出 JSON。导出只包含确认项，坐标为原图的 [左, 上, 右, 下, 类别]，0 表示人，1 表示车。页面内嵌预览图，导出含文件名和摘要，请勿公开。v4 的配置标识与 v2 的风险模型不同，勿直接混用反馈导入器。
