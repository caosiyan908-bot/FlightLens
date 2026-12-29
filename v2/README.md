# FlightLens · 航拍小目标检测与复核

**1,610 张照片都能看一次，只够给 322 张再看两块，选哪些？**

先用微调后的 YOLO11n 跑整图，再用低分候选框的数量、尺度和分布估计每张图可能有多少错漏，挑出最值得复查的图片。Windows C++ 程序按计划仅计算入选区域。复核员在离线页面修正标注，确认过的结果可以回流成 YOLO 数据。

[交互评测（下载后打开）](FlightLens-评测.html) · [逐图结果](results/frames.csv) · [实验协议](docs/protocol.md) · [复算脚本](tools/check_report.py) · [推理程序](src/main.cpp)

## 先看同预算的取舍

在 VisDrone2019-DET test-dev 上，同样调用检测器 **2,254 次**，风险排序相对均匀随机抽取的期望值，少漏约 **1,847** 个目标，同时多出约 **817** 个误报。小目标召回率增加 **3.24 个百分点**。若把每次误报的成本计作 1，漏检代价高于约 0.443 时，按这批数据的线性估算，优先补扫更划算。这里没有企业工时或财务数据。

| 策略 | 调用次数 | 精确率 | 召回率 | F1 | 小目标召回 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| 通用检测器 @0.25 | 1,610 | 77.83% | 9.06% | 16.22% | 1.70% | 1,724 | 60,775 |
| 航拍微调 @0.25 | 1,610 | 61.88% | 31.44% | 41.69% | 14.32% | 12,943 | 45,817 |
| 航拍微调，分类阈值 | 1,610 | 76.77% | 25.93% | 38.76% | 9.72% | 5,244 | 49,499 |
| 随机补扫 20%（期望） | 2,254 | 74.24% | 28.46% | 41.15% | 12.34% | 6,599 | 47,808 |
| **优先补扫 20%** | **2,254** | **73.78%** | **31.22%** | **43.88%** | **15.58%** | **7,416** | **45,961** |
| 所有照片均补扫两块 | 4,830 | 68.21% | 38.58% | 49.28% | 22.82% | 12,017 | 41,045 |

- 前两行用相同的 0.25 阈值隔离微调收益。后四行使用验证集选定的分类阈值。误报与漏检数四舍五入到整数。随机对照按每张图入选概率 0.2 加权汇总 TP、FP、FN，再计算比率。
- 固定两块时，四个候选区域各覆盖图宽和图高的 56%。以整图候选框中心所属象限累计分数，偏向较小目标，并用同类 NMS 合并。抽图时预测的目标是该帧的 FP + FN，未专门拟合切片收益。对比随机方案时仅改变选择哪些图，两块的选法相同。
- 复查计划另跑了一次。对 322 张图做 644 次局部前向，原始输出逐项与全量回放相符。整图 CPU 四线程，i7-14650HX，单轮中位数 36.15 ms，P95 40.74 ms。含读图、预处理、推理、后处理，不含启动、序列化、排序和页面生成。推理次数相同不意味着端到端延迟相同。
- 评测范围是人员（1、2）和四轮机动车（4、5、6、9）。同类置信度降序一对一匹配，IoU ≥ 0.5。未匹配框若与某个无效区域或类别 0、11 重叠达自身面积一半则忽略。小目标在原图中面积小于 1,024 px²。共 66,826 个目标，其中小目标 44,369 个。不可与官方十类 AP 直接比较。

## 抽检与验收

在未补扫的分类阈值结果上，按模型风险排序的前 322 张覆盖 21,275 / 54,743 个错漏（38.86%）。随机期望为 20%，按已检框数排序为 30.35%，按弱候选数排序为 39.10%。弱候选是同类 NMS 后分数在 [0.025, 0.25) 的框。简单计数略高，部署时值得保留这个对照。图内的目标数差异很大，不能把错漏覆盖率当作工时节省率。

验证集的两类精确率均达到 85% 目标，test-dev 整图只有 76.77%，优先补扫后为 73.78%。42 张无输出照片仍有 761 个漏检。对光照变化和密集人群应保留随机抽查，不能把空结果视作安全。按文件名前缀聚成 61 组，做 1,000 次分组重采样，风险排序的 20% 覆盖率区间为 14.28%–80.83%，同阈值微调的 F1 差值区间为 +21.02 至 +28.53 个百分点。分组大小很不均匀，前缀仅用作相关性近似。

## 复核结果

在项目根目录运行。第一条命令只用 Python 3.11 标准库，从逐图 CSV 复算表格和各抽检预算。第二条需要安装依赖。

```powershell
python v2/tools/check_report.py
python -m unittest discover -s v2/tests -v
```

## 跑自己的照片

准备好原生程序、ONNX 权重和相匹配的 review.json 后，Python 侧仅需 Pillow。支持 JPG、JPEG 和 PNG，单图不超过 6,000 万像素，按原始像素坐标处理，不自动旋转。文件夹只读取第一层，同名不同后缀请先分开存放。

```powershell
python v2/tools/review.py --images C:/photos --zoom 20
python v2/tools/feedback.py C:/downloads/review-xxx.json C:/photos
```

每批在 v2/batches 新建子目录。queue.csv 按整批初筛风险排序，每 24 张生成一个 review-*.html。包内可切换排序、缩放、增删和更改类别。页面编辑保存在当前浏览器，换设备前请导出。点击完成复核后才能导出该项。导入脚本核对原始文件哈希、尺寸、类别、坐标和策略版本，生成 v2/feedback 下的图像及归一化标签。0 为人，1 为车。不会自动重训。页面内含照片预览，请按原始影像的权限管理。

## 从头复现

在新的项目副本中运行。C++ 程序拒绝覆盖已有 jsonl。Python 3.11、Windows x64、VS 2022 的 x64 开发者终端和 [ONNX Runtime 1.20.1 CPU SDK](https://github.com/microsoft/onnxruntime/releases/download/v1.20.1/onnxruntime-win-x64-1.20.1.zip)。ORT_ROOT 应指向包含 include 和 lib 的文件夹。训练使用 RTX 4060 Laptop 和 PyTorch 2.7.1 CUDA 12.6，重新训练可能因环境产生浮点差异。

从 [VisDrone 官方项目](https://github.com/VisDrone/VisDrone-Dataset) 或 [数据配置中的归档](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/VisDrone.yaml) 获取 DET train、val、test-dev，分别解压到 data/VisDrone2019-DET-{train,val,test-dev}，每个目录下有 images 和 annotations。按 v2/train_ids.txt 固定取 1,280 张训练图，来自当时可用的训练子集，未声称对整个训练集均匀抽样。其余两份用全部 548、1,610 张。文件哈希检查训练、验证、测试间无完全重复图片，无法排除相似场景。

```powershell
$env:ORT_ROOT = "C:\sdk\onnxruntime-win-x64-1.20.1"
$env:MKL_THREADING_LAYER = "SEQUENTIAL"
$env:YOLO_CONFIG_DIR = "$PWD\.work\yolo"
python -m pip install -r requirements.txt
.\v2\build.cmd
python tools/export.py
python v2/tools/train.py
python v2/tools/export.py
python v2/tools/verify_export.py
.\v2\bin\flightlens.exe v2/models/aerial.onnx data/VisDrone2019-DET-val/images v2/results/val.jsonl 0 4
python v2/tools/calibrate.py
.\v2\bin\flightlens.exe models/yolo11n.onnx data/VisDrone2019-DET-test-dev/images v2/results/coco.jsonl 0 4
.\v2\bin\flightlens.exe v2/models/aerial.onnx data/VisDrone2019-DET-test-dev/images v2/results/adapted.jsonl 0 4
python v2/tools/scheduler.py
python v2/tools/audit.py
python v2/tools/verify_sparse.py
python v2/tools/check_report.py
python v2/tools/review.py --demo
```

微调使用 74,993 个有效标注，冻结前 10 个模块，640 输入、batch 8、10 轮、AdamW、seed 17。验证集兼用于选检查点、阈值与训练 ExtraTrees，最终比较只看 test-dev。原始模型导出程序下载并核对官方权重。仅加载可信的本地检查点。验证集每类按 0.05 至 0.95 的 0.01 网格，要求命中至少 200 且精确率达 0.85，优先保留更多命中。锁定人员 0.43 和车辆 0.38 后，回归器仅用检测输出。树被序列化成 JSON，标准库推理结果与训练端已对齐。

## 来源和边界

项目是公开数据上的离线算法原型，未在真实无人机或企业生产线验收。[YOLO11](https://docs.ultralytics.com/models/yolo11/) 提供初始化权重，[ONNX Runtime](https://github.com/microsoft/onnxruntime) 执行推理。源码按根目录 LICENSE 中的 AGPL-3.0 发布，模型、数据和第三方软件各有独立条款。源码包不包含训练权重、SDK、原图、逐框标注或个人材料。
