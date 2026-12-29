# FlightLens　航拍小目标检测与推理加速

一批航测照片要走过读图、整图检测、局部复检、人工确认，再回流成标注。不同环节的瓶颈并不相同。这个仓库保留了 YOLO11n 微调、C++ 推理、CUDA 预处理、TensorRT 部署和离线复核的实现与逐图对照。

**[离线交互报告](FlightLens.html)**　·　[CUDA 源码](src/vision.cu)　·　[预取队列](tools/pipeline.py)　·　[实验协议](docs/protocol.md)　·　[第二版训练与评测](../v2/README.md)

## 三次对照

| 具体问题 | 基线 | 改动后 | 保持不变的条件 |
| --- | ---: | ---: | --- |
| 串行单张，读图到输出中位数 | 31.65 ms | 6.75 ms | 同一模型和阈值，CPU ORT 对 GPU TensorRT FP16 |
| 整图初筛吞吐 | 136.8 张/秒 | 313.9 张/秒 | 同一 GPU、同一 FP16 引擎，顺序读图对双线程预取 |
| 100 张图写出 5 份复核包 | 7.982 秒 | 4.670 秒 | 同一 FP16 流程，重新编码对复用合规 JPEG 扫描数据 |

第一项改变了硬件和运行库，不能把差距都归给 FP16。TensorRT FP32 单张为 7.07 ms。整图初筛的 2.29 倍吞吐来自读取流水线优化。第三项包括新进程启动、校验、检测、局部补扫、风险排序和写盘，未计引擎构建、人工操作和上传。样本为额外留出清单的前 100 张，均为可复用的基线 JPEG，其他编码的收益可能更低。

- RTX 4060 Laptop、i7-14650HX 四线程、TensorRT 10.9、CUDA 12.5 编译、ONNX Runtime 1.20.1，640 × 640，batch 1。速度测试为本机公开数据回放。
- 初筛测 1,610 张 test-dev，先预热，再分别计时。吞吐 A/B 交替三轮，计入读图、预处理、推理、后处理和结果收集，排除局部补扫、排序与写盘。每轮都校验图像顺序、大小、候选框和选区优先级的浮点字节摘要。
- CUDA 核函数把双线性采样、补边、通道重排和归一化合并。WIC 解码与 C++ NMS 在两种后端共享同一口径。12 张图 × 5 个区域，与参考预处理的最大元素差约 1.19e-7。
- 采用行人 0.43、车辆 0.38 阈值。CPU F1 为 38.764%，FP16 为 38.784%，112 张图片的通过阈值框数有变化。0.25 个百分点是后端一致性的项目内门槛。精确率仍低于 85% 的目标，不能凭空检测结果断定没有目标。
- 内存管理使用两个读图线程、三个轮换的页锁定缓冲槽和单个 GPU 执行上下文。设备到主机复制完成后再复用槽位，防止覆盖尚未消费的图像。图像较大时槽位会扩容，CPU 与 GPU 并行只用于整图阶段。
- 对单扫描、尺寸和编码符合要求的 JPEG，复用压缩数据并去掉注释和附加段。其他情况包括渐进式 JPEG、特殊色彩配置与 PNG，走常规解码和重编码路径。预览仍然包含图片内容，应按原图的保密等级管理。

## 一项未替换默认策略的实验

固定预算，每张先跑一次，再给其中 20% 各加两块。旧策略预测整图错漏数，再按候选框密度和尺度选区。新策略在 548 张验证图上枚举全部 3,288 组两块组合，直接预测正确检出和误报的增量，用预估 ΔTP − ΔFP 选图和选区。每次漏检和误报按相同代价计算。

| 对照 | 旧策略 FP + FN | 联合策略 FP + FN | 联合策略相对旧策略 |
|---|---:|---:|---|
| test-dev，1,610 张 | 53,377 | 53,359 | 少 296 个误报，多 278 个漏检 |
| 额外留出，795 张 | 26,034 | 25,935 | 少 164 个误报，多 65 个漏检 |

新方案有更多漏检。固定各自选择清单，按文件名前缀进行 2,000 次分组重采样，额外留出每百张净减少错漏的 95% 区间为 [−5.47, 34.16]，故保留旧策略为默认。交互报告另有弱候选数排序、随机期望及两组消融。所有调度对照来自 CPU 参考输出。

这些结果基于 VisDrone 自定义人车二分类，不可与官方十类 AP 直接比较。训练、验证和 test-dev 分工见 [v2](../v2/README.md)。test-dev 以前已分析过。额外留出来自官方 train 中此前没有训练的图像，在当时可获取的归档区间内筛选、每个前缀不超过 40 张，去掉已用前缀与完全相同的图像，覆盖 26 组。其清单在额外预测前锁定。它是同数据源的便利样本，不能替代跨城市或客户现场验证。

## 核对与运行

在仓库根目录使用 Python 3.11。前两条命令只需标准库，不需要显卡或原始图像。第三条需要安装基础依赖。

```powershell
python v2/tools/check_report.py
python v3/tools/check.py
python -m unittest discover -s v3/tests -v
```

完整仓库按以下顺序构建。请在新解压的副本中运行。评测程序会拒绝覆盖已存在的大型缓存。公开包没有具体设备的引擎、DLL、权重、原始照片或个人材料，报告和逐图汇总可直接核对。

1. 参照 v2/README.md 运行训练、导出、构建、校准和 CPU 基准。保留其权重、JSONL 输出及 v2/models/review.json。训练可能因环境产生微小差别。
2. 在 Visual Studio 2022 x64 开发者终端使用下列命令，CUDA Toolkit 的 nvcc 需在 PATH 中。构建脚本按本机 Ada 架构 sm_89 配置，其他 GPU 根据实际架构修改。TensorRT 计划须在目标设备构建，禁止加载来源不明的计划文件。
3. 使用对应 CUDA 12 的 [PyTorch](https://pytorch.org/get-started/locally/) 和 [NVIDIA TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/latest/) 环境。这里用 tensorrt-cu12 10.9.0.34，GPU 引擎为固定 shape，FP16 允许层混合精度，不保证所有算子均为半精度。

```powershell
python -m pip install tensorrt-cu12==10.9.0.34
.\v3\BuildGPU.cmd
python v3/tools/build_engine.py fp16 fp32
python v3/tools/benchmark.py
python v3/tools/export_trace.py
python v3/tools/throughput.py
python v3/tools/cache_views.py
python v3/tools/learn.py
python v3/tools/reserve.py
.\v2\bin\flightlens.exe v2/models/aerial.onnx .work/v3/reserve/images v3/results/reserve4.jsonl 4 4
python v3/tools/study.py test reserve
python v3/tools/job_final.py
python v3/tools/check.py
python v3/tools/report.py
```

[逐图延迟](results/latency.csv) 和 [调度记录](results/test_decisions.csv) 可单独解析。每张图片对应一行，TP / FP / GT 按同类 IoU ≥ 0.5 一对一匹配。v3/results/reserve.json 提供额外评测的图像 ID 与校验值。

## 接入个人照片

```powershell
python v3/tools/run_batch.py C:/photos --backend auto --method risk --percent 20
python v3/tools/run_batch.py C:/photos --backend cpu --method gain --percent 20
python v2/tools/feedback.py C:/downloads/review-xxx.json C:/photos
```

- auto 检查模型、阈值策略、引擎版本和验收结果，GPU 不可用时回退到 C++ CPU 后端。指定 fp16 或 fp32 则明确报告失败。每批写入新的 v3/batches 子目录。以 run.json 的 ready_for_review 状态为完成标志。报告生成后可在浏览器离线复核，复核标签单独保存到 v2/feedback。
- risk 是默认策略，gain 是实验分支。方法只控制复检调度，页面内按风险、弱候选数或检测框数重新排序不会重新推理。percent 为整批图像补扫比例，非零时小批次至少处理一张。照片目录要求首层扁平且主文件名唯一。
- 仅限公开数据实验和个人研究。[VisDrone](https://github.com/VisDrone/VisDrone-Dataset)、[Ultralytics](https://docs.ultralytics.com/models/yolo11/)、[ONNX Runtime](https://github.com/microsoft/onnxruntime) 和 NVIDIA 组件的许可分别适用。项目沿用 AGPL-3.0，见 LICENSE。
