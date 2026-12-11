# FTCN-Physics 在 FF++ 上的实验记录

## Phase 0 · 数据和环境

使用 DeepfakeBench `f188b1c105465e2e5377eb536a95022ae0e4522d` 的原始 FTCN 和官方 I3D 初始化权重。环境为 Windows、RTX 4060、PyTorch 2.7.1+cu126，视频处理另用 PyAV 14.2 和 OpenCV 4.10。FF++ C23 通过官方 EU2 媒体端点下载，500 组源视频配对与官方 split 一致。60 个试跑视频均通过首帧解码检查。详细命令见 [DATASET_STATUS.md](DATASET_STATUS.md)。

## Phase 1 · FTCN-RGB 试跑通过

固定数据种子和训练种子 17，官方 train/val/test 各 20 片，包括 4 真与每种伪造各 4 片。实际检查 60 个不同视频 SHA-256，无跨 split 的源视频 ID。输入为每视频一段连续 16 帧、224×224 原帧率人脸 RGB，固定裁剪框，不做旋转对齐。60 个片段的 PTS 严格递增，训练阶段从固定随机窗口取样，验证和测试从中心取样。1 个训练片段因首选窗口人脸跟踪不足，按所有视频共用的规则改用首个候补窗口。最终 60 段均 16/16 帧检测到目标人脸。

上游结构和权重不变，使用 PyTorch AMP、batch=1、Adam `2e-4`、权重衰减 `5e-4`、无增强，训练 1 个 epoch。首轮直接在上游 sigmoid 概率上计算 BCE 时出现饱和和梯度溢出。复跑从同一 sigmoid 前读取 logit，在 float32 中计算数学等价的 `BCEWithLogits`，AMP 初始缩放设为 256。20 个批次全部完成更新。检查点严格重载后，验证预测与保存模型时一致。视频分数为 clip logit 均值，分类阈值从验证集 Youden J 选定为 `0.2404892181`。

| 划分 | AUC | AP | EER | ACC（验证阈值） | Precision（验证阈值） | Recall（验证阈值） | ACC（0.5） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Val | 0.3750 | 0.7790 | 0.6250 | 0.2500 | 1.0000 | 0.0625 | 0.2000 |
| Test | 0.5156 | 0.8584 | 0.5000 | 0.2000 | 0.0000 | 0.0000 | 0.2000 |

测试集在两个阈值下均预测为真实。没有预测为伪造的样本时 Precision 按 0 记录。试跑只有 20 个测试视频、单个种子、1 个 epoch，用于确认训练和评估链路。训练与首次验证及保存共 8.35 秒，PyTorch CUDA 峰值分配 1,614,692,352 字节，耗时不含解码、裁剪和后续检查点复验。

```powershell
$base = 'experiments/ftcn_physics'
$av = 'C:\Users\yt_\.conda\envs\tobacco-api\python.exe'
$torch = 'C:\Users\yt_\.conda\envs\py310\python.exe'
& $av -B "$base/phase1/prepare_rgb.py" "$base/data/FaceForensics++" "$base/phase1/pilot_rgb" `
    --face-model 'vendor/face_models/face_detection_yunet_2023mar.onnx' `
    --acquisition-log "$base/phase0/ffpp_acquisition/pilot.jsonl"
& $torch -B "$base/phase1/train_rgb.py" "$base/phase1/pilot_rgb/manifest.jsonl" `
    "$base/phase1/pilot_seed17_stable" --pilot
```

新增 `phase0/ffpp_acquisition/acquire_c23.py`、`phase1/ftcn_runtime.py`、`phase1/prepare_rgb.py` 和 `phase1/train_rgb.py`。试跑记录在 `experiments/ftcn_physics/phase1/pilot_seed17_stable/`，含配置、训练日志、checkpoint、val/test 预测和指标。

## Phase 2 · 五种运动表征试跑通过

60 个真实 FF++ 视频的同一组 RGB clip 共生成 300 个特征条目。全量逐条校验 `[16,3,224,224]`、原视频连续时间顺序、数值有限性、掩码及范围。缓存前按 `float32` 核验，缓存以 `float16` 存储并检查转换溢出。五个数值单测全部通过，覆盖带符号的 Residual 与 Gradient、TV-L1 的向量方向和幅值、相位反向一致性与无纹理抑制、已知整体平移及关键点缺失处理。12 张可视化保存在本地运行目录。

| 模态 | 提取中位数（秒/16 帧 clip） | 有效覆盖 |
| --- | ---: | --- |
| Residual | 0.0055 | 960/960 帧对 |
| Flow | 1.6942 | 960/960 帧对 |
| Gradient | 0.0166 | 960/960 帧对 |
| Phase | 0.2894 | 47,845,336/48,168,960 像素 |
| Physical | 1.7290 | 827/960 帧对 |

耗时在 OpenCV 4.10 CPU、双线程下测量，不含解码、裁剪、缓存写盘或模型前向。Physical 包含实测 TV-L1 与补偿步骤的中位耗时之和。眼中心和鼻尖用于 RANSAC 估计二维相似变换。共有 133 个帧对被标记为不可靠。所有模态保留原 clip 集合，训练时把无效值掩码填为标准化空间中的 0。归一化只用 train 有效像素拟合。试跑保留视频各自的原生帧率，实际为 25/30/50/60 fps。

```powershell
& $av -B "$base/phase2/test_physics_features.py"
& $av -B "$base/phase2/prepare_features.py" "$base/phase1/pilot_rgb/manifest.jsonl" `
    "$base/phase2/pilot_features_verified"
```

新增 `phase2/features.yaml`、`physics_features.py`、`prepare_features.py`、`test_physics_features.py`。配置 SHA-256 为 `0d0cf8a18cd032dee242084d5fad936f62d72cd95202a3b6d7d384eacf1d03b3`。完整运行记录见 `experiments/ftcn_physics/phase2/pilot_features_verified/`，含可追溯到帧索引的特征清单、关键点质量、提取成本和训练集归一化统计。试跑五种特征缓存约 0.78 GiB，按 5,000 视频、32 帧线性外推约 131 GiB，加上 RGB 缓存及原 MP4 约 156 GiB。实际容量取决于视频与缓存压缩率。

## Phase 3 · 六模态单种子试跑通过

六路均使用种子 17、16 帧、1 个 epoch、同一份 FF++ C23 清单和相同 I3D 预训练参数。每个模型 20 个批次全部有效，共 120 次更新。六个模型均通过严格 checkpoint 重载，验证预测通过复验。已脚本比对六路配置、预训练哈希、数据清单哈希，以及测试集逐视频 ID 和标签。一轮试跑中的 AUC 如下。

| 模态 | Val AUC | Test AUC | Test AP | Test EER | Test ACC（验证阈值） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB | 0.4375 | 0.5000 | 0.8553 | 0.5000 | 0.2000 |
| Residual | 0.3281 | 0.7344 | 0.8443 | 0.2500 | 0.2000 |
| Flow | 0.5469 | 0.1563 | 0.6743 | 0.7500 | 0.3000 |
| Gradient | 0.4844 | 0.6719 | 0.8768 | 0.2500 | 0.7000 |
| Phase | 0.4063 | 0.5781 | 0.8619 | 0.5000 | 0.2500 |
| Physical | 0.4844 | 0.3125 | 0.7609 | 0.7500 | 0.5500 |

表格用于单种子工程验收。每个 split 只有 4 个真实视频。两个独立的 RGB 试跑存在小幅差异，正式训练需要单独核验独立复跑的可重复性。六路试跑输出均在 `experiments/ftcn_physics/phase3/`。

另外在 6 个不同的 FF++ 视频上验证了计划建议的 32 帧输入。RTX 4060 完成两次有效更新与 checkpoint 重载，PyTorch CUDA 峰值分配 2,981,412,864 字节。该子运行只验证输入尺寸和显存，运行记录位于 `phase3/clip32_smoke/`。

```powershell
foreach ($modality in @('rgb','residual','flow','gradient','phase','physical')) {
    & $torch -B "$base/phase1/train_rgb.py" "$base/phase1/pilot_rgb/manifest.jsonl" `
        "$base/phase3/${modality}_seed17" --pilot --modality $modality `
        --features "$base/phase2/pilot_features_verified"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
```

## Phase 4 · 本轮范围

本轮只做 FF++。Celeb-DF-v2、DFDC Preview 及其他外部数据集未运行。

## Phase 5 · FF++ 配对鲁棒性试跑

在固定的 20 个 C23 测试视频上建立同源 C40 配对。20 对视频分辨率、clip 帧索引、PTS 和裁剪框逐条核验。五种运动特征重新计算，训练集的标准化系数通过配置哈希及来源清单哈希锁定。六个模型全部重载 Phase 3 的权重与 C23 验证阈值，C40 测试未用于模型选择。C40 中 Physical 有 278/320 个有效帧对。

```powershell
& $av -B "$base/phase0/ffpp_acquisition/acquire_c23.py" "$base/data/FaceForensics++" `
    --log "$base/phase0/ffpp_acquisition/pilot_c40_test.jsonl" --pilot-pairs 2 --split test --compression c40 --workers 4
& $av -B "$base/phase5/prepare_c40.py" "$base/data/FaceForensics++" "$base/phase1/pilot_rgb/manifest.jsonl" `
    "$base/phase5/c40_rgb" --condition c40 --face-model 'vendor/face_models/face_detection_yunet_2023mar.onnx'
& $av -B "$base/phase2/prepare_features.py" "$base/phase5/c40_rgb/manifest.jsonl" "$base/phase5/c40_features" `
    --normalization-from "$base/phase2/pilot_features_verified/feature_report.json"
& $torch -B "$base/phase5/evaluate_c40.py" "$base/phase1/pilot_rgb/manifest.jsonl" "$base/phase5/c40_rgb/manifest.jsonl" `
    "$base/phase5/c40_features" "$base/phase3" "$base/phase5/c40_eval" --condition c40
```

受控扰动沿用同一原 C23 测试视频、统一 ROI 和帧索引。模糊采用 `5×5` 高斯核与 `σ=1.2`，缩放将图像降到一半后恢复到原尺寸，亮度乘以 `0.7`，丢帧以原视频全局帧索引每四帧重复上一帧一次。每种条件重新检测关键点并提取运动特征；固定 ROI、C23 训练归一化、权重和验证阈值保持一致。合成检查覆盖模糊幅度、缩放输出尺寸、亮度偏移及丢帧的前序方向。其他单独的帧率、运动强度和关键点质量扰动实验仍待正式运行。

## Phase 6 · 试跑汇总与全量状态

从原始逐视频预测重新计算并验证了 36 个鲁棒性 AUC 和 24 个伪造方法分组 AUC。每种伪造方法组复用相同的 4 个真实测试视频。Phase 5 五个条件分别完成 6 个模型的配对验收。所有测试结果均采用种子 17，测试组来自两个官方源视频配对，单个模态的表现起伏不宜用于模型排名或显著性推断。跨种子均值、标准差和置信区间待全量实验。

| 模态 | C23 | C40 | 模糊 | 缩放 | 降低亮度 | 丢帧后补帧 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB | 0.5000 | 0.5469 | 0.5469 | 0.5625 | 0.5625 | 0.5000 |
| Residual | 0.7344 | 0.7656 | 0.7500 | 0.7500 | 0.7500 | 0.6719 |
| Flow | 0.1563 | 0.2188 | 0.2188 | 0.1719 | 0.1563 | 0.6406 |
| Gradient | 0.6719 | 0.6563 | 0.6250 | 0.6406 | 0.8750 | 0.7656 |
| Phase | 0.5781 | 0.5156 | 0.5781 | 0.5781 | 0.5781 | 0.5313 |
| Physical | 0.3125 | 0.7813 | 0.4375 | 0.3281 | 0.4063 | 0.4375 |

```powershell
& $torch -B "$base/phase6/summarize_ffpp.py" "$base/phase3" "$base/phase5" "$base/phase6/pilot_summary"
```

截至 2026-12-11 09:56（北京时间），官方 C23 目录审计为 795/5,000 个 MP4，0 个清单外视频。下载任务仍在执行，日志记录为 `phase0/ffpp_acquisition/full_c23.jsonl`。本轮工作区只允许在 C 盘指定目录写入，最近检查 C 盘剩余约 15.26 GiB。整库 32 帧方案按已测缓存外推约需 156 GiB。完整 FF++ C23 三种子训练、配对 C40 全测试及正式统计仍待整库和额外可写磁盘。正式训练预计按种子 `17, 42, 2026` 顺序逐个模型执行。
