# FTCN Phases

面向 FaceForensics++ 的 FTCN 六模态控制变量实验。六路输入为 RGB、Residual、Flow、Gradient、Phase 和 Physical。Phase 0–6 的执行顺序和验收要求见 [实验计划](docs/FTCN_Physics_Experiment_Plan_for_Codex.md)。[结果报告](docs/RESULTS_REPORT.md) 记录了单种子试跑和正式实验的未完成项。

## 环境与资源

1. 将 [DeepfakeBench](https://github.com/SCLBD/DeepfakeBench) 放在 `vendor/DeepfakeBench` 并检出 `f188b1c105465e2e5377eb536a95022ae0e4522d`。将 [官方 I3D 初始化权重](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.3) 放在该仓库的 `training/pretrained/I3D_8x8_R50.pth`。
2. 将 [OpenCV Zoo YuNet 2023mar ONNX](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) 放在 `vendor/face_models/face_detection_yunet_2023mar.onnx`。解码与特征提取需要 PyAV、NumPy、PyYAML 和包含 `optflow` 的 OpenCV contrib。训练环境与版本记录见 [环境报告](docs/ENVIRONMENT_REPORT.md)。项目本地训练依赖可放在 `vendor/ftcn_dependencies/`，也可直接安装到对应 Python 环境。
3. 将获准取得的 `faceforensics_download_v4.py` 放在 `experiments/ftcn_physics/phase0/ffpp_acquisition/`。下载器从该文件读取官方 EU2 发布端点。

## E 盘数据目录

项目约定将 FF++ MP4 放在 `E:\Dataset\FTCN_Phases\data\FaceForensics++`。脚本会逐个校验源文件与目标 SHA-256，保留原始目录并拒绝覆盖内容不同的目标文件。

```powershell
$base = 'experiments/ftcn_physics'
$dataRoot = 'E:/Dataset/FTCN_Phases/data/FaceForensics++'
# 从原工作区复制已有视频。请将源路径替换为实际的数据目录。
python "$base/phase0/copy_ffpp.py" 'C:/path/to/FaceForensics++' $dataRoot
# 按官方发布清单补齐 C23，并复用已有视频。
python "$base/phase0/ffpp_acquisition/acquire_c23.py" $dataRoot `
  --log "$base/phase0/ffpp_acquisition/full_c23.jsonl" --workers 8
python "$base/phase0/check_data.py" --ffpp $dataRoot --ffpp-only
```

从 Phase 1 起可将裁剪与运动特征产物直接写入 `E:\Dataset\FTCN_Phases` 下的独立目录。正式配置建议为 32 帧，先核验 5,000 个 C23 视频。仓库包含实验代码、划分与报告。视频、特征缓存、模型权重、上游仓库和授权下载脚本由各环境单独管理。
