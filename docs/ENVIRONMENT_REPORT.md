# Phase 0 · 环境检查

检查日期为 2026-12-10（北京时间）。实验规范为同目录的 `FTCN_Physics_Experiment_Plan_for_Codex.md`，SHA-256 为 `c35062a8dabb8fda63c3f97726994a8057605221674d56456be9497067ab26b0`。本次完成环境验收项中的独立探针，完整训练环境尚待验证。

## 检查结果

| 项目 | 实测结果 | 影响 |
|---|---|---|
| 系统 | Windows 11，构建 26200，NVIDIA WDDM | 未验证 Linux、WSL 或容器训练路径 |
| `nvidia-smi` | RTX 4060，驱动 591.86，总显存 8,188 MiB，复查可用 4,692 MiB | 数值随桌面负载变化，显存峰值待实际 FTCN 测量 |
| 默认 `base` | Python 3.13.5，PyTorch `2.10.0+cpu`，无 CUDA/cuDNN，未发现 `torchvision` 或 OpenCV | 无法运行当前上游启动时设置 CUDA 设备的训练入口 |
| `py310` | Python 3.10.18，PyTorch `2.7.1+cu126`，torchvision `0.22.1+cu126`，CUDA 12.6，cuDNN 9.7.1，OpenCV 4.13.0 | CUDA 卷积探针通过。未找到 `albumentations`、`lmdb`、`einops`、`dlib`、`timm`、`simplejson`、`av` 和 TV‑L1 工厂函数 |
| `abnormalDetect` | Python 3.10.18，PyTorch `2.7.1+cu126`，CUDA 张量计算通过，未发现 OpenCV | 训练依赖不齐 |
| `tobacco-api` | Python 3.11.15，PyTorch `2.12.0+cpu`，PyAV 14.2.0，OpenCV 4.10.0 | 解码和 TV‑L1 探针均通过。可评估作为离线预处理环境 |
| 磁盘可用空间 | `C:` 28 GiB，`D:` 799 GiB，`E:` 967 GiB | 工作区位于 `C:`。本次未验证 `D:` / `E:` 的写入能力 |

驱动报告的 CUDA 支持版本为 13.1，`py310` 实际使用 PyTorch 自带的 CUDA 12.6。`wsl --list --verbose` 在当前执行环境返回 `Wsl/E_ACCESSDENIED`。只读取了已有环境，未安装或升级依赖。

## 命令与测试

在项目根目录运行：

```powershell
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
python -m conda env list
python -c 'import shutil; print([(p, shutil.disk_usage(p).free // 2**30) for p in ("C:/", "D:/", "E:/")])'
& 'C:\Users\yt_\.conda\envs\py310\python.exe' 'experiments/ftcn_physics/phase0/probe_environment.py' cuda
& 'C:\Users\yt_\.conda\envs\tobacco-api\python.exe' 'experiments/ftcn_physics/phase0/probe_environment.py' video
```

| 测试 | 结果 |
|---|---|
| CUDA Conv3d 前向、反向及有限梯度 | 通过，输出 `(1, 4, 4, 16, 16)`。这是运行时独立探针 |
| MPEG-4 编解码与 PTS | 通过，内存测试片段 4 帧，时间戳 `0.00, 0.04, 0.08, 0.12` 秒。首轮临时文件路径权限错误，改为内存容器后重跑 |
| TV-L1 位移方向和数值 | 通过，输入为向右平移 2 px 的测试纹理，内部区域中位数 `dx=2.000 px, dy=0.001 px` |
| FTCN 与数据加载器导入、模型显存、真实视频解码 | 待运行，依赖本地源码、数据和权重 |

原始输出见 [`cuda.log`](../experiments/ftcn_physics/phase0/cuda.log) 与 [`video.log`](../experiments/ftcn_physics/phase0/video.log)，检查程序见 [`probe_environment.py`](../experiments/ftcn_physics/phase0/probe_environment.py)。

## Phase 1 资源建议

- 先用独立环境补齐并锁定上游依赖。现有 `py310` 可作为兼容性验证起点。若环境导入失败，保留原始异常，按固定 commit 核对依赖，验证后再冻结环境。 [上游安装脚本](https://github.com/SCLBD/DeepfakeBench/blob/f188b1c105465e2e5377eb536a95022ae0e4522d/install.sh)
- 单 batch 先用 `B=1`、上游 16 帧、224² 实测峰值。正式六模态的建议起点为单卡 24 GiB，最终 batch size 按共同的吞吐和显存测试冻结。当前 RTX 4060 能否完成设计尺寸的完整模型反向传播仍待测量。
- 原始视频和缓存规划到有写权限的大容量盘。按未压缩 float32、六模态、每视频 1 个 32×3×224×224 clip 测算，约 110.25 MiB/视频。5,000 个 clip 约 538 GiB，尚需计入原始视频、跨域与扰动数据、更多 clip 和权重。缓存总量按实际分片与编码试测后定额。

## 2026-12-11 · 上游运行时复测

先从 PyPI 请求 `simplejson==3.20.2`，本机 `pip download` 没有返回可用分发包。后用固定的上游源码，将 `simplejson`、`fvcore`、`yacs`、`efficientnet_pytorch`、`termcolor` 放入项目隔离目录 `vendor/ftcn_dependencies`，校验 Git blob 并保留许可证。`tabulate 0.9.0` 来自本机 Anaconda，`iopath 0.1.10`、`portalocker 3.2.0`、`einops 0.8.2` 来自本机缓存中的纯 Python wheel。Python 解释器和 DeepfakeBench 工作树均未修改。

| 上游源码 | 固定版本 |
|---|---|
| simplejson | `10e5aaffd4823faf5dedcea8bc43ce2c82c5ca4c`（3.20.2） |
| fvcore | `8363d8d9e048e04a528112a15a50696fe125f97f` |
| yacs | `32d5e4ac300eca6cd3b839097dde39c4017a1070`（0.1.8） |
| EfficientNet-PyTorch | `7e8b0d312162f335785fb5dcfa1df29a75a1783a` |
| termcolor | `1e0ae11ba804f391c1d843c2512b37e8744b0ada`（3.1.0） |

`py310` 在 RTX 4060 上通过上游 I3D SlowFast ResNet 骨干初始化及一次 CUDA 前向。使用 FTCN 源码里的骨干配置、固定种子 17、随机初始化、零输入和 `eval()`。形状为 `[1, 3, 16, 224, 224] → [1, 1]`，输出有限。这次随机初始化探针覆盖骨干运行时。首轮 `detector-import` 在 `detectors/__init__.py` 导入 FaceXray 时进入 `torch.utils.tensorboard`，当时的首个报错为缺少 `tensorboard`，本机兼容 wheel 缓存未发现 TensorBoard。

```powershell
$python = 'C:\Users\yt_\.conda\envs\py310\python.exe'
& $python -B 'experiments/ftcn_physics/phase0/probe_upstream.py' backbone
& $python -B 'experiments/ftcn_physics/phase0/probe_upstream.py' detector-import
```

首轮输出见 [`upstream-backbone.log`](../experiments/ftcn_physics/phase0/upstream-backbone.log) 和 [`detector-import.log`](../experiments/ftcn_physics/phase0/detector-import.log)。官方 `I3D_8x8_R50.pth` 的首次下载只留下约 6 MiB 的未完成文件。 [官方初始化权重](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.3)

### 权重下载成功与依赖补齐

- 已重试并从 DeepfakeBench 官方 `v1.0.3` Release 下载完整的 `I3D_8x8_R50.pth`，文件大小与官方资产一致。下载文件及 `vendor/DeepfakeBench/training/pretrained/` 下副本的 SHA-256 均为 `c9e4e6c8e86ce23176da6426d5e33b2fc6c653e29e672ac67c62c5761254e728`。该 SHA-256 为本机计算值。未修改上游跟踪文件。 [官方 Release](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.3)
- 以 `weights_only=True` 读取官方文件，按上游 FTCN 初始化步骤调整投影层后，320 项参数和缓冲区严格加载成功，RTX 4060 骨干前向 `[1, 3, 16, 224, 224] → [1, 1]` 成功。原始记录见 [`upstream-pretrained.log`](../experiments/ftcn_physics/phase0/upstream-pretrained.log)。
- PyPI 上游指定的 `tensorboard 2.10.1` wheel 下载并通过发布 SHA-256 校验。在现有环境里先触发 Protobuf 6 的 descriptors 兼容错误，临时使用纯 Python Protobuf 实现后又因 NumPy 2 缺少 `np.bool8` 失败。将 `tensorboard 2.20.0` 及 `absl-py 1.4.0`、`grpcio 1.74.0`、`Markdown 3.8.2`、`tensorboard-data-server 0.7.2` 的官方 wheel 按 SHA-256 核验后放入项目隔离目录，成功导入 `SummaryWriter`。原解释器包未替换。 [TensorBoard NumPy 2 兼容说明](https://github.com/tensorflow/tensorboard/releases/tag/2.18.0) · [2.20.0 发布包](https://pypi.org/project/tensorboard/2.20.0/)
- 已按 PyPI SHA-256 核验并加入 `kornia 0.6.12`、`imageio 2.37.0`、`loralib 0.1.2`、`timm 0.6.12`、`scikit-image 0.25.2`、`albumentations 1.1.0`、`lmdb 1.7.3`、`lazy-loader 0.4`、`tifffile 2025.5.10`。Qudida 0.0.4 使用上游固定 commit `cc10727852b2cbb2a7a47dd9c6302f3c1fb94181`，核验 Git blob 后加入。完整导入已越过 TensorBoard 与这些依赖，在上游数据增强模块导入 `dlib` 时停下。最新异常见 [`detector-import-dec11.log`](../experiments/ftcn_physics/phase0/detector-import-dec11.log)。
- 环境候选为 conda-forge 的 Windows x86-64、Python 3.10 CPU `dlib` 构建，由 conda 解析原生库依赖。当前已验证的是带权重的骨干，完整 FTCN 和数据集训练仍未运行。 [conda-forge 构建](https://anaconda.org/conda-forge/dlib-cpu/files)

```powershell
$python = 'C:\Users\yt_\.conda\envs\py310\python.exe'
& $python -B 'experiments/ftcn_physics/phase0/probe_upstream.py' backbone `
    --weights 'vendor/DeepfakeBench/training/pretrained/I3D_8x8_R50.pth'
```

### FTCN 完整运行时验收

原仓库的 `detectors` 注册入口会同时导入其他检测器，目前仍有 `dlib` 依赖缺口。独立启动器复用上游的注册对象，并只加载 FTCN 及其实际依赖，保留原仓库文件。以官方权重完成随机输入 CPU 前向和 FF++ C23 CUDA 实际训练、检查点重载与评估。首轮 AMP 概率 BCE 出现饱和，切换到同一分类头的 sigmoid 前 logit 和 float32 `BCEWithLogits` 后，小样本 20 次更新全部通过。具体配置、指标和复现命令见 [RESULTS_REPORT.md](RESULTS_REPORT.md)。

预处理采用本机 `tobacco-api` Python 3.11 环境中的 PyAV 14.2 和 OpenCV contrib 4.10。OpenCV Zoo 的 YuNet 2023mar ONNX 已按上游 LFS SHA-256 核对，模型哈希 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`。首轮 RGB 裁剪产物通过尺寸、时间顺序和样本数校验。 [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
