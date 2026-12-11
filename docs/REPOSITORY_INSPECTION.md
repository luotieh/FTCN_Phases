# Phase 0 · FTCN 仓库检查

检查更新于 2026-12-11（北京时间）。**DeepfakeBench 已在 `vendor/DeepfakeBench` 完成固定版本本地检出。Phase 0 尚未通过。** 官方初始化权重已严格加载到骨干，完整环境导入和真实数据仍待核验。

## 工作区和版本

- 项目目录为 `C:\Users\yt_\Desktop\Passive-Early-Deepfake-Detection`。项目根目录没有 Git commit，DeepfakeBench 使用 `vendor/DeepfakeBench` 中独立的 Git 仓库。
- 已从 GitHub 读取 DeepfakeBench `main` 在检查时的 commit `f188b1c105465e2e5377eb536a95022ae0e4522d`。8 个关键源码与配置文件按该 commit 重取后，Git blob SHA 与初查一致。以下结论来自该固定版本的静态检查。 [DeepfakeBench commit](https://github.com/SCLBD/DeepfakeBench/commit/f188b1c105465e2e5377eb536a95022ae0e4522d)
- 本机执行 `git ls-remote https://github.com/SCLBD/DeepfakeBench.git HEAD` 时，配置的本机代理 `127.0.0.1:7890` 不可连接。命令级禁用 Git HTTP 代理后报告 `getaddrinfo() thread failed to start`。`curl.exe --noproxy '*' -I --max-time 8 https://codeload.github.com/SCLBD/DeepfakeBench/zip/refs/heads/main` 同样未能解析。未改动全局代理或上游文件。

### SSH 复查

按要求改用系统 OpenSSH 复查 GitHub 的标准 SSH 端口和官方备用 443 端口，并让 Git 直接调用系统 `ssh.exe`，避开 Git 自带的 MSYS shell 启动错误。

```powershell
ssh -T -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=yes git@github.com
ssh -T -p 443 -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=yes git@ssh.github.com
Resolve-DnsName github.com -Type A -DnsOnly -QuickTimeout
Resolve-DnsName ssh.github.com -Type A -DnsOnly -QuickTimeout
$env:GIT_SSH = 'C:/Windows/System32/OpenSSH/ssh.exe'
$env:GIT_SSH_VARIANT = 'ssh'
git ls-remote ssh://git@ssh.github.com:443/SCLBD/DeepfakeBench.git HEAD
```

两个 SSH 主机名均未解析。系统 DNS 查询均返回「拒绝访问」，Git SSH 远程探测也在解析 `ssh.github.com` 时退出。复查本机代理端口的连接也返回 `AccessDenied`。当前没有 SSH 握手或认证测试结果，未改动密钥、主机信任记录或全局 Git 配置。 [GitHub 官方 SSH 443 说明](https://docs.github.com/en/authentication/troubleshooting-ssh/using-ssh-over-the-https-port)

### 本地检出恢复与验收

GitHub 仓库主页可访问，浏览器的 ZIP 下载在跳转到 `codeload.github.com` 后返回 `ERR_BLOCKED_BY_CLIENT`。随后通过 GitHub 连接器读取固定 commit 的完整目录树及 242 个 blob，验证了每个文件的字节数和 Git blob SHA-1，再用原始签名提交数据恢复为单 commit 浅仓库。整棵树哈希为 `d162fbcf90b8c64ddffa023a34163bac44ad60e3`，HEAD 为 `f188b1c105465e2e5377eb536a95022ae0e4522d`。工作区干净，`git fsck --full` 通过。`origin` 配置为 GitHub SSH 443，远程访问仍受限。 [上游固定 commit](https://github.com/SCLBD/DeepfakeBench/commit/f188b1c105465e2e5377eb536a95022ae0e4522d)

在项目根目录可复核本地检出：

```powershell
git -C vendor/DeepfakeBench log -1 --format='%H %T %s'
git -C vendor/DeepfakeBench status --short --branch
git -C vendor/DeepfakeBench fsck --full
git -C vendor/DeepfakeBench ls-files | Measure-Object -Line
```

本地 `py310` 检查通过了 FTCN、Transformer、Dataset 和 train/test 共 5 个 Python 文件的 AST 解析，并解析了 `ftcn.yaml`。已补齐骨干与 TensorBoard 相关依赖并通过官方预训练 I3D 骨干严格加载与 GPU 前向。完整 `FTCNDetector` 导入复测现在停在 `dlib`，剪裁卷积和 Temporal Transformer 之后的完整 FTCN 仍未运行。详见[环境报告](ENVIRONMENT_REPORT.md)。

## 上游调用链与接口

| 入口 | 核验结果 | 源码 |
|---|---|---|
| `training/train.py`、`training/test.py` | 读取 detector YAML 与全局配置，按 `model_name` 查注册表。训练入口构造训练 loader 和 `mode='test'` 的评估 loader，`Trainer` 可按该评估结果存最佳权重。测试入口对权重严格加载 | [train.py](https://github.com/SCLBD/DeepfakeBench/blob/f188b1c105465e2e5377eb536a95022ae0e4522d/training/train.py#L224) · [test.py](https://github.com/SCLBD/DeepfakeBench/blob/f188b1c105465e2e5377eb536a95022ae0e4522d/training/test.py#L148) · [trainer.py](https://github.com/SCLBD/DeepfakeBench/blob/f188b1c105465e2e5377eb536a95022ae0e4522d/training/trainer/trainer.py#L375) |
| `training/detectors/ftcn_detector.py` | 注册名为 `ftcn`。使用 SlowFast 单路径 I3D 配置的 3D R50，按实现收缩空间卷积核并调整池化，跳过 `s5`，将 `s4` 的 1024 通道交给空间平均池化和单层 Temporal Transformer，分类后接 sigmoid | [detector](https://github.com/SCLBD/DeepfakeBench/blob/f188b1c105465e2e5377eb536a95022ae0e4522d/training/detectors/ftcn_detector.py#L133) · [SlowFast ResNet](https://github.com/SCLBD/DeepfakeBench/blob/f188b1c105465e2e5377eb536a95022ae0e4522d/training/detectors/utils/slowfast/models/video_model_builder.py) |
| 张量契约 | 按源码推导，`batch['image']` 为 `[B,T,3,224,224]`，模型转为 `[B,3,T,224,224]`。头部预期池化特征为 `[B,1024,T,1,1]`，每 clip 返回 `[B,1]` 的 `cls` 和 `prob`。标签为长度 `B` 的 0/1，损失为 sigmoid 概率上的 BCE。YAML 虽写 `cross_entropy`，构造器实际直接设定 `nn.BCELoss()`。实际模型形状待运行确认 | [输入、损失与输出](https://github.com/SCLBD/DeepfakeBench/blob/f188b1c105465e2e5377eb536a95022ae0e4522d/training/detectors/ftcn_detector.py#L171) · [分类头](https://github.com/SCLBD/DeepfakeBench/blob/f188b1c105465e2e5377eb536a95022ae0e4522d/training/detectors/ftcn_detector.py#L271) |
| 时序边界 | `TimeTransformer` 在 FTCN 路径中未传时间遮罩，注意力覆盖完整 clip。只允许在整段 clip 可用后评分，本实验沿用离线定位 | [Attention](https://github.com/SCLBD/DeepfakeBench/blob/f188b1c105465e2e5377eb536a95022ae0e4522d/training/networks/time_transformer.py#L54) |
| 预处理与 Dataset | 默认每视频等间隔保存 32 帧，走 dlib 人脸 crop。Dataset 读帧路径 JSON 或 LMDB，按帧号排序，在保存的帧列表中取 clip。相邻列表项可能跨越原视频多帧。读图异常会递归取第 0 样本，评估前需显式检查路径与失败状态 | [preprocess.py](https://github.com/SCLBD/DeepfakeBench/blob/f188b1c105465e2e5377eb536a95022ae0e4522d/preprocessing/preprocess.py#L259) · [preprocessing config](https://github.com/SCLBD/DeepfakeBench/blob/f188b1c105465e2e5377eb536a95022ae0e4522d/preprocessing/config.yaml#L11) · [Dataset](https://github.com/SCLBD/DeepfakeBench/blob/f188b1c105465e2e5377eb536a95022ae0e4522d/training/dataset/abstract_dataset.py#L198) |
| 视频级聚合 | clip 模式下，`Trainer` 交给指标函数的是帧路径列表和逐 clip 分数。该分支直接取 `video_auc=auc`，多 clip 时没有按源视频汇总。项目需保存稳定 `video_id` 并先做统一聚合，主实验按计划优先验证平均 logit | [trainer.py](https://github.com/SCLBD/DeepfakeBench/blob/f188b1c105465e2e5377eb536a95022ae0e4522d/training/trainer/trainer.py#L419) · [metrics/utils.py](https://github.com/SCLBD/DeepfakeBench/blob/f188b1c105465e2e5377eb536a95022ae0e4522d/training/metrics/utils.py#L71) |
| 初始化和 checkpoint | 默认初始化文件为 `training/pretrained/I3D_8x8_R50.pth`。构造器先严格载入 I3D 参数，再替换部分卷积并换用新分类头。已核验官方权重文件并验证严格加载到 I3D 骨干，完整 FTCN 构造器尚待验证 | [加载顺序](https://github.com/SCLBD/DeepfakeBench/blob/f188b1c105465e2e5377eb536a95022ae0e4522d/training/detectors/ftcn_detector.py#L135) · [官方训练初始化权重](https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.3/I3D_8x8_R50.pth) |

## 与 ICCV 2021 论文的差异

| 项目 | 论文或作者实现 | DeepfakeBench 固定版本 |
|---|---|---|
| 片段 | 论文表 1 为 32 帧、224²，§4.5 表 7 讨论了 16/32/64 帧的取舍 | YAML 为 16 帧、224² |
| Temporal Transformer | §4.1 为一层、12 heads、隐藏维 1024、MLP 2048 | 实际 FTCN 头为一层、16 heads、1024、2048 |
| 优化 | §4.1 为 batch 32、momentum SGD、weight decay `1e-4`，前 10 epoch 从 0.01 升至 0.1，后 90 epoch 余弦降至 0 | YAML 为 batch 8、Adam `2e-4`、weight decay `5e-4`、scheduler 为 null，`nEpochs: 10`。当前入口以包含上界的循环运行，起始 0 时对应 11 次 epoch 循环 |
| 压缩、初始化 | §4.1 使用 FF++ HQ。论文报告从头训练可行 | YAML 使用 `c23` 并指定 I3D 初始化权重 |
| 测试与选模 | §4.1 报告视频级 AUC，Celeb‑DF‑v2 属于泛化评估。作者公开推理例程会输出 clip 概率的平均值 | YAML 配置 Celeb‑DF‑v2 为训练内评估集。实际训练入口把评估集用于选模，且指标函数在 clip 模式下未完成视频聚合 |

来源为 [FTCN 论文 §4.1](https://arxiv.org/pdf/2108.06693#page=5)、[表 1](https://arxiv.org/pdf/2108.06693#page=4)、[表 7](https://arxiv.org/pdf/2108.06693#page=8)、[作者推理例程](https://github.com/yinglinzheng/FTCN/blob/master/test_on_raw_video.py#L150) 和 [DeepfakeBench FTCN YAML](https://github.com/SCLBD/DeepfakeBench/blob/f188b1c105465e2e5377eb536a95022ae0e4522d/training/config/detector/ftcn.yaml)。

## 运行记录与进入 Phase 1 的条件

已执行本地 Git 检查、两种代理配置的远程探测，以及固定 commit 源码读取和比对。静态断言重跑通过 7 项，覆盖注册名与 YAML 冲突、运行时 sigmoid/BCE、clip 指标未分组、训练内调用外部评估集、完整片段注意力、稀疏预处理、读图失败回退。CUDA、解码和划分结果分别见[环境报告](ENVIRONMENT_REPORT.md)和[数据报告](DATASET_STATUS.md)。

Phase 0 新增三份报告以及 `experiments/ftcn_physics/phase0/` 下的探针和原始输出。DeepfakeBench 检出已验收，官方权重已通过骨干探针。Phase 1–6 尚未开始。启动前需补齐完整训练依赖，核验三项 P0 数据及授权。基线适配应显式选 `ftcn`，限定 FF++ val 选模与定阈值，并按视频 ID 汇总后再独立测 FF++ test。保留原 YAML 和原实现。

### Phase 1 的最小 FTCN-RGB 检查命令

以下命令是 Phase 1 预案，本次未运行。从已检出的 DeepfakeBench 根目录执行，使用已验证依赖和官方初始化文件的 GPU 环境。命令只对一个确定性输入做架构检查，后续仍需真实两类样本的 DataLoader、checkpoint 回读和视频级指标测试。

```powershell
$python = 'C:\Users\yt_\.conda\envs\py310\python.exe'
git rev-parse HEAD
& $python -c 'import sys, torch, yaml; sys.path.insert(0, "training"); from detectors.ftcn_detector import FTCNDetector; cfg = yaml.safe_load(open("training/config/detector/ftcn.yaml", encoding="utf-8")); torch.manual_seed(cfg["manualSeed"]); torch.cuda.reset_peak_memory_stats(); model = FTCNDetector(cfg).cuda().train(); x = torch.rand(1, cfg["clip_size"], 3, cfg["resolution"], cfg["resolution"], device="cuda") * 2 - 1; batch = {"image": x, "label": torch.ones(1, device="cuda", dtype=torch.long)}; out = model(batch); loss = model.get_losses(batch, out)["overall"]; assert out["prob"].shape == (1, 1) and torch.isfinite(loss).item(); loss.backward(); grads = [p.grad for p in model.parameters() if p.grad is not None]; assert grads and all(torch.isfinite(g).all().item() for g in grads); torch.cuda.synchronize(); print("loss", loss.item(), "peak MiB", torch.cuda.max_memory_allocated() / 2**20)'
```
