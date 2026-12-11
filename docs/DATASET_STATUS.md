# Phase 0 · 数据集状态

更新于 2026-12-11（北京时间）。按实验计划 §3.4，主实验启动前需取得并核验 FF++ C23、Celeb‑DF‑v2 和 DFDC Preview。FF++ 已通过 EU2 单条原视频下载和解码。三套主数据的全量验收仍待完成。

## 实际盘点

| 数据 | 本次可核验视频数 | 数据统计状态 | 授权或缺项 |
|---|---:|---|---|
| FF++ C23 | 1 | `585.mp4` 匹配官方 `val` 划分，内部标签为 `0` | 用户已提供获批脚本。完整原片及四种伪造视频待到货并核验 |
| Celeb‑DF‑v2 | 0 | 实际总数、Real/Fake 和官方测试列表匹配待核验 | 缺视频根目录与 `List_of_testing_videos.txt`。官方在接受申请后发下载链接 |
| DFDC Preview | 0 | 实际总数、Real/Fake 和官方 `set` 字段待核验 | 缺 Preview 视频及其 `dataset.json`，还需确认获授权版本。Meta 页面公示 AWS 访问前置条件 |
| FF++ C40、FaceShifter、DeeperForensics‑1.0 | 0 | 扩展样本未核验 | Phase 0 内记录为未发现，不影响启动条件判定 |

表中数值是已发现并能确认归属的视频数。全量解码失败数与重复视频数尚未测量。项目文献目录发现了 DeePhyV2 图件中的 FaceShifter 命名示例，其归属与计划所需的 FaceShifter 评测版未能对应，未纳入统计。上游文档记载的发行规模仅用于核对版本。

官方来源为 [FaceForensics++ 授权及下载说明](https://github.com/ondyari/FaceForensics#access)、[Celeb‑DF 申请和数据结构](https://github.com/yuezunli/celeb-deepfakeforensics#download)、[Meta DFDC 版本及访问条件](https://ai.meta.com/datasets/dfdc/) 和 [DFDC Preview 论文](https://arxiv.org/abs/1910.08854)。

## 标签证据与后续核对

| 数据 | 已定位的标签来源 | 收到文件后验证 |
|---|---|---|
| FF++ C23 | 官方 train/val/test 源 ID 对和四种方法的目录规范。上游配置将 `FF-real` 映射为 0，将 `FF-DF`、`FF-F2F`、`FF-FS`、`FF-NT` 映射为 1 | 核对原始视频可读性、两端源 ID 和方法，并确保同一视频及派生数据只落在一个 split。单独排除其他数据集，如 DFD |
| Celeb‑DF‑v2 | 官方发行说明列出 `Celeb-real`、`YouTube-real`、`Celeb-synthesis` 和随包测试列表。DeepfakeBench 映射 `CelebDFv2_real=0`、`CelebDFv2_fake=1` | 逐行读取发行列表中的标签和路径，并与原始文件、目录类别交叉核对；记录未知、缺失、冲突项 |
| DFDC Preview | 上游 `DFDCP` 分支读取原始 `dataset.json` 的 `label` 和 `set`，对应 `DFDCP_Real=0`、`DFDCP_FakeA/FakeB=1` | 检查该包确为 Preview，据原标签、方法和 split 字段核对视频。保留原始 `set`，由实验协议明确外测范围，避免误用完整 DFDC 数据 |

DeepfakeBench 的参考映射见 [train_config.yaml](https://github.com/SCLBD/DeepfakeBench/blob/f188b1c105465e2e5377eb536a95022ae0e4522d/training/config/train_config.yaml#L10) 和 [rearrange.py](https://github.com/SCLBD/DeepfakeBench/blob/f188b1c105465e2e5377eb536a95022ae0e4522d/preprocessing/rearrange.py#L298)。这些映射尚未对本地真实视频运行。

## 已运行的 FF++ 官方划分检查

从 FaceForensics 官方 GitHub 固定 commit `b952e41cba017eb37593c39e12bd884a934791e1` 读取 `dataset/splits/{train,val,test}.json`。解析每组双元素配对，检查每个 ID 均由三位数字组成，验证组内唯一性及两两交集。初查与固定 commit 返回的文件 Git blob SHA 一致。

| Split | 官方配对数 | 唯一源视频 ID 数 | Git blob SHA |
|---|---:|---:|---|
| train | 360 | 720 | `979240f9091412ad17b998ab7b06899e54c3b771` |
| val | 70 | 140 | `731b584efea371a81a55c59b3200c2b1320d72f4` |
| test | 70 | 140 | `854b8019a5e279473ac41671d0946b8476920d6b` |

**通过。** 源 ID 的 `train ∩ val`、`train ∩ test`、`val ∩ test` 均为 0。这项测试只覆盖官方 split 文件，真实文件的跨分割重复及伪造双源映射仍待检查。 [官方固定版本 split](https://github.com/ondyari/FaceForensics/tree/b952e41cba017eb37593c39e12bd884a934791e1/dataset/splits)

## 本地搜索命令与待验收项

项目根目录以及 `E:\Dataset`、`E:\Models`、`E:\Desktop`、`E:\Downloads`、`E:\Files`、`E:\BaiduNetdiskDownload`、`C:\Users\yt_\Downloads`、相邻 `fakeVideo`、`projects`、`papers of fogeryDetection` 已执行最多四层的命名搜索。`D:\` 的根目录列表未显示可用数据。未对未挂载位置或远程机器做检查。

```powershell
$roots = @('.', 'E:\Dataset', 'E:\Models', 'E:\Desktop', 'E:\Downloads',
    'E:\Files', 'E:\BaiduNetdiskDownload', 'C:\Users\yt_\Downloads',
    '..\fakeVideo', '..\projects', '..\papers of fogeryDetection')
foreach ($root in $roots) {
    if (Test-Path -LiteralPath $root) {
        Get-ChildItem -LiteralPath $root -Recurse -Depth 4 -Force -ErrorAction SilentlyContinue |
            Where-Object Name -Match 'DeepfakeBench|FTCN|FaceForensics|Celeb[-_ .]*DF|DFDC|DeeperForensics|FaceShifter|ffpp' |
            Select-Object -ExpandProperty FullName
    }
}
```

收到已授权数据的根目录后，先只读盘点，抽样解码并对照带版本的原始元数据，再生成真实 manifest。需要记录视频数量、真伪与 split 分布、PTS、解码失败、缺失、内容重复及同源跨 split 的核查结果。在完成这些检查前，启动门槛未满足，本阶段未生成实验 manifest。

## 2026-12-11 数据预检进展

新增 [`check_data.py`](../experiments/ftcn_physics/phase0/check_data.py)。程序只读三套数据，核对目录与发行清单，按划分及内部标签计数，列出缺文件、额外视频以及每组抽样解码结果和第一帧 PTS。FF++ 使用仓库中固定版本的官方 split，核对原始视频和同一对源视频生成的双方向伪造路径。Celeb‑DF‑v2 核对 518 条官方测试条目及其原始标签。DFDC Preview 读取 `dataset.json` 的 `label`、`set` 字段，核对发行目录类别与视频文件。

```powershell
& 'C:\Users\yt_\.conda\envs\tobacco-api\python.exe' -B `
    'experiments/ftcn_physics/phase0/check_data.py' `
    --ffpp 'E:\Dataset\FaceForensics++' `
    --celeb-df 'E:\Dataset\Celeb-DF-v2' `
    --dfdc-preview 'E:\Dataset\DFDC-Preview'
```

示例根目录需替换为实际位置。FF++ 官方 split 文件的 SHA-256 分别为：

| 文件 | SHA-256 |
|---|---|
| `train.json` | `e59386911255e6fb0a79a7808ec2210536b8c0474268342694c4bca766d1b347` |
| `val.json` | `b48cc511f66938e05356aaa9c67e150b1e3638c355db3d745225b0022884b36e` |
| `test.json` | `886f5a0da623c25820692e0d8dc33d197ddb1db527a7f1cfcb9bcbca60fe4f40` |

通过了 FF++ 官方 split 展开为 5,000 条期望路径的测试，另用临时样本验证了 Celeb 原始标签映射、冲突拒绝、Preview 清单解析、缺文件检测、首帧 PTS 和损坏视频处理。5,000 是期望路径数，临时样本只用于验证代码。复查时数据盘和项目内都未发现三项主数据，实际执行仍返回 `missing_root`。发行清单与样本预检完成后，还需运行全量重复内容与同源分割检查。

### 官方获取路线

| 数据 | 推荐获取方式 | 到货时需要确认 |
|---|---|---|
| FF++ C23 | 使用用户上传的 v4 脚本，已确认 EU2 可下载 C23 原片。完整数据分组下载前核对四种伪造类型的授权范围。 [官方入口](https://github.com/ondyari/FaceForensics#access) · [使用条款](https://kaldir.vc.in.tum.de/faceforensics_tos.pdf) | `original`、Deepfakes、Face2Face、FaceSwap、NeuralTextures 的 `c23` 原 MP4。获批脚本的 `-h` 已核验。逐项选 `-d`，使用 `-c c23 -t videos`。 [官方脚本说明](https://github.com/ondyari/FaceForensics/blob/master/dataset/README.md) |
| Celeb‑DF‑v2 | 作者仓库提供 Google 和腾讯问卷。建议使用腾讯入口申请 v2，批准后使用发放的下载链接。 [作者仓库](https://github.com/yuezunli/celeb-deepfakeforensics#download) · [腾讯问卷](https://wj.qq.com/s2/8540155/b5d9/) | 原视频目录和 `List_of_testing_videos.txt`。测试按官方 518 条清单核对。 |
| DFDC Preview | Meta 导向的 `dfdc.ai` 浏览器实测可打开登录页。官方列有 AWS 账号及 IAM 前置条件，已获访问权限后通过平台选择 **Preview**。 [Meta 官方说明](https://ai.meta.com/datasets/dfdc/) · [官方登录](https://dfdc.ai/login) | `dataset.json` 与原始视频。全量 Kaggle 竞赛版与 Preview 的版本和样本范围不同。 |

DeepfakeBench 提供三项数据的预处理 RGB/LMDB，说明为每视频 32 个已裁剪帧。它可用于获准后的 RGB 工程验证。FTCN-Physics 的像素残差、光流及相位表征要从连续解码帧计算，再按共同时间索引取样，因此 Phase 0 主数据仍按原始 MP4 验收。 [DeepfakeBench 数据说明](https://github.com/SCLBD/DeepfakeBench#2-download-data)

### FF++ v4 链接核验

2026-12-11（北京时间）收到用户提供的 TUM 脚本地址。浏览器访问该地址返回 `ERR_BLOCKED_BY_CLIENT`，复查本地下载目录也未发现生成的 `.py` 文件。脚本内容、版本哈希和 EU2 媒体端点均未实测，FF++ 视频下载尚未开始。 [用户提供的 v4 地址](https://kaldir.vc.in.tum.de/faceforensics_download_v4.py)

脚本文件到位后，先读取代码并运行 `-h`。若参数与官方文档及项目讨论中的 v4 一致，先用 `-d original -c c23 -t videos --server EU2 --num_videos 1` 下载单条样本，核验文件大小、解码和 PTS。`original` 是首条视频的连通性验证，整套 C23 仍需确认四种伪造类型和官方划分。现场磁盘检查为 `C:` 剩余约 17 GiB、`E:` 剩余约 967 GiB。全量数据优先放已有写入权限的大盘数据目录。 [官方参数说明](https://github.com/ondyari/FaceForensics/blob/master/dataset/README.md) · [官方仓库的 v4 参数讨论](https://github.com/ondyari/FaceForensics/issues/100)

### FF++ v4 附件及首条 C23 原视频验收

用户提供的脚本为 10,727 字节，SHA-256 为 `5d0b220ad0c88bba9d80f45426aef48a89d182e88956ded85c8a9d310f8d04d0`。源码和 `-h` 已检查。离线模拟确认单视频参数只交付一个 MP4 下载项，写入 `original_sequences/youtube/c23/videos`。真实 EU2 的 HEAD 探测先超时，按脚本实际路径发出的 GET 返回 500 个源视频配对。随后用原脚本、每个连接 30 秒超时执行单原片下载，进程退出码为 0。

```powershell
$phase = 'experiments/ftcn_physics/phase0/ffpp_acquisition'
$python = 'C:\Users\yt_\.conda\envs\py310\python.exe'
& $python -B "$phase/faceforensics_download_v4.py" "$phase/original_smoke" `
    -d original -c c23 -t videos --server EU2 --num_videos 1
```

下载的 `585.mp4` 为 H.264，1,626,367 字节，分辨率 1280×720，平均帧率 30 fps。PyAV 完整解码 359 帧。PTS 从 0 到约 11.933 秒，严格递增。文件 ID 匹配官方 `val`，内部标签 `0`。文件 SHA-256 为 `0bec823c4ffd8e72102ab953a522a224f694b7ab7194d6e8b7c74a8e878a05ab`。原始输出为 [下载日志](../experiments/ftcn_physics/phase0/ffpp_acquisition/eu2-original-smoke.log) 和 [解码记录](../experiments/ftcn_physics/phase0/ffpp_acquisition/first-video-report.json)。

整库预检计数为 5,000 个预期路径、1 个匹配视频、4,999 个缺失、0 个清单外视频，按预期返回 `incomplete`。该单视频记录通过了连通性、路径、划分和解码检查。整库去重、四类伪造视频及另外两个 P0 数据仍待核验。

### FF++ C23 专项检查

本轮实验范围为 FF++。EU2 提供的 500 组源视频配对与官方 train、val、test 划分完全吻合。标签通过该划分和官方发布路径映射，真实视频为 `0`，四种伪造视频为 `1`，每个伪造配对包含两个方向。源视频 ID 不跨 split。整库预期包括 3,600 个训练视频、700 个验证视频和 700 个测试视频。

2026-12-11（北京时间）完成 60 个 C23 视频的下载与首帧 PTS 检查，下载失败 0。每个 split 采用种子 17 抽取两组源视频配对，共 4 真和 16 假。60 个文件合计 103,859,526 字节，按样本均值估算整库 MP4 约 8.06 GiB。整库下载已启动，实际进度和失败项以 `full_c23.jsonl` 为准。

```powershell
$base = 'experiments/ftcn_physics'
$python = 'C:\Users\yt_\.conda\envs\tobacco-api\python.exe'
& $python -B "$base/phase0/ffpp_acquisition/acquire_c23.py" "$base/data/FaceForensics++" `
    --log "$base/phase0/ffpp_acquisition/pilot.jsonl" --pilot-pairs 2 --workers 6
& $python -B "$base/phase0/ffpp_acquisition/acquire_c23.py" "$base/data/FaceForensics++" `
    --log "$base/phase0/ffpp_acquisition/full_c23.jsonl" --workers 8
```
