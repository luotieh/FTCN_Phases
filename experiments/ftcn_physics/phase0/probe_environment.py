"""Run small hardware and decoder checks without accessing experiment data."""

import argparse
import io
import platform
import sys


def check_cuda():
    import torch

    print(f"torch={torch.__version__}, CUDA={torch.version.cuda}, cuDNN={torch.backends.cudnn.version()}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this interpreter")
    torch.manual_seed(17)
    layer = torch.nn.Conv3d(3, 4, kernel_size=(3, 1, 1), padding=(1, 0, 0)).cuda()
    x = torch.rand(1, 3, 4, 16, 16, device="cuda")
    result = layer(x)
    loss = result.square().mean()
    loss.backward()
    torch.cuda.synchronize()
    assert result.shape == (1, 4, 4, 16, 16)
    assert layer.weight.grad is not None
    assert torch.isfinite(layer.weight.grad).all().item()
    print(f"PASS CUDA Conv3d forward/backward on {torch.cuda.get_device_name()}, shape={tuple(result.shape)}")


def check_video():
    import av
    import cv2
    import numpy as np

    print(f"av={av.__version__}, OpenCV={cv2.__version__}, numpy={np.__version__}")
    sample = io.BytesIO()
    with av.open(sample, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=25)
        stream.width = stream.height = 64
        stream.pix_fmt = "yuv420p"
        for index in range(4):
            image = np.full((64, 64, 3), 24 + 30 * index, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    sample.seek(0)
    with av.open(sample) as container:
        stream = container.streams.video[0]
        frames = list(container.decode(stream))
        assert stream.average_rate == 25
        assert len(frames) == 4
        assert all((frame.width, frame.height) == (64, 64) for frame in frames)
        timestamps = [float(frame.pts * frame.time_base) for frame in frames]
        assert np.allclose(timestamps, np.arange(4) / 25)
        assert all(np.diff([frame.to_ndarray(format="rgb24").mean() for frame in frames]) > 0)
        print(f"PASS MPEG-4 round trip, decoded frames={len(frames)}, PTS seconds={timestamps}")

    tvl1 = cv2.optflow.DualTVL1OpticalFlow_create()
    image = np.random.default_rng(17).integers(0, 256, (64, 64), dtype=np.uint8)
    image = cv2.GaussianBlur(image, (5, 5), 0)
    moved = cv2.warpAffine(image, np.float32([[1, 0, 2], [0, 1, 0]]), (64, 64))
    flow = tvl1.calc(image, moved, None)
    assert flow.shape == (64, 64, 2) and flow.dtype == np.float32
    assert np.isfinite(flow).all()
    dx, dy = np.median(flow[12:-12, 12:-12], axis=(0, 1))
    assert abs(dx - 2) < 0.5 and abs(dy) < 0.5
    print(f"PASS CPU TV-L1 horizontal translation, median dx={dx:.3f}, dy={dy:.3f} px")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=("cuda", "video"))
    args = parser.parse_args()
    print(f"{platform.platform()}, Python {platform.python_version()}, {sys.executable}")
    if args.check == "cuda":
        check_cuda()
    else:
        check_video()
