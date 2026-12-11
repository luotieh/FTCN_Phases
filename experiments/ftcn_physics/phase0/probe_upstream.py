"""Probe the unmodified DeepfakeBench import or I3D backbone on CUDA."""

import argparse
import ast
from pathlib import Path
import sys


def probe_backbone(training, weights):
    import torch

    sys.path.insert(0, str(training / "detectors" / "utils"))
    from slowfast.config.defaults import get_cfg
    from slowfast.models.video_model_builder import ResNet

    detector = training / "detectors" / "ftcn_detector.py"
    declarations = ast.parse(detector.read_bytes(), filename=str(detector)).body
    settings = next(
        ast.literal_eval(declaration.value)
        for declaration in declarations
        if isinstance(declaration, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "config_text" for target in declaration.targets)
    )
    config = get_cfg()
    config.merge_from_str(settings)
    config.NUM_GPUS = 1
    torch.manual_seed(17)
    backbone = ResNet(config)
    if weights is not None:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        state = {name.replace("resnet.", ""): value for name, value in state.items()}
        state["head.projection.weight"] = state["head.projection.weight"][:1, :]
        state["head.projection.bias"] = state["head.projection.bias"][:1]
        backbone.load_state_dict(state, strict=True)
        print(f"PASS strict checkpoint load: {len(state)} state entries from {weights.name}")
    backbone.cuda().eval()
    shape = (1, 3, config.DATA.NUM_FRAMES, config.DATA.TRAIN_CROP_SIZE, config.DATA.TRAIN_CROP_SIZE)
    with torch.inference_mode():
        result = backbone([torch.zeros(shape, device="cuda")])
        assert result.shape == (1, 1) and torch.isfinite(result).all().item()
    print(f"PASS upstream I3D backbone forward: {shape} -> {tuple(result.shape)} on {torch.cuda.get_device_name()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=("backbone", "detector-import"))
    parser.add_argument("--weights", type=Path, help="Optional I3D initialization checkpoint for the backbone probe")
    args = parser.parse_args()
    if args.weights is not None and args.component != "backbone":
        parser.error("--weights requires the backbone probe")
    root = Path(__file__).resolve().parents[3]
    training = root / "vendor" / "DeepfakeBench" / "training"
    dependencies = root / "vendor" / "ftcn_dependencies"
    sys.path[:0] = [str(path) for path in sorted(dependencies.iterdir()) if path.is_dir()] + [str(training)]
    if args.component == "detector-import":
        from detectors.ftcn_detector import FTCNDetector

        print(f"PASS detector import: {FTCNDetector.__name__}")
    else:
        probe_backbone(training, args.weights)


if __name__ == "__main__":
    main()
