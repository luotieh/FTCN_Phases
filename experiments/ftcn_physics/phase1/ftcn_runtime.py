"""Load the upstream FTCN without running the registry's other detectors."""

from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType

import yaml


ROOT = Path(__file__).resolve().parents[3]
TRAINING = ROOT / "vendor" / "DeepfakeBench" / "training"
WEIGHTS = TRAINING / "pretrained" / "I3D_8x8_R50.pth"


def load_ftcn():
    dependencies = ROOT / "vendor" / "ftcn_dependencies"
    sys.path[:0] = [str(path) for path in sorted(dependencies.glob("*")) if path.is_dir()] + [str(TRAINING)]
    registry = import_module("metrics.registry")

    # FTCN imports these package-level registries. Expose the upstream instances
    # while loading the actual FTCN and its child modules from the pinned source.
    for name, key in (("detectors", "DETECTOR"), ("networks", "BACKBONE"), ("loss", "LOSSFUNC")):
        if name in sys.modules:
            raise RuntimeError(f"The FTCN-only launcher needs a fresh process ({name} is already loaded)")
        package = ModuleType(name)
        package.__package__ = name
        package.__path__ = [str(TRAINING / name)]
        setattr(package, key, getattr(registry, key))
        sys.modules[name] = package
    import_module("loss.cross_entropy_loss")
    import_module("detectors.ftcn_detector")

    with (TRAINING / "config" / "detector" / "ftcn.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    config.update(model_name="ftcn", pretrained=str(WEIGHTS), use_data_augmentation=False)
    return registry.DETECTOR["ftcn"], config
