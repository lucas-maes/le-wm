"""Optional single-device Ascend support for Lightning and planning."""

import torch
from lightning.pytorch.accelerators import Accelerator
from lightning.pytorch.plugins.precision import MixedPrecision
from lightning.pytorch.strategies import SingleDeviceStrategy


def npu_device(device: str) -> torch.device:
    """Register the PyTorch backend before parsing an NPU device string."""
    try:
        import torch_npu  # noqa: F401
    except ModuleNotFoundError as error:
        if error.name != "torch_npu":
            raise
        raise RuntimeError(
            "Ascend requires torch_npu matching your PyTorch build"
        ) from error

    if not torch.npu.is_available():
        raise RuntimeError("No Ascend NPU available. Check CANN and device visibility.")
    return torch.device(device)


class NPUAccelerator(Accelerator):
    """Use the first visible Ascend device for single-process training."""

    training_device = "npu:0"

    @staticmethod
    def name() -> str:
        return "npu"

    @staticmethod
    def is_available() -> bool:
        return hasattr(torch, "npu") and torch.npu.is_available()

    @staticmethod
    def auto_device_count() -> int:
        return 1

    @staticmethod
    def parse_devices(devices) -> int:
        if devices != 1:
            raise ValueError("Single-NPU training requires trainer.devices=1 or auto")
        return 1

    @classmethod
    def get_parallel_devices(cls, devices: int) -> list[torch.device]:
        return [npu_device(cls.training_device)]

    def setup_device(self, device: torch.device) -> None:
        torch.npu.set_device(device)

    def teardown(self) -> None:
        torch.npu.empty_cache()


def npu_trainer_kwargs(trainer) -> dict:
    """Keep the Hydra config serializable and scope the plugins to this run."""
    kwargs = dict(trainer)
    if "plugins" in kwargs or "strategy" in kwargs:
        raise ValueError("Single-NPU training configures its own strategy and plugins")
    precision = kwargs.pop("precision")
    if precision in ("bf16", "bf16-mixed"):
        # Lightning otherwise chooses CUDA autocast for custom accelerators.
        kwargs["plugins"] = [MixedPrecision("bf16-mixed", device="npu")]
    elif precision in (32, "32", "32-true"):
        kwargs["precision"] = "32-true"
    else:
        raise ValueError("Ascend supports trainer.precision=bf16-mixed or 32-true")

    kwargs["accelerator"] = NPUAccelerator()
    kwargs["strategy"] = SingleDeviceStrategy(
        device=npu_device(NPUAccelerator.training_device)
    )
    return kwargs
