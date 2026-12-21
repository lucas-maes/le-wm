"""Run with python -m unittest discover -s tests, including on CPU-only hosts."""

import sys
import unittest
from unittest.mock import patch

import lightning as pl
import torch

from npu import NPUAccelerator, npu_device, npu_trainer_kwargs


class AscendTests(unittest.TestCase):
    def test_missing_backend(self):
        with (
            patch.dict(sys.modules, {"torch_npu": None}),
            self.assertRaisesRegex(RuntimeError, "torch_npu"),
        ):
            npu_device("npu:0")

    def test_unavailable_device(self):
        with (
            patch.dict(sys.modules, {"torch_npu": object()}),
            patch.object(torch, "npu", create=True) as backend,
        ):
            backend.is_available.return_value = False
            with self.assertRaisesRegex(RuntimeError, "No Ascend NPU"):
                npu_device("npu:0")

    def test_unsupported_precision(self):
        with self.assertRaisesRegex(ValueError, "precision"):
            npu_trainer_kwargs({"precision": "16-mixed"})

    def test_single_device_only(self):
        with self.assertRaisesRegex(ValueError, "devices"):
            NPUAccelerator.parse_devices(2)

    @patch.object(NPUAccelerator, "is_available", return_value=True)
    @patch("npu.npu_device", return_value=torch.device("cpu"))
    def test_lightning_configuration(self, device, available):
        for precision, expected in (("bf16", "bf16-mixed"), (32, "32-true")):
            with self.subTest(precision=precision):
                cfg = {"accelerator": "npu", "devices": "auto", "precision": precision}
                trainer = pl.Trainer(**npu_trainer_kwargs(cfg), logger=False)
                self.assertIsInstance(trainer.accelerator, NPUAccelerator)
                self.assertEqual(trainer.precision, expected)
                self.assertEqual(trainer.num_devices, 1)
                device.assert_called_with("npu:0")
                if precision == "bf16":
                    self.assertEqual(trainer.precision_plugin.device, "npu")
                self.assertEqual(cfg["accelerator"], "npu")
                self.assertEqual(cfg["precision"], precision)

    def test_planning_device(self):
        from eval import load_planning_model

        with (
            patch("eval.swm.wm.utils.load_pretrained") as load,
            patch("npu.npu_device", return_value=torch.device("cpu")) as resolve,
        ):
            load_planning_model("checkpoint", "cuda")
            load.return_value.to.assert_called_once_with("cuda")
            resolve.assert_not_called()

            load_planning_model("checkpoint", "npu:0")
            resolve.assert_called_once_with("npu:0")
            load.return_value.to.assert_called_with(resolve.return_value)
