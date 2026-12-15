import unittest
from copy import deepcopy
from types import SimpleNamespace

import torch
from torch import nn

from jepa import JEPA
from module import MLP


class Encoder(nn.Module):
    def forward(self, pixels, interpolate_pos_encoding):
        return SimpleNamespace(last_hidden_state=pixels.flatten(1).unsqueeze(1))


class Predictor(nn.Module):
    def forward(self, emb, act_emb):
        return emb + act_emb


class TestCausality(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = JEPA(
            Encoder(),
            Predictor(),
            nn.Identity(),
            projector=MLP(12, 16, 8, norm_fn=nn.BatchNorm1d),
            pred_proj=MLP(8, 16, 8, norm_fn=nn.BatchNorm1d),
        )

    def test_future_frame_does_not_change_context(self):
        pixels = torch.randn(6, 4, 3, 2, 2)
        before = self.model.encode({"pixels": pixels})["emb"]
        pixels[:, 3] = torch.randn_like(pixels[:, 3])
        after = self.model.encode({"pixels": pixels})["emb"]
        torch.testing.assert_close(before[:, :3], after[:, :3])
        self.assertFalse(torch.equal(before[:, 3], after[:, 3]))

    def test_future_action_does_not_change_earlier_predictions(self):
        emb, actions = torch.randn(6, 3, 8), torch.randn(6, 3, 8)
        before = self.model.predict(emb, actions)
        actions[:, 2] = torch.randn_like(actions[:, 2])
        after = self.model.predict(emb, actions)
        torch.testing.assert_close(before[:, :2], after[:, :2])
        self.assertFalse(torch.equal(before[:, 2], after[:, 2]))

    def test_sequence_projection_updates_running_stats_once(self):
        head = self.model.pred_proj
        pooled = deepcopy(head)
        x = torch.randn(6, 3, 8, requires_grad=True)
        y = head(x)
        pooled(x.flatten(0, 1))
        for actual, expected in zip(head.buffers(), pooled.buffers(), strict=True):
            torch.testing.assert_close(actual, expected)
        (grad,) = torch.autograd.grad(y[:, 0].square().sum(), x)
        self.assertGreater(grad[:, 0].count_nonzero().item(), 0)
        self.assertEqual(grad[:, 1:].count_nonzero().item(), 0)
        head.eval()
        torch.testing.assert_close(head(x), head(x.flatten(0, 1)).reshape_as(y))

    def test_single_sequence_uses_running_stats(self):
        pixels = torch.randn(1, 4, 3, 2, 2)
        actions = torch.randn(1, 3, 8)
        emb = self.model.encode({"pixels": pixels})["emb"]
        pred = self.model.predict(emb[:, :3], actions)
        self.model.eval()
        torch.testing.assert_close(emb, self.model.encode({"pixels": pixels})["emb"])
        torch.testing.assert_close(pred, self.model.predict(emb[:, :3], actions))
