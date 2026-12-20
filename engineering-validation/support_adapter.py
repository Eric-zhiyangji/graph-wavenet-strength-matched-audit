"""Frozen, independent adaptive-order injection for the local Graph WaveNet."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def native_adaptive_support(backbone):
    """Extract the adaptive matrix using the same operators as gwnet.forward."""
    return F.softmax(F.relu(torch.mm(backbone.nodevec1, backbone.nodevec2)), dim=1)


class _ExplicitAdaptiveOrders(nn.Module):
    def __init__(self, layer, first, second):
        super().__init__()
        self.nconv = layer.nconv
        self.mlp = layer.mlp
        self.dropout = layer.dropout
        self.register_buffer("first", first, persistent=False)
        self.register_buffer("second", second, persistent=False)

    def forward(self, x, supports):
        features = [x]
        for physical in supports[:2]:
            first = self.nconv(x, physical)
            features.extend((first, self.nconv(first, physical)))
        # Both adaptive slots receive the same pre-diffusion layer input.
        # "second" already represents the desired effective two-step operator.
        features.extend((self.nconv(x, self.first), self.nconv(x, self.second)))
        return F.dropout(self.mlp(torch.cat(features, dim=1)), self.dropout, training=self.training)


class FrozenSupportAdapter(nn.Module):
    """Bind a pair of graph operators to a private copy of an eval-mode donor.

    Provide the donor, its two physical supports and the replacement operators on
    the intended inference device in FP32. The original forward still computes
    its native adaptive matrix, but only the two physical entries are consumed
    from that list. Distinct adapters share no mutable model state.
    """

    def __init__(self, backbone, first, second):
        super().__init__()
        if (not backbone.gcn_bool or not backbone.addaptadj or backbone.supports_len != 3
                or backbone.supports is None or len(backbone.supports) != 2
                or len(backbone.gconv) != backbone.blocks * backbone.layers
                or any(layer.order != 2 for layer in backbone.gconv)):
            raise ValueError("expected two physical supports and one order-two adaptive branch")
        device = backbone.nodevec1.device
        if any(t.device != device or (t.is_floating_point() and t.dtype != torch.float32)
               for t in (*backbone.parameters(), *backbone.buffers())):
            raise ValueError("all donor parameters and buffers must use one device and FP32 floating tensors")
        nodes = backbone.nodevec1.shape[0]
        for support in (*backbone.supports, first, second):
            if (support.shape != (nodes, nodes) or support.dtype != torch.float32
                    or support.device != device or support.layout != torch.strided):
                raise ValueError("each support must be a dense FP32 N×N tensor on the donor device")
            if not torch.isfinite(support).all() or (support < 0).any():
                raise ValueError("supports must be finite and nonnegative")

        self.backbone = deepcopy(backbone)
        self.backbone.requires_grad_(False)
        first = first.detach().clone()
        second = second.detach().clone()
        for index, layer in enumerate(self.backbone.gconv):
            self.backbone.gconv[index] = _ExplicitAdaptiveOrders(layer, first, second)
        self.eval()

    @torch.inference_mode()
    def forward(self, x):
        if any(layer.training for layer in self.modules()):
            raise RuntimeError("frozen support evaluation requires eval() for all layers")
        device = self.backbone.nodevec1.device
        if x.device != device or any(road.device != device for road in self.backbone.supports):
            raise ValueError("input, physical supports and donor must share a device")
        if (x.dtype != torch.float32 or self.backbone.nodevec1.dtype != torch.float32
                or torch.is_autocast_enabled(device.type)):
            raise ValueError("frozen support evaluation requires FP32 with autocast disabled")
        return self.backbone(x)
