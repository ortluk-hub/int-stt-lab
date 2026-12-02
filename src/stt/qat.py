"""Quantisation-aware training with explicit per-layer bit widths.

Why not torch.ao.quantization FX-QAT
------------------------------------
The FX QAT path expresses int8 only.  This project needs a mixed graph: A8
where that is accurate enough, A16 for the output projection and, if int8 costs
WER, elsewhere as well (the HTP accuracy ladder is A8 < A16 < FP16).  A custom
fake-quant module is the only way to control that, and it has a second benefit:
every scale in the exported ONNX becomes an initialiser we can read back and
assert on.  See ``export.assert_encodings_survive``.

The failure this module exists to prevent
-----------------------------------------
Inserting fake-quant only inside a narrow fine-tune stage is post-training
quantisation wearing a QAT costume: the observers calibrate on a few hours of
command phrases and learn nothing robust.  ``assert_qat_live`` makes "QAT was
actually enabled during fine-tuning" a checkable fact rather than an intention.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class QScheme:
    """Quantisation scheme for one layer."""

    weight_bits: int = 8
    act_bits: int = 8
    weight_symmetric: bool = True
    act_symmetric: bool = False
    weight_per_channel: bool = True
    act_per_channel: bool = False

    def __post_init__(self) -> None:
        for bits in (self.weight_bits, self.act_bits):
            if bits not in (8, 16):
                raise ValueError(f"only 8- and 16-bit are supported, got {bits}")


def int_range(bits: int, symmetric: bool) -> tuple[int, int]:
    if symmetric:
        half = 1 << (bits - 1)
        return -half, half - 1
    return 0, (1 << bits) - 1


class FakeQuant(nn.Module):
    """Min/max observer plus affine quantise-dequantise with straight-through gradients."""

    def __init__(
        self,
        bits: int = 8,
        symmetric: bool = False,
        per_channel: bool = False,
        ch_axis: int = 0,
        momentum: float = 0.9,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.bits = bits
        self.symmetric = symmetric
        self.per_channel = per_channel
        self.ch_axis = ch_axis
        self.momentum = momentum
        self.eps = eps
        self.qmin, self.qmax = int_range(bits, symmetric)
        self.enabled = True
        self.frozen = False
        self.register_buffer("scale", torch.ones(1))
        self.register_buffer("zero_point", torch.zeros(1))
        self.register_buffer("min_val", torch.full((1,), float("inf")))
        self.register_buffer("max_val", torch.full((1,), float("-inf")))

    # -- observation -----------------------------------------------------
    def _reduce(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.per_channel:
            dims = [d for d in range(x.dim()) if d != self.ch_axis]
            return x.detach().amin(dim=dims), x.detach().amax(dim=dims)
        return x.detach().amin().view(1), x.detach().amax().view(1)

    def _observe(self, x: torch.Tensor) -> None:
        low, high = self._reduce(x)
        if self.min_val.numel() != low.numel():
            self.min_val = low.clone()
            self.max_val = high.clone()
        else:
            momentum = self.momentum
            self.min_val.mul_(momentum).add_(low * (1.0 - momentum))
            self.max_val.mul_(momentum).add_(high * (1.0 - momentum))
        self._recompute()

    def _recompute(self) -> None:
        if self.symmetric:
            magnitude = torch.maximum(self.min_val.abs(), self.max_val.abs()).clamp(min=self.eps)
            scale = magnitude / self.qmax
            zero_point = torch.zeros_like(scale)
        else:
            span = (self.max_val - self.min_val).clamp(min=self.eps)
            scale = span / (self.qmax - self.qmin)
            zero_point = torch.clamp(torch.round(self.qmin - self.min_val / scale), self.qmin, self.qmax)
        self.scale = scale.detach()
        self.zero_point = zero_point.detach()

    # -- apply -----------------------------------------------------------
    def _broadcast(self, value: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if not self.per_channel:
            return value
        shape = [1] * x.dim()
        shape[self.ch_axis] = -1
        return value.view(shape)

    def quantize_dequantize(self, x: torch.Tensor) -> torch.Tensor:
        scale = self._broadcast(self.scale, x).clamp(min=self.eps)
        zero_point = self._broadcast(self.zero_point, x)
        codes = torch.clamp(torch.round(x / scale) + zero_point, self.qmin, self.qmax)
        return (codes - zero_point) * scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        if self.training and not self.frozen:
            self._observe(x)
        dequantized = self.quantize_dequantize(x)
        return x + (dequantized - x).detach()

    def snapshot(self) -> dict:
        return {
            "scale": self.scale.detach().cpu().flatten().tolist(),
            "zero_point": self.zero_point.detach().cpu().flatten().tolist(),
            "bits": self.bits,
            "symmetric": self.symmetric,
            "per_channel": self.per_channel,
        }


class _QATBase(nn.Module):
    """Shared plumbing: activation observer on the input, weight observer on the parameter."""

    def __init__(self, scheme: QScheme) -> None:
        super().__init__()
        self.scheme = scheme
        self.a_quant = FakeQuant(bits=scheme.act_bits, symmetric=scheme.act_symmetric)
        self.w_quant = FakeQuant(
            bits=scheme.weight_bits,
            symmetric=scheme.weight_symmetric,
            per_channel=scheme.weight_per_channel,
            ch_axis=0,
        )

    def dequantized_weight(self) -> torch.Tensor:
        return self.w_quant.quantize_dequantize(self.weight)

    def qparams(self) -> dict:
        return {"weight": self.w_quant.snapshot(), "act_in": self.a_quant.snapshot()}


class QATConv1d(_QATBase):
    def __init__(self, conv: nn.Conv1d, scheme: QScheme) -> None:
        super().__init__(scheme)
        # Keeping the parameter named ``weight`` preserves the ONNX initialiser
        # name ``<module path>.weight``, which export.py relies on.
        self.weight = nn.Parameter(conv.weight.detach().clone())
        self.bias = (
            nn.Parameter(conv.bias.detach().clone()) if conv.bias is not None else None
        )
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.a_quant(x)
        weight = self.w_quant(self.weight)
        return F.conv1d(
            x,
            weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


class QATLinear(_QATBase):
    def __init__(self, linear: nn.Linear, scheme: QScheme) -> None:
        super().__init__(scheme)
        self.weight = nn.Parameter(linear.weight.detach().clone())
        self.bias = (
            nn.Parameter(linear.bias.detach().clone()) if linear.bias is not None else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.a_quant(x)
        return F.linear(x, self.w_quant(self.weight), self.bias)


def _set_module(root: nn.Module, path: str, replacement: nn.Module) -> None:
    parent = root
    *parents, leaf = path.split(".")
    for part in parents:
        parent = getattr(parent, part)
    setattr(parent, leaf, replacement)


def _scheme(spec: dict) -> QScheme:
    """Build a scheme from a config block, ignoring prose annotations.

    Configs carry ``comment`` keys next to the numbers so the reasoning travels
    with the setting.  Those are documentation, not fields, so they are dropped
    -- but any other unknown key is a typo that would otherwise be silently
    ignored, which is why it still raises.
    """
    allowed = {field.name for field in fields(QScheme)}
    unknown = {key for key in spec if key not in allowed and key != "comment"}
    if unknown:
        raise ValueError(
            f"unknown quantisation key(s) {sorted(unknown)} in {sorted(spec)}; "
            f"accepted: {sorted(allowed)}"
        )
    return QScheme(**{key: value for key, value in spec.items() if key in allowed})


def build_qat_plan(qat_cfg: dict) -> dict:
    """Turn the ``qat`` block of a config into {default, overrides} schemes.

    ``overrides`` keys are module paths as reported by ``named_modules()``, so a
    layer can be promoted to 16-bit without touching code, e.g.
    ``{"head": {"weight_bits": 16, "act_bits": 16}}``.
    """
    default = _scheme(qat_cfg.get("default", {}))
    overrides = {name: _scheme(spec) for name, spec in qat_cfg.get("overrides", {}).items()}
    return {"default": default, "overrides": overrides}


def enable_qat(model: nn.Module, plan: dict) -> list[str]:
    """Replace Conv1d and Linear with fake-quant wrappers.  Returns module paths."""
    default: QScheme = plan["default"]
    overrides: dict[str, QScheme] = plan.get("overrides", {})

    replaced: list[str] = []
    for name, module in list(model.named_modules()):
        if not name:
            continue
        scheme = overrides.get(name, default)
        if isinstance(module, nn.Conv1d):
            _set_module(model, name, QATConv1d(module, scheme))
            replaced.append(name)
        elif isinstance(module, nn.Linear):
            _set_module(model, name, QATLinear(module, scheme))
            replaced.append(name)
    return replaced


def convert_qat(model: nn.Module) -> nn.Module:
    """Freeze observers and bake the quantised weight values into the parameters.

    After this the model is a float model whose weights happen to be exactly
    representable in the target integer format, which is what gets exported and
    then wrapped in QDQ nodes.
    """
    model.eval()
    for module in model.modules():
        if isinstance(module, FakeQuant):
            module.frozen = True
            module.enabled = True
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, _QATBase):
                module.weight.copy_(module.dequantized_weight())
    return model


def collect_qparams(model: nn.Module, vocab_size: int) -> dict:
    """Everything export.py needs to rebuild the graph's encodings."""
    modules: dict[str, dict] = {}
    for name, module in model.named_modules():
        if isinstance(module, _QATBase):
            spec = module.qparams()
            spec["bits"] = module.scheme.act_bits
            modules[name] = spec
    return {"vocab_size": vocab_size, "modules": modules}


def assert_qat_live(model: nn.Module) -> None:
    """Raise unless fake-quant is actually active on the model."""
    observers = [
        module
        for module in model.modules()
        if isinstance(module, FakeQuant) and module.enabled
    ]
    if not observers:
        raise RuntimeError(
            "no active fake-quant modules: this run would be post-training "
            "quantisation in disguise, which is the outcome the project set out to avoid"
        )
