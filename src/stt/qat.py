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
        # The buffers start at +/-inf as an "uninitialised" sentinel.  A
        # per-tensor observer holds one value, so the numel check cannot tell the
        # first batch from a later one and the inf would be blended into the
        # running range: it never washes out, the span stays at the epsilon
        # floor and the activation is quantised to zero from then on.  That is
        # what a scale of 1e-8/255 in the encodings means.
        uninitialised = not torch.isfinite(self.min_val).all() or not torch.isfinite(
            self.max_val
        ).all()
        if uninitialised or self.min_val.numel() != low.numel():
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

    def observe_exact(self, x: torch.Tensor) -> None:
        """Replace the observed range with exactly the range of ``x``.

        Used after BatchNorm is folded into a weight: the momentum-smoothed range
        describes the pre-fold weight, and a smoothed range would keep describing
        it for many steps.  The scale recorded for the exporter has to belong to
        the values that are actually shipped, so this path has no momentum.
        """
        low, high = self._reduce(x.detach())
        self.min_val = low.clone()
        self.max_val = high.clone()
        self._recompute()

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


_BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)


def _fold_pair(quantised: _QATBase, bn: nn.Module) -> None:
    """Fold one BatchNorm into the quantised layer that feeds it, in eval mode."""
    channels = int(quantised.weight.shape[0])
    if int(bn.num_features) != channels:
        raise ValueError(
            f"cannot fold {type(bn).__name__} with {bn.num_features} features into "
            f"a layer with {channels} output channels"
        )

    factor = bn.weight.detach() / torch.sqrt(bn.running_var.detach() + bn.eps)
    shape = [channels] + [1] * (quantised.weight.dim() - 1)
    with torch.no_grad():
        quantised.weight.mul_(factor.view(shape))
        bias = (
            quantised.bias.detach()
            if quantised.bias is not None
            else torch.zeros_like(bn.running_mean)
        )
        folded_bias = (bias - bn.running_mean) * factor + bn.bias
        if quantised.bias is None:
            # The conv was built bias=False because BatchNorm supplied the shift;
            # folding has to supply it now, or the folded conv loses the shift.
            quantised.bias = nn.Parameter(folded_bias.detach().clone())
        else:
            quantised.bias.copy_(folded_bias)

    # Re-observe: every scale the exporter records must describe the folded
    # weight, since the folded weight is what the converter ships.
    quantised.w_quant.observe_exact(quantised.weight)


def fold_batch_norm(model: nn.Module) -> list[str]:
    """Fold each BatchNorm into the quantised Conv1d/Linear defined before it.

    Must run in eval mode (``convert_qat`` sets it) so the fold uses running
    statistics and is an exact rewrite of the forward pass.  Pairing is by
    definition order among one parent's children -- ``self.conv`` then
    ``self.bn``, which is how every block in this model is written -- because a
    module cannot know what consumes its output.

    Returns the module paths that were folded, for the run summary.
    """
    if model.training:
        # BatchNorm in train mode normalises by batch statistics, so there is no
        # fixed fold to apply and folding anyway would silently change the model.
        raise RuntimeError(
            "fold_batch_norm must run in eval mode: the fold uses running statistics"
        )

    folded: list[str] = []
    for parent_name, parent in list(model.named_modules()):
        children = list(parent.named_children())
        for index, (_child_name, child) in enumerate(children[:-1]):
            next_name, next_child = children[index + 1]
            if not isinstance(child, _QATBase) or not isinstance(next_child, _BN_TYPES):
                continue
            _fold_pair(child, next_child)
            setattr(parent, next_name, nn.Identity())
            path = f"{parent_name}.{children[index][0]}" if parent_name else children[index][0]
            folded.append(path)
    return folded


class _PlainLinear(nn.Module):
    """Linear layer with its weight in ONNX's MatMul layout, ``[in, out]``.

    ``nn.Linear`` stores ``[out, in]`` and computes ``x @ weight.T``.  The
    exporters render that transpose either as a Transpose node on the shipped
    weight or, with constant folding, as a synthetic ``onnx::MatMul_12``
    initialiser -- and the second one loses the parameter name that QDQ insertion
    and the encoding overrides attach to.  Storing the transpose here removes
    both problems instead of working around them, and the graph then reads like
    ONNX wants a MatMul to read: the weight is the second input, and its output
    channels are axis 1.
    """

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight.transpose(0, 1).contiguous().clone())
        self.bias = nn.Parameter(bias.clone()) if bias is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.matmul(x, self.weight)
        return out if self.bias is None else out + self.bias


def strip_qat(model: nn.Module) -> list[str]:
    """Replace the fake-quant wrappers with plain layers holding the baked weights.

    Call this *after* ``collect_qparams``: the encodings come from the wrappers.

    Why it is necessary rather than cosmetic: ``QATConv1d``/``QATLinear`` apply
    their quantise-dequantise as tensor arithmetic, so tracing them writes
    Div/Round/Clip/Sub/Mul into the graph -- a second, unrecorded copy of the
    rounding that ``export.insert_qdq`` expresses properly, plus a ``Clip-13``
    the converter does not accept.  Stripping leaves Conv/Gemm, and the QDQ
    insertion then adds exactly one pair per recorded boundary.

    Returns the module paths that were unwrapped.
    """
    stripped: list[str] = []
    for name, module in list(model.named_modules()):
        if not name or not isinstance(module, _QATBase):
            continue
        if isinstance(module, QATConv1d):
            out_channels, in_channels, kernel = (int(size) for size in module.weight.shape)
            replacement = nn.Conv1d(
                in_channels,
                out_channels,
                kernel,
                stride=module.stride,
                padding=module.padding,
                dilation=module.dilation,
                groups=module.groups,
                bias=module.bias is not None,
            )
        elif isinstance(module, QATLinear):
            replacement = _PlainLinear(
                module.weight.detach(),
                module.bias.detach() if module.bias is not None else None,
            )
        else:  # pragma: no cover - _QATBase has exactly two subclasses
            raise TypeError(f"no plain equivalent for {type(module).__name__}")

        if not isinstance(replacement, _PlainLinear):
            # _PlainLinear is built from the trained tensors and holds the
            # transposed layout, so copying the layer's own weight onto it would
            # be a shape error rather than a no-op.
            with torch.no_grad():
                replacement.weight.copy_(module.weight)
                if module.bias is not None:
                    replacement.bias.copy_(module.bias)
        _set_module(model, name, replacement)
        stripped.append(name)
    return stripped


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
    """Freeze observers, fold BatchNorm, then bake the quantised weight values.

    The order is the point.  BatchNorm has to fold before the encodings are
    recorded, because the scale of a conv weight must describe the weight the
    converter will ship -- after a fold that is the folded one, and a scale taken
    before the fold is wrong by the BatchNorm scale factor on every channel.
    Only then is the fake-quantised weight written back into the parameter, so
    the float graph carries exactly the values whose codes were trained.

    After this the model is a float model whose weights happen to be exactly
    representable in the target integer format, which is what gets exported and
    then wrapped in QDQ nodes (``strip_qat`` first, see there).
    """
    model.eval()
    for module in model.modules():
        if isinstance(module, FakeQuant):
            module.frozen = True
            module.enabled = True
    fold_batch_norm(model)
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
