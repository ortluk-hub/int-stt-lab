"""QDQ ONNX export plus the assertion that the encodings survived.

Why this is hand-written
------------------------
PyTorch's own QAT path emits QDQ for int8 only; it cannot express a mixed
8/16-bit graph, and HTP needs one (A8 where int8 is accurate enough, A16 for the
output projection).  So the graph is built here, from scales that
``qat.collect_qparams`` recorded: each quantised weight becomes an integer
initialiser plus a ``DequantizeLinear``, and each activation boundary becomes a
``QuantizeLinear``/``DequantizeLinear`` pair.

The point of writing it ourselves is that every scale in the finished file is an
initialiser we can read back.  ``assert_encodings_survive`` re-loads the
artifact and checks the graph really carries the schemes QAT trained, which is
the failure mode that otherwise only shows up as unexplained WER on device.
"""

from __future__ import annotations

import inspect
import json
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

_DTYPE = {
    (8, True): TensorProto.INT8,
    (8, False): TensorProto.UINT8,
    (16, True): TensorProto.INT16,
    (16, False): TensorProto.UINT16,
}
_NUMPY = {
    TensorProto.INT8: np.int8,
    TensorProto.UINT8: np.uint8,
    TensorProto.INT16: np.int16,
    TensorProto.UINT16: np.uint16,
}


def int_range(bits: int, symmetric: bool) -> tuple[int, int]:
    """Duplicated from qat.int_range so this module can be used without torch."""
    if symmetric:
        half = 1 << (bits - 1)
        return -half, half - 1
    return 0, (1 << bits) - 1


def _expand(value: np.ndarray, ndim: int, per_channel: bool, axis: int = 0) -> np.ndarray:
    flat = np.asarray(value, dtype=np.float32).reshape(-1)
    if not per_channel:
        return flat.reshape([1] * ndim)
    shape = [1] * ndim
    shape[axis] = flat.size
    return flat.reshape(shape)


def _channel_axis(node) -> int:
    """Which axis of a weight carries the output channels.

    A Conv weight is ``[out, in, k]``.  A MatMul weight is ``[in, out]``, because
    that is what ONNX MatMul means; ``qat.strip_qat`` stores linear weights that
    way so the graph carries no transpose of the shipped parameter.
    """
    return 1 if node.op_type == "MatMul" else 0


# ONNX added int16/int4 support to QuantizeLinear/DequantizeLinear in opset 21,
# but Qualcomm documents that "inference fails for CPU and DSP runtimes if QAT
# encodings contain 16-bit", and expects 16-bit to arrive as an encoding
# override instead.  So the graph itself stays at 8-bit and opset 13, which the
# converter supports, and wider layers are promoted through
# --quantization_overrides (see build_quantization_overrides).
IN_GRAPH_MAX_BITS = 8


def needs_overrides(spec: dict) -> bool:
    """True when a layer must be expressed outside the graph, via overrides."""
    if spec["weight"]["bits"] > IN_GRAPH_MAX_BITS:
        return True
    activation = spec.get("act_in") or {}
    return bool(activation) and activation.get("bits", 0) > IN_GRAPH_MAX_BITS


def export_float_onnx(
    model,
    path: str,
    n_mels: int,
    frames: int = 500,
    opset: int = 13,
    batch: int = 1,
    static: bool = False,
) -> str:
    """Export the (already converted) model as a plain float graph.

    ``dynamo`` is passed only if this torch build knows the argument, and is
    disabled so the exporter keeps parameter names as initialiser names -- the
    insertion pass below matches on those.  The TorchScript exporter caps at
    opset 20; opset 13 is deliberate, because it is what the QNN converter is
    documented to accept together with 8-bit QDQ.

    ``static=False`` keeps batch and time dynamic, which is what training and
    evaluation need: a graph baked at batch 1 silently rejects the batch the loop
    feeds it.  ``static=True`` pins ``batch`` and ``frames`` because the HTP
    context binary is static -- the shape has to be decided before conversion, not
    left for the runtime to guess.  See ``stt.shape`` for the numbers.
    """
    import torch

    model.eval()
    dummy = torch.zeros(batch, frames, n_mels)
    kwargs: dict[str, Any] = {
        "opset_version": opset,
        "input_names": ["features"],
        "output_names": ["logits"],
        "do_constant_folding": True,
    }
    if not static:
        kwargs["dynamic_axes"] = {
            "features": {0: "batch", 1: "time"},
            "logits": {0: "batch", 1: "time"},
        }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(model, (dummy,), path, **kwargs)
    assert_no_fake_quant_residue(path)
    return path


# The only things in this model that round or clamp are the fake-quant modules
# (and, after BatchNorm folds, nothing else).  If one of these appears in the
# float graph, the wrappers were still attached while it was traced.  A
# deployment graph is the one exception, and only for the log floor of the
# front-end: that Clip is a clamp to a fixed physical floor, not rounding.
_FAKE_QUANT_RESIDUE = ("Round", "Clip")


def _constants(graph) -> dict[str, np.ndarray]:
    """Every constant a node can read: initialisers and folded Constant nodes.

    The TorchScript exporter writes a scalar clamp bound as a ``Constant`` node
    rather than an initialiser, so resolving both is what makes the Clip check
    work on a real graph instead of only on a hand-built one.
    """
    values = {
        initialiser.name: numpy_helper.to_array(initialiser)
        for initialiser in graph.initializer
    }
    for node in graph.node:
        if node.op_type != "Constant" or len(node.output) != 1:
            continue
        for attribute in node.attribute:
            if attribute.name == "value":
                values[node.output[0]] = numpy_helper.to_array(attribute.t)
            elif attribute.name in ("value_float", "value_int"):
                values[node.output[0]] = np.array(attribute.f, dtype=np.float32)
    return values


def _clip_min(node, constants: dict[str, np.ndarray], allowed: float) -> bool:
    """True when this Clip clamps to exactly ``allowed`` and nothing else.

    The deploy graph's only legitimate Clip is ``log(clamp(mel, LOG_FLOOR))``.  A
    fake-quant Clip clamps to the quantisation range (+-127 for int8), and also
    carries a max, so requiring both a floor-equal min and no max keeps the two
    apart without guessing from node names.
    """
    if len(node.input) < 2 or node.input[1] == "":
        return False
    if len(node.input) > 2 and node.input[2] != "":
        return False
    value = constants.get(node.input[1])
    if value is None:
        return False
    flat = np.asarray(value, dtype=np.float32).reshape(-1)
    if flat.size != 1:
        return False
    return float(flat[0]) == float(np.float32(allowed))


def assert_no_fake_quant_residue(path: str, allowed_clip_min: float | None = None) -> None:
    """The float graph must be plain Conv/Gemm; rounding is QDQ's job.

    ``QATConv1d``/``QATLinear`` apply their quantise-dequantise as tensor
    arithmetic, so tracing them leaves Div/Round/Clip/Sub/Mul in the graph -- a
    second, unrecorded copy of the rounding that ``insert_qdq`` expresses
    properly, and a ``Clip-13`` the converter does not accept.  ``qat.strip_qat``
    removes the wrappers before export; this check turns a forgotten call into a
    failing export instead of a graph that quietly needs unsupported ops.

    ``allowed_clip_min`` exists for ``export_deploy_onnx``: the graph-embedded
    front-end clamps mel energies to ``preprocess.LOG_FLOOR`` before the log, and
    that clamp is not fake-quant.  Only a Clip whose minimum is *exactly* that
    value and which has no maximum is excused, so a wrapper's +-127 clamp still
    fails.  The default of ``None`` keeps the old strict behaviour.
    """
    graph = onnx.load(path).graph
    constants = _constants(graph) if allowed_clip_min is not None else {}
    found: set[str] = set()
    for node in graph.node:
        if node.op_type not in _FAKE_QUANT_RESIDUE:
            continue
        if (
            node.op_type == "Clip"
            and allowed_clip_min is not None
            and _clip_min(node, constants, allowed_clip_min)
        ):
            continue
        found.add(node.op_type)
    if found:
        raise AssertionError(
            f"{path} still contains fake-quant arithmetic {sorted(found)}; call "
            "qat.strip_qat(model) after collect_qparams and before exporting"
        )


def export_deploy_onnx(
    model,
    path: str,
    *,
    frames: int,
    n_mels: int,
    batch: int = 1,
    opset: int = 13,
    frontend=None,
) -> str:
    """Export the front-end and the encoder as one graph whose input is PCM.

    The model does not take audio, it takes log-mel frames, so a package that
    ships only the encoder assumes the app owns a second, hand-written extractor.
    Two implementations of the same front-end drift -- a periodic Hann here, a
    20 Hz mel floor there -- and the resulting input mismatch is indistinguishable
    from model error on device.  So the front-end goes into the artifact: this
    graph takes ``[batch, frames * hop]`` float32 PCM at 32 kHz and returns logits,
    and there is nothing left for the app to reimplement.

    The front-end is fixed-weight and stays float.  Its operators never receive a
    QDQ pair from ``insert_qdq`` (they are buffers read by ``F.conv1d``, so no entry
    is recorded for them), which is deliberate: an int8 transform quantises the
    amplitudes *before* the log and destroys the small bins that carry quiet
    speech.  What the HTP runs is the encoder; the transform is the converter's
    problem to place, and ``frontend.constants()`` is written into the model
    metadata so the artifact states its own contract.

    That last point is the reason the front-end is in the package at all.  Shipping
    it does not mean it has to run on the NPU: a converter that keeps these
    operators on the CPU, or an app that runs the sidecar instead, produces the
    same frames and is equally correct.  What the package fixes is the input
    contract -- 32 kHz, exactly ``frames * hop`` samples, these tables -- and the
    metadata says so with ``"frontend_placement": "unspecified"``.

    ``static`` is not an option here.  An HTP context binary pins batch and time,
    and a PCM-input graph has to pin the sample count too: the front-end refuses
    anything but ``frames * hop`` samples rather than silently resampling.
    """
    import torch

    from . import frontend as frontend_module
    from . import preprocess

    extractor = frontend_module.MelFrontEnd(frames, n_mels) if frontend is None else frontend
    samples = int(getattr(extractor, "samples", frontend_module.samples_for(frames)))
    if samples != frontend_module.samples_for(frames):
        raise ValueError(
            f"the front-end consumes {samples} samples but {frames} frames need "
            f"{frontend_module.samples_for(frames)}"
        )

    class Deploy(torch.nn.Module):
        """PCM in, logits out; the two halves are exported as one artifact."""

        def __init__(self, extractor, encoder) -> None:
            super().__init__()
            self.frontend = extractor
            self.encoder = encoder

        def forward(self, pcm):
            return self.encoder(self.frontend(pcm))

    deploy = Deploy(extractor, model).eval()
    dummy = torch.zeros(batch, samples)
    kwargs: dict[str, Any] = {
        "opset_version": opset,
        "input_names": ["pcm"],
        "output_names": ["logits"],
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(deploy, (dummy,), path, **kwargs)

    # A static graph should not ship dynamic pad arguments.  The exporter writes
    # them as a constant expression; fold it and drop whatever that leaves dead.
    exported = onnx.load(path)
    folded = _freeze_pad_arguments(exported)
    pruned = _prune_dead_nodes(exported.graph)
    onnx.checker.check_model(exported)
    onnx.save(exported, path)

    # The log floor is the one Clip this graph is allowed to keep.
    assert_no_fake_quant_residue(path, allowed_clip_min=preprocess.LOG_FLOOR)

    exported = onnx.load(path)
    contract = frontend_module.constants(n_mels)
    contract.update(
        {
            "frames": int(frames),
            "batch": int(batch),
            "pcm_samples": samples,
            "input": "pcm",
            "output": "logits",
            "frontend_in_graph": True,
            "frontend_quantised": False,
            # Where the arithmetic runs is not part of the contract; the tables are.
            "frontend_placement": "unspecified",
            "folded_pad_arguments": folded,
            "pruned_nodes": pruned["nodes"],
            "pruned_initialisers": pruned["initialisers"],
        }
    )
    # The exporter leaves batch and time unset on the output even though the graph
    # is pinned.  HTP compiles against declared shapes, so state them: the encoder
    # subsamples by ``model.subsampling`` and the head fixes the vocabulary.
    subsampling = int(getattr(model, "subsampling", 4) or 4)
    vocab = int(getattr(model, "vocab_size", 0) or 0)
    if vocab and frames >= subsampling:
        contract["logit_steps"] = int(frames) // subsampling
        contract["vocab_size"] = vocab
        shape = exported.graph.output[0].type.tensor_type.shape
        del shape.dim[:]
        for value in (int(batch), int(frames) // subsampling, vocab):
            dimension = shape.dim.add()
            dimension.dim_value = value

    helper.set_model_props(
        exported,
        {
            "stt_frontend": json.dumps(contract, sort_keys=True),
            "stt_output_frames": str(int(frames)),
        },
    )
    onnx.checker.check_model(exported)
    onnx.save(exported, path)
    return path


def _constant_value(graph, name: str, dtype, opset_imports) -> np.ndarray | None:
    """Evaluate ``name`` if every node it depends on is constant, else None.

    The TorchScript exporter emits a ``Pad`` pads argument as a chain
    (``ConstantOfShape`` -> ``Concat`` -> ``Reshape`` -> ``Cast``) so that a
    general tensor could be padded.  In a graph pinned to one sample count those
    nodes are constants, and a converter that does not fold them sees dynamic pad
    arguments in a static graph.  Folding here is cheap and removes that question.
    """
    producers = {output: node for node in graph.node for output in node.output}
    initialisers = {initialiser.name for initialiser in graph.initializer}
    if name in initialisers:
        return None

    ordered: list[onnx.NodeProto] = []
    seen: set[str] = set()
    needed_initialisers: set[str] = set()

    def walk(tensor: str) -> bool:
        if not tensor:
            return True
        if tensor in seen:
            return True
        seen.add(tensor)
        if tensor in initialisers:
            needed_initialisers.add(tensor)
            return True
        producer = producers.get(tensor)
        if producer is None:
            return False
        if producer.op_type != "Constant" and not all(walk(item) for item in producer.input):
            return False
        ordered.append(producer)
        return True

    if not walk(name):
        return None

    subgraph = helper.make_graph(
        ordered,
        "constant",
        [],
        [helper.make_tensor_value_info(name, TensorProto.INT64, None)],
        initializer=[i for i in graph.initializer if i.name in needed_initialisers],
    )
    model = helper.make_model(subgraph, opset_imports=list(opset_imports))
    try:
        from onnx.reference import ReferenceEvaluator

        evaluated = ReferenceEvaluator(model).run(None, {})[0]
        return np.asarray(evaluated).astype(dtype)
    except Exception:  # noqa: BLE001 - folding is an optimisation, not a requirement
        return None


def _freeze_pad_arguments(model) -> int:
    """Replace each computable ``Pad`` pads input with a constant initialiser."""
    graph = model.graph
    folded = 0
    for index, node in enumerate(graph.node):
        if node.op_type != "Pad" or len(node.input) < 2 or not node.input[1]:
            continue
        value = _constant_value(graph, node.input[1], np.int64, model.opset_import)
        if value is None:
            continue
        name = f"pad_pads_{index}"
        graph.initializer.append(numpy_helper.from_array(value.reshape(-1).astype(np.int64), name))
        node.input[1] = name
        folded += 1
    return folded


def _prune_dead_nodes(graph) -> dict:
    """Drop nodes and initialisers that nothing reads any more."""
    used = {output.name for output in graph.output}
    used.update(name for node in graph.node for name in node.input)
    kept: list[onnx.NodeProto] = []
    for node in reversed(graph.node):
        if any(output in used for output in node.output):
            kept.append(node)
            used.update(name for name in node.input if name)
    removed = len(graph.node) - len(kept)
    del graph.node[:]
    graph.node.extend(reversed(kept))

    referenced = {name for node in graph.node for name in node.input}
    initialisers = [i for i in graph.initializer if i.name in referenced]
    removed_initialisers = len(graph.initializer) - len(initialisers)
    del graph.initializer[:]
    graph.initializer.extend(initialisers)
    return {"nodes": removed, "initialisers": removed_initialisers}


def assert_frontend_tables(path: str, n_mels: int) -> dict:
    """Check the graph carries the same tables the sidecar file carries.

    The package is one graph plus one table file.  If they were built from
    different tables -- a stale ``frontend.bin`` beside a regenerated graph -- the
    app and the graph would disagree about the input, and the symptom on device is
    bad transcripts rather than an error.  Shapes identify the two fixed weights;
    values are compared against ``frontend.dft_basis`` and ``frontend.mel_bank``.
    """
    from . import frontend as frontend_module

    graph = onnx.load(path).graph
    cos, sin = frontend_module.dft_basis()
    expected = {
        "dft": np.concatenate([cos, sin], axis=0)[:, None, :],
        "mel": frontend_module.mel_bank(n_mels)[:, :, None],
    }

    found: dict[str, str] = {}
    for initialiser in graph.initializer:
        array = numpy_helper.to_array(initialiser)
        if array.shape == expected["dft"].shape:
            if not np.array_equal(array.astype(np.float32), expected["dft"]):
                raise AssertionError(
                    f"{initialiser.name} is a DFT basis but not the front-end's; "
                    "regenerate the sidecar tables and this graph together"
                )
            found["dft"] = initialiser.name
        elif array.shape == expected["mel"].shape:
            if not np.array_equal(array.astype(np.float32), expected["mel"]):
                raise AssertionError(
                    f"{initialiser.name} is a mel bank but not the front-end's; "
                    "regenerate the sidecar tables and this graph together"
                )
            found["mel"] = initialiser.name
    missing = sorted(set(expected) - set(found))
    if missing:
        raise AssertionError(
            f"{path} carries no initialiser shaped like the {missing} table; the "
            "graph was exported without the front-end"
        )
    return {"dft_weight": found["dft"], "mel_weight": found["mel"], "opset": onnx.load(path).opset_import[0].version}


def insert_qdq(src_path: str, dst_path: str, qparams: dict) -> str:
    """Rewrite a float graph into a QDQ graph carrying the given encodings.

    Runs in a single pass so the result stays topologically sorted: each
    quantise/dequantise pair is emitted immediately before the node that
    consumes it.
    """
    model = onnx.load(src_path)
    graph = model.graph

    existing = {initialiser.name: initialiser for initialiser in graph.initializer}
    added: dict[str, onnx.TensorProto] = {}

    def add_initialiser(name: str, array: np.ndarray) -> str:
        if name in existing or name in added:
            raise ValueError(f"initialiser {name!r} already exists")
        initialiser = numpy_helper.from_array(np.ascontiguousarray(array), name)
        added[name] = initialiser
        return name

    owner: dict[str, tuple[str, dict]] = {}
    for module_path, spec in qparams["modules"].items():
        owner[f"{module_path}.weight"] = (module_path, spec)
    if not owner:
        raise ValueError("qparams contain no quantised modules; nothing to insert")

    consumed: set[str] = set()
    matched: set[str] = set()
    produced: dict[str, str] = {}
    # A weight or activation may feed more than one node; build each set of
    # quantise nodes once and reuse it, or the initialiser names collide.
    emitted_weight: dict[str, str] = {}
    emitted_activation: dict[str, str] = {}
    nodes: list[onnx.NodeProto] = []

    for node in graph.node:
        match = None
        for index, input_name in enumerate(node.input):
            if input_name in owner:
                match = (index, input_name, *owner[input_name])
                break

        if match is not None and needs_overrides(match[3]):
            # 16-bit layers stay float here and are promoted by the converter
            # from the override file, which is the documented route.
            nodes.append(node)
            continue

        if match is not None:
            weight_index, weight_name, module_path, spec = match
            if module_path not in emitted_weight:
                weight_spec = spec["weight"]
                bits = weight_spec["bits"]
                symmetric = weight_spec["symmetric"]
                per_channel = weight_spec["per_channel"]
                onnx_dtype = _DTYPE[(bits, symmetric)]
                numpy_dtype = _NUMPY[onnx_dtype]
                qmin, qmax = int_range(bits, symmetric)

                weight = numpy_helper.to_array(existing[weight_name])
                scale = np.asarray(weight_spec["scale"], dtype=np.float32).reshape(-1)
                zero_point = np.rint(
                    np.asarray(weight_spec["zero_point"], dtype=np.float32)
                ).reshape(-1)

                axis = _channel_axis(node)
                if per_channel and int(weight.shape[axis]) != scale.size:
                    raise ValueError(
                        f"{weight_name}: {scale.size} per-channel scales but axis {axis} "
                        f"of {weight.shape} has {weight.shape[axis]} entries"
                    )

                scale_b = _expand(scale, weight.ndim, per_channel, axis)
                codes = np.clip(
                    np.rint(weight / scale_b)
                    + _expand(zero_point, weight.ndim, per_channel, axis),
                    qmin,
                    qmax,
                )

                q_name = add_initialiser(f"{module_path}.weight_q", codes.astype(numpy_dtype))
                scale_name = add_initialiser(f"{module_path}.weight_scale", scale)
                zero_name = add_initialiser(
                    f"{module_path}.weight_zp", zero_point.astype(numpy_dtype)
                )
                dequant_name = f"{module_path}.weight_dq"
                nodes.append(
                    helper.make_node(
                        "DequantizeLinear",
                        [q_name, scale_name, zero_name],
                        [dequant_name],
                        name=f"{module_path}.wdq",
                        **({"axis": axis} if per_channel else {}),
                    )
                )
                emitted_weight[module_path] = dequant_name
                consumed.add(weight_name)
            node.input[weight_index] = emitted_weight[module_path]
            matched.add(module_path)

            activation_spec = spec.get("act_in")
            source = node.input[0]
            if activation_spec and source and source not in existing:
                if module_path in emitted_activation:
                    node.input[0] = emitted_activation[module_path]
                elif source not in produced:
                    act_onnx_dtype = _DTYPE[(activation_spec["bits"], activation_spec["symmetric"])]
                    act_numpy_dtype = _NUMPY[act_onnx_dtype]
                    act_scale = np.asarray(activation_spec["scale"], dtype=np.float32).reshape(-1)[:1]
                    act_zero = np.rint(
                        np.asarray(activation_spec["zero_point"], dtype=np.float32).reshape(-1)[:1]
                    ).astype(act_numpy_dtype)
                    act_scale_name = add_initialiser(f"{module_path}.act_scale", act_scale)
                    act_zero_name = add_initialiser(f"{module_path}.act_zp", act_zero)
                    quantised = f"{source}__q"
                    nodes.append(
                        helper.make_node(
                            "QuantizeLinear",
                            [source, act_scale_name, act_zero_name],
                            [quantised],
                            name=f"{module_path}.aq",
                        )
                    )
                    nodes.append(
                        helper.make_node(
                            "DequantizeLinear",
                            [quantised, act_scale_name, act_zero_name],
                            [f"{source}__dq"],
                            name=f"{module_path}.adq",
                        )
                    )
                    produced[source] = f"{source}__dq"
                    emitted_activation[module_path] = produced[source]
                node.input[0] = produced[source] if module_path not in emitted_activation else emitted_activation[module_path]

        nodes.append(node)

    unmatched = sorted(
        path
        for path, spec in qparams["modules"].items()
        if path not in matched and not needs_overrides(spec)
    )
    if unmatched:
        raise ValueError(
            "these quantised weights feed no Conv/Gemm/MatMul, so the QDQ insertion "
            f"would silently skip them: {unmatched}. This is what an unfolded "
            "BatchNorm looks like after export (parameters become onnx::Conv_18); "
            "convert_qat folds it before the export."
        )

    del graph.node[:]
    graph.node.extend(nodes)

    kept = [initialiser for initialiser in graph.initializer if initialiser.name not in consumed]
    del graph.initializer[:]
    graph.initializer.extend(kept + list(added.values()))

    onnx.checker.check_model(model)
    onnx.save(model, dst_path)
    return dst_path


def save_qparams(qparams: dict, path: str) -> str:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(qparams, handle, indent=2, sort_keys=True)
    return path


def load_qparams(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _tensor_encoding(spec: dict) -> dict:
    """One QNN encoding entry from a recorded fake-quant snapshot.

    Only bitwidth, min, max and is_symmetric are emitted.  The docs state that
    scale and offset are recomputed from bw/min/max whether or not they are
    supplied, and QNN's offset convention for symmetric parameter encodings
    differs from ONNX zero-point, so supplying them is an opportunity to be
    subtly wrong for no benefit.
    """
    bits = int(spec["bits"])
    symmetric = bool(spec["symmetric"])
    scale = float(np.asarray(spec["scale"], dtype=np.float32).reshape(-1)[0])
    qmin, qmax = int_range(bits, symmetric)

    if symmetric:
        magnitude = scale * max(abs(qmin), abs(qmax))
        low, high = -magnitude, magnitude
    else:
        zero_point = float(
            np.rint(np.asarray(spec["zero_point"], dtype=np.float32).reshape(-1)[0])
        )
        low = (qmin - zero_point) * scale
        high = (qmax - zero_point) * scale

    encoding = {"bitwidth": bits, "min": low, "max": high}
    if symmetric:
        encoding["is_symmetric"] = "True"
    return encoding


def build_quantization_overrides(qparams: dict, onnx_path: str) -> dict:
    """Encodings for layers kept out of the graph, in QNN override format.

    Tensor names must match the ONNX file exactly.  A name that does not
    resolve is silently ignored by the converter -- the layer quietly takes
    ``--act_bw``/``--weight_bw`` defaults instead, which is post-training
    quantisation wearing a QAT costume.  ``assert_overrides_resolve`` exists to
    make that impossible to ship.
    """
    graph = onnx.load(onnx_path).graph

    # Which activation each layer multiplies.  It is the tensor the layer consumes
    # at input 0: keying the encoding by the layer's *output* would attach it to a
    # tensor that is not the one QAT observed.  A Transpose in front of a linear
    # weight belongs to the weight, not the activation, so it is followed back.
    transposed: dict[str, str] = {}
    for node in graph.node:
        if node.op_type == "Transpose" and len(node.input) == 1:
            transposed[node.output[0]] = node.input[0]

    layer_inputs: dict[str, str] = {}
    for node in graph.node:
        if node.op_type in ("Conv", "Gemm", "MatMul") and len(node.input) > 1:
            weight = transposed.get(node.input[1], node.input[1])
            layer_inputs.setdefault(weight, node.input[0])

    activations: dict[str, list] = {}
    parameters: dict[str, list] = {}

    for module_path, spec in qparams["modules"].items():
        if not needs_overrides(spec):
            continue

        weight_spec = spec["weight"]
        weight_name = f"{module_path}.weight"
        if weight_name not in {i.name for i in graph.initializer}:
            raise ValueError(
                f"{weight_name} is not an initialiser in {onnx_path}; the override "
                "would not attach to anything"
            )

        if weight_spec["per_channel"]:
            channels = len(np.asarray(weight_spec["scale"]).reshape(-1))
            parameters[weight_name] = [
                _tensor_encoding(
                    {
                        **weight_spec,
                        "scale": [np.asarray(weight_spec["scale"]).reshape(-1)[c]],
                        "zero_point": [np.asarray(weight_spec["zero_point"]).reshape(-1)[c]],
                    }
                )
                for c in range(channels)
            ]
        else:
            parameters[weight_name] = [_tensor_encoding(weight_spec)]

        activation_spec = spec.get("act_in")
        if activation_spec:
            activation_name = layer_inputs.get(weight_name)
            if activation_name is None:
                raise ValueError(
                    f"cannot find the operator consuming {weight_name} in {onnx_path}"
                )
            activations[activation_name] = [_tensor_encoding(activation_spec)]

    return {"activation_encodings": activations, "param_encodings": parameters}


def save_quantization_overrides(overrides: dict, path: str) -> str:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(overrides, handle, indent=2, sort_keys=True)
    return path


def assert_overrides_resolve(onnx_path: str, overrides: dict) -> dict:
    """Every encoding key must name something that exists in the graph."""
    graph = onnx.load(onnx_path).graph
    known = {initialiser.name for initialiser in graph.initializer}
    for node in graph.node:
        known.update(node.output)

    problems: list[str] = []
    for section in ("activation_encodings", "param_encodings"):
        if section not in overrides:
            problems.append(f"missing top-level section {section!r}")
            continue
        for tensor_name, encodings in overrides[section].items():
            if tensor_name not in known:
                problems.append(f"{section}[{tensor_name!r}] does not exist in the graph")
            if not encodings:
                problems.append(f"{section}[{tensor_name!r}] is an empty encoding list")
            for encoding in encodings:
                if "bitwidth" not in encoding:
                    problems.append(f"{section}[{tensor_name!r}] has no bitwidth")

    if problems:
        raise AssertionError(
            "quantization overrides would be silently ignored:\n  " + "\n  ".join(problems)
        )

    return {
        "activation_tensors": len(overrides.get("activation_encodings", {})),
        "param_tensors": len(overrides.get("param_encodings", {})),
        "bitwidths": sorted(
            {
                encoding["bitwidth"]
                for section in ("activation_encodings", "param_encodings")
                for encodings in overrides.get(section, {}).values()
                for encoding in encodings
            }
        ),
    }


def assert_encodings_survive(path: str, qparams: dict, rtol: float = 1e-4) -> dict:
    """Verify the exported graph carries exactly the encodings QAT trained.

    Checks, per quantised module: the weight is an integer initialiser of the
    expected width; it is consumed by a DequantizeLinear; that node's scale
    equals the recorded scale; no float copy of the weight survives; and the
    activation quantise/dequantise pair exists with the recorded activation
    scale.  Raises with every problem listed, rather than the first.

    Modules wider than ``IN_GRAPH_MAX_BITS`` are skipped and listed under
    ``deferred``: they travel in the override file instead, and are checked by
    ``assert_overrides_resolve``.
    """
    model = onnx.load(path)
    graph = model.graph
    initialisers = {initialiser.name: initialiser for initialiser in graph.initializer}
    nodes = {node.name: node for node in graph.node}
    quantise_nodes = sum(1 for node in graph.node if node.op_type == "QuantizeLinear")
    dequantise_nodes = sum(1 for node in graph.node if node.op_type == "DequantizeLinear")

    problems: list[str] = []
    report: dict = {
        "path": path,
        "quantize_nodes": quantise_nodes,
        "dequantize_nodes": dequantise_nodes,
        "modules": {},
        "deferred": {},
    }

    for module_path, spec in qparams["modules"].items():
        if needs_overrides(spec):
            report["deferred"][module_path] = spec["weight"]["bits"]
            continue
        weight_spec = spec["weight"]
        expected_dtype = _DTYPE[(weight_spec["bits"], weight_spec["symmetric"])]
        quantised_name = f"{module_path}.weight_q"

        if f"{module_path}.weight" in initialisers:
            problems.append(f"{module_path}: float weight initialiser still present")
        if quantised_name not in initialisers:
            problems.append(f"{module_path}: quantised weight initialiser missing")
            continue

        stored = initialisers[quantised_name]
        if stored.data_type != expected_dtype:
            problems.append(
                f"{module_path}: weight dtype {stored.data_type} != expected {expected_dtype}"
            )

        dequantise = nodes.get(f"{module_path}.wdq")
        if dequantise is None:
            problems.append(f"{module_path}: no DequantizeLinear for the weight")
            continue
        if dequantise.input[0] != quantised_name:
            problems.append(f"{module_path}: weight DequantizeLinear reads {dequantise.input[0]}")

        expected_scale = np.asarray(weight_spec["scale"], dtype=np.float32).reshape(-1)
        found_scale = numpy_helper.to_array(initialisers[dequantise.input[1]]).reshape(-1)
        if found_scale.shape != expected_scale.shape or not np.allclose(
            found_scale, expected_scale, rtol=rtol, atol=0.0
        ):
            problems.append(
                f"{module_path}: weight scale {found_scale.tolist()[:4]} != "
                f"recorded {expected_scale.tolist()[:4]}"
            )

        activation_spec = spec.get("act_in")
        if activation_spec:
            for node_name in (f"{module_path}.aq", f"{module_path}.adq"):
                if node_name not in nodes:
                    problems.append(f"{module_path}: missing activation node {node_name}")
                    continue
                if node_name.endswith(".aq"):
                    expected = np.asarray(activation_spec["scale"], dtype=np.float32).reshape(-1)[:1]
                    found = numpy_helper.to_array(initialisers[nodes[node_name].input[1]]).reshape(-1)
                    if not np.allclose(found, expected, rtol=rtol, atol=0.0):
                        problems.append(
                            f"{module_path}: activation scale {found.tolist()} != "
                            f"recorded {expected.tolist()}"
                        )

        report["modules"][module_path] = {
            "dtype": int(stored.data_type),
            "weight_bits": weight_spec["bits"],
            "activation_bits": (activation_spec or {}).get("bits"),
            "per_channel": weight_spec["per_channel"],
            "scale_count": int(expected_scale.size),
        }

    if problems:
        raise AssertionError(
            "QDQ export does not carry the trained encodings:\n  " + "\n  ".join(problems)
        )

    report["ok"] = True
    return report
