"""QAT plumbing, QDQ export and the encoding-survival assertion.

Run either with pytest or directly: ``python src/tests/test_qdq_export.py``.
"""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from stt import export, model as model_module, qat, replay, text

MODEL_CFG = {
    "n_mels": 8,
    "vocab_size": text.VOCAB_SIZE,
    "channels": (8,),
    "gru_hidden": 0,
    "dropout": 0.0,
    "kernel": 3,
}

QAT_CFG = {
    "default": {"weight_bits": 8, "act_bits": 8},
    "overrides": {"head": {"weight_bits": 16, "act_bits": 16}},
}


def _tiny_model() -> torch.nn.Module:
    torch.manual_seed(0)
    return model_module.build_model(MODEL_CFG, text.VOCAB_SIZE)


def _exercise(model: torch.nn.Module, steps: int = 8) -> torch.Tensor:
    """Run real gradient steps so the observers see non-trivial ranges."""
    model.train()
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-2)
    inputs = torch.randn(2, 24, MODEL_CFG["n_mels"])
    for _ in range(steps):
        optimiser.zero_grad()
        logits = model(inputs)
        logits.pow(2).mean().backward()
        optimiser.step()
    return inputs


def test_model_rejects_vocab_mismatch() -> None:
    try:
        model_module.build_model({**MODEL_CFG, "vocab_size": 41}, text.VOCAB_SIZE)
    except ValueError:
        return
    raise AssertionError("build_model accepted a vocabulary of the wrong size")


def test_assert_qat_live_catches_a_plain_model() -> None:
    try:
        qat.assert_qat_live(_tiny_model())
    except RuntimeError:
        return
    raise AssertionError("assert_qat_live accepted a model with no fake-quant")


def test_enable_qat_replaces_the_projection() -> None:
    model = _tiny_model()
    replaced = qat.enable_qat(model, qat.build_qat_plan(QAT_CFG))
    assert "head" in replaced, replaced
    assert "encoder.0.conv" in replaced, replaced
    head = dict(model.named_modules())["head"]
    assert isinstance(head, qat.QATLinear)
    assert head.scheme.weight_bits == 16, "head override to 16-bit was not applied"
    assert head.w_quant.qmax == 32767, head.w_quant.qmax
    qat.assert_qat_live(model)


def test_shipped_configs_load() -> None:
    """The files in src/configs are what training reads, not the dicts above."""
    configs = pathlib.Path(__file__).resolve().parents[1] / "configs"
    for name in ("pretrain.json", "finetune.json"):
        config = json.loads((configs / name).read_text(encoding="utf-8"))
        plan = qat.build_qat_plan(config["qat"])
        assert isinstance(plan["default"], qat.QScheme), name

    finetune = json.loads((configs / "finetune.json").read_text(encoding="utf-8"))
    plan = qat.build_qat_plan(finetune["qat"])
    assert plan["overrides"]["head"].weight_bits == 16, plan["overrides"]

    model = model_module.build_model(finetune["model"], text.VOCAB_SIZE)
    replaced = qat.enable_qat(model, plan)
    assert replaced == ["encoder.0.conv", "encoder.1.conv", "head"], replaced


def test_unknown_quant_key_is_rejected() -> None:
    try:
        qat.build_qat_plan({"default": {"weight_bits": 8, "weight_bitz": 8}})
    except ValueError:
        return
    raise AssertionError("build_qat_plan silently accepted a misspelled key")


def test_static_export_pins_the_deployment_shape() -> None:
    """The converter gets one fixed shape; the training graph stays dynamic.

    HTP binaries cannot take a symbolic batch or time, so if this path ever
    regresses the failure shows up as a conversion error on the user's machine
    rather than here.
    """
    import onnxruntime as ort

    model = _tiny_model()
    frames = 40
    with tempfile.TemporaryDirectory() as folder:
        path = str(pathlib.Path(folder) / "static.onnx")
        export.export_float_onnx(
            model, path, n_mels=MODEL_CFG["n_mels"], frames=frames, batch=1, static=True
        )
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        assert session.get_inputs()[0].shape == [1, frames, MODEL_CFG["n_mels"]], (
            session.get_inputs()[0].shape
        )
        output_shape = session.get_outputs()[0].shape
        assert output_shape[0] == 1 and output_shape[2] == text.VOCAB_SIZE, output_shape
        result = session.run(
            None, {"features": np.zeros((1, frames, MODEL_CFG["n_mels"]), dtype=np.float32)}
        )[0]
        assert list(result.shape) == output_shape, (result.shape, output_shape)


def test_replay_ratio_is_honoured() -> None:
    mixed = list(replay.mix_replay(range(10), ["r0", "r1"], 0.2))
    assert len(mixed) == 12, mixed
    assert sum(1 for item in mixed if isinstance(item, str)) == 2


def test_replay_rejects_bad_ratios() -> None:
    for bad in (0.0, 1.0, -0.5):
        try:
            list(replay.mix_replay([1], [2], bad))
        except ValueError:
            continue
        raise AssertionError(f"mix_replay accepted ratio {bad}")


def test_qdq_export_keeps_encodings() -> None:
    """8-bit layers travel in the graph; the 16-bit head travels as overrides."""
    model = _tiny_model()
    qat.enable_qat(model, qat.build_qat_plan(QAT_CFG))
    inputs = _exercise(model)

    qat.convert_qat(model)
    qparams = qat.collect_qparams(model, text.VOCAB_SIZE)
    assert set(qparams["modules"]) == {"encoder.0.conv", "head"}, sorted(qparams["modules"])

    with tempfile.TemporaryDirectory() as directory:
        float_path = f"{directory}/model_float.onnx"
        qdq_path = f"{directory}/model_qdq.onnx"

        export.export_float_onnx(model, float_path, MODEL_CFG["n_mels"], frames=inputs.shape[1])
        export.insert_qdq(float_path, qdq_path, qparams)
        report = export.assert_encodings_survive(qdq_path, qparams)

        assert report["ok"] is True
        assert report["modules"]["encoder.0.conv"]["weight_bits"] == 8
        assert report["deferred"] == {"head": 16}, report["deferred"]
        assert report["quantize_nodes"] >= 1, report
        assert report["dequantize_nodes"] >= 2, report

        # The int8 conv weight really is an integer initialiser in the file.
        import onnx

        graph = onnx.load(qdq_path).graph
        stored = {initialiser.name: initialiser for initialiser in graph.initializer}
        assert stored["encoder.0.conv.weight_q"].data_type == onnx.TensorProto.INT8
        assert "encoder.0.conv.weight" not in stored, "float weight survived the export"
        assert "head.weight_q" not in stored, "16-bit weight must not be in the graph"

        # The head travels as QNN encodings, and every key must resolve.
        overrides = export.build_quantization_overrides(qparams, qdq_path)
        resolved = export.assert_overrides_resolve(qdq_path, overrides)
        assert resolved["bitwidths"] == [16], resolved

        head_encodings = overrides["param_encodings"]["head.weight"]
        assert len(head_encodings) == text.VOCAB_SIZE, len(head_encodings)
        assert all(encoding["bitwidth"] == 16 for encoding in head_encodings)
        assert all(encoding["is_symmetric"] == "True" for encoding in head_encodings)
        assert all(encoding["min"] < encoding["max"] for encoding in head_encodings)
        assert len(overrides["activation_encodings"]) == 1, overrides["activation_encodings"]

        # The graph must execute at the batch and length the loop actually uses.
        # A graph baked at batch 1 would reject this and look like a shape bug.
        import onnxruntime as ort

        session = ort.InferenceSession(qdq_path, providers=["CPUExecutionProvider"])
        assert session.get_inputs()[0].shape[0] in ("batch", None), session.get_inputs()[0].shape
        onnx_out = session.run(None, {"features": inputs.numpy()})[0]

        model.eval()
        with torch.no_grad():
            torch_out = model(inputs).numpy()

        assert onnx_out.shape == torch_out.shape, (onnx_out.shape, torch_out.shape)
        assert np.isfinite(onnx_out).all()
        relative = np.linalg.norm(onnx_out - torch_out) / max(np.linalg.norm(torch_out), 1e-9)
        print(f"     QDQ vs torch relative error: {relative:.4f}")
        assert relative < 0.25, f"QDQ graph diverges from the trained model: {relative:.4f}"


def main() -> int:
    failures = 0
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            try:
                function()
            except Exception as error:  # noqa: BLE001 - test runner
                failures += 1
                print(f"FAIL {name}: {type(error).__name__}: {error}")
            else:
                print(f"ok   {name}")
    print(f"\n{'FAILED' if failures else 'PASSED'}: {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
