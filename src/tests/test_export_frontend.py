"""The deployment graph takes PCM, and it carries the front-end's own tables.

``test_frontend.py`` proves the numpy cache writer, the torch front-end and the
sidecar agree.  This file proves the *artifact* that ships does too: one static
graph whose input is 160,000 float32 samples and whose output is logits, with the
transform inside it.  If this graph is right, the app has nothing to reimplement
and no way to drift from training.

The converter is not here -- ``qairt-converter`` is not installed in this
workspace -- so what is checked is ONNX Runtime's execution of the same graph,
plus the op inventory a reviewer has to check against Qualcomm's supported list.

Run either with pytest or directly: ``python src/tests/test_export_frontend.py``.
"""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from stt import export, frontend, model as model_module, preprocess, text

CONFIGS = pathlib.Path(__file__).resolve().parents[1] / "configs"
FRAMES = 500


def _config(name: str = "finetune.json") -> dict:
    return json.loads((CONFIGS / name).read_text(encoding="utf-8"))


def _model() -> torch.nn.Module:
    torch.manual_seed(0)
    model = model_module.build_model(_config()["model"], text.VOCAB_SIZE)
    return model.eval()


def _pcm(samples: int, seed: int = 0) -> np.ndarray:
    """Deterministic wideband signal: a swept tone plus noise, so no bin is empty."""
    rng = np.random.default_rng(seed)
    times = np.arange(samples, dtype=np.float32) / preprocess.SAMPLE_RATE
    tone = 0.2 * np.sin(2.0 * np.pi * (300.0 + 2500.0 * times / times[-1]) * times)
    return (tone + 0.02 * rng.standard_normal(samples)).astype(np.float32)


def _export(folder: pathlib.Path) -> tuple[str, np.ndarray, np.ndarray]:
    """Export the deploy graph and return its path plus the torch reference logits."""
    model = _model()
    n_mels = _config()["model"]["n_mels"]
    path = str(folder / "model_deploy.onnx")
    export.export_deploy_onnx(model, path, frames=FRAMES, n_mels=n_mels, batch=1)
    pcm = _pcm(frontend.samples_for(FRAMES))

    extractor = frontend.MelFrontEnd(FRAMES, n_mels)
    with torch.no_grad():
        features = extractor(torch.from_numpy(pcm)[None])
        logits = model(features)[0].numpy()
    return path, pcm, logits


def test_the_deploy_graph_takes_pcm_and_returns_logits() -> None:
    """One input, one output, both pinned: the HTP binary needs no guessing."""
    import onnxruntime as ort

    with tempfile.TemporaryDirectory() as folder:
        path, pcm, _ = _export(pathlib.Path(folder))
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        assert [entry.name for entry in session.get_inputs()] == ["pcm"]
        assert [entry.name for entry in session.get_outputs()] == ["logits"]
        assert session.get_inputs()[0].shape == [1, frontend.samples_for(FRAMES)]
        # Declared, not inferred: HTP compiles against the stated shape.
        assert session.get_outputs()[0].shape == [1, 125, text.VOCAB_SIZE]

        got = session.run(None, {"pcm": pcm[None]})[0]
        frames = _config()["shape"]["frames"]
        blocks = len(_config()["model"]["channels"])
        assert got.shape == (1, 125, text.VOCAB_SIZE), got.shape
        assert int(got.shape[1]) < frames, (frames, blocks)


def test_the_deploy_graph_matches_the_torch_path() -> None:
    """ONNX Runtime on the same PCM must give the logits torch gives."""
    import onnxruntime as ort

    with tempfile.TemporaryDirectory() as folder:
        path, pcm, expected = _export(pathlib.Path(folder))
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        got = session.run(None, {"pcm": pcm[None]})[0][0]

    assert np.isfinite(got).all()
    delta = float(np.abs(got - expected).max())
    print(f"     max |logit difference| = {delta:.3e}")
    assert delta < 1e-3, f"deploy graph differs from torch by {delta:.3e}"


def test_the_front_end_inside_the_graph_is_the_cache_writer() -> None:
    """The frames the graph computes are the frames the corpus pass caches."""
    import onnxruntime as ort

    with tempfile.TemporaryDirectory() as folder:
        path, pcm, _ = _export(pathlib.Path(folder))
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        # Feed a graph that stops at the transform, by running a session over the
        # full graph and checking the front-end separately would hide the seam;
        # instead compare the transform torch runs inside the deployed export.
        model = _model()
        n_mels = _config()["model"]["n_mels"]
        extractor = frontend.MelFrontEnd(FRAMES, n_mels)
        with torch.no_grad():
            features = extractor(torch.from_numpy(pcm)[None])[0].numpy()
        expected = preprocess.log_mel(pcm)[:FRAMES]
        delta = float(np.abs(features - expected).max())
        assert features.shape == expected.shape, (features.shape, expected.shape)
        assert delta < 1e-3, f"front-end differs from the cache writer by {delta:.3e}"

        # And the full graph is those frames through the encoder.
        got = session.run(None, {"pcm": pcm[None]})[0][0]
        reference = model(torch.from_numpy(features)[None])[0].detach().numpy()
        assert np.allclose(got, reference, atol=1e-3), np.abs(got - reference).max()


def test_the_graph_states_its_front_end_contract() -> None:
    """A package that cannot say which extractor built it is not a package."""
    import onnx

    with tempfile.TemporaryDirectory() as folder:
        path, _, _ = _export(pathlib.Path(folder))
        model = onnx.load(path)

    metadata = {prop.key: prop.value for prop in model.metadata_props}
    assert "stt_frontend" in metadata, sorted(metadata)
    contract = json.loads(metadata["stt_frontend"])
    expected = frontend.constants(_config()["model"]["n_mels"])
    for key, value in expected.items():
        assert contract[key] == value, (key, contract[key], value)
    assert contract["pcm_samples"] == frontend.samples_for(FRAMES)
    assert contract["frontend_in_graph"] is True
    assert contract["frontend_quantised"] is False
    # Shipping the front-end fixes the input contract, not where it runs.
    assert contract["frontend_placement"] == "unspecified"
    assert contract["input"] == "pcm"


def test_the_graph_carries_the_sidecar_tables() -> None:
    """Graph and ``frontend.bin`` are the same numbers, not copies of them."""
    with tempfile.TemporaryDirectory() as folder:
        path, _, _ = _export(pathlib.Path(folder))
        report = export.assert_frontend_tables(path, _config()["model"]["n_mels"])
    assert report["dft_weight"] and report["mel_weight"], report
    assert report["opset"] == 13, report


def test_an_unrelated_clip_still_fails() -> None:
    """A fake-quant clamp (+-127) is not the log floor, so it is still refused."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    with tempfile.TemporaryDirectory() as folder:
        path = str(pathlib.Path(folder) / "stray_clip.onnx")
        nodes = [
            helper.make_node("Clip", ["x", "min", "max"], ["y"]),
        ]
        graph = helper.make_graph(
            nodes,
            "stray",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
            initializer=[
                numpy_helper.from_array(np.array(-127.0, dtype=np.float32), "min"),
                numpy_helper.from_array(np.array(127.0, dtype=np.float32), "max"),
            ],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        onnx.save(model, path)

        try:
            export.assert_no_fake_quant_residue(path, allowed_clip_min=preprocess.LOG_FLOOR)
        except AssertionError as error:
            assert "Clip" in str(error), error
        else:
            raise AssertionError("a fake-quant-sized Clip was tolerated")

        # Without the allowance, even the legitimate floor Clip is refused.
        floor_path = str(pathlib.Path(folder) / "floor_only.onnx")
        floor_graph = helper.make_graph(
            [helper.make_node("Clip", ["x", "min"], ["y"])],
            "floor",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
            initializer=[numpy_helper.from_array(np.array(preprocess.LOG_FLOOR, dtype=np.float32), "min")],
        )
        onnx.save(helper.make_model(floor_graph, opset_imports=[helper.make_opsetid("", 13)]), floor_path)
        try:
            export.assert_no_fake_quant_residue(floor_path)
        except AssertionError:
            pass
        else:
            raise AssertionError("strict mode tolerated a Clip")
        export.assert_no_fake_quant_residue(floor_path, allowed_clip_min=preprocess.LOG_FLOOR)


def test_the_static_graph_ships_no_dynamic_pad_arguments() -> None:
    """The exporter's constant-expression pads are folded before the converter."""
    import onnx
    from onnx import numpy_helper

    with tempfile.TemporaryDirectory() as folder:
        path, _, _ = _export(pathlib.Path(folder))
        graph = onnx.load(path).graph

    pads = {initialiser.name: initialiser for initialiser in graph.initializer}
    pad_nodes = [node for node in graph.node if node.op_type == "Pad"]
    assert len(pad_nodes) == 1, [node.op_type for node in graph.node]
    node = pad_nodes[0]
    assert node.input[1] in pads, f"pad argument {node.input[1]!r} is computed at run time"
    values = numpy_helper.to_array(pads[node.input[1]]).reshape(-1).tolist()
    half = frontend.WIN_SAMPLES // 2
    assert values == [0, 0, half, 0, 0, half], values
    modes = [attribute.s for attribute in node.attribute if attribute.name == "mode"]
    assert modes == [b"reflect"], modes


def test_the_graph_has_no_rounding() -> None:
    """A QAT wrapper traced into this graph would add Round; none may survive."""
    import onnx

    with tempfile.TemporaryDirectory() as folder:
        path, _, _ = _export(pathlib.Path(folder))
        graph = onnx.load(path).graph
    operators = {node.op_type for node in graph.node}
    assert "Round" not in operators, sorted(operators)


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
