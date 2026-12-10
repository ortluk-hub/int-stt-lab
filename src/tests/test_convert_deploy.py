"""The converter script must be right where the SDK is absent.

``qairt-converter`` is not installed here, so the script is tested against a fake
SDK: a stand-in converter and a stand-in HTP context-binary generator, both
executables in a temporary ``bin/<host>/`` directory.  That proves the parts this
repo owns -- what it feeds the tools, what it reads back, how it decides a
placement, and the exit code -- without pretending to prove anything about
Qualcomm's tools.

What the fake cannot prove: that the real converter accepts these arguments.  That
is the point of running the script on the user's machine.

Run either with pytest or directly: ``python src/tests/test_convert_deploy.py``.
"""

from __future__ import annotations

import json
import os
import pathlib
import stat
import subprocess
import sys
import tempfile

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from stt import convert_deploy, export, model as model_module, text  # noqa: E402

SRC = pathlib.Path(__file__).resolve().parents[1]
CONFIGS = SRC / "configs"
FRAMES = 500

_GRAPH: pathlib.Path | None = None
_TEMP: pathlib.Path | None = None


def _config() -> dict:
    return json.loads((CONFIGS / "finetune.json").read_text(encoding="utf-8"))


def _deploy_graph() -> pathlib.Path:
    """Export once: every test compares against the same artifact."""
    global _GRAPH, _TEMP
    if _GRAPH is None:
        _TEMP = pathlib.Path(tempfile.mkdtemp(prefix="stt_convert_"))
        torch.manual_seed(0)
        model = model_module.build_model(_config()["model"], text.VOCAB_SIZE).eval()
        _GRAPH = _TEMP / "model_deploy.onnx"
        export.export_deploy_onnx(
            model, str(_GRAPH), frames=FRAMES, n_mels=_config()["model"]["n_mels"], batch=1
        )
    return _GRAPH


def _tool(path: pathlib.Path, body: str) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env python3\n" + body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _fake_sdk(folder: pathlib.Path, *, dry_run: str = "Conversion dry run finished", compose: str | None = None) -> pathlib.Path:
    """A directory that looks like an SDK: tools in ``bin/<host>/``, a backend lib."""
    sdk = folder / "sdk"
    host = "x86_64-linux-clang"
    _tool(
        sdk / "bin" / host / "qairt-converter",
        """
import pathlib
import sys

args = sys.argv[1:]
if "--version" in args:
    print("fake qairt-converter 0.0")
    raise SystemExit(0)
if "--dry_run" in args:
    print(__DRY__)
    raise SystemExit(0)
target = pathlib.Path(args[args.index("--output_path") + 1])
target.write_bytes(b"FAKEDLC")
print("Conversion completed: " + str(target))
""".replace("__DRY__", repr(dry_run)),
    )
    (sdk / "lib" / host).mkdir(parents=True, exist_ok=True)
    (sdk / "lib" / host / "libQnnHtp.so").write_bytes(b"\x7fELF fake")
    (sdk / "lib" / host / "libQnnModelDlc.so").write_bytes(b"\x7fELF fake")
    if compose is not None:
        _tool(
            sdk / "bin" / host / "qnn-context-binary-generator",
            """
import sys

sys.stdout.write(__LOG__)
raise SystemExit(1)
""".replace("__LOG__", repr(compose)),
        )
    return sdk


def _run(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    return subprocess.run(
        [sys.executable, "-m", "stt.convert_deploy", *args],
        cwd=str(SRC),
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )


def test_the_inventory_separates_the_two_halves() -> None:
    """Every node is attributed to the half that produced it, by its name."""
    ops = convert_deploy.inventory(_deploy_graph())
    table = convert_deploy.aggregate(ops)

    frontend_ops = set(table["front-end"])
    encoder_ops = set(table["encoder"])
    assert {"Conv", "Pad", "Split", "Clip", "Log"} <= frontend_ops, sorted(frontend_ops)
    assert {"Conv", "GRU", "MatMul"} <= encoder_ops, sorted(encoder_ops)
    # Conv appears in both halves, so the halves are compared by node, not by type.
    frontend_nodes = {name for names in table["front-end"].values() for name in names}
    encoder_nodes = {name for names in table["encoder"].values() for name in names}
    assert not frontend_nodes & encoder_nodes
    # The exporter also leaves a few unnamed constants at top level; they belong to
    # neither half, so they must be reported as "other" rather than guessed at.
    assert all(op.part != "other" or op.op_type == "Constant" for op in ops), [
        op for op in ops if op.part == "other"
    ]
    # The DFT and mel convolutions are both in the transform.
    assert len(table["front-end"]["Conv"]) == 2, table["front-end"]["Conv"]


def test_a_refusal_line_names_the_operator() -> None:
    """Only a line that names the operator *and* reads like a refusal counts."""
    log = """
<W> Warning: unsupported op Split, splitting the graph
202.2ms [ ERROR ] Failed to validate op /frontend/Log with error 0xc26
202.2ms [ INFO ] graph split into 2 partitions
Conversion completed
"""
    found = convert_deploy.refusal_evidence(log, ["Split", "Log", "Conv", "Add"])
    assert "Split" in found and "Log" in found, found
    assert "Conv" not in found, found
    # Lower-case prose about splitting must not be read as evidence about Split
    # in a log that does not name the operator.
    prose = convert_deploy.refusal_evidence("the graph split failed", ["Split"])
    assert "Split" not in prose, prose


def test_the_converter_gets_the_shape_the_artifact_pins() -> None:
    """The DLC must be built for 160,000 samples, not for a guess."""
    sdk = _fake_sdk(pathlib.Path(tempfile.mkdtemp(prefix="stt_sdk_")))
    converter = convert_deploy.find_tool("qairt-converter", sdk)
    assert converter is not None
    command = convert_deploy.convert_args(
        converter,
        _deploy_graph(),
        pathlib.Path("/tmp/x.dlc"),
        soc="SM8350",
        overrides=None,
        dry_run=False,
    )
    joined = " ".join(command)
    assert "--target_backend HTP" in joined, joined
    assert "--target_soc_model SM8350" in joined, joined
    assert "--source_model_input_shape pcm 1,160000" in joined, joined
    assert "--out_tensor_node logits" in joined, joined
    assert "--dry_run" not in joined, joined


def test_a_refused_operator_is_reported_as_not_htp() -> None:
    """A failed HTP compose names the operator, and the table says CPU/other."""
    folder = pathlib.Path(tempfile.mkdtemp(prefix="stt_convert_run_"))
    sdk = _fake_sdk(
        folder,
        dry_run="Unsupported attributes for op Log: axis",
        compose="202.2ms [ ERROR ] Failed to validate op /frontend/Log with error 0xc26\nGraph Compose failure\n",
    )
    report = folder / "report.json"
    result = _run("--onnx", str(_deploy_graph()), "--out", str(folder / "out"), "--sdk", str(sdk), "--report", str(report))

    assert result.returncode == 2, (result.returncode, result.stdout, result.stderr)
    assert "CPU/other" in result.stdout, result.stdout
    assert "HTP compose: failed" in result.stdout, result.stdout
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["compose_state"] == "refused", payload["compose_state"]
    assert payload["operators"]["front-end"]["Log"]["placement"] == "CPU/other", payload["operators"]
    # A failed compose proves nothing about the others: "not refused", not "HTP".
    assert payload["operators"]["front-end"]["Conv"]["placement"] == "not refused", payload["operators"]["front-end"]
    attempts = [stage for stage in payload["stages"] if stage["name"].startswith("htp_compose")]
    assert len(attempts) == 1 and attempts[0]["returncode"] == 1, attempts
    # A refusal is real evidence, so there is no second attempt with a config.
    # The first attempt also carries no --config_file: the least there is to get wrong.
    assert "--config_file" not in attempts[0]["command"], attempts[0]["command"]
    # The exact command is on record, so it can be re-run by hand.
    convert = next(stage for stage in payload["stages"] if stage["name"] == "convert")
    assert "--input_network" in " ".join(convert["command"]), convert["command"]


def test_a_bad_generated_config_is_a_setup_failure_not_a_refusal() -> None:
    """A guessed config that the SDK rejects must not become an operator refusal.

    The fake compose fails the way a wrong config does -- naming a file, and naming
    an operator in the same breath.  The report must call this a setup failure, keep
    every operator row unknown, and say so in the exit code (4), never 2.
    """
    folder = pathlib.Path(tempfile.mkdtemp(prefix="stt_convert_setup_"))
    sdk = _fake_sdk(
        folder,
        compose=(
            "202.2ms [ ERROR ] failed to parse config file htp_backend_config_generated.json: devices[0]\n"
            "202.2ms [ ERROR ] invalid value for op /frontend/Log while reading the config\n"
            "Graph Compose failure\n"
        ),
    )
    report = folder / "report.json"
    result = _run("--onnx", str(_deploy_graph()), "--out", str(folder / "out"), "--sdk", str(sdk), "--report", str(report))

    assert result.returncode == 4, (result.returncode, result.stdout, result.stderr)
    assert "failed on setup, not on an operator" in result.stdout, result.stdout
    assert "CPU/other" not in result.stdout, result.stdout

    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["compose_state"] == "setup", payload["compose_state"]
    assert payload["operators"]["front-end"]["Log"]["placement"] == "unclear", payload["operators"]["front-end"]
    assert payload["operators"]["front-end"]["Log"]["evidence"] == [], payload["operators"]["front-end"]
    assert payload["operators"]["front-end"]["Conv"]["placement"] == "unclear", payload["operators"]["front-end"]

    attempts = [stage for stage in payload["stages"] if stage["name"].startswith("htp_compose")]
    assert [stage["name"] for stage in attempts] == ["htp_compose", "htp_compose_config"], attempts
    assert "--config_file" in attempts[1]["command"], attempts[1]["command"]
    assert "generated config" in attempts[1]["note"], attempts[1]


def test_a_config_that_works_on_the_retry_still_proves_the_htp() -> None:
    """An SDK that needs a config still answers the question when the retry works."""
    folder = pathlib.Path(tempfile.mkdtemp(prefix="stt_convert_retry_"))
    sdk = _fake_sdk(folder, compose="")
    tool = sdk / "bin" / "x86_64-linux-clang" / "qnn-context-binary-generator"
    # First call (no config) fails like an SDK that wants one; the retry succeeds.
    _tool(
        tool,
        """
import sys

if "--config_file" in sys.argv:
    print("Graph composed successfully")
    raise SystemExit(0)
print("202.2ms [ ERROR ] failed to load backend extensions: config required")
raise SystemExit(1)
""",
    )
    report = folder / "report.json"
    result = _run("--onnx", str(_deploy_graph()), "--out", str(folder / "out"), "--sdk", str(sdk), "--report", str(report))

    assert result.returncode == 0, (result.returncode, result.stdout, result.stderr)
    assert "HTP compose: succeeded" in result.stdout, result.stdout
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["compose_state"] == "ok", payload["compose_state"]
    assert payload["operators"]["front-end"]["Log"]["placement"] == "HTP", payload["operators"]["front-end"]


def test_a_clean_run_that_cannot_compose_does_not_claim_the_htp() -> None:
    """No compose tool means placement is unknown -- exit 4, not a pass."""
    folder = pathlib.Path(tempfile.mkdtemp(prefix="stt_convert_clean_"))
    sdk = _fake_sdk(folder)
    result = _run("--onnx", str(_deploy_graph()), "--out", str(folder / "out"), "--sdk", str(sdk))

    assert result.returncode == 4, (result.returncode, result.stdout, result.stderr)
    assert "placement is unknown" in result.stdout, result.stdout
    assert "CPU/other" not in result.stdout, result.stdout


def test_a_clean_run_with_a_good_compose_reports_the_whole_graph_on_htp() -> None:
    """The one case where the report may say the front-end is on the HTP."""
    folder = pathlib.Path(tempfile.mkdtemp(prefix="stt_convert_ok_"))
    sdk = _fake_sdk(folder, compose="Graph composed successfully\n")
    # Exit 0 from the fake generator: rewrite it to succeed.
    tool = sdk / "bin" / "x86_64-linux-clang" / "qnn-context-binary-generator"
    _tool(tool, '\nimport sys\n\nprint("Graph composed successfully")\nraise SystemExit(0)\n')

    result = _run("--onnx", str(_deploy_graph()), "--out", str(folder / "out"), "--sdk", str(sdk))
    assert result.returncode == 0, (result.returncode, result.stdout, result.stderr)
    assert "HTP compose: succeeded" in result.stdout, result.stdout
    assert "CPU/other" not in result.stdout, result.stdout


def test_a_missing_converter_is_a_clear_failure() -> None:
    """No SDK is a message, not a traceback."""
    result = _run("--onnx", str(_deploy_graph()), "--sdk", "/nonexistent/sdk", "--out", str(pathlib.Path(tempfile.mkdtemp()) / "out"))
    assert result.returncode == 3, (result.returncode, result.stdout, result.stderr)
    assert "qairt-converter not found" in result.stderr, result.stderr


def main() -> int:
    failures = 0
    for name, function in sorted(globals().items()):
        if not name.startswith("test_") or not callable(function):
            continue
        try:
            function()
        except Exception as error:  # noqa: BLE001 - a test runner reports, it does not raise
            failures += 1
            print(f"FAIL {name}: {type(error).__name__}: {error}")
        else:
            print(f"ok   {name}")
    print(f"\n{'FAILED' if failures else 'PASSED'}: {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
