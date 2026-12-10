"""Convert ``model_deploy.onnx`` with ``qairt-converter`` and report what the HTP takes.

Why a script and not a line in the docs
--------------------------------------
The front-end is float by design (see ``docs/frontend-contract.md``): an int8
transform would quantise amplitudes before the log.  That leaves one question the
tests here cannot answer, because the SDK is not in this workspace: does the HTP
accept the transform's operators, or does it refuse them and force them onto the
CPU?  The answer changes the package -- accepted, the artifact is one HTP graph;
refused, the app runs the C sidecar (or a second, CPU graph) for the front-end.

How the placement is read
-------------------------
The HTP backend does not move single operators to the CPU.  It composes the whole
graph on the HTP or it fails, and when it fails the log names the operator it
refused.  So "which ops land on the CPU" here means "which ops the HTP refused,
and which therefore have to run somewhere else".  The stages are:

1. ``qairt-converter --dry_run info`` -- the converter's own check of the target
   backend, before anything is written.  Reported, not trusted alone.
2. ``qairt-converter`` -- the real conversion to a DLC.
3. ``qnn-context-binary-generator --backend libQnnHtp.so`` -- the HTP composes the
   graph and prints what it accepts.  This is the placement evidence.  Skipped
   with a clear message when the tools are not on the PATH.

The compose step runs twice if it has to: first with no ``--config_file`` at all,
and only when that fails without naming an operator, again with a config.  A config
written by this script is a guess about the SDK's schema.  If the guess is wrong,
the failure is reported as a setup problem and the operator rows stay unknown -- it
must never turn into "the HTP refused Log".  A refusal is read only from an
operator-validation line, never from a generic error.

Every stage writes its full output to ``<out>/logs/``.  The report is printed as a
table and, with ``--report``, written as JSON.

Usage
-----
    cd src && python -m stt.convert_deploy --onnx ../build/model_deploy.onnx

The SDK is found through ``QAIRT_SDK_ROOT`` (or ``QNN_SDK_ROOT``), or ``--sdk``.
Pass ``--no-compose`` to stop after the DLC, and ``--extra`` to append arguments
this SDK version spells differently.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Iterable, NamedTuple

#: Node names in the deploy graph carry their origin: ``/frontend/...`` is the
#: transform, ``/encoder/...`` the quantised part.  Splitting the report that way
#: is the whole point -- one line says whether the transform blocks the HTP.
FRONTEND_PREFIX = "/frontend/"
ENCODER_PREFIX = "/encoder/"

#: A line is an operator refusal only when it names an operator of this graph *and*
#: carries one of these markers.  "fail" or "error" alone is not enough: a broken
#: backend config, a missing library and a missing file say "error" too, and
#: turning one of those into "the HTP refused Log" is the wrong answer to the very
#: question this script exists to answer.  Matched case-insensitively; operator
#: names are matched case-sensitively.
OP_REFUSAL_MARKERS = (
    "validate op",
    "validateopconfig",
    "opconfig failed",
    "unsupported op",
    "unsupported operator",
    "operator is not supported",
    "op is not supported",
    "op not supported",
    "not supported by htp",
    "not supported on htp",
    "no implementation for op",
    "cannot add op",
    "failed to compose op",
)

#: A failure that talks about a file, a config or a library is a setup failure, so it
#: is reported as one and the operator rows are left unknown.
CONFIG_FAILURE_MARKERS = (
    "config",
    ".json",
    "backend_extensions",
    "shared_library",
    "shared library",
    "no such file",
    "could not open",
    "cannot open",
    "failed to open",
    "failed to load",
    "failed to parse",
    "parse error",
    "invalid argument",
    "unrecognized arguments",
    "unknown argument",
    "usage:",
)

DEFAULT_SOC = "SM8350"

#: HTP revision per SoC, for the generated config.  Only the SoC this project
#: targets is stated: an invented ``v`` number for another chip would be worse than
#: no number at all.
DSP_ARCH = {"SM8350": "v68"}


class Op(NamedTuple):
    name: str
    op_type: str
    part: str


def part_of(node_name: str) -> str:
    """Which half of the deploy graph a node belongs to."""
    if node_name.startswith(FRONTEND_PREFIX):
        return "front-end"
    if node_name.startswith(ENCODER_PREFIX):
        return "encoder"
    return "other"


def inventory(onnx_path: str | pathlib.Path) -> list[Op]:
    """Every node in the graph, named after the half it belongs to.

    The names are read, not guessed: ``torch.onnx.export`` keeps the module path
    as the node name, and ``export.export_deploy_onnx`` builds the deploy graph as
    ``frontend`` plus ``encoder``.  A graph from another source lands in "other"
    instead of being silently attributed.  Constants are included because the
    converter has to accept them too.
    """
    import onnx

    graph = onnx.load(str(onnx_path)).graph
    return [Op(node.name or f"node_{index}", node.op_type, part_of(node.name or "")) for index, node in enumerate(graph.node)]


def aggregate(ops: Iterable[Op]) -> dict[str, dict[str, list[str]]]:
    """``part -> op_type -> node names``, for a table with one row per operator."""
    table: dict[str, dict[str, list[str]]] = {}
    for op in ops:
        table.setdefault(op.part, {}).setdefault(op.op_type, []).append(op.name)
    return table


def has_op_refusal(text: str) -> bool:
    """True when any line carries an operator-validation marker."""
    lowered = text.lower()
    return any(marker in lowered for marker in OP_REFUSAL_MARKERS)


def refusal_evidence(text: str, op_types: Iterable[str]) -> dict[str, list[str]]:
    """Which operator types a log named in an operator-validation line.

    Only operators this graph actually contains are searched for, so prose about
    "the output" cannot be mistaken for evidence about ``Output``.  The operator
    name must appear with word boundaries and the line must carry one of
    ``OP_REFUSAL_MARKERS``; both conditions are required.  A log that merely lists an
    operator, or that fails while reading a config that mentions one, has said
    nothing about accepting or refusing it.
    """
    found: dict[str, list[str]] = {}
    patterns = {op: re.compile(rf"(?<![\w]){re.escape(op)}(?![\w])") for op in sorted(set(op_types))}
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line:
            continue
        lowered = line.lower()
        if not any(marker in lowered for marker in OP_REFUSAL_MARKERS):
            continue
        for op_type, pattern in patterns.items():
            if pattern.search(line):
                found.setdefault(op_type, []).append(line.strip())
    return found


class Tool(NamedTuple):
    path: pathlib.Path
    version: str


def sdk_root(explicit: str | None) -> pathlib.Path | None:
    """``--sdk``, then the two variables the SDK docs use, in that order."""
    for candidate in (explicit, os.environ.get("QAIRT_SDK_ROOT"), os.environ.get("QNN_SDK_ROOT")):
        if candidate:
            path = pathlib.Path(candidate).expanduser()
            if path.is_dir():
                return path
    return None


def find_tool(name: str, sdk: pathlib.Path | None) -> pathlib.Path | None:
    """A tool from the SDK's ``bin/<host>/`` directories, else from the PATH.

    The host directory (``x86_64-linux-clang``, ``aarch64-linux``, ...) differs per
    install, so it is globbed rather than assumed; the PATH is the fallback for a
    user who set the SDK up with ``source env.sh``.
    """
    if sdk is not None:
        for candidate in sorted(sdk.glob(f"bin/*/{name}")) + [sdk / "bin" / name]:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate
    found = shutil.which(name)
    return pathlib.Path(found) if found else None


def find_lib(name: str, sdk: pathlib.Path | None) -> pathlib.Path | None:
    """A backend library from the SDK's ``lib/<host>/`` directories."""
    if sdk is not None:
        for candidate in sorted(sdk.glob(f"lib/*/{name}")):
            if candidate.is_file():
                return candidate
    return None


def version_of(tool: pathlib.Path) -> str:
    """First line of ``--version``; empty when the tool has no such flag."""
    try:
        result = subprocess.run([str(tool), "--version"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return ""
    first = (result.stdout or result.stderr).strip().splitlines()
    return first[0][:120] if first else ""


def _input_shape(onnx_path: str | pathlib.Path) -> tuple[str, str]:
    """The single input's name and ``1,160000``-style dimensions, from the graph.

    Taken from the file rather than from the config: the converter has to be told
    the shape the artifact actually pins, or it guesses and the HTP context is
    built for a different sample count.
    """
    import onnx

    graph = onnx.load(str(onnx_path)).graph
    inputs = [value for value in graph.input if value.name not in {i.name for i in graph.initializer}]
    if len(inputs) != 1:
        raise SystemExit(f"{onnx_path}: expected one graph input, found {[value.name for value in inputs]}")
    entry = inputs[0]
    dims = entry.type.tensor_type.shape.dim
    if not all(dim.dim_value for dim in dims):
        raise SystemExit(
            f"{onnx_path}: input {entry.name!r} has symbolic dimensions; export a static graph "
            "(export.export_deploy_onnx) before converting"
        )
    return entry.name, ",".join(str(dim.dim_value) for dim in dims)


def convert_args(
    converter: pathlib.Path,
    onnx_path: pathlib.Path,
    dlc_path: pathlib.Path,
    *,
    soc: str,
    overrides: pathlib.Path | None,
    dry_run: bool,
    extra: Iterable[str] = (),
) -> list[str]:
    """The converter command line, printed before it runs so it can be re-run.

    ``--target_backend HTP`` is explicit even though HTP is the QAIRT default: a
    version where the default differs would otherwise answer a different question.
    """
    name, shape = _input_shape(onnx_path)
    command = [
        str(converter),
        "--input_network",
        str(onnx_path),
        "--output_path",
        str(dlc_path),
        "--source_model_input_shape",
        name,
        shape,
        "--out_tensor_node",
        "logits",
        "--target_backend",
        "HTP",
        "--target_soc_model",
        soc,
    ]
    if overrides is not None:
        command += ["--quantization_overrides", str(overrides)]
    if dry_run:
        command += ["--dry_run", "info"]
    command += list(extra)
    return command


class Stage(NamedTuple):
    name: str
    command: list[str]
    returncode: int
    output: str
    log: pathlib.Path | None
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    @property
    def skipped(self) -> bool:
        return self.returncode == -2


def run_stage(name: str, command: list[str], log_dir: pathlib.Path, timeout: float | None) -> Stage:
    """Run one SDK tool, keep its whole output, never raise on a non-zero exit."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{name}.log"
    print(f"\n$ {' '.join(command)}")
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        log.write_text("tool not found\n", encoding="utf-8")
        return Stage(name, command, -2, "tool not found", log)
    except subprocess.TimeoutExpired as expired:
        output = (expired.stdout or "") + (expired.stderr or "")
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        log.write_text(output + f"\n[timed out after {timeout}s]\n", encoding="utf-8")
        return Stage(name, command, -1, output, log)
    output = (result.stdout or "") + (result.stderr or "")
    log.write_text(output, encoding="utf-8")
    if output.strip():
        print(output.rstrip())
    print(f"[{name}] exit {result.returncode}  (log: {log})")
    return Stage(name, command, result.returncode, output, log)


def skipped_stage(name: str, reason: str) -> Stage:
    print(f"\n[{name}] skipped: {reason}")
    return Stage(name, [], -2, reason, None)


def compose_stage(
    dlc_path: pathlib.Path,
    out_dir: pathlib.Path,
    sdk: pathlib.Path | None,
    soc: str,
    log_dir: pathlib.Path,
    timeout: float | None,
    *,
    config_file: pathlib.Path | None = None,
    generated_config: bool = True,
) -> list[Stage]:
    """Ask the HTP backend to build a context binary, twice if the first try fails.

    This is the stage that answers the question: the HTP composes the graph or it
    refuses an operator.  The first attempt passes no ``--config_file`` at all --
    the least there is to get wrong -- and is retried with a config only when it
    fails *without naming an operator*.

    The ordering is the point.  A config written here is a guess about this SDK's
    schema; if the guess is wrong the compose fails while reading it, and that must
    be reported as a setup problem with every operator row left unknown.  Reading
    it as an operator refusal would answer "does the HTP take the transform?" with
    a fact about a JSON file.

    Returns every attempt in order, so the report can show both and the logs keep
    the evidence for each.
    """
    generator = find_tool("qnn-context-binary-generator", sdk)
    htp = find_lib("libQnnHtp.so", sdk)
    if generator is None:
        return [skipped_stage("htp_compose", "qnn-context-binary-generator is not in the SDK or on the PATH")]
    if htp is None:
        return [skipped_stage("htp_compose", "libQnnHtp.so was not found in the SDK's lib/<host>/ directories")]

    attempts: list[Stage] = []
    model, model_args, preamble = _htp_model(dlc_path, out_dir, sdk, log_dir, timeout)
    attempts.extend(preamble)
    if model is None:
        attempts.append(
            skipped_stage(
                "htp_compose",
                "neither libQnnModelDlc.so nor qnn-model-lib-generator is available, so the DLC "
                "cannot be handed to the HTP",
            )
        )
        return attempts

    command = [
        str(generator),
        "--backend",
        str(htp),
        "--model",
        str(model),
        *model_args,
        "--binary_file",
        f"{dlc_path.stem}.serialized.bin",
        "--output_dir",
        str(out_dir),
        "--log_level",
        "verbose",
    ]

    first = run_stage("htp_compose", command, log_dir, timeout)
    attempts.append(first)
    if first.ok or has_op_refusal(first.output):
        # A real refusal needs no config to become a better answer.
        return attempts

    config = config_file
    note = "user config"
    if config is None and generated_config:
        config = _generated_config(out_dir, soc, htp)
        note = "generated config -- a wrong file here is a setup failure, not a refusal"
    if config is None:
        return attempts

    retry = run_stage("htp_compose_config", command + ["--config_file", str(config)], log_dir, timeout)
    attempts.append(retry._replace(note=note))
    return attempts


def _htp_model(
    dlc_path: pathlib.Path,
    out_dir: pathlib.Path,
    sdk: pathlib.Path | None,
    log_dir: pathlib.Path,
    timeout: float | None,
) -> tuple[pathlib.Path | None, list[str], list[Stage]]:
    """The ``--model`` the compose step needs, the arguments it implies, its stages.

    Newer SDKs ship ``libQnnModelDlc.so``, which reads the DLC directly; older ones
    need ``qnn-model-lib-generator`` to turn the DLC into a model ``.so`` first.  That
    conversion is its own stage so its failure is reported as the tool failure it
    is, not folded into the compose verdict.
    """
    loader = find_lib("libQnnModelDlc.so", sdk)
    if loader is not None:
        return loader, ["--dlc_path", str(dlc_path)], []

    lib_generator = find_tool("qnn-model-lib-generator", sdk)
    if lib_generator is None:
        return None, [], []
    model_dir = out_dir / "model_lib"
    model_dir.mkdir(parents=True, exist_ok=True)
    built = run_stage(
        "model_lib",
        [str(lib_generator), "--input_dlc", str(dlc_path), "--output_dir", str(model_dir)],
        log_dir,
        timeout,
    )
    libraries = sorted(model_dir.glob("*.so"))
    if not built.ok or not libraries:
        return None, [], [built]
    return libraries[0], [], [built]


def _generated_config(out_dir: pathlib.Path, soc: str, htp: pathlib.Path) -> pathlib.Path:
    """A backend config guessed from the SoC, used only as the second attempt.

    The shape follows the SDK's ``backend_extensions`` description, but no SDK here
    can test it, so a failure with this file is evidence about the file and not
    about the graph.  ``classify_compose`` reports it as a setup problem for exactly
    that reason.

    Only SM8350's HTP revision is written (v68).  Another SoC gets no ``dsp_arch``
    rather than an invented number.
    """
    device: dict[str, str] = {"soc_model": soc}
    if soc.upper() in DSP_ARCH:
        device["dsp_arch"] = DSP_ARCH[soc.upper()]
    backend = out_dir / "htp_backend_config_generated.json"
    backend.write_text(json.dumps({"devices": [device]}, indent=2) + "\n", encoding="utf-8")
    context = out_dir / "htp_context_generated.json"
    context.write_text(
        json.dumps(
            {"backend_extensions": {"shared_library_path": str(htp), "config_file_path": str(backend)}},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return context


def classify_compose(stages: list[Stage]) -> str:
    """What the compose attempts proved: ``ok``, ``refused``, ``setup``, ``failed``, ``skipped``.

    ``setup`` is the case this module exists to keep separate: the tool ran but a
    config, a library or a file it was given was not usable.  It says nothing about
    the operators, so nothing may be attributed to them.
    """
    attempts = [stage for stage in stages if stage.name.startswith("htp_compose")]
    if not attempts:
        return "skipped"
    last = attempts[-1]
    if last.skipped:
        return "skipped"
    if last.ok:
        return "ok"
    if has_op_refusal(last.output):
        return "refused"
    lowered = last.output.lower()
    if any(marker in lowered for marker in CONFIG_FAILURE_MARKERS):
        return "setup"
    return "failed"


def placement(op_type: str, refused: dict[str, list[str]], state: str) -> str:
    """One operator's verdict, as strong as the evidence allows and no stronger.

    ``CPU/other`` only when an operator-validation line named the operator.  ``HTP``
    only when the HTP composed the whole graph, which is the single case that proves
    acceptance.  A run that failed on a config or never ran leaves ``unclear``:
    claiming the HTP from the absence of a message would be the silent-CPU-fallback
    mistake in reverse.
    """
    if refused.get(op_type):
        return "CPU/other"
    if state == "ok":
        return "HTP"
    if state == "refused":
        return "not refused"
    return "unclear"


def report(
    ops: list[Op],
    stages: list[Stage],
    refused: dict[str, list[str]],
    state: str,
) -> str:
    """The table the user reads: one row per operator, and where it can run."""
    table = aggregate(ops)
    lines = []
    header = f"{'part':9s} {'operator':16s} {'nodes':>5s}  {'placement':12s} evidence"
    lines.append(header)
    lines.append("-" * len(header))
    for part in ("front-end", "encoder", "other"):
        for op_type, names in sorted(table.get(part, {}).items()):
            evidence = refused.get(op_type, [])
            verdict = placement(op_type, refused, state)
            if evidence:
                note = evidence[0]
                if len(note) > 96:
                    note = note[:93] + "..."
            elif state == "ok":
                note = "composed on the HTP"
            elif state == "refused":
                note = "no refusal named it"
            else:
                note = "placement unknown"
            lines.append(f"{part:9s} {op_type:16s} {len(names):5d}  {verdict:12s} {note}")

    lines.append("")
    if state == "ok":
        lines.append("HTP compose: succeeded -- the whole graph, front-end included, is on the HTP.")
    elif state == "refused":
        lines.append("HTP compose: failed -- the HTP refused an operator. See the refused rows above")
        lines.append("and htp_compose.log; those operators must run elsewhere (C sidecar or CPU graph).")
    elif state == "setup":
        lines.append("HTP compose: failed on setup, not on an operator. A config, a library or a file")
        lines.append("could not be used, so this run says nothing about the transform: every row")
        lines.append("above stays unknown. Fix --config-file or the SoC, then run again.")
    elif state == "failed":
        lines.append("HTP compose: failed without naming an operator, so placement is unknown.")
        lines.append("Read the compose log before reading anything into the operator rows.")
    else:
        lines.append("HTP compose: not run -- placement is unknown. The converter's acceptance check is")
        lines.append("the only evidence above; run this again where qnn-context-binary-generator exists.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert the deploy graph for the HTP and report which operators it accepts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "The HTP backend composes a graph whole: an operator it refuses fails the build\n"
            "rather than moving to the CPU by itself. 'CPU/other' below therefore means\n"
            "'the HTP refused it and it has to run outside the HTP graph'.\n"
        ),
    )
    parser.add_argument("--onnx", required=True, help="path to model_deploy.onnx")
    parser.add_argument("--out", default="build/qnn", help="output directory (default: build/qnn)")
    parser.add_argument("--sdk", default=None, help="QAIRT/QNN SDK root (default: QAIRT_SDK_ROOT, QNN_SDK_ROOT)")
    parser.add_argument("--soc", default=DEFAULT_SOC, help=f"SoC model (default: {DEFAULT_SOC})")
    parser.add_argument("--overrides", default=None, help="quantization_overrides.json for the 16-bit layers")
    parser.add_argument("--no-compose", action="store_true", help="stop after the DLC; do not build an HTP context")
    parser.add_argument("--no-dry-run", action="store_true", help="skip the converter's own acceptance check")
    parser.add_argument("--config-file", default=None, help="HTP backend config for the compose retry")
    parser.add_argument(
        "--no-generated-config",
        action="store_true",
        help="do not retry the compose with a config generated here",
    )
    parser.add_argument("--report", default=None, help="write the findings as JSON to this path")
    parser.add_argument("--extra", action="append", default=[], help="extra converter argument (repeatable)")
    parser.add_argument("--timeout", type=float, default=1800.0, help="seconds per stage (default: 1800)")
    args = parser.parse_args(argv)

    onnx_path = pathlib.Path(args.onnx).expanduser().resolve()
    if not onnx_path.is_file():
        print(f"no such file: {onnx_path}", file=sys.stderr)
        return 3
    out_dir = pathlib.Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"

    ops = inventory(onnx_path)
    table = aggregate(ops)
    frontend_ops = sorted(table.get("front-end", {}))
    print(f"graph:      {onnx_path}")
    print(f"operators:  {len(ops)} nodes, front-end {len(table.get('front-end', {}))} kinds, encoder {len(table.get('encoder', {}))} kinds")
    print(f"front-end:  {', '.join(frontend_ops) if frontend_ops else 'none (the graph starts at the encoder)'}")

    sdk = sdk_root(args.sdk)
    print(f"sdk:        {sdk if sdk is not None else 'not set (falling back to PATH)'}")
    converter = find_tool("qairt-converter", sdk)
    if converter is None:
        print(
            "\nqairt-converter not found. Set QAIRT_SDK_ROOT (the directory holding bin/ and lib/) "
            "or pass --sdk.",
            file=sys.stderr,
        )
        return 3
    print(f"converter:  {converter}")
    version = version_of(converter)
    if version:
        print(f"version:    {version}")

    overrides = pathlib.Path(args.overrides).expanduser().resolve() if args.overrides else None
    if overrides is not None and not overrides.is_file():
        print(f"no such overrides file: {overrides}", file=sys.stderr)
        return 3

    config_file = pathlib.Path(args.config_file).expanduser().resolve() if args.config_file else None
    if config_file is not None and not config_file.is_file():
        print(f"no such config file: {config_file}", file=sys.stderr)
        return 3

    dlc_path = out_dir / f"{onnx_path.stem}.dlc"
    stages: list[Stage] = []

    if not args.no_dry_run:
        stages.append(
            run_stage(
                "dry_run",
                convert_args(converter, onnx_path, dlc_path, soc=args.soc, overrides=overrides, dry_run=True, extra=args.extra),
                log_dir,
                args.timeout,
            )
        )

    conversion = run_stage(
        "convert",
        convert_args(converter, onnx_path, dlc_path, soc=args.soc, overrides=overrides, dry_run=False, extra=args.extra),
        log_dir,
        args.timeout,
    )
    stages.append(conversion)
    if not conversion.ok:
        refused = refusal_evidence(conversion.output, (op_type for part in table.values() for op_type in part))
        print("\n" + report(ops, stages, refused, "failed"))
        print("\nconversion failed; see convert.log", file=sys.stderr)
        if args.report:
            _write_report(args.report, onnx_path, args.soc, stages, ops, refused, "failed")
        return 2

    if not dlc_path.is_file():
        print(f"\nconverter exited 0 but wrote no DLC at {dlc_path}", file=sys.stderr)
        return 2

    if args.no_compose:
        stages.append(skipped_stage("htp_compose", "--no-compose"))
    else:
        stages.extend(
            compose_stage(
                dlc_path,
                out_dir,
                sdk,
                args.soc,
                log_dir,
                args.timeout,
                config_file=config_file,
                generated_config=not args.no_generated_config,
            )
        )

    state = classify_compose(stages)
    op_types = [op_type for part in table.values() for op_type in part]
    refused: dict[str, list[str]] = {}
    # A setup failure names files, not operators.  Nothing it said is attributed.
    if state != "setup":
        for stage in stages:
            for op_type, lines in refusal_evidence(stage.output, op_types).items():
                refused.setdefault(op_type, []).extend(lines)

    print("\n" + report(ops, stages, refused, state))

    status = 0
    if refused or state == "refused":
        status = 2
    elif state != "ok":
        status = 4  # converted, but the placement question was not answered

    if args.report:
        _write_report(args.report, onnx_path, args.soc, stages, ops, refused, state)
        print(f"\nreport:     {args.report}")

    return status


def _write_report(
    path: str,
    onnx_path: pathlib.Path,
    soc: str,
    stages: list[Stage],
    ops: list[Op],
    refused: dict[str, list[str]],
    state: str,
) -> None:
    table = aggregate(ops)
    payload = {
        "onnx": str(onnx_path),
        "soc": soc,
        "compose_state": state,
        "operators": {
            part: {
                op_type: {
                    "nodes": len(names),
                    "placement": placement(op_type, refused, state),
                    "evidence": refused.get(op_type, []),
                }
                for op_type, names in sorted(ops_of_part.items())
            }
            for part, ops_of_part in table.items()
        },
        "stages": [
            {
                "name": stage.name,
                "command": stage.command,
                "returncode": stage.returncode,
                "skipped": stage.skipped,
                "note": stage.note,
                "log": str(stage.log) if stage.log else None,
            }
            for stage in stages
        ],
    }
    pathlib.Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
