"""Command line: ``logogram`` (start the app), ``open``, ``run``, ``doctor``, ``env``, ``serve``,
commands that read and check runs without the app: ``list``, ``show``, ``compare``, ``diff``,
``verify``, ``robustness``, ``sweep``, ``export``, ``validate``, ``tasks`` and ``generate``;
``saes``, the published SAEs for a model and what Logogram reads of them;
commands that manage them: ``rename``, ``star``, ``archive`` and ``delete``; projects: ``new``,
``projects`` and ``projects forget`` (the recent list), ``project rename`` and ``project delete``;
datasets: ``datasets``, ``datasets rename`` and ``datasets delete``; ``models add``,
``models list`` and ``models remove`` for model folders on this machine; ``toy``, a model whose
circuit is known; the project's run queue: ``queue add``, ``queue list``, ``queue clear`` and
``queue run``; its corpora (``corpora``, ``corpora import``, ``corpora rename`` and ``corpora
delete``) and directions (``directions``, ``directions save``, ``directions rename`` and
``directions delete``); ``activations``, which exports the activations at sites over a dataset or
a corpus; and SAEs and tuned lenses trained in the project: ``sae train``, ``sae list``, ``lens
train`` and ``lens list``."""

from __future__ import annotations

import contextlib
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Annotated, Any

import typer

from logogram import __version__


def _quiet_environment() -> None:
    """No telemetry from libraries we depend on, and deterministic cuBLAS."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("WANDB_SILENT", "true")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


app = typer.Typer(
    add_completion=False,
    invoke_without_command=True,
    help="Logogram: a local workbench for causal experiments inside language models.",
    rich_markup_mode=None,
)


def _version(value: bool) -> None:
    if value:
        typer.echo(f"logogram {__version__}")
        raise typer.Exit()


def _bind(preferred: int) -> socket.socket:
    """Bind 127.0.0.1 on ``preferred`` or the next free port (any free port for 0).

    The socket is handed to the server as it is, so no other process can take the port between
    choosing it and serving on it.
    """
    candidates = [preferred, *range(preferred + 1, min(preferred + 20, 65536))] if preferred else []
    for port in [*candidates, 0]:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if sys.platform != "win32":
            # Like uvicorn: reuse a port a just-stopped server left in TIME_WAIT.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
            return sock
        except OSError:
            sock.close()
    raise RuntimeError("No free port on 127.0.0.1.")


def _open_when_started(server: Any, security: Any) -> None:
    """Open the browser once the server is serving, with a single-use launch code."""

    def wait_and_open() -> None:
        while not server.started:
            if server.should_exit:
                return
            time.sleep(0.1)
        code = security.new_launch_code()
        webbrowser.open(f"http://127.0.0.1:{security.port}/?token={code}")

    threading.Thread(target=wait_and_open, daemon=True).start()


def _configure_logging(verbose: bool, log_file: Path | None) -> None:
    """Where the server's log goes: errors and warnings to the terminal, as uvicorn's own
    defaults did, and with ``verbose`` also what the server does (jobs, runs and their
    tracebacks). ``log_file`` gets the same, appended. Requests aren't logged: the address a
    browser opens carries a launch code."""
    import logging

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file is not None:
        try:
            handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
        except OSError as exc:
            raise _fail(
                f"Logogram can't write its log to {log_file}: {exc.strerror or exc}. Choose a "
                "file in a folder you can write to."
            ) from exc
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    for handler in handlers:
        handler.setFormatter(formatter)
    root = logging.getLogger()
    for old in list(root.handlers):
        root.removeHandler(old)
    for handler in handlers:
        root.addHandler(handler)
    root.setLevel(logging.INFO if verbose else logging.WARNING)
    logging.getLogger("logogram").setLevel(logging.DEBUG if verbose else logging.WARNING)


def _forwarded_ports(given: list[int] | None) -> list[int]:
    """The ports from --forwarded-port and LOGOGRAM_FORWARDED_PORTS, each once."""
    from logogram.server.security import FORWARDED_PORTS_ENV, parse_ports

    try:
        listed = parse_ports(os.environ.get(FORWARDED_PORTS_ENV))
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    return list(dict.fromkeys([*(given or []), *listed]))


def _serve(
    *,
    port: int,
    open_browser: bool,
    project: Path | None = None,
    dev: bool = False,
    verbose: bool = False,
    log_file: Path | None = None,
    forwarded_ports: list[int] | None = None,
) -> None:
    from logogram.server.security import SecurityConfig, new_token

    _configure_logging(verbose, log_file)
    forwarded = _forwarded_ports(forwarded_ports)
    sock = _bind(port)
    port = int(sock.getsockname()[1])
    token = os.environ.get("LOGOGRAM_TOKEN") if dev else None
    dev_list = (
        [o.strip() for o in os.environ.get("LOGOGRAM_DEV_ORIGINS", "").split(",") if o.strip()]
        or ["http://localhost:5173", "http://127.0.0.1:5173"]
        if dev
        else []
    )
    security = SecurityConfig(
        token=token or new_token(), port=port, dev_origins=dev_list, forwarded_ports=forwarded
    )
    url = f"http://127.0.0.1:{port}/?token={security.token}"
    # Print the address first: loading PyTorch takes a few seconds.
    typer.echo(f"Logogram {__version__} is running at:\n\n  {url}\n")
    others = [p for p in forwarded if p != port]
    if others:
        where = "the forwarded port" if len(others) == 1 else "the forwarded ports"
        typer.echo(f"Through {where}, open:\n")
        for other in others:
            typer.echo(f"  http://127.0.0.1:{other}/?token={security.token}")
        typer.echo("")
    if dev:
        typer.echo(
            f"Development UI (npm run dev):\n\n  {dev_list[0]}/api/session?token={security.token}\n"
        )
    typer.echo("Everything runs on this machine. Press Ctrl+C to stop.")
    _update_notice()

    import uvicorn

    from logogram.runner import configure_determinism
    from logogram.server.app import create_app

    configure_determinism()
    application = create_app(
        security, initial_project=project, serve_web=not dev, check_updates=True
    )
    config = uvicorn.Config(
        application,
        host="127.0.0.1",
        port=port,
        # Uvicorn's messages go through the handlers set up above.
        log_config=None,
        log_level="info" if verbose else "warning",
        access_log=False,
        ws="auto",
        # Open event streams (browser tabs) must not keep Ctrl+C from stopping the server.
        timeout_graceful_shutdown=2,
    )
    server = uvicorn.Server(config)
    if open_browser:
        _open_when_started(server, security)
    with contextlib.suppress(KeyboardInterrupt):
        server.run(sockets=[sock])


PortOption = typer.Option(
    min=0, max=65535, help="Port to listen on (127.0.0.1 only; 0 picks any free port)."
)
VerboseOption = typer.Option(
    "--verbose", "-v", help="Log what the server does, with the traceback of each error."
)
LogFileOption = typer.Option(
    "--log-file",
    metavar="PATH",
    dir_okay=False,
    help="Also append the log to this file.",
)
ForwardedPortOption = typer.Option(
    "--forwarded-port",
    min=1,
    max=65535,
    help="A port on the browser's computer that forwards to this server, such as an SSH "
    "tunnel's local end (ssh -L 9000:127.0.0.1:8765 HOST): addresses on it are accepted too. "
    "Repeat it for several, or list them in LOGOGRAM_FORWARDED_PORTS.",
)


def _update_notice() -> None:
    """One line about newer versions, from what is already known (no network here)."""
    from logogram import updates
    from logogram.project import config_dir

    choice = _settings().get("update_check")
    info = updates.status(
        choice if isinstance(choice, bool) else None,
        updates.read_cache(config_dir() / "updates.json"),
    )
    if info.available:
        typer.echo(
            f"\nLogogram {info.latest} is out (you have {info.current}). Update: {info.command}"
        )
    elif info.old:
        typer.echo(
            f"\nThis version of Logogram is from {info.released}. "
            "Newer ones may be out: logogram check-updates"
        )


def _settings() -> dict:  # type: ignore[type-arg]
    import json

    from logogram.project import config_dir

    try:
        data = json.loads((config_dir() / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


@app.callback()
def main_callback(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version, is_eager=True, help="Show the version."),
    ] = False,
    port: Annotated[int, PortOption] = 8765,
    no_browser: Annotated[bool, typer.Option("--no-browser", help="Don't open a browser.")] = False,
    verbose: Annotated[bool, VerboseOption] = False,
    log_file: Annotated[Path | None, LogFileOption] = None,
    forwarded_port: Annotated[list[int] | None, ForwardedPortOption] = None,
) -> None:
    """Start Logogram and open it in your browser."""
    _quiet_environment()
    if ctx.invoked_subcommand is None:
        _serve(
            port=port,
            open_browser=not no_browser,
            verbose=verbose,
            log_file=log_file,
            forwarded_ports=forwarded_port,
        )


@app.command("open")
def open_cmd(
    path: Annotated[Path, typer.Argument(help="A project folder.")],
    port: Annotated[int, PortOption] = 8765,
    no_browser: Annotated[bool, typer.Option("--no-browser", help="Don't open a browser.")] = False,
    verbose: Annotated[bool, VerboseOption] = False,
    log_file: Annotated[Path | None, LogFileOption] = None,
    forwarded_port: Annotated[list[int] | None, ForwardedPortOption] = None,
) -> None:
    """Start Logogram with a project open."""
    from logogram.project import Project, ProjectError

    try:
        project = Project.open(path)
    except ProjectError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    _serve(
        port=port,
        open_browser=not no_browser,
        project=project.root,
        verbose=verbose,
        log_file=log_file,
        forwarded_ports=forwarded_port,
    )


@app.command()
def serve(
    port: Annotated[int, PortOption] = 8765,
    dev: Annotated[
        bool, typer.Option("--dev", help="API only, for the Vite dev server in web/.")
    ] = False,
    no_browser: Annotated[bool, typer.Option("--no-browser", help="Don't open a browser.")] = False,
    project: Annotated[Path | None, typer.Option(help="Open this project.")] = None,
    verbose: Annotated[bool, VerboseOption] = False,
    log_file: Annotated[Path | None, LogFileOption] = None,
    forwarded_port: Annotated[list[int] | None, ForwardedPortOption] = None,
) -> None:
    """Run the server (use --dev with `npm run dev` when working on the web app)."""
    _serve(
        port=port,
        open_browser=not (no_browser or dev),
        project=project,
        dev=dev,
        verbose=verbose,
        log_file=log_file,
        forwarded_ports=forwarded_port,
    )


@app.command("check-updates")
def check_updates_cmd() -> None:
    """Ask PyPI whether a newer Logogram is out (sends nothing about you or your work)."""
    from logogram import updates
    from logogram.project import config_dir

    path = config_dir() / "updates.json"
    cache = updates.check(path)
    choice = _settings().get("update_check")
    info = updates.status(choice if isinstance(choice, bool) else None, cache)
    if info.error:
        typer.echo(info.error)
    if info.available:
        typer.echo(f"Logogram {info.latest} is out (you have {info.current}).")
        typer.echo(f"Update: {info.command}")
        if info.notes_url:
            typer.echo(f"What's new: {info.notes_url}")
    elif info.latest:
        typer.echo(f"Logogram {info.current} is the newest version.")


@app.command()
def doctor(
    report_only: Annotated[
        bool,
        typer.Option(
            "--report",
            help="Print only a short report to paste into an issue: versions, the operating "
            "system's family and the device, without names, paths or hardware models.",
        ),
    ] = False,
    hardware: Annotated[
        bool,
        typer.Option(
            "--hardware", help="With --report, add the processor, GPUs, memory and OS version."
        ),
    ] = False,
) -> None:
    """Report the environment and hardware, with fixes for common problems."""
    from logogram.system import format_bytes, system_report

    if hardware and not report_only:
        raise _fail("--hardware adds to the report: use it with --report.")
    report = system_report()
    if report_only:
        from logogram.support import NEW_ISSUE_URL, build_report

        # The report alone on stdout, so it can be piped to the clipboard; the advice on stderr.
        typer.echo(build_report(include_hardware=hardware, system=report).text, nl=False)
        typer.echo(
            "\nNothing was sent. To report a problem, paste this into a new issue:\n"
            f"  {NEW_ISSUE_URL}",
            err=True,
        )
        return
    rows = [
        ("Logogram", __version__),
        ("Operating system", f"{report.os} ({report.machine})"),
        ("Python", report.python),
        (
            "Processor",
            f"{report.cpu} · {report.cpu_cores or '?'} cores, {report.cpu_threads} threads",
        ),
        (
            "Memory",
            f"{format_bytes(report.memory_total)} total, {format_bytes(report.memory_available)} available",
        ),
    ]
    for gpu in report.gpus:
        free = f", {format_bytes(gpu.memory_free)} free" if gpu.memory_free is not None else ""
        # Several GPUs: each by the device a spec names it with, and which is the default.
        which = (
            f"cuda:{gpu.index}{' (default)' if gpu.index == report.default_gpu else ''} · "
            if gpu.index is not None and len(report.gpus) > 1
            else ""
        )
        rows.append(("GPU", f"{which}{gpu.name} · {format_bytes(gpu.memory_total)}{free}"))
    if not report.gpus:
        rows.append(("GPU", "none detected"))
    backend = {"cuda": "CUDA", "mps": "Apple Metal (MPS)", "cpu": "CPU"}[report.backend]
    rows += [
        ("Compute backend", backend),
        ("Recommended precision", report.recommended_dtype),
        ("PyTorch", report.torch + (f" (CUDA {report.torch_cuda})" if report.torch_cuda else "")),
        ("TransformerLens", report.transformer_lens or "not installed"),
        ("Transformers", report.transformers or "not installed"),
        ("Updates", _updates_row()),
    ]
    width = max(len(k) for k, _ in rows)
    for key, value in rows:
        typer.echo(f"{key:<{width}}  {value}")
    typer.echo("")
    typer.echo(report.precision_note)
    typer.echo("")
    if not report.issues:
        typer.echo("No problems found.")
        return
    for issue in report.issues:
        typer.echo(f"[{issue.severity}] {issue.title}")
        typer.echo(f"  {issue.detail}")
        if issue.fix:
            typer.echo(f"  Fix: {issue.fix}")
        typer.echo("")


@app.command()
def env(
    hardware: Annotated[
        bool, typer.Option("--hardware", help="Also name the processor, the GPUs and the memory.")
    ] = False,
    requirements: Annotated[
        bool,
        typer.Option(
            "--requirements", help="Print pinned requirements that install these versions instead."
        ),
    ] = False,
) -> None:
    """Print what results depend on beyond the spec, as JSON: Logogram's, Python's and the
    libraries' versions, the operating system's family and the devices PyTorch can use. The same
    spec, on the same machine with the same versions, gives bit-identical results; other versions
    or devices may differ in the last digits. Nothing names you or this machine: no user or host
    names, no paths, and no hardware models unless --hardware is given."""
    import json

    from logogram import system

    if requirements:
        typer.echo(system.requirements(), nl=False)
        return
    typer.echo(json.dumps(system.environment(hardware=hardware), indent=2))


def _updates_row() -> str:
    from logogram import updates
    from logogram.project import config_dir

    choice = _settings().get("update_check")
    info = updates.status(
        choice if isinstance(choice, bool) else None,
        updates.read_cache(config_dir() / "updates.json"),
    )
    automatic = {True: "checked daily", False: "automatic checks off", None: "not set up"}[
        info.automatic
    ]
    known = (
        f"{info.latest} available" if info.available else "up to date" if info.latest else "unknown"
    )
    return f"{known} · {automatic} · check now with logogram check-updates"


@app.command()
def run(
    spec_path: Annotated[Path, typer.Argument(metavar="SPEC.json", help="An experiment spec.")],
    project_dir: Annotated[
        Path | None,
        typer.Option("--project", help="Project folder (default: the one containing the spec)."),
    ] = None,
    top: Annotated[int, typer.Option(help="How many sites to list.")] = 10,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="If the run fails, print its traceback.")
    ] = False,
) -> None:
    """Run an experiment headlessly and print a summary."""
    from logogram.project import Project, ProjectError
    from logogram.spec import Spec, describe_experiment

    if not spec_path.exists():
        typer.echo(f"Error: {spec_path} doesn't exist.", err=True)
        raise typer.Exit(1)
    root = project_dir or Project.find_root(spec_path.parent)
    if root is None:
        typer.echo("Error: no project.json found above the spec. Pass --project PATH.", err=True)
        raise typer.Exit(1)
    try:
        project = Project.open(root)
        spec = Spec.from_path(project.readable(spec_path.absolute()))
    except (ProjectError, ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc

    original = spec_path.resolve().parent
    original_results = original / "results.parquet"
    compare_to = (
        project.readable(original_results)
        if project.inside(original_results) and original_results.is_file()
        else None
    )

    typer.echo(f"{spec.name}")
    typer.echo(f"  {describe_experiment(spec)}")
    typer.echo(f"  model {spec.model.id} · dataset {spec.dataset.path}")
    outcome = _run_spec(project, spec, verbose=verbose)
    _print_summary(outcome.summary or {}, top)
    _print_continuations(project, outcome.run_id)
    rel = outcome.folder.relative_to(project.root)
    typer.echo(f"\nSaved to {rel} ({outcome.manifest.get('wall_time_s')} s)")
    if compare_to is not None:
        _report_reproduction(compare_to, outcome.folder / "results.parquet", original.name)


def _run_spec(
    project: Any,
    spec: Any,
    *,
    verbose: bool = False,
    derived: dict[str, Any] | None = None,
    run_id: str | None = None,
    backend: Any = None,
    exit_on_failure: bool = True,
) -> Any:
    """Run ``spec`` (in the folder ``run_id``, if given; with ``backend`` when it is the spec's
    model), showing its progress. A run that doesn't finish ends the command (unless
    ``exit_on_failure`` is false): it says why, what it kept of what finished, and where the
    traceback is (printing it with ``verbose``). Ctrl+C records the run as cancelled first,
    keeping what finished."""
    from logogram.runner import run_spec

    printer = _ProgressPrinter()
    try:
        outcome = run_spec(
            spec, project, run_id=run_id, backend=backend, on_event=printer, derived_from=derived
        )
    except KeyboardInterrupt:
        printer.close()
        kept = _kept_text(printer.partial, printer.run_id)
        typer.echo(
            f"\nInterrupted. The run is recorded as cancelled{'.' if kept else '; its spec was kept.'}"
            f"{f' {kept}' if kept else ''}",
            err=True,
        )
        raise typer.Exit(130) from None
    printer.close()
    if outcome.status != "finished":
        typer.echo(f"The run {outcome.status}: {outcome.manifest.get('error')}", err=True)
        kept = _kept_text((outcome.summary or {}).get("partial"), outcome.run_id)
        if kept:
            typer.echo(kept, err=True)
        if outcome.traceback and verbose:
            typer.echo(f"\n{outcome.traceback.rstrip()}", err=True)
        elif outcome.traceback:
            rel = (outcome.folder / "traceback.txt").relative_to(project.root).as_posix()
            typer.echo(f"Its traceback is in {rel}; --verbose prints it.", err=True)
        if exit_on_failure:
            raise typer.Exit(1)
    return outcome


def _kept_text(partial: dict[str, Any] | None, run_id: str | None) -> str:
    """What a run that stopped early kept, and how to see it; "" when it kept nothing."""
    if not partial:
        return ""
    show = f" `logogram show {run_id}` prints them." if run_id else ""
    return f"{partial['note']}{show}"


class _ProgressPrinter:
    def __init__(self) -> None:
        self.last = 0.0
        self.active = False
        # The run in progress, and what it kept if it stopped early.
        self.run_id: str | None = None
        self.partial: dict[str, Any] | None = None

    def __call__(self, kind: str, data: dict) -> None:  # type: ignore[type-arg]
        now = time.monotonic()
        if kind == "started":
            self.run_id = data.get("run_id")
        if kind in ("cancelled", "failed"):
            self.partial = data.get("partial")
        if kind == "model":
            stage = data.get("stage")
            if stage == "downloading" and data.get("total"):
                if now - self.last > 0.25 or data.get("done") == data.get("total"):
                    self.last = now
                    pct = 100 * data["done"] / data["total"]
                    self._line(f"  downloading {pct:5.1f}% of {data['total'] / 1e6:,.0f} MB")
            elif stage in ("hashing", "checking") and data.get("total"):
                if now - self.last > 0.25 or data.get("done") == data.get("total"):
                    self.last = now
                    pct = 100 * data["done"] / data["total"]
                    self._line(f"  {stage} files {pct:5.1f}% of {data['total'] / 1e6:,.0f} MB")
            elif stage in ("resolving", "loading", "processing"):
                self._line(f"  model: {stage}")
        elif kind == "progress":
            if now - self.last > 0.2 or data["done"] == data["total"]:
                self.last = now
                pct = 100 * data["done"] / data["total"]
                self._line(f"  running layer {data['layer']} · {pct:5.1f}%")
        elif kind == "status":
            self._line(f"  {data.get('message')}")

    def _line(self, text: str) -> None:
        if sys.stderr.isatty():
            sys.stderr.write("\r" + text.ljust(60))
            sys.stderr.flush()
            self.active = True
        else:
            sys.stderr.write(text + "\n")

    def close(self) -> None:
        if self.active:
            sys.stderr.write("\r" + " " * 60 + "\r")
            sys.stderr.flush()


def _fmt(x: float | None, signed: bool = True) -> str:
    if x is None:
        return "—"
    return f"{x:+.3f}" if signed else f"{x:.3f}"


DELTA_LABELS = {
    "logit_diff": "Δ logit diff",
    "logprob_diff": "Δ log-prob diff",
    "logprob": "Δ log-prob",
    "prob": "Δ prob",
    "prob_diff": "Δ prob diff",
    "kl": "Δ KL",
}


def _interval(stat: dict[str, Any]) -> str:
    return f"{_fmt(stat['mean'])} [{_fmt(stat['lo'])}, {_fmt(stat['hi'])}]"


def _print_continuations(project: Any, run_id: str) -> None:
    """What a steering run's model said after its first continued prompt, at the first steered
    site: without steering and at each strength."""
    from logogram.runs import load_continuations

    data = load_continuations(project, run_id)
    if not data or not data["prompts"]:
        return
    first = data["prompts"][0]
    typer.echo(
        f"\nWhat the model says after prompt {first['index']} ({len(data['prompts'])} prompts in "
        f"experiments/{run_id}/continuations.json):"
    )
    lines = [("without steering", first["unsteered"]["tokens"])]
    lines += [(s["key"], s["tokens"]) for s in first["steered"] if s["row"] == 0]
    for label, tokens in lines:
        typer.echo(f"  {label:<18} {''.join(tokens)!r}")


def _print_probes(summary: dict, ci: int, top: int) -> None:  # type: ignore[type-arg]
    """A probe run: each site's held-out accuracy beside its control's, and their difference."""
    probe = summary["probe"]
    typer.echo(
        f"\nThe probes read {probe['labels']}: {', '.join(probe['classes'])}. Chance (the most "
        f"common training class) scores {_fmt(probe['chance'])} on {probe['examples']['test']} "
        f"held-out examples; {probe['examples']['train']} examples trained them."
    )
    sites = {s["index"]: s for s in summary["sites"]}
    chosen = {c["index"]: c for c in probe.get("selectivity") or []}
    probes = [s for s in summary["sites"] if not (s.get("variant") or {}).get("control")]
    probes = sorted(probes, key=lambda s: -(s["effect"]["mean"] or 0.0))[:top]
    width = max([22, *(len(s["label"]) for s in probes)])
    typer.echo("")
    typer.echo(
        f"{'site':<{width}} {'accuracy':>9}  {f'{ci}% CI':<19} {'control':>8} {'selectivity':>12}"
    )
    for s in probes:
        e = s["effect"]
        sel = chosen.get(s["index"]) or {}
        control = sites.get(sel.get("control_index", -1))
        mark = "  selective" if sel.get("selective") else ""
        interval = f"[{_fmt(e['lo'])}, {_fmt(e['hi'])}]"
        held = None if control is None else control["effect"]["mean"]
        typer.echo(
            f"{s['label']:<{width}} {_fmt(e['mean']):>9}  {interval:<19} {_fmt(held):>8} "
            f"{_fmt(sel.get('difference')):>12}{mark}"
        )
    typer.echo(
        "\nA probe shows what can be read at a site, not what the model uses. Save a site's "
        "direction (logogram directions save RUN SITE NAME) and patch along it to test that."
    )


def _print_summary(summary: dict, top: int) -> None:  # type: ignore[type-arg]
    base = summary["baseline"]
    clean = base["clean"]["logit_diff"]["mean"]
    corrupt = base["corrupt"]["logit_diff"]["mean"]
    partial = summary.get("partial")
    if partial:
        # A run that stopped early: what it kept, and what it doesn't.
        typer.echo(f"\nPartial: {partial['note']}")
        for item in partial.get("left_out") or []:
            typer.echo(f"  {item}")
    typer.echo("")
    typer.echo(
        f"Baseline over {summary['n_prompts']} prompts: logit difference clean {_fmt(clean)}, "
        f"corrupt {_fmt(corrupt)}"
    )
    metric = summary["metric"]
    if metric.get("kind", "logit_diff") != "logit_diff":
        values = {k: (base[k].get("metric") or {}).get("mean") for k in ("clean", "corrupt")}
        typer.echo(
            f"Metric: {metric.get('description')}; clean {_fmt(values['clean'])}, corrupt "
            f"{_fmt(values['corrupt'])}"
        )
    typer.echo(f"Normalized effect: {summary['metric']['normalized_effect']}")
    stats = summary["statistics"]
    ci = round(stats["ci"] * 100)
    typer.echo(
        f"Confidence intervals: {ci}% {stats['method']}, {stats['bootstrap']} resamples, seed {stats['seed']}"
    )
    if summary.get("probe"):
        _print_probes(summary, ci, top)
        return
    # What the values are depends on the method: patched runs, estimates of them, or terms of a
    # split; only patched runs can flip a prompt.
    measure = summary.get("measure", "intervention")
    delta = DELTA_LABELS.get(metric.get("kind", "logit_diff"), "Δ metric")
    value, change = {
        "intervention": ("effect", delta),
        "estimate": ("estimated", "estimated Δ"),
        "attribution": ("share", "direct"),
    }.get(measure, ("effect", delta))
    acdc = summary.get("acdc")
    # An ACDC run's values are changes between circuits, not patched runs of the whole model.
    flips = measure == "intervention" and not acdc
    sites = sorted(summary["sites"], key=lambda s: -abs(s["effect"]["mean"] or 0.0))
    if acdc:
        # The circuit's edges first, then the strongest of the edges removed.
        circuit = set(acdc["kept"])
        sites = [s for s in sites if s["index"] in circuit] + [
            s for s in sites if s["index"] not in circuit
        ]
        value = "change"
    sites = sites[:top]
    typer.echo("")
    # Edges are named by both ends ("L5 H5 → L9 H6 q"): the column fits the longest.
    width = max([22, *(len(s["label"]) for s in sites)])
    header = f"{'site':<{width}} {value:>9}  {f'{ci}% CI':<19} {change:>12}"
    typer.echo(header + (f"  {'flipped':>8}" if flips else "") + ("  circuit" if acdc else ""))
    for s in sites:
        e = s["effect"]
        interval = f"[{_fmt(e['lo'])}, {_fmt(e['hi'])}]"
        line = (
            f"{s['label']:<{width}} {_fmt(e['mean']):>9}  {interval:<19} "
            f"{_fmt(s['delta']['mean']):>12}"
        )
        if flips:
            line += f"  {s['sign_flips']:>3} / {s['n']:<3}"
        if acdc:
            line += "  kept" if s["index"] in circuit else "  removed"
        typer.echo(line)
    if summary.get("edges"):
        _print_edges(summary["edges"], ci)
    if summary.get("das"):
        das = summary["das"]
        typer.echo(
            f"\nEach site's subspace of {das['dimensions']} dimension"
            f"{'s' if das['dimensions'] != 1 else ''} was learned on {len(das['train'])} pairs and "
            f"measured on the {len(das['test'])} held-out pairs, beside the whole site and (with "
            "the control) a random subspace. Save one as a direction with logogram directions "
            "save RUN SITE NAME."
        )
    if acdc:
        _print_acdc(summary, ci)
    if summary.get("direct"):
        d = summary["direct"]
        typer.echo(
            f"\nThe mean {d['prompts']} logit difference {_fmt(d['logit_diff'])} splits into attention "
            f"{_fmt(d['attention'])}, MLPs {_fmt(d['mlp'])}, embeddings {_fmt(d['embeddings'])} "
            f"and biases {_fmt(d['biases'])}."
        )
    if summary.get("steering"):
        st = summary["steering"]
        feature = st.get("feature")
        if feature:
            typical = ", ".join(f"{a:.4g}" for a in feature["activations"])
            typer.echo(
                f"\nStrength 1 is SAE feature {feature['feature']}'s typical activation, {typical}: "
                "the mean of its positive activations at the steered token of the "
                f"{len(st['train'])} training pairs; measured on the {len(st['test'])} held-out "
                "pairs."
            )
        else:
            typer.echo(
                f"\nDirections from {len(st['train'])} training pairs; measured on the "
                f"{len(st['test'])} held-out pairs."
            )
    if summary.get("features"):
        f = summary["features"]
        fit = f.get("fit") or {}
        typer.echo(
            f"\nSAE {f['sae']['repo']} {f['sae']['path']}: explains "
            f"{fit.get('variance_explained', float('nan')):.1%} of the variance on these prompts."
        )
        if f.get("chosen_on"):
            typer.echo(
                f"The strongest features were chosen on {len(f['chosen_on'])} prompts and are "
                f"reported on the other {len(f['reported_on'] or [])}."
            )
        if f.get("features_estimate") is not None:
            typer.echo(
                f"Estimated effect of the whole site {_fmt(f['site_estimate'])}, of which the "
                f"features carry {_fmt(f['features_estimate'])}."
            )
    if summary.get("circuit"):
        rows = [r for r in summary["circuit"]["rows"] if r.get("share")]
        if rows:
            typer.echo("\nAgainst replacing everything:")
            for r in rows:
                share = r["share"]
                line = f"  {r['label']:<24} share {_interval(share)}"
                if r.get("faithfulness"):
                    line += f"  faithfulness {_interval(r['faithfulness'])}"
                typer.echo(line)
                if r.get("without"):
                    w = r["without"]
                    typer.echo(
                        f"  {'':<24} {w['site']} adds {_interval(w['drop'])} faithfulness to "
                        f"{w['of']}"
                    )
        for r in summary["circuit"]["rows"]:
            if r.get("interaction"):
                i = r["interaction"]
                typer.echo(
                    f"\n{r['label']}: beyond {i['a']} and {i['b']} alone, an effect of "
                    f"{_interval(i['effect'])}"
                )
    corrections = (summary.get("edges") or summary.get("acdc") or {}).get("corrections")
    if stats.get("band_level") is not None and corrections:
        # Counted over every edge: the summary lists only the strongest.
        typer.echo(
            f"\nCorrected for {corrections['edges']:,} edges: {corrections['banded']:,} exclude "
            f"zero with simultaneous bands, {corrections['discoveries']:,} have q < "
            f"{1 - stats['ci']:g} (Benjamini–Hochberg)."
        )
    elif stats.get("band_level") is not None:
        sites_all = summary["sites"]
        alpha = 1 - stats["ci"]
        banded = sum(
            1 for x in sites_all if x.get("band") and (x["band"]["lo"] > 0 or x["band"]["hi"] < 0)
        )
        discoveries = sum(1 for x in sites_all if x.get("q") is not None and x["q"] < alpha)
        typer.echo(
            f"\nCorrected for {len(sites_all)} sites: {banded} exclude zero with simultaneous "
            f"bands, {discoveries} have q < {alpha:g} (Benjamini–Hochberg)."
        )
    for warning in summary.get("warnings") or []:
        typer.echo(f"\nNote: {warning}")


def _report_reproduction(original: Path, new: Path, original_id: str) -> None:
    """Whether the new run's per-prompt values match the run its spec came from, as the app says
    it when a rerun finishes (logogram.compare.reproduction_of)."""
    import pyarrow.parquet as pq

    from logogram.compare import reproduction_of

    typer.echo(reproduction_of(pq.read_table(original), pq.read_table(new), original_id)["text"])


# -- runs without the app ---------------------------------------------------------------------

ProjectOption = typer.Option(
    "--project", help="Project folder (default: the one containing the current folder)."
)


def _fail(message: str) -> typer.Exit:
    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(1)


def _open_project(project_dir: Path | None, near: Path | None = None) -> Any:
    from logogram.project import Project, ProjectError

    root = project_dir or Project.find_root(near or Path.cwd())
    if root is None:
        raise _fail("no project.json found here or above. Pass --project PATH.")
    try:
        return Project.open(root)
    except ProjectError as exc:
        raise _fail(str(exc)) from exc


def _run_id(project: Any, run: str) -> str:
    """A run given by its id, or by its folder (absolute or relative)."""
    path = Path(run)
    if path.exists() and path.is_dir():
        run = path.resolve().name
    try:
        if not (project.run_dir(run) / "spec.json").is_file():
            raise _fail(f"there is no run {run} in {project.meta.name}.")
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    return run


@app.command("list")
def list_cmd(
    project_dir: Annotated[Path | None, ProjectOption] = None,
    archived: Annotated[bool, typer.Option("--archived", help="List archived runs too.")] = False,
) -> None:
    """List the project's runs and drafts, newest first, by their titles (★ starred). Archived
    runs are left out unless --archived is given."""
    project = _open_project(project_dir)
    runs = project.list_runs()
    if not runs:
        typer.echo("No runs yet. Run a spec with `logogram run SPEC.json`.")
        return
    from logogram.schema import stopped_text

    shown = runs if archived else [r for r in runs if not r.archived]
    width = max(len(r.id) for r in runs)
    for r in shown:
        name = f"{'★ ' if r.starred else ''}{r.title or r.name}"
        typer.echo(f"{r.id:<{width}}  {r.status:<9}  {name}{' (archived)' if r.archived else ''}")
        where = " · running in another process" if r.elsewhere else ""
        if r.partial is not None:
            where += f" · partial: {stopped_text(r.partial)}, kept what finished"
        typer.echo(f"{'':<{width}}  {'':<9}  {r.error if r.damaged else r.description}{where}")
        if r.annotations_error:
            typer.echo(f"{'':<{width}}  {'':<9}  Note: {r.annotations_error}")
    hidden = len(runs) - len(shown)
    if hidden:
        them = "it" if hidden == 1 else "them"
        typer.echo(
            f"\n{hidden} archived run{'' if hidden == 1 else 's'} not listed: list {them} with --archived."
        )


def _named_run(project: Any, run: str) -> str:
    """A run to change, given by its id or by its folder. Its spec may be unreadable (a damaged
    run can still be renamed or deleted), and a folder is taken as it is named, never resolved
    through a link to the run it points at."""
    if os.sep in run or (os.altsep and os.altsep in run) or run in (".", ".."):
        path = Path(os.path.abspath(run))
        if path.parent.resolve() != project.experiments_dir.resolve():
            raise _fail(
                f"{run} isn't a run folder of {project.meta.name} (they are in experiments/)."
            )
        run = path.name
    try:
        if not project.run_dir(run).is_dir():
            raise _fail(f"there is no run {run} in {project.meta.name}.")
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    return run


def _annotate(project_dir: Path | None, run: str, **changes: Any) -> Any:
    from logogram.history import annotate_run, reason

    project = _open_project(project_dir, Path(run) if Path(run).exists() else None)
    try:
        return annotate_run(project, _named_run(project, run), **changes)
    except ValueError as exc:
        raise _fail(reason(exc)) from exc


@app.command()
def rename(
    run: Annotated[str, typer.Argument(help="A run id, or its folder.")],
    title: Annotated[
        str, typer.Argument(help='The title to show instead of the spec\'s name ("" clears it).')
    ],
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Give a run a title, shown instead of its spec's name. The spec never changes: the title is
    kept beside it, in annotations.json."""
    listing = _annotate(project_dir, run, title=title)
    if listing.title:
        typer.echo(f"{listing.id} is now called “{listing.title}”.")
    else:
        typer.echo(f"{listing.id} shows its spec's name again: “{listing.name}”.")


@app.command()
def star(
    run: Annotated[str, typer.Argument(help="A run id, or its folder.")],
    remove: Annotated[bool, typer.Option("--remove", help="Remove the star instead.")] = False,
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Star a run: ★ in `logogram list`, and found first in the app's history."""
    listing = _annotate(project_dir, run, starred=not remove)
    name = listing.title or listing.name
    typer.echo(f"Starred “{name}”." if listing.starred else f"Removed the star from “{name}”.")


@app.command()
def archive(
    run: Annotated[str, typer.Argument(help="A run id, or its folder.")],
    restore: Annotated[
        bool, typer.Option("--restore", help="Bring it back from the archive instead.")
    ] = False,
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Archive a run: it stays in the project, but out of `logogram list` and the app's history
    until they are asked to show archived runs. Nothing is deleted."""
    listing = _annotate(project_dir, run, archived=not restore)
    name = listing.title or listing.name
    typer.echo(f"Archived “{name}”." if listing.archived else f"“{name}” is back from the archive.")


@app.command()
def delete(
    run: Annotated[str, typer.Argument(help="A run id, or its folder.")],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Delete without asking first.")] = False,
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Delete a finished, failed or cancelled run, or a draft: its folder and everything in it.
    A run in progress, or a draft waiting in the queue, can't be deleted. There is no undo;
    `logogram archive` keeps a run out of the way instead."""
    from logogram.history import check_deletable, delete_run, display_name, reason

    project = _open_project(project_dir, Path(run) if Path(run).exists() else None)
    run_id = _named_run(project, run)
    try:
        listing = check_deletable(project, run_id)  # before asking
    except ValueError as exc:
        raise _fail(reason(exc)) from exc
    name = display_name(listing) if listing else run_id
    if not yes:
        derived = [
            r for r in project.list_runs() if r.derived_from and r.derived_from.run == run_id
        ]
        typer.echo(
            f"This deletes {name}: experiments/{run_id} and everything in it (its spec, and any "
            "results, summary and manifest). It can't be undone."
        )
        if derived:
            n = len(derived)
            stays, links = ("stays", "links") if n == 1 else ("stay", "link")
            typer.echo(
                f"{n} run{'' if n == 1 else 's'} derived from it {stays}, but no longer {links} "
                "back to it."
            )
        if not typer.confirm("Delete it?", default=False):
            typer.echo("Nothing was deleted.")
            raise typer.Exit(1)
    try:
        delete_run(project, run_id)
    except ValueError as exc:
        raise _fail(reason(exc)) from exc
    typer.echo(f"Deleted {name} (experiments/{run_id}).")


@app.command()
def show(
    run: Annotated[str, typer.Argument(help="A run id, or its folder.")],
    project_dir: Annotated[Path | None, ProjectOption] = None,
    top: Annotated[int, typer.Option(help="How many sites to list.")] = 10,
) -> None:
    """Print a finished run's method, baseline and strongest sites, or why a run failed, with
    the traceback it kept. A run that stopped early also prints what it kept of what finished."""
    project = _open_project(project_dir, Path(run) if Path(run).exists() else None)
    run_id = _run_id(project, run)
    summary = project.read_json(project.run_dir(run_id) / "summary.json", optional=True)
    listing = project.run_listing(run_id)
    if summary is None:
        if listing is not None and listing.status in ("failed", "cancelled"):
            _print_failure(project, listing)
            raise typer.Exit(1)
        status = "unreadable" if listing is None else listing.status
        if listing is not None and listing.elsewhere:
            status = "running in another process"
        raise _fail(f"{run_id} has no results ({status}).")
    typer.echo(f"{summary['name']}\n  {summary['description']}")
    if listing is not None and listing.partial is not None:
        # How it ended; the traceback stays in its file (`logogram show` of a run that kept
        # nothing prints it).
        failed = listing.status == "failed"
        reason = listing.error or ("No reason was recorded." if failed else "")
        typer.echo(f"\n{'Failed' if failed else 'Cancelled'}{f': {reason}' if reason else '.'}")
        if (project.run_dir(run_id) / "traceback.txt").is_file():
            typer.echo(f"Its traceback is in experiments/{run_id}/traceback.txt.")
    _print_summary(summary, top)


def _print_failure(project: Any, listing: Any) -> None:
    """Why a run failed or was cancelled, and the traceback a failed run kept."""
    typer.echo(f"{listing.name}\n  {listing.description}")
    reason = listing.error or "No reason was recorded."
    typer.echo(f"\n{'Failed' if listing.status == 'failed' else 'Cancelled'}: {reason}")
    try:
        detail = project.run_traceback(listing.id)
    except (ValueError, OSError) as exc:
        detail = None
        typer.echo(f"Its traceback can't be read: {exc}", err=True)
    if detail:
        typer.echo(f"\n{detail.rstrip()}")


@app.command()
def compare(
    run_a: Annotated[str, typer.Argument(help="The first run.")],
    run_b: Annotated[str, typer.Argument(help="The second run.")],
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Compare two finished runs: rank correlation, top sites, conclusions that changed, and
    paired differences where they measured the same prompts. A run that stopped early is
    compared on what it kept."""
    from logogram.compare import CompareError, compare_runs

    project = _open_project(project_dir, Path(run_a) if Path(run_a).exists() else None)
    a, b = _run_id(project, run_a), _run_id(project, run_b)
    try:
        result = compare_runs(project, a, b)
    except (CompareError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    _print_comparison(result)


def _print_comparison(result: dict[str, Any]) -> None:
    from logogram.schema import stopped_text

    for side, run in (("a", result["run_a"]), ("b", result["run_b"])):
        partial = result.get(f"partial_{side}")
        if partial:
            typer.echo(f"{run} {stopped_text(partial)}: the comparison covers what both runs kept.")
    rho = result["spearman"]
    typer.echo(
        f"{result['n_common']} sites in common. Rank correlation of mean effects: "
        f"{'—' if rho is None else f'{rho:.3f}'}. Top {result['top_k']} overlap: "
        f"{result['top_overlap']} of {result['top_k']}."
    )
    for difference in result["spec_differences"]:
        typer.echo(f"  {difference['path']}: {difference['a']!r} → {difference['b']!r}")
    environment = result.get("environment_differences") or []
    if environment:
        typer.echo(
            "They ran with other versions or devices, which alone can change results in the last "
            "digits:"
        )
        for difference in environment:
            typer.echo(f"  {difference['label']}: {difference['a']} → {difference['b']}")
    if result["paired"]:
        typer.echo(
            f"Paired prompt by prompt: {result['n_differs']} site(s) differ (interval of b − a "
            "excludes zero)."
        )
    for change in result["changes"]:
        flags = ", ".join(change["flags"]) or "top in both"
        a, b = change["effect_a"]["mean"], change["effect_b"]["mean"]
        line = f"  {change['label']:<20} {_fmt(a)} → {_fmt(b)}  ({flags})"
        if change.get("difference"):
            d = change["difference"]
            line += f"  b − a {_fmt(d['mean'])} [{_fmt(d['lo'])}, {_fmt(d['hi'])}]"
        typer.echo(line)


@app.command()
def diff(
    a: Annotated[str, typer.Argument(help="A run id, its folder, or a spec file.")],
    b: Annotated[str, typer.Argument(help="Another run id, folder or spec file.")],
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """List every choice that differs between two specs (name and notes aside)."""
    from logogram.compare import spec_differences
    from logogram.spec import Spec

    def load(ref: str) -> Spec:
        path = Path(ref)
        if path.is_file():
            return Spec.from_path(path)
        project = _open_project(project_dir, path if path.exists() else None)
        return Spec.from_path(project.run_dir(_run_id(project, ref)) / "spec.json")

    try:
        differences = spec_differences(
            load(a).model_dump(mode="json"), load(b).model_dump(mode="json")
        )
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    if not differences:
        typer.echo("The two specs make the same choices.")
        return
    for d in differences:
        typer.echo(f"{d['path']}: {d['a']!r} → {d['b']!r}")


def _run_and_report(project: Any, spec: Any, derived: dict[str, Any], top: int) -> Any:
    outcome = _run_spec(project, spec, derived=derived)
    _print_summary(outcome.summary or {}, top)
    typer.echo(f"\nSaved to {outcome.folder.relative_to(project.root)}")
    return outcome


@app.command()
def verify(
    run: Annotated[
        str,
        typer.Argument(help="An attribution or head patching run, or an ACDC run with --circuit."),
    ],
    dataset: Annotated[
        str | None, typer.Option(help="Test frozen heads or edges on a disjoint project dataset.")
    ] = None,
    circuit: Annotated[
        bool, typer.Option("--circuit", help="Test a frozen head or edge set jointly.")
    ] = False,
    indices: Annotated[
        list[int] | None,
        typer.Option("--index", help="Site index to freeze. Repeat for each selection."),
    ] = None,
    draws: Annotated[int, typer.Option(help="Random control draws (1 to 16).")] = 4,
    seed: Annotated[int, typer.Option(help="Random control seed.")] = 0,
    patch: Annotated[
        str, typer.Option(help="For circuits, patch chosen edges or the rest.")
    ] = "chosen",
    require_new_templates: Annotated[
        bool,
        typer.Option(
            "--require-new-templates", help="Require disjoint meta.template IDs in both files."
        ),
    ] = False,
    prior_exposure: Annotated[
        bool | None,
        typer.Option(
            "--seen-results/--unseen-results",
            help="Record whether you saw results on these prompts before.",
        ),
    ] = None,
    top: Annotated[
        int,
        typer.Option(
            help="How many of the strongest estimates to patch (of an edge attribution run's, at "
            "most 50)."
        ),
    ] = 10,
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Patch, for real, the sites an attribution patching run estimated to matter most (or path
    patch, one at a time, the edges an edge attribution run estimated), and compare the
    measurement with the estimate."""
    from logogram.compare import compare_runs
    from logogram.edges import VERIFY_MAX
    from logogram.robustness import require_finished
    from logogram.spec import Spec
    from logogram.verify import plan_verification

    project = _open_project(project_dir, Path(run) if Path(run).exists() else None)
    run_id = _run_id(project, run)
    folder = project.run_dir(run_id)
    try:
        require_finished(project, run_id, "Verifying by patching")
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    summary = project.read_json(folder / "summary.json", optional=True)
    if summary is None:
        raise _fail("only a finished run can be verified.")
    try:
        spec, change = plan_verification(
            project,
            Spec.from_path(project.readable(folder / "spec.json")),
            summary,
            top,
            dataset,
            require_new_templates=require_new_templates,
            prior_exposure=prior_exposure,
            circuit=circuit,
            indices=indices or None,
            draws=draws,
            seed=seed,
            patch=patch,
        )
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    if not circuit and summary.get("edges") and top > VERIFY_MAX:
        typer.echo(
            f"Edges are path patched one at a time, so at most the strongest {VERIFY_MAX} are "
            "verified.",
            err=True,
        )
    if dataset or circuit:
        typer.echo(change)
    derived = {"run": run_id, "kind": "verification", "change": change}
    outcome = _run_and_report(project, spec, derived, top)
    typer.echo("")
    if circuit:
        return
    if summary.get("edges") and outcome.summary:
        from logogram.edges import verification_table

        _print_edge_verification(verification_table(summary, outcome.summary))
        return
    _print_comparison(compare_runs(project, run_id, outcome.run_id))


def _print_edges(edges: dict[str, Any], ci: int) -> None:
    """An edge attribution run's graph, what it cost, and its faithfulness curve."""
    typer.echo(
        f"\n{edges['n_edges']:,} edges ({edges['n_senders']} senders, {edges['n_receivers']} "
        f"receivers); the summary lists {edges['reported']:,} edges, edges.parquet "
        "every edge."
    )
    typer.echo(f"Cost: {edges['cost']['text']}.")
    curve = edges.get("curve")
    if not curve:
        return
    patched = (
        "the chosen edges patched"
        if curve["patch"] == "chosen"
        else "every edge but the chosen ones patched"
    )
    typer.echo(f"\nFaithfulness, {patched} (0: no edge chosen, 1: every edge):")
    label = "frozen" if curve.get("frozen_indices") else "strongest"
    typer.echo(f"{'edges':>8}  {label:>10}  {f'{ci}% CI':<19} {'random':>8}")
    for p, q in zip(curve["strongest"], curve["random"], strict=True):
        f, r = p["faithfulness"], q["faithfulness"]
        interval = f"[{_fmt(f['lo'])}, {_fmt(f['hi'])}]"
        typer.echo(f"{p['k']:>8,}  {_fmt(f['mean']):>10}  {interval:<19} {_fmt(r['mean']):>8}")
    difference = curve.get("source_difference")
    if difference is not None:
        typer.echo(f"Patching every edge reproduces the source run within {difference:.2g}.")


def _print_acdc(summary: dict[str, Any], ci: int) -> None:
    """An ACDC run's circuit: how many edges it kept and by which rule, how faithful it is, and
    what the run cost."""
    acdc = summary["acdc"]
    label = summary["metric"].get("label") or "metric"
    receiver, source = summary["receiver"], summary["reference"]
    moved = (
        f"moved the {label} toward the {source} prompts' by less than"
        if acdc["rule"] == "toward_source"
        else f"moved the {label} either way by less than"
    )
    typer.echo(
        f"\nACDC kept {acdc['n_kept']:,} of {acdc['n_edges']:,} edges: an edge stayed removed when "
        f"removing it {moved} {acdc['threshold']:g}. Each edge's change is what its removal did "
        "when it was tested."
    )
    typer.echo(
        f"The circuit's faithfulness: {_interval(acdc['faithfulness'])} ({ci}% CI; 0 is the "
        f"{source} run, 1 the {receiver} run). Mean {label}: every edge kept "
        f"{_fmt(acdc['full'])}, the circuit {_fmt(acdc['circuit'])}."
    )
    typer.echo(
        f"The summary lists the circuit's edges, then the strongest removed ({acdc['reported']:,} "
        "in all); edges.parquet has every edge, and whether it was kept."
    )
    typer.echo(f"Cost: {acdc['cost']['text']}.")


def _print_edge_verification(table: dict[str, Any]) -> None:
    """Each verified edge's estimate beside its path-patched measurement, and how they agree."""
    rho = table["spearman"]
    typer.echo(
        f"Estimate against path patching, {table['n']} edges: Spearman's rank correlation "
        f"{'n/a' if rho is None else f'{rho:.3f}'}, {table['same_sign']} of {table['n']} with the "
        "same sign."
    )
    typer.echo(f"{'edge':<34}{'estimate':>12}{'measured':>12}")
    for row in table["rows"]:
        estimate, measured = row["estimate"]["mean"], row["measured"]["mean"]
        typer.echo(
            f"{row['label']:<34}"
            f"{'n/a' if estimate is None else f'{estimate:+.3f}':>12}"
            f"{'n/a' if measured is None else f'{measured:+.3f}':>12}"
        )


@app.command()
def robustness(
    run: Annotated[str, typer.Argument(help="A finished run.")],
    experiment: Annotated[
        str | None,
        typer.Option(help='The experiment to run instead, as JSON: {"kind": "ablation", ...}.'),
    ] = None,
    dtype: Annotated[
        str | None, typer.Option(help="The dtype to rerun in instead (float32, float16, bfloat16).")
    ] = None,
    top: Annotated[int, typer.Option(help="How many sites to list.")] = 10,
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Rerun with one methodological choice changed, then compare the two runs."""
    import json

    from logogram.compare import compare_runs
    from logogram.robustness import require_finished, robustness_spec
    from logogram.spec import Spec

    project = _open_project(project_dir, Path(run) if Path(run).exists() else None)
    run_id = _run_id(project, run)
    try:
        require_finished(project, run_id, "Checking robustness")
        change = json.loads(experiment) if experiment is not None else None
        spec, words = robustness_spec(
            Spec.from_path(project.run_dir(run_id) / "spec.json"), experiment=change, dtype=dtype
        )
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    outcome = _run_and_report(
        project, spec, {"run": run_id, "kind": "robustness", "change": words}, top
    )
    typer.echo("")
    _print_comparison(compare_runs(project, run_id, outcome.run_id))


@app.command()
def sweep(
    source: Annotated[
        str,
        typer.Argument(
            metavar="SPEC_OR_RUN",
            help="A spec file, or a run (its id or folder). A finished run stands in for its own "
            "value, which isn't run again.",
        ),
    ],
    field: Annotated[
        str | None,
        typer.Option(
            help="The field to vary, dotted as in the spec: statistics.seed, "
            "experiment.baseline.seed (resample ablation's donors), experiment.seed (steering's "
            "split) or scope.seed (the features' split). Give its values with --values."
        ),
    ] = None,
    values: Annotated[
        str | None,
        typer.Option(help="The field's values, in order, separated by commas, such as 0,1,2,3."),
    ] = None,
    datasets: Annotated[
        str | None,
        typer.Option(
            help="Sweep the dataset instead: dataset files of the project, in order, separated by "
            "commas (a bare name is looked for in datasets/)."
        ),
    ] = None,
    revisions: Annotated[
        str | None,
        typer.Option(
            help="Sweep the model's revision instead: commits, tags or branches of its Hugging "
            "Face repository, in order, separated by commas, such as step1000,step2000."
        ),
    ] = None,
    top: Annotated[
        int, typer.Option(min=0, max=500, help="How many of the strongest sites to show (0: all).")
    ] = 10,
    choose: Annotated[
        str,
        typer.Option(help="Choose the strongest sites on the first value (first) or on all (all)."),
    ] = "first",
    csv_path: Annotated[
        Path | None,
        typer.Option("--csv", help="Also write the table, one row per site and value, as CSV."),
    ] = None,
    project_dir: Annotated[Path | None, ProjectOption] = None,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="If a run fails, print its traceback.")
    ] = False,
) -> None:
    """Run one spec across several values of one choice (seeds, datasets or revisions), one run
    after another, and compare the signs and intervals of its strongest sites."""
    from logogram.spec import Spec
    from logogram.sweeps import SweepError, plan_sweep, run_sweep, value_name

    given = [x for x in (field is not None or values is not None, datasets, revisions) if x]
    if len(given) != 1:
        raise _fail(
            "choose what to sweep: --field FIELD --values A,B,..., --datasets A,B,... or "
            "--revisions A,B,..."
        )
    if choose not in ("first", "all"):
        raise _fail("--choose is first (the sites strongest at the first value) or all.")
    path = Path(source)
    project = _open_project(project_dir, path if path.exists() else None)
    original = None
    try:
        if path.is_file():
            spec = Spec.from_path(project.readable(path.absolute()))
            # A run's own spec.json is that run.
            folder = path.resolve().parent
            if folder.parent == project.experiments_dir.resolve():
                original = project.run_listing(folder.name)
        else:
            run_id = _run_id(project, source)
            spec = Spec.from_path(project.readable(project.run_dir(run_id) / "spec.json"))
            original = project.run_listing(run_id)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    if datasets is not None:
        name, items = "dataset.path", [_project_path(project, d) for d in _listed(datasets)]
    elif revisions is not None:
        name, items = "model.revision", _listed(revisions)
    else:
        if field is None or values is None:
            raise _fail("give the field with --field and its values with --values.")
        name, items = field, _listed(values)
        if field.endswith("seed"):
            try:
                items = [int(v) for v in items]
            except ValueError:
                raise _fail(
                    "--values for a seed are whole numbers separated by commas, such as 0,1,2,3."
                ) from None
    try:
        plan = plan_sweep(project, spec, name, items, original=original)
    except SweepError as exc:
        raise _fail(str(exc)) from exc

    words = plan.field
    shown = ", ".join(str(v) for v in plan.values)
    typer.echo(f"Sweep {plan.id}: {spec.name}, over {words.plural} {shown}")
    if plan.stands_in is not None and plan.original is not None:
        stood = value_name(words, plan.values[plan.stands_in])
        typer.echo(f"  {plan.original} stands in for {stood}: it isn't run again.")
    total = sum(1 for r in plan.runs if r.spec is not None)
    done = [0]
    printer = _ProgressPrinter()

    def starting(item: Any) -> None:
        done[0] += 1
        printer.close()
        typer.echo(f"Running {value_name(words, item.value)} ({done[0]} of {total})", err=True)

    try:
        outcomes, _ = run_sweep(plan, project, on_event=printer, on_run=starting)
    except KeyboardInterrupt:
        printer.close()
        typer.echo(
            "\nInterrupted. The run is recorded as cancelled; the values after it didn't run.",
            err=True,
        )
        raise typer.Exit(130) from None
    printer.close()
    failed = [o for o in outcomes if o is not None and o.status != "finished"]
    for outcome in failed:
        typer.echo(f"{outcome.run_id} {outcome.status}: {outcome.manifest.get('error')}", err=True)
        if outcome.traceback and verbose:
            typer.echo(f"\n{outcome.traceback.rstrip()}", err=True)
    _show_sweep(project, plan.id, choose, top, csv_path)
    if failed:
        raise typer.Exit(1)


def _listed(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def _project_path(project: Any, value: str) -> str:
    """A dataset named on the command line, as specs name it: relative to the project. A path
    from the current folder that leads into the project is taken from the project's root."""
    path = Path(value)
    candidate = path if path.is_absolute() else Path.cwd() / path
    if not (project.root / value).exists() and candidate.exists():
        try:
            return candidate.resolve().relative_to(project.root.resolve()).as_posix()
        except ValueError:
            raise _fail(f"{value} isn't inside the project {project.meta.name}.") from None
    return value


def _show_sweep(project: Any, sweep_id: str, choose: str, top: int, csv_path: Path | None) -> None:
    """Print a sweep's table: its strongest sites' means at each value, and whether they hold."""
    from logogram.exports import sweep_csv
    from logogram.sweeps import sweep_table, table_rows

    table = sweep_table(project, sweep_id, choose=choose, top=top)  # type: ignore[arg-type]
    typer.echo(f"\n{table['headline']}.")
    if table["problem"]:
        typer.echo(table["problem"])
    else:
        typer.echo(table["chosen"])
    values = table["values"]
    for value in values:
        run = value["run"] or "no run"
        stands = ", the run it was made from" if value["original"] else ""
        typer.echo(f"  {table['label']} {value['label']}: {run}{stands} · {value['status']}")
    shown = values[:8]
    if table["sites"]:
        width = max(12, *(len(s["label"]) for s in table["sites"])) + 2
        cell = max(9, *(min(14, len(v["label"])) for v in shown)) + 1
        head = "".join(f"{v['label'][: cell - 1]:>{cell}}" for v in shown)
        typer.echo(f"\n{'site':<{width}}{head}  across values")
        for site in table["sites"]:
            means = "".join(
                f"{_fmt((site['points'][v['index']] or {}).get('mean')):>{cell}}" for v in shown
            )
            typer.echo(f"{site['label']:<{width}}{means}  {_VERDICTS[site['verdict']]}")
        if len(values) > len(shown):
            typer.echo(f"… and {len(values) - len(shown)} more values: --csv writes them all.")
        elif csv_path is None:
            typer.echo("Each site's interval at every value: --csv FILE writes them.")
        typer.echo("")
        for site in table["sites"]:
            if site["verdict"] != "holds":
                typer.echo(f"{site['label']}: {site['text']}")
        typer.echo(table["spread"])
    for note in table["notes"]:
        typer.echo(f"Note: {note}")
    if csv_path is not None:
        csv_path.write_text(sweep_csv(table_rows(table)), encoding="utf-8")
        typer.echo(f"Wrote {csv_path}", err=True)


_VERDICTS = {
    "holds": "consistent direction",
    "uncertain": "direction uncertain",
    "size": "changes size",
    "sign": "flips sign",
    "unknown": "too few values",
}


@app.command()
def bundle(
    run: Annotated[str, typer.Argument(help="A finished run.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="A new ZIP file.")],
    include_inputs: Annotated[
        bool,
        typer.Option(
            "--include-inputs",
            help="Include the prompt snapshot, notes and project run. Review before sharing.",
        ),
    ] = False,
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Export a numeric summary or a replication project with inputs."""
    from logogram.bundles import save_bundle

    project = _open_project(project_dir, Path(run) if Path(run).exists() else None)
    try:
        save_bundle(project, _run_id(project, run), output, inputs=include_inputs)
    except (OSError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"Wrote {output}")


@app.command()
def export(
    run: Annotated[str, typer.Argument(help="A finished run.")],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Where to write the CSV (default: stdout)."),
    ] = None,
    sites: Annotated[
        bool,
        typer.Option(
            "--sites",
            help="One row per site instead of per site and prompt (for an edge attribution or "
            "ACDC run, every edge of its graph).",
        ),
    ] = False,
    prompt_text: Annotated[
        bool, typer.Option("--prompt-text", help="Add each prompt's text to its rows.")
    ] = False,
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Write a finished run's values as CSV: one row per site and prompt, or per site."""
    from logogram.exports import results_csv, sites_csv
    from logogram.report import sites_table
    from logogram.runs import load_summary, run_records
    from logogram.schema import EDGES_FILE
    from logogram.spec import Spec

    project = _open_project(project_dir, Path(run) if Path(run).exists() else None)
    run_id = _run_id(project, run)
    folder = project.run_dir(run_id)
    path = folder / "results.parquet"
    if not path.is_file():
        raise _fail(f"{run_id} has no results to export.")
    edges = folder / EDGES_FILE
    if sites and edges.is_file():
        # The summary lists the strongest edges; edges.parquet holds every one.
        chunks: Any = results_csv(project.readable(edges))
    elif sites:
        chunks = iter([sites_csv(sites_table(load_summary(project, run_id)))])
    else:
        records = None
        if prompt_text:
            records = run_records(project, Spec.from_path(project.readable(folder / "spec.json")))
            if records is None:
                raise _fail(
                    f"{run_id}'s prompts are gone or have changed since it ran, so its rows can't "
                    "carry their text. Export without --prompt-text."
                )
        chunks = results_csv(project.readable(path), records)
    if output is None:
        for chunk in chunks:
            sys.stdout.write(chunk)
        return
    with output.open("w", encoding="utf-8", newline="") as fh:
        for chunk in chunks:
            fh.write(chunk)
    typer.echo(f"Wrote {output}", err=True)


@app.command()
def report(
    run: Annotated[str, typer.Argument(help="A finished run.")],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Where to write the page (default: RUN.html here)."),
    ] = None,
    hardware: Annotated[
        bool,
        typer.Option("--hardware", help="Name the CPU or GPU it ran on (left out by default)."),
    ] = False,
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Write a finished run as one HTML page anyone can open: its map, strongest sites, every
    site's numbers, the methods and where it came from."""
    from logogram.report import run_report
    from logogram.runs import load_continuations, load_summary
    from logogram.spec import Spec

    project = _open_project(project_dir, Path(run) if Path(run).exists() else None)
    run_id = _run_id(project, run)
    folder = project.run_dir(run_id)
    if not (folder / "summary.json").is_file():
        raise _fail(f"{run_id} has no results to report.")
    spec = Spec.from_path(project.readable(folder / "spec.json"))
    manifest = project.read_json(folder / "manifest.json", optional=True) or {}
    page = run_report(
        spec,
        load_summary(project, run_id),
        manifest,
        run_id,
        hardware=hardware,
        continuations=load_continuations(project, run_id),
    )
    target = output or Path(f"{run_id}.html")
    target.write_text(page, encoding="utf-8")
    typer.echo(f"Wrote {target}", err=True)


@app.command()
def methods(
    run: Annotated[str, typer.Argument(help="A run.")],
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Print a run's methods paragraph: every choice that can change a number, in sentences."""
    from logogram.report import methods_text
    from logogram.spec import Spec

    project = _open_project(project_dir, Path(run) if Path(run).exists() else None)
    run_id = _run_id(project, run)
    folder = project.run_dir(run_id)
    spec = Spec.from_path(project.readable(folder / "spec.json"))
    summary = project.read_json(folder / "summary.json", optional=True)
    manifest = project.read_json(folder / "manifest.json", optional=True) or {}
    typer.echo(methods_text(spec, summary, manifest, run_id))


@app.command()
def validate(
    spec_path: Annotated[Path, typer.Argument(metavar="SPEC.json", help="An experiment spec.")],
) -> None:
    """Check a spec without running it, and say what it describes and what it left out."""
    from pydantic import ValidationError

    from logogram.spec import Spec, describe_experiment

    try:
        spec = Spec.from_path(spec_path)
    except ValidationError as exc:
        typer.echo(f"{spec_path} isn't a valid spec:", err=True)
        for error in exc.errors():
            where = ".".join(str(p) for p in error["loc"]) or "spec"
            typer.echo(f"  {where}: {error['msg']}", err=True)
        raise typer.Exit(1) from exc
    except (OSError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"{spec.name}\n  {describe_experiment(spec)}")
    if spec.upgraded_fields:
        typer.echo(
            "This is a version 1 spec. These choices weren't stated and take version 1's values:"
        )
        for field in spec.upgraded_fields:
            typer.echo(f"  {field}")
    else:
        typer.echo("Every choice that can change a number is stated.")


@app.command()
def tasks() -> None:
    """List the tasks Logogram generates prompts for, with their options and metric."""
    from logogram.tasks import TASKS

    for task in TASKS.values():
        typer.echo(f"{task.id}: {task.name}")
        typer.echo(f"  {task.description}")
        typer.echo(f"  Reads its answers with metric.kind = {task.metric!r}.")
        for option in task.options:
            default = option.default
            if isinstance(default, list | tuple):
                default = ",".join(default)
            allowed = f" ({', '.join(option.allowed)})" if option.allowed else ""
            typer.echo(f"  --option {option.name}={default}{allowed}")
            typer.echo(f"      {option.description}")


@app.command()
def saes(
    model: Annotated[
        str, typer.Argument(help="The model's Hugging Face id, such as openai-community/gpt2.")
    ],
    search: Annotated[
        list[str] | None,
        typer.Argument(
            help="Words to search for: a release, a hook, layer 8, a width such as 16k."
        ),
    ] = None,
    exact: Annotated[
        bool, typer.Option("--exact", help="List only the SAEs Logogram reads exactly.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print them as JSON.")] = False,
) -> None:
    """List the published SAEs trained on MODEL, from SAELens's registry as the catalogue that
    ships with Logogram records it (nothing is fetched), and whether Logogram reads each exactly
    or why not."""
    import json

    from logogram.backends.catalogue import load_catalogue, order
    from logogram.backends.catalogue import search as matching

    catalogue = load_catalogue()
    source = f"SAELens {catalogue.source.version}'s registry"
    entries = catalogue.for_model(model)
    if not entries:
        close = sorted(
            {
                e.hf_models[0]
                for e in catalogue.entries
                if model.casefold() in e.hf_models[0].casefold()
            }
        )
        hint = f" Did you mean {' or '.join(close[:4])}?" if close else ""
        raise _fail(
            f"{source} has no SAEs for {model}.{hint} It names models by their Hugging Face id, "
            "such as openai-community/gpt2 or google/gemma-2-2b."
        )
    query = " ".join(search or [])
    found = order(matching(entries, query) if query else entries)
    if exact:
        found = [e for e in found if e.exact]
    if as_json:
        typer.echo(json.dumps([e.to_dict() for e in found], indent=2))
        return
    n_exact = sum(e.exact for e in entries)
    typer.echo(
        f"{count_text(len(entries), 'SAE')} for {model} in {source}; Logogram reads "
        f"{n_exact} exactly."
    )
    if query or exact:
        typer.echo(f"{count_text(len(found), 'matches', 'match')} {_shown_filter(query, exact)}.")
    by_release: dict[str, list[Any]] = {}
    for e in found:
        by_release.setdefault(e.release, []).append(e)
    for release, rows in by_release.items():
        first = rows[0]
        typer.echo(f"\n{release}  ({first.repo})")
        width = max(len(e.id) for e in rows)
        for e in rows:
            where = f"layer {e.layer}" if e.layer is not None else "layer ?"
            size = f"{e.width:,}" if e.width else "?"
            status = {"exact": "reads exactly", "refused": "refused", "unknown": "unknown"}
            typer.echo(
                f"  {e.id:<{width}}  {where:<9}  {e.site or '?':<10}  {size:>9}  "
                f"{e.architecture or '?':<12}  {status[e.reads]}"
            )
        for reason in dict.fromkeys(e.reason for e in rows if e.reason):
            typer.echo(f"  Why: {reason}")
    typer.echo(
        "\nLoad one in the app (Explore, Features), or from Python with "
        "load_sae(release=..., sae_id=..., model=...). Specs record its repository and folder."
    )


def count_text(n: int, noun: str, singular: str | None = None) -> str:
    """A count and its noun: "1 SAE", "3 SAEs", "1 match", "2 matches"."""
    one = singular or noun
    return f"{n:,} {one if n == 1 else noun if singular else noun + 's'}"


def _shown_filter(query: str, exact: bool) -> str:
    parts = [f"“{query}”"] if query else []
    if exact:
        parts.append("read exactly")
    return " and ".join(parts)


def _task_options(task_id: str, given: list[str]) -> dict[str, Any]:
    """Options typed as NAME=VALUE, read by the task's own option types."""
    from logogram.tasks import TaskError, get_task

    try:
        task = get_task(task_id)
    except TaskError as exc:
        raise _fail(str(exc)) from exc
    types = {o.name: o.type for o in task.options}
    options: dict[str, Any] = {}
    for item in given:
        name, sep, value = item.partition("=")
        if not sep or name not in types:
            known = ", ".join(types) or "none"
            raise _fail(f"give options as NAME=VALUE; {task_id}'s options are {known}.")
        if types[name] == "bool":
            if value.lower() not in ("true", "false"):
                raise _fail(f"{name} is true or false.")
            options[name] = value.lower() == "true"
        elif types[name] == "choices":
            options[name] = [v.strip() for v in value.split(",") if v.strip()]
        else:
            options[name] = value
    return options


@app.command()
def generate(
    task: Annotated[str, typer.Argument(help="A task, as `logogram tasks` lists them.")],
    n: Annotated[int, typer.Option("-n", help="How many prompt pairs.")],
    seed: Annotated[int, typer.Option(help="The generator's seed: the same seed, the same file.")],
    name: Annotated[
        str | None, typer.Option(help="The dataset's file name (default: the task's id).")
    ] = None,
    option: Annotated[
        list[str] | None,
        typer.Option("--option", "-O", help="A task option as NAME=VALUE (lists comma-separated)."),
    ] = None,
    tokenizer: Annotated[
        str | None,
        typer.Option(
            help="A model already in the Hugging Face cache whose tokenizer the prompts are "
            "made for (words it splits are left out). Nothing is downloaded."
        ),
    ] = None,
    overwrite: Annotated[bool, typer.Option(help="Replace a dataset of the same name.")] = False,
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Write a seeded dataset of prompt pairs for a task into the project's datasets folder.
    --overwrite replaces a dataset of the same name, unless a saved draft or a queued run names
    it (they would fail, or run on other prompts); finished runs keep their own copy."""
    from logogram.datasets import DatasetError, check_dataset_name, check_unused, write_dataset
    from logogram.tasks import TaskError, generate_task, get_task

    project = _open_project(project_dir)
    options = _task_options(task, option or [])
    single = count = None
    if tokenizer is not None:
        single, count = _cached_tokenizer(tokenizer)
    try:
        records = generate_task(task, n, seed, options, single_token=single, token_count=count)
        path = project.dataset_file(check_dataset_name(name or task))
    except (TaskError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    rel = path.relative_to(project.root).as_posix()
    if os.path.lexists(path):
        if not overwrite:
            raise _fail(f"{path.name} already exists. Choose another --name, or pass --overwrite.")
        try:
            check_unused(project, rel, "replaced")
        except DatasetError as exc:
            raise _fail(str(exc)) from exc
    write_dataset(path, records)
    metric = get_task(task).recommended_metric(options)
    typer.echo(f"Wrote {len(records)} prompt pairs to {rel}.")
    typer.echo(f'Read them with "metric": {{"kind": "{metric}", ...}} in the spec.')
    if tokenizer is None:
        typer.echo(
            "Words were assumed to be single tokens. Pass --tokenizer MODEL to check them "
            "against the model's own tokenizer."
        )


def _cached_tokenizer(model_id: str) -> tuple[Any, Any]:
    """single_token and token_count from a tokenizer in the Hugging Face cache (never fetched)."""
    _quiet_environment()
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            model_id, local_files_only=True, trust_remote_code=False
        )
    except Exception as exc:
        raise _fail(
            f"{model_id}'s tokenizer isn't in the Hugging Face cache. Load the model once (in the "
            "app or with `logogram run`), or leave out --tokenizer."
        ) from exc

    def ids(text: str) -> list[int]:
        return list(tok(text, add_special_tokens=False)["input_ids"])

    return (lambda text: len(ids(text)) == 1), (lambda text: len(ids(text)))


# -- projects ----------------------------------------------------------------------------------


@app.command()
def new(
    name: Annotated[str, typer.Argument(help="The project's name; its folder is named after it.")],
    parent: Annotated[
        Path | None,
        typer.Option(
            "--parent",
            file_okay=False,
            help="The folder to make it in (default: the projects folder the app uses, "
            "Documents/Logogram).",
        ),
    ] = None,
) -> None:
    """Create a project, as the app's Create project does: a folder named after NAME, with
    project.json, datasets/ and experiments/. Prints its path."""
    from logogram.project import Project, ProjectError, default_projects_parent, remember_recent

    try:
        project = Project.create(parent or default_projects_parent(), name)
    except ProjectError as exc:
        raise _fail(str(exc)) from exc
    with contextlib.suppress(Exception):  # the app lists it among the recent projects
        remember_recent(project)
    typer.echo(f"Created the project “{project.meta.name}” in\n\n  {project.root}\n")
    typer.echo(f"Open it in the app: logogram open {project.root}")


projects_app = typer.Typer(
    add_completion=False,
    invoke_without_command=True,
    rich_markup_mode=None,
    help="The projects opened lately, as the app lists them: list them, or take one out of the "
    "list.",
)
app.add_typer(projects_app, name="projects")


@projects_app.callback()
def projects_list(ctx: typer.Context) -> None:
    """List the projects opened lately, last opened first. A project whose folder can't be found
    (moved, deleted, or on a drive that isn't connected) is marked, and stays listed until
    `logogram projects forget PATH` takes it out."""
    if ctx.invoked_subcommand is not None:
        return
    from logogram.project import load_recent

    listed = load_recent()
    if not listed:
        typer.echo(
            "No projects opened yet. Make one with `logogram new NAME`, or open a folder with "
            "`logogram open PATH`."
        )
        return
    for item in listed:
        mark = f"  ({item['problem']})" if item["missing"] else ""
        typer.echo(f"{item['name']}{mark}\n  {item['path']}")


@projects_app.command("forget")
def projects_forget(
    path: Annotated[str, typer.Argument(help="The project's folder, as the list shows it.")],
) -> None:
    """Take a project out of the recent list. Its folder is left as it is."""
    from logogram.project import forget_recent

    if not forget_recent(path):
        raise _fail(f"{path} isn't in the recent list (`logogram projects` lists it).")
    typer.echo(f"Took {path} out of the recent list. Its folder is left as it is.")


project_app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode=None,
    help="The project: give it another name, or delete it.",
)
app.add_typer(project_app, name="project")


@project_app.command("rename")
def project_rename(
    name: Annotated[str, typer.Argument(help="The project's new name.")],
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Give the project another name, in its project.json. Its folder keeps its name."""
    project = _open_project(project_dir)
    old = project.meta.name
    try:
        project.rename(name)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"“{old}” is now called “{project.meta.name}”. Its folder keeps its name.")


@project_app.command("delete")
def project_delete(
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Delete it without asking first.")
    ] = False,
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Delete the project's folder and everything in it, for good: its runs, drafts, datasets and
    queue. Asks for the project's name to be typed first, unless --yes. Refused while a run is in
    progress in it or its queue is being run, and when the folder holds anything Logogram doesn't
    make there (it may be your own folder), listing it."""
    from logogram.project import delete_project, deletion_plan

    project = _open_project(project_dir)
    try:
        plan = deletion_plan(project)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    if plan.problem:
        raise _fail(plan.problem)
    if not yes:
        typer.echo(plan.text)
        typed = typer.prompt(
            f"Type the project's name, {plan.name}, to delete it", default="", show_default=False
        )
        if typed.strip() != plan.name:
            typer.echo("That isn't its name. Nothing was deleted.")
            raise typer.Exit(1)
    try:
        delete_project(project)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"Deleted “{plan.name}” ({plan.path}).")


# -- datasets ----------------------------------------------------------------------------------

datasets_app = typer.Typer(
    add_completion=False,
    invoke_without_command=True,
    rich_markup_mode=None,
    help="The project's datasets: list them, rename one, delete one. Runs keep their own copy of "
    "the prompts they ran on, so neither changes a run.",
)
app.add_typer(datasets_app, name="datasets")


@datasets_app.callback()
def datasets_list(
    ctx: typer.Context, project_dir: Annotated[Path | None, ProjectOption] = None
) -> None:
    """List the project's datasets: each file in datasets/, its prompts, and the drafts and queued
    runs that name it."""
    if ctx.invoked_subcommand is not None:
        return
    from logogram.datasets import dataset_users, users_text

    project = _open_project(project_dir)
    listed = project.list_datasets()
    if not listed:
        typer.echo("No datasets yet. Make one with `logogram generate TASK`, or in the app.")
        return
    width = max(len(d["name"]) for d in listed)
    for d in listed:
        about = f"error: {d['error']}" if d.get("error") else count_text(d["n"], "prompt pair")
        typer.echo(f"{d['name']:<{width}}  {about}")
        users = dataset_users(project, d["path"])
        if users:
            typer.echo(f"{'':<{width}}  named by {users_text(users)}")


def _dataset_or_fail(project: Any, name: str, action: str) -> Any:
    """The dataset file ``name``, once checked to be there and free to ``action``."""
    from logogram.datasets import check_unused, existing_dataset

    try:
        path = existing_dataset(project, name)
        check_unused(project, f"datasets/{path.name}", action)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    return path


@datasets_app.command("delete")
def datasets_delete(
    name: Annotated[str, typer.Argument(help="The dataset's file name, such as ioi.jsonl.")],
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Delete it without asking first.")
    ] = False,
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Delete a dataset file from the project, for good. Runs that ran on it keep their own copy
    of its prompts in datasets/snapshots/. Refused while a saved draft or a queued run names it."""
    from logogram.datasets import delete_dataset

    project = _open_project(project_dir)
    path = _dataset_or_fail(project, name, "deleted")
    if not yes:
        typer.echo(
            f"This deletes datasets/{path.name}, for good. Runs that ran on it keep their own copy "
            "of its prompts, in datasets/snapshots/."
        )
        if not typer.confirm("Delete it?", default=False):
            typer.echo("Nothing was deleted.")
            raise typer.Exit(1)
    try:
        rel = delete_dataset(project, name)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"Deleted {rel}.")


@datasets_app.command("rename")
def datasets_rename(
    name: Annotated[str, typer.Argument(help="The dataset's file name, such as ioi.jsonl.")],
    new_name: Annotated[str, typer.Argument(metavar="NEW", help="Its new file name.")],
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Give a dataset file another name. Its prompts, and so its hash, stay the same; runs that
    ran on it keep their own copy. Refused while a saved draft or a queued run names it."""
    from logogram.datasets import rename_dataset

    project = _open_project(project_dir)
    path = _dataset_or_fail(project, name, "renamed")
    try:
        rel = rename_dataset(project, name, new_name)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"Renamed datasets/{path.name} to {rel}.")


# -- local models ------------------------------------------------------------------------------

models_app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode=None,
    help="Model folders on this machine: add one under a name, list them, remove one. Specs name "
    "a local model by its name and the hash of its files, never by its folder.",
)
app.add_typer(models_app, name="models")


@models_app.command("add")
def models_add(
    path: Annotated[
        Path,
        typer.Argument(help="The model's folder: config.json, tokenizer files, safetensors."),
    ],
    name: Annotated[str, typer.Option("--name", help="What specs call it, such as my-fine-tune.")],
) -> None:
    """Hash a model folder's files and add it under NAME."""
    from logogram.backends.base import BackendError
    from logogram.local_models import add_model
    from logogram.system import format_bytes

    printer = _ProgressPrinter()

    def progress(done: int, total: int, file: str) -> None:
        printer("model", {"stage": "hashing", "done": done, "total": total, "file": file})

    try:
        model = add_model(path, name, progress)
    except BackendError as exc:
        printer.close()
        raise _fail(str(exc)) from exc
    except KeyboardInterrupt:
        printer.close()
        typer.echo("\nInterrupted. Nothing was added.", err=True)
        raise typer.Exit(130) from None
    printer.close()
    typer.echo(f"Added {model.name}: {len(model.files)} files, {format_bytes(model.size)}.")
    typer.echo(f"  SHA-256 of its files: {model.sha256}")
    typer.echo(
        f'  Specs name it "model": {{"id": "{model.name}", "source": "local", '
        f'"sha256": "{model.sha256}", "revision": null, ...}}.'
    )


@models_app.command("list")
def models_list() -> None:
    """List the model folders added on this machine."""
    from logogram.backends.base import BackendError
    from logogram.local_models import list_models
    from logogram.system import format_bytes

    try:
        models = list_models()
    except BackendError as exc:
        raise _fail(str(exc)) from exc
    if not models:
        typer.echo("No local models. Add a folder with: logogram models add PATH --name NAME")
        return
    for m in models:
        typer.echo(f"{m.name}  {m.sha256[:12]}  {format_bytes(m.size)}  {m.folder}")


@models_app.command("remove")
def models_remove(
    name: Annotated[str, typer.Argument(help="The name it was added under.")],
) -> None:
    """Forget a local model. Its folder and files are left as they are."""
    from logogram.backends.base import BackendError
    from logogram.local_models import remove_model

    try:
        model = remove_model(name)
    except BackendError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"Removed {model.name} from the local models. Its folder is untouched.")


# -- toy models --------------------------------------------------------------------------------


@app.command()
def toy(
    name: Annotated[
        str | None, typer.Argument(help="induction or ioi. Leave it out to list the toys.")
    ] = None,
    folder: Annotated[
        Path | None,
        typer.Argument(help="Where its project goes (default: toy-NAME in the projects folder)."),
    ] = None,
) -> None:
    """Write a model whose circuit is known, with its datasets and experiments that say what each
    method should find, add it to the local models, and check that it does what it was built
    to."""
    from logogram.backends.base import BackendError
    from logogram.toys import TOYS, ToyError, load_toy, write_toy

    if name is None:
        for t in TOYS.values():
            typer.echo(f"{t.name}: {t.title}")
            typer.echo(f"  {t.summary}")
        typer.echo("\nWrite one with: logogram toy NAME [FOLDER]")
        return
    _quiet_environment()
    try:
        made = write_toy(name, folder)
    except (ToyError, BackendError, OSError) as exc:
        raise _fail(str(exc)) from exc
    root = made.project.root
    added = (
        f"added to the local models as {made.local_name}"
        if made.registered == "added"
        else f"already added to the local models, as {made.local_name}"
    )
    typer.echo(f"Wrote the {made.toy.name} toy to {root} (a project):")
    typer.echo(f"  model/  the model's files, {added}")
    typer.echo(f"          (SHA-256 of its files: {made.toy.sha256})")
    for path in made.datasets:
        typer.echo(f"  {path}")
    typer.echo(
        f"  experiments/  {len(made.experiments)} experiments, each saying what it should find"
    )
    typer.echo("Loading and checking it…")
    try:
        model, check = load_toy(made.toy.name, made.local_name)
    except (ToyError, BackendError) as exc:
        raise _fail(str(exc)) from exc
    model.close()
    n, solved, diff = check["n_prompts"], check["solved"], check["logit_diff"]
    typer.echo(
        f"It prefers the answer on {solved['clean']} of {n} clean prompts and the distractor on "
        f"{solved['corrupt']} of {n} corrupt ones, each by {check['margin']:g} or more (mean "
        f"logit differences {diff['clean']:+.2f} and {diff['corrupt']:+.2f})."
    )
    for h in check["heads"]:
        kind = h["kind"].replace("_", "-")
        typer.echo(f"  {h['label']} {kind} head: attends {h['least']:.3f} {h['where']}")
    first = root / made.experiments[0]
    typer.echo(f"\nRun an experiment: logogram run {first}")
    typer.echo(f"Or open the project in the app: logogram open {root}")


# -- the run queue -----------------------------------------------------------------------------

queue_app = typer.Typer(
    help="The project's run queue, kept in the project: add specs to it, list it, clear it, and "
    "run it to the end without the app (overnight on a remote GPU, say). The app shows the same "
    "queue.",
    no_args_is_help=True,
    rich_markup_mode=None,
)
app.add_typer(queue_app, name="queue")


def _queue_standing(project: Any, n: int) -> str:
    """How the queue stands, in a sentence: who runs it, or that it is paused."""
    from logogram import runqueue

    runner = runqueue.queue_runner(project)
    if runner is not None:
        return f"It is being run by {runqueue.runner_text(runner)}."
    if n == 0:
        return "Nothing waits in it."
    return "It is paused: `logogram queue run` runs it to the end, or start it in the app."


@queue_app.command("add")
def queue_add(
    spec_path: Annotated[Path, typer.Argument(metavar="SPEC.json", help="An experiment spec.")],
    project_dir: Annotated[
        Path | None,
        typer.Option("--project", help="Project folder (default: the one containing the spec)."),
    ] = None,
) -> None:
    """Add a spec to the end of the project's queue. Nothing runs yet: `logogram queue run` runs
    the queue, or start it in the app."""
    from logogram import runqueue
    from logogram.project import Project, ProjectError
    from logogram.spec import Spec

    if not spec_path.exists():
        raise _fail(f"{spec_path} doesn't exist.")
    root = project_dir or Project.find_root(spec_path.parent)
    if root is None:
        raise _fail("no project.json found above the spec. Pass --project PATH.")
    try:
        project = Project.open(root)
        spec = Spec.from_path(project.readable(spec_path.absolute()))
        # What can be checked now is, as the app checks it: a run that can't start isn't queued.
        project.resolve_dataset(spec.dataset.path)
        runqueue.add_to_queue(project, spec)
        n = len(runqueue.read_queue(project))
    except (ProjectError, ValueError, OSError) as exc:
        raise _fail(str(exc)) from exc
    waiting = "1 run waits" if n == 1 else f"{n} runs wait"
    typer.echo(f"Queued “{spec.name}”. {waiting} in the queue. {_queue_standing(project, n)}")


@queue_app.command("split")
def queue_split(
    output: Annotated[Path, typer.Argument(help="A new folder for the worker projects.")],
    workers: Annotated[int, typer.Option("--workers", help="How many independent workers.")],
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Partition the waiting experiments and their prompts into isolated worker projects.
    The original queue stays intact. No data is sent. Run each copy with logogram queue run."""
    from logogram.workers import split_queue

    project = _open_project(project_dir)
    try:
        plan = split_queue(project, output, workers)
    except (ValueError, OSError) as exc:
        raise _fail(str(exc)) from exc
    typer.echo(
        f"Prepared {len(plan['jobs'])} experiments across {workers} workers. The source queue is unchanged."
    )


@queue_app.command("list")
def queue_list(project_dir: Annotated[Path | None, ProjectOption] = None) -> None:
    """List the queued runs, first in line first, and say whether the queue is paused or who runs
    it."""
    from datetime import UTC, datetime

    from logogram import runqueue
    from logogram.spec import describe_experiment

    project = _open_project(project_dir)
    try:
        queued = runqueue.read_queue(project)
    except runqueue.QueueError as exc:
        raise _fail(str(exc)) from exc
    if not queued:
        typer.echo(f"The queue is empty. {_queue_standing(project, 0)}".rstrip())
        return
    holds = "1 run" if len(queued) == 1 else f"{len(queued)} runs"
    typer.echo(f"The queue holds {holds}. {_queue_standing(project, len(queued))}")
    for i, item in enumerate(queued, 1):
        when = datetime.fromtimestamp(item.queued_at, UTC).strftime("%Y-%m-%d %H:%M UTC")
        draft = f" · in its draft {item.draft_id}" if item.draft_id else ""
        typer.echo(f"{i:>3}. {item.title}")
        typer.echo(
            f"     {describe_experiment(item.spec)} · {item.spec.model.id} · queued {when}{draft}"
        )


@queue_app.command("clear")
def queue_clear(
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Clear it without asking first.")
    ] = False,
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Take every run out of the queue. A run in progress goes on; nothing starts after it."""
    from logogram import runqueue

    project = _open_project(project_dir)
    try:
        n = len(runqueue.read_queue(project))
        readable = True
    except runqueue.QueueError:
        n, readable = 0, False
    if readable and n == 0:
        typer.echo("The queue is already empty.")
        return
    if not yes:
        what = f"the {n} runs waiting in the queue" if n != 1 else "the run waiting in the queue"
        if not readable:
            what = "the saved queue, which can't be read"
        typer.echo(f"This takes out {what}. Their specs aren't kept anywhere else.")
        if not typer.confirm("Clear the queue?", default=False):
            typer.echo("The queue is as it was.")
            raise typer.Exit(1)
    try:
        runqueue.clear_queue(project)
    except (runqueue.QueueError, OSError) as exc:
        raise _fail(str(exc)) from exc
    typer.echo("Cleared the queue." if readable else "Cleared the saved queue.")


def _queued_folder(project: Any, item: Any) -> str | None:
    """The folder a queued run runs in: its draft's, or None for a new one, which the run makes
    as it starts. What the app checks before a queued run starts is checked first, so a run that
    can't start leaves no folder behind."""
    project.resolve_dataset(item.spec.dataset.path)
    if item.draft_id is None:
        return None
    folder = project.run_dir(item.draft_id)
    project.readable(folder / "spec.json")
    if (folder / "manifest.json").exists():
        raise ValueError(f"{item.draft_id} has already run.")
    project.prepare_run_dir(item.draft_id)
    return item.draft_id


@queue_app.command("run")
def queue_run(
    project_dir: Annotated[Path | None, ProjectOption] = None,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="If a run fails, print its traceback.")
    ] = False,
) -> None:
    """Run the project's queue to the end, one run at a time, headless: overnight on a remote
    GPU, say. Each run's progress is printed, and runs added meanwhile (here or in the app) run
    too. A run that fails doesn't stop the queue. Ctrl+C stops the run in progress (it keeps
    what finished) and leaves the rest queued. The app can't run the queue at the same time."""
    from logogram import runqueue
    from logogram.runner import model_matches
    from logogram.spec import describe_experiment

    project = _open_project(project_dir)
    try:
        hold = runqueue.take_queue(project, "cli")
    except (runqueue.QueueError, ValueError, OSError) as exc:
        raise _fail(str(exc)) from exc
    ended: dict[str, int] = {}
    backend = None
    # A run taken out of the queue that hasn't started yet: Ctrl+C puts it back.
    taken: runqueue.Queued | None = None

    def left() -> str:
        try:
            n = len(runqueue.read_queue(project))
        except (runqueue.QueueError, OSError):
            return "The rest stay queued"
        return "1 run is still queued" if n == 1 else f"{n} runs are still queued"

    try:
        while True:
            try:
                queued = runqueue.read_queue(project)
            except runqueue.QueueError as exc:
                raise _fail(str(exc)) from exc
            if not queued:
                break
            item = queued[0]
            # It starts: out of the queue first, so a run taken out meanwhile (in the app, say)
            # never starts.
            if runqueue.remove_from_queue(project, item.id) is None:
                continue
            taken = item
            done = sum(ended.values())
            typer.echo(f"\n[{done + 1} of {done + len(queued)}] {item.title}")
            typer.echo(f"  {describe_experiment(item.spec)} · {item.spec.model.id}")
            try:
                run_id = _queued_folder(project, item)
            except (ValueError, OSError) as exc:
                taken = None
                ended["skipped"] = ended.get("skipped", 0) + 1
                why = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
                typer.echo(f"  It couldn't start and left the queue: {why}", err=True)
                continue
            if backend is not None and not model_matches(backend, item.spec.model):
                backend.close()  # another model: make room for it
                backend = None
            # From here Ctrl+C is the run's: it is recorded as cancelled, in its folder.
            taken = None
            outcome = _run_spec(
                project,
                item.spec,
                verbose=verbose,
                derived=item.derived_from,
                run_id=run_id,
                backend=backend,
                exit_on_failure=False,
            )
            backend = outcome.backend or backend
            ended[outcome.status] = ended.get(outcome.status, 0) + 1
            if outcome.status == "finished":
                seconds = outcome.manifest.get("wall_time_s")
                typer.echo(f"  Finished in {seconds} s: experiments/{outcome.run_id}")
    except KeyboardInterrupt:  # between two runs
        if taken is not None:  # it hadn't started: back to the front of the queue
            with contextlib.suppress(runqueue.QueueError, OSError):
                runqueue.put_back(project, taken)
        typer.echo(f"\nStopped. {left()}: `logogram queue run` runs them.", err=True)
        raise typer.Exit(130) from None
    except typer.Exit as exc:
        if exc.exit_code == 130:  # Ctrl+C during a run, which is recorded as cancelled
            typer.echo(f"Stopped. {left()}: `logogram queue run` runs them.", err=True)
        raise
    finally:
        with contextlib.suppress(runqueue.QueueError, ValueError, OSError):
            runqueue.release_queue(project, hold)
    if not ended:
        typer.echo("The queue is empty: there was nothing to run.")
        return
    ran = sum(ended.values())
    counts = ", ".join(
        f"{n} {word}"
        for word, n in (
            ("finished", ended.get("finished", 0)),
            ("failed", ended.get("failed", 0)),
            ("cancelled", ended.get("cancelled", 0)),
            ("couldn't start", ended.get("skipped", 0)),
        )
        if n
    )
    typer.echo(f"\nThe queue is empty. Of its {ran} run{'s' if ran != 1 else ''}: {counts}.")
    if ended.get("failed") or ended.get("skipped"):
        raise typer.Exit(1)


# -- corpora, directions and activations --------------------------------------------------------

corpora_app = typer.Typer(
    add_completion=False,
    invoke_without_command=True,
    rich_markup_mode=None,
    help="The project's corpora: plain texts in its corpora/ folder, for the analyses that read "
    "text rather than prompt pairs. Without a command, list them.",
)
app.add_typer(corpora_app, name="corpora")


@corpora_app.callback()
def corpora_list(
    ctx: typer.Context, project_dir: Annotated[Path | None, ProjectOption] = None
) -> None:
    """List the project's corpora: how many texts each has, its labels and where they came
    from."""
    if ctx.invoked_subcommand is not None:
        return
    from logogram.corpora import list_corpora

    project = _open_project(project_dir)
    corpora = list_corpora(project)
    if not corpora:
        typer.echo(
            "No corpora yet. Import one with `logogram corpora import NAME FILE`, from a Hugging "
            "Face dataset (--hub REPO --file PATH) or from a dataset's prompts (--dataset PATH)."
        )
        return
    width = max(len(c["name"]) for c in corpora)
    for c in corpora:
        if c["error"]:
            typer.echo(f"{c['name']:<{width}}  can't be read: {c['error']}")
            continue
        labels = f" · labels {', '.join(c['labels'][:6])}" if c["labels"] else ""
        more = f" and {len(c['labels']) - 6} more" if len(c["labels"]) > 6 else ""
        typer.echo(f"{c['name']:<{width}}  {count_text(c['n'], 'text')}{labels}{more}")
        if c["source"]:
            typer.echo(f"{'':<{width}}  {c['source']['detail']}")


@corpora_app.command("import")
def corpora_import(
    name: Annotated[str, typer.Argument(help="The corpus's name in the project.")],
    file: Annotated[
        Path | None,
        typer.Argument(help="A file on this machine: Parquet, JSON Lines, JSON, CSV, TSV or text."),
    ] = None,
    hub: Annotated[
        str | None,
        typer.Option("--hub", help="A Hugging Face dataset, such as stanfordnlp/imdb."),
    ] = None,
    hub_file: Annotated[
        str | None,
        typer.Option(
            "--file", help="With --hub: the file in the dataset, such as data/train.parquet."
        ),
    ] = None,
    revision: Annotated[
        str | None,
        typer.Option(
            help="With --hub: a commit, branch or tag (default: main), pinned as a commit."
        ),
    ] = None,
    dataset: Annotated[
        str | None,
        typer.Option("--dataset", help="A project dataset's prompts, such as datasets/ioi.jsonl."),
    ] = None,
    sides: Annotated[
        str,
        typer.Option(
            help="With --dataset: clean, corrupt or both (each pair's clean prompt first)."
        ),
    ] = "both",
    label: Annotated[
        str | None,
        typer.Option(help="With --dataset: label texts by side, or by a meta field as meta:FIELD."),
    ] = None,
    format: Annotated[
        str | None,
        typer.Option(
            "--format",
            help="lines, paragraphs, jsonl, json, csv, tsv or parquet (default: from the file's name).",
        ),
    ] = None,
    split: Annotated[
        str,
        typer.Option(
            help="A text file's texts: one per line (lines) or by blank lines (paragraphs)."
        ),
    ] = "lines",
    text_field: Annotated[
        str, typer.Option(help="The field or column that holds each text.")
    ] = "text",
    label_field: Annotated[
        str | None, typer.Option(help="The field or column that holds each text's label.")
    ] = None,
    limit: Annotated[
        int | None, typer.Option(help="Keep the first N texts (with --dataset, the first N pairs).")
    ] = None,
    overwrite: Annotated[bool, typer.Option(help="Replace a corpus of the same name.")] = False,
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Import texts as a corpus: from a file, from one file of a Hugging Face dataset (downloaded
    once, at the exact commit its revision names), or from a project dataset's prompts. Rows
    without text are left out, and counted."""
    from logogram.backends.base import BackendError
    from logogram.corpora import CorpusError
    from logogram.corpus_import import FORMATS, import_file, import_hub, import_prompts

    project = _open_project(project_dir)
    if sum(x is not None for x in (file, hub, dataset)) != 1:
        raise _fail("import from one place: a FILE, --hub REPO --file PATH, or --dataset PATH.")
    if format is not None and format not in FORMATS:
        raise _fail(f"--format is one of {', '.join(FORMATS)}.")
    try:
        if file is not None:
            done = import_file(
                project,
                name,
                file,
                fmt=format,  # type: ignore[arg-type]
                split=split,
                text_field=text_field,
                label_field=label_field,
                limit=limit,
                overwrite=overwrite,
            )
        elif hub is not None:
            if not hub_file:
                raise _fail("--hub needs --file: the file in the dataset to import.")
            _quiet_environment()
            printer = _ProgressPrinter()

            def progress(done: int, total: int, path: str) -> None:
                printer("model", {"stage": "downloading", "done": done, "total": total})

            try:
                done = import_hub(
                    project,
                    name,
                    repo=hub,
                    path=hub_file,
                    revision=revision,
                    text_field=text_field,
                    label_field=label_field,
                    limit=limit,
                    split=split,
                    progress=progress,
                    overwrite=overwrite,
                )
            finally:
                printer.close()
        else:
            if sides not in ("clean", "corrupt", "both"):
                raise _fail("--sides is clean, corrupt or both.")
            done = import_prompts(
                project,
                name,
                dataset=str(dataset),
                sides=sides,  # type: ignore[arg-type]
                label=label,
                limit=limit,
                overwrite=overwrite,
            )
    except (CorpusError, BackendError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    except KeyboardInterrupt:
        typer.echo("\nInterrupted. No corpus was written.", err=True)
        raise typer.Exit(130) from None
    corpus = done.corpus
    labels = f", labelled {', '.join(corpus.labels()[:6])}" if corpus.labels() else ""
    skipped = f" ({count_text(done.skipped, 'row')} without text left out)" if done.skipped else ""
    typer.echo(
        f"Wrote {count_text(len(corpus.records), 'text')}{labels} to {corpus.path}{skipped}."
    )
    if corpus.meta is not None:
        typer.echo(f"  {corpus.meta.source.detail}")
    typer.echo(f"  SHA-256 of the corpus: {corpus.sha256}")


@corpora_app.command("rename")
def corpora_rename(
    name: Annotated[str, typer.Argument(help="The corpus's name.")],
    new: Annotated[str, typer.Argument(help="Its new name.")],
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Give a corpus another name."""
    from logogram.corpora import CorpusError, rename_corpus

    project = _open_project(project_dir)
    try:
        corpus = rename_corpus(project, name, new)
    except CorpusError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"Renamed {name} to {corpus.name} ({corpus.path}).")


@corpora_app.command("delete")
def corpora_delete(
    name: Annotated[str, typer.Argument(help="The corpus's name.")],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Delete without asking first.")] = False,
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Delete a corpus: its texts and their description. There is no undo."""
    from logogram.corpora import CorpusError, delete_corpus, read_corpus

    project = _open_project(project_dir)
    try:
        corpus = read_corpus(project, name)
    except CorpusError as exc:
        raise _fail(str(exc)) from exc
    if not yes:
        typer.echo(f"This deletes {corpus.path} ({count_text(len(corpus.records), 'text')}).")
        if not typer.confirm("Delete it?", default=False):
            typer.echo("Nothing was deleted.")
            raise typer.Exit(1)
    delete_corpus(project, corpus.name)
    typer.echo(f"Deleted the corpus {corpus.name}.")


directions_app = typer.Typer(
    add_completion=False,
    invoke_without_command=True,
    rich_markup_mode=None,
    help="The directions saved in the project (its directions/ folder): probes' weights, learned "
    "subspaces, principal components and mean differences. Without a command, list them.",
)
app.add_typer(directions_app, name="directions")


@directions_app.callback()
def directions_list(
    ctx: typer.Context, project_dir: Annotated[Path | None, ProjectOption] = None
) -> None:
    """List the project's directions: what made each, where and on which model."""
    if ctx.invoked_subcommand is not None:
        return
    from logogram.directions import METHOD_WORDS, list_directions

    project = _open_project(project_dir)
    directions = list_directions(project)
    if not directions:
        typer.echo(
            "No directions yet. Save a probe's or a learned subspace's from its run (logogram "
            "directions save RUN SITE NAME), or a principal component or a mean difference in the "
            "app's Representations view, or from Python with save_direction."
        )
        return
    width = max(len(d["name"]) for d in directions)
    for d in directions:
        if d["error"]:
            typer.echo(f"{d['name']:<{width}}  can't be read: {d['error']}")
            continue
        site = d["site"]
        where = f"{site['kind']}:{site['layer']}" if site else "no site"
        dims = "1 dimension" if d["dimensions"] == 1 else f"{d['dimensions']} dimensions"
        model = d["model"]
        found = (
            f"{model['id']} at {model['revision'][:7]}"
            if model["source"] == "hub" and model["revision"]
            else model["id"]
        )
        method = METHOD_WORDS.get(d["made_by"]["method"], d["made_by"]["method"])
        typer.echo(f"{d['name']:<{width}}  {dims} of {d['width']:,} · {where} · {found}")
        typer.echo(f"{'':<{width}}  {method}: {d['made_by']['detail']}")


@directions_app.command("rename")
def directions_rename(
    name: Annotated[str, typer.Argument(help="The direction's name.")],
    new: Annotated[str, typer.Argument(help="Its new name.")],
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Give a direction another name. Runs that used it keep their own copy."""
    from logogram.directions import DirectionError, rename_direction

    project = _open_project(project_dir)
    try:
        rename_direction(project, name, new)
    except DirectionError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"Renamed the direction {name} to {new}.")


@directions_app.command("delete")
def directions_delete(
    name: Annotated[str, typer.Argument(help="The direction's name.")],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Delete without asking first.")] = False,
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Delete a direction. Runs that used it keep their own copy."""
    from logogram.directions import DirectionError, delete_direction, read_direction

    project = _open_project(project_dir)
    try:
        read_direction(project, name)
    except DirectionError as exc:
        raise _fail(str(exc)) from exc
    if not yes and not typer.confirm(f"Delete the direction {name}?", default=False):
        typer.echo("Nothing was deleted.")
        raise typer.Exit(1)
    delete_direction(project, name)
    typer.echo(f"Deleted the direction {name}.")


@directions_app.command("save")
def directions_save(
    run_id: Annotated[str, typer.Argument(help="A probe or learned subspace run's id.")],
    site: Annotated[
        int, typer.Argument(help="The site's index, as logogram show lists the run's sites.")
    ],
    name: Annotated[str, typer.Argument(help="The direction's name.")],
    row: Annotated[
        int | None,
        typer.Option(
            "--row",
            help="One vector of a learned subspace, or a probe of more than two classes: the "
            "class whose weights are saved.",
        ),
    ] = None,
    replace: Annotated[
        bool, typer.Option("--replace", help="Replace a direction of the same name.")
    ] = False,
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Save what a probe or a learned subspace run found at one of its sites as a direction: a
    probe's weights (with two classes, toward the second class from the first), or the learned
    subspace. Steering, directional ablation, subspace patching and readouts can then use it."""
    from logogram.directions import DirectionError, save_run_direction

    project = _open_project(project_dir)
    try:
        saved = save_run_direction(project, run_id, site, name, row=row, replace=replace)
    except DirectionError as exc:
        raise _fail(str(exc)) from exc
    dims = "1 dimension" if saved.dimensions == 1 else f"{saved.dimensions} dimensions"
    typer.echo(f"Saved the direction {saved.name}: {dims}, {saved.meta.made_by.detail}.")


def _rows_source(
    project: Any, value: str, sides: str, mark: str | None, limit: int | None, max_tokens: int
) -> Any:
    """A dataset or a corpus named as the command line names them: a dataset's path in the
    project (datasets/ioi.jsonl), a corpus's (corpora/reviews.jsonl), or a corpus's name."""
    from logogram.representations import CorpusRows, DatasetRows

    path = Path(value)
    if path.is_absolute() or (Path.cwd() / path).exists():
        with contextlib.suppress(ValueError, OSError):
            value = path.resolve().relative_to(project.root.resolve()).as_posix()
    text = value.replace("\\", "/")
    if text.startswith("corpora/") and text.endswith(".jsonl"):
        return CorpusRows(
            name=text[len("corpora/") : -len(".jsonl")], limit=limit, max_tokens=max_tokens
        )
    if text.endswith(".jsonl"):
        if sides not in ("clean", "corrupt", "both"):
            raise _fail("--sides is clean, corrupt or both.")
        dataset = text if "/" in text else f"datasets/{text}"
        return DatasetRows(path=dataset, sides=sides, mark=mark, limit=limit)  # type: ignore[arg-type]
    return CorpusRows(name=text, limit=limit, max_tokens=max_tokens)


@app.command()
def activations(
    source: Annotated[
        str,
        typer.Argument(
            metavar="DATASET_OR_CORPUS",
            help="A dataset's path in the project (datasets/ioi.jsonl), or a corpus's name.",
        ),
    ],
    site: Annotated[
        list[str],
        typer.Option("--site", help="KIND:LAYER, such as resid_post:6; repeat it for more sites."),
    ],
    output: Annotated[
        str, typer.Option("-o", "--output", help="The export's name: activations/NAME.safetensors.")
    ],
    model: Annotated[
        str, typer.Option(help="The model: a Hugging Face id, or a local model's name.")
    ],
    position: Annotated[
        str,
        typer.Option(
            help="last, mean, a token index (negative counts from the end) or label:NAME."
        ),
    ] = "last",
    revision: Annotated[str | None, typer.Option(help="The model's commit, branch or tag.")] = None,
    dtype: Annotated[str, typer.Option(help="float32, float16 or bfloat16.")] = "float32",
    device: Annotated[str, typer.Option(help="auto, cpu, cuda, cuda:N or mps.")] = "auto",
    process_weights: Annotated[
        bool, typer.Option(help="Fold LayerNorm weights as TransformerLens does by default.")
    ] = True,
    bos: Annotated[
        bool, typer.Option(help="Begin each text with the beginning-of-sequence token.")
    ] = True,
    batch_size: Annotated[int, typer.Option(help="Prompts or texts in a batch.")] = 16,
    sides: Annotated[
        str, typer.Option(help="A dataset's clean, corrupt or both prompts (each clean first).")
    ] = "both",
    mark: Annotated[
        str | None,
        typer.Option(help="A dataset's rows' class, recorded with each: side, or meta:FIELD."),
    ] = None,
    limit: Annotated[
        int | None, typer.Option(help="Read the first N prompt pairs or texts only.")
    ] = None,
    max_tokens: Annotated[
        int, typer.Option(help="A corpus's texts are cut to their first N tokens.")
    ] = 128,
    overwrite: Annotated[bool, typer.Option(help="Replace an export of the same name.")] = False,
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Write the activations at sites and a position, one row per prompt or text, to
    activations/NAME.safetensors (one float32 tensor per site, [rows, width]), with
    activations/NAME.json saying what they are: the model, the sites, the position, the dataset or
    corpus and its hash, and each row's index, side and class."""
    from logogram.backends.base import BackendError
    from logogram.corpora import CorpusError
    from logogram.project import ProjectError
    from logogram.representations import (
        export_activations,
        load_rows,
        parse_position,
        parse_site,
    )

    project = _open_project(project_dir)
    try:
        sites = [parse_site(s) for s in site]
        where = parse_position(position)
        rows_source = _rows_source(project, source, sides, mark, limit, max_tokens)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    _quiet_environment()
    from logogram.api import LogogramError, load_model

    printer = _ProgressPrinter()
    try:
        backend = load_model(
            model,
            revision=revision,
            dtype=dtype,
            device=device,
            process_weights=process_weights,
            on_progress=lambda data: printer("model", data),
        )
    except (BackendError, LogogramError) as exc:
        printer.close()
        raise _fail(str(exc)) from exc
    printer.close()

    last = {"time": 0.0}

    def progress(done: int, total: int) -> None:
        now = time.monotonic()
        if done == total or now - last["time"] > 0.25:
            last["time"] = now
            printer("status", {"message": f"read {done:,} of {total:,} prompts or texts"})

    try:
        loaded = load_rows(backend, project, rows_source, bos)
        written = export_activations(
            project,
            output,
            backend,
            loaded,
            sites,
            where,
            prepend_bos=bos,
            batch_size=batch_size,
            overwrite=overwrite,
            progress=progress,
        )
    except (CorpusError, ProjectError, BackendError, ValueError) as exc:
        printer.close()
        raise _fail(str(exc)) from exc
    except KeyboardInterrupt:
        printer.close()
        typer.echo("\nInterrupted. Nothing was written.", err=True)
        raise typer.Exit(130) from None
    printer.close()
    typer.echo(
        f"Wrote {count_text(written['n'], 'row')} of {', '.join(written['sites'])} to "
        f"{written['path']}, and what they are to {written['json_path']}."
    )
    typer.echo(f"  SHA-256 of the tensors: {written['sha256']}")


# -- SAEs and lenses trained in the project ----------------------------------------------------

sae_app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode=None,
    help="SAEs trained in the project: train one, deterministically, from a training spec or "
    "from options that state every choice, or list them. Each is saved as saes/NAME in SAELens's "
    "format, and specs name it by that folder and the hash of its files.",
)
app.add_typer(sae_app, name="sae")
lens_app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode=None,
    help="Tuned lenses trained in the project: train one, deterministically, from a training "
    "spec or from options that state every choice, or list them. Each is saved as lenses/NAME; "
    "the layer predictions of a spec read it by name and the hash of its file.",
)
app.add_typer(lens_app, name="lens")

SpecArgument = typer.Argument(
    metavar="SPEC.json",
    help="A training spec. Leave it out to state every choice with the options instead.",
)


def _list_value(text: str, what: str, cast: Any = float) -> list[Any]:
    try:
        return [cast(part.strip()) for part in text.split(",") if part.strip()]
    except ValueError as exc:
        raise _fail(f"{what} is a list of numbers separated by commas.") from exc


def _model_option(
    model: str, revision: str, dtype: str, device: str, process_weights: bool
) -> dict[str, Any]:
    """The spec's model from options: a local model by the name it was added under (and the hash
    of its files), otherwise a Hugging Face id."""
    from logogram.local_models import find_model

    local = find_model(name=model) if "/" not in model else None
    revision_value = None if revision.lower() == "none" else revision
    return {
        "id": model,
        "source": "local" if local else "hub",
        "revision": None if local else revision_value,
        "sha256": local.sha256 if local else None,
        "dtype": dtype,
        "device": device,
        "process_weights": process_weights,
    }


def _training_spec(
    spec_path: Path | None,
    project_dir: Path | None,
    options: dict[str, Any],
    build: Any,
    load: Any,
) -> tuple[Any, Any]:
    """The project and the training spec: read from ``spec_path``, or built by ``build`` from
    ``options``, every one of which must then be given."""
    from logogram.fileio import JSON_LIMIT, read_limited

    given = {name: value for name, value in options.items() if value is not None}
    if spec_path is not None:
        if given:
            names = ", ".join(f"--{n.replace('_', '-')}" for n in given)
            raise _fail(f"give either SPEC.json or the options, not both ({names}).")
        if not spec_path.exists():
            raise _fail(f"{spec_path} doesn't exist.")
        project = _open_project(project_dir, spec_path.absolute().parent)
        try:
            spec = load(
                read_limited(
                    project.readable(spec_path.absolute()),
                    JSON_LIMIT,
                    "A training spec is a few kilobytes: check the file.",
                )
            )
        except (ValueError, OSError) as exc:
            raise _fail(str(exc)) from exc
        return project, spec
    missing = [name for name, value in options.items() if value is None]
    if missing:
        names = ", ".join(f"--{n.replace('_', '-')}" for n in missing)
        raise _fail(
            f"a training states every choice: give SPEC.json, or these options too: {names}."
        )
    project = _open_project(project_dir)
    try:
        spec = build(options)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    return project, spec


class _TrainingPrinter:
    """A training's progress on stderr: each stage, the loss curve's latest point."""

    def __init__(self) -> None:
        self.model = _ProgressPrinter()
        self.stage: str | None = None
        self.last = 0.0

    def __call__(self, data: dict[str, Any]) -> None:
        stage = data.get("stage")
        now = time.monotonic()
        done, total = int(data.get("done") or 0), int(data.get("total") or 0)
        final = bool(total) and done == total
        if stage == self.stage and not final and now - self.last < 0.2:
            return
        self.stage, self.last = stage, now
        if stage == "collecting" and total:
            self.model._line(
                f"  collecting activations {100 * done / total:5.1f}% of {total:,} tokens"
            )
        elif stage == "training" and total:
            point = (data.get("curve") or [{}])[-1]
            loss = (
                f"FVU {point['fvu']:.4f} · L0 {point['l0']:.1f}"
                if "fvu" in point
                else f"KL {point['kl']:.4f}"
                if "kl" in point
                else ""
            )
            self.model._line(f"  step {done:,} of {total:,} · {loss}")
        elif stage == "evaluating" and total:
            self.model._line(f"  measuring on the held-out texts: {done:,} of {total:,}")
        elif stage in ("loading", "reading", "writing"):
            words = {
                "loading": "loading the model",
                "reading": "reading and tokenizing the corpus",
                "writing": "writing",
            }
            self.model._line(f"  {words[stage]}")

    def close(self) -> None:
        self.model.close()


def _train(project: Any, spec: Any, train: Any, what: str) -> Any:
    from logogram.backends.base import BackendError
    from logogram.runner import default_provider
    from logogram.training import TrainingError

    _quiet_environment()
    printer = _TrainingPrinter()
    try:
        trained = train(
            spec, project, provider=default_provider(printer.model), on_progress=printer
        )
    except (TrainingError, BackendError, ValueError, OSError) as exc:
        printer.close()
        raise _fail(str(exc)) from exc
    except KeyboardInterrupt:
        printer.close()
        typer.echo(f"\nInterrupted. Nothing was written: the {what} isn't saved.", err=True)
        raise typer.Exit(130) from None
    printer.close()
    return trained


@sae_app.command("train")
def sae_train(
    spec_path: Annotated[Path | None, SpecArgument] = None,
    name: Annotated[str | None, typer.Option(help="Its name: it is saved as saes/NAME.")] = None,
    model: Annotated[
        str | None, typer.Option(help="A Hugging Face id, or the name of a local model.")
    ] = None,
    revision: Annotated[
        str | None,
        typer.Option(help="The model's commit, tag or branch, or none (the current main)."),
    ] = None,
    dtype: Annotated[str | None, typer.Option(help="float32, float16 or bfloat16.")] = None,
    device: Annotated[str | None, typer.Option(help="auto, cpu, cuda, cuda:N or mps.")] = None,
    process_weights: Annotated[
        bool | None,
        typer.Option(
            "--process-weights/--no-process-weights",
            help="Load the model with TransformerLens's weight processing, or without.",
        ),
    ] = None,
    corpus: Annotated[str | None, typer.Option(help="The corpus's name, in corpora/.")] = None,
    site: Annotated[
        str | None,
        typer.Option(
            help="SITE:LAYER, such as resid_post:6 (resid_pre, resid_post, attn_out, mlp_out)."
        ),
    ] = None,
    d_sae: Annotated[int | None, typer.Option(help="How many features.")] = None,
    k: Annotated[int | None, typer.Option(help="How many features each token keeps.")] = None,
    steps: Annotated[int | None, typer.Option(help="Steps of the optimizer.")] = None,
    batch_tokens: Annotated[int | None, typer.Option(help="Tokens per step.")] = None,
    lr: Annotated[float | None, typer.Option(help="Adam's learning rate.")] = None,
    betas: Annotated[str | None, typer.Option(help="Adam's betas, such as 0.9,0.999.")] = None,
    eps: Annotated[float | None, typer.Option(help="Adam's epsilon, such as 1e-8.")] = None,
    seed: Annotated[int | None, typer.Option(help="The seed of everything random.")] = None,
    held_out: Annotated[
        float | None, typer.Option(help="The share of texts held out and measured on.")
    ] = None,
    normalize: Annotated[
        str | None,
        typer.Option(
            help="mean_squared_norm (scaled to a mean squared norm of the width) or none."
        ),
    ] = None,
    auxk: Annotated[
        str | None,
        typer.Option(help="The AuxK loss as K,COEFFICIENT,DEAD_AFTER (tokens), or none."),
    ] = None,
    log_every: Annotated[
        int | None, typer.Option(help="Steps per point of the loss curve.")
    ] = None,
    prepend_bos: Annotated[
        bool | None,
        typer.Option("--prepend-bos/--no-prepend-bos", help="Begin each text with BOS, or not."),
    ] = None,
    max_tokens: Annotated[int | None, typer.Option(help="The most tokens read of a text.")] = None,
    model_batch: Annotated[int | None, typer.Option(help="Texts per forward pass.")] = None,
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Train a TopK SAE on one site of one layer, on a corpus of the project, and save it as
    saes/NAME (in SAELens's format, with training.json and metrics.json). The same spec on the
    same machine gives the same weights, bit for bit."""
    from logogram.sae_training import SAETrainingSpec, load_training_spec, train_sae

    options = {
        "name": name,
        "model": model,
        "revision": revision,
        "dtype": dtype,
        "device": device,
        "process_weights": process_weights,
        "corpus": corpus,
        "site": site,
        "d_sae": d_sae,
        "k": k,
        "steps": steps,
        "batch_tokens": batch_tokens,
        "lr": lr,
        "betas": betas,
        "eps": eps,
        "seed": seed,
        "held_out": held_out,
        "normalize": normalize,
        "auxk": auxk,
        "log_every": log_every,
        "prepend_bos": prepend_bos,
        "max_tokens": max_tokens,
        "model_batch": model_batch,
    }

    def build(o: dict[str, Any]) -> SAETrainingSpec:
        where, _, layer = str(o["site"]).partition(":")
        if not layer.isdigit():
            raise ValueError("--site is SITE:LAYER, such as resid_post:6.")
        aux = None
        if str(o["auxk"]).lower() != "none":
            parts = _list_value(o["auxk"], "--auxk")
            if len(parts) != 3:
                raise ValueError("--auxk is K,COEFFICIENT,DEAD_AFTER, or none.")
            aux = {"k": int(parts[0]), "coefficient": parts[1], "dead_after": int(parts[2])}
        return SAETrainingSpec.model_validate(
            {
                "logogram_sae_training": 1,
                "name": o["name"],
                "model": _model_option(
                    o["model"], o["revision"], o["dtype"], o["device"], o["process_weights"]
                ),
                "corpus": {"name": o["corpus"], "sha256": None},
                "tokenization": {"prepend_bos": o["prepend_bos"], "max_tokens": o["max_tokens"]},
                "site": where,
                "layer": int(layer),
                "architecture": {"kind": "topk", "k": o["k"]},
                "d_sae": o["d_sae"],
                "steps": o["steps"],
                "batch_tokens": o["batch_tokens"],
                "lr": o["lr"],
                "betas": _list_value(o["betas"], "--betas"),
                "eps": o["eps"],
                "seed": o["seed"],
                "held_out": o["held_out"],
                "normalize": o["normalize"],
                "auxk": aux,
                "log_every": o["log_every"],
                "model_batch": o["model_batch"],
            }
        )

    project, spec = _training_spec(spec_path, project_dir, options, build, load_training_spec)
    typer.echo(
        f"Training the SAE {spec.name}: {spec.site} of layer {spec.layer} of {spec.model.id}"
    )
    typer.echo(
        f"  {spec.d_sae:,} features, the top {spec.architecture.k} per token · {spec.steps:,} "
        f"steps of {spec.batch_tokens:,} tokens · corpus {spec.corpus.name}"
    )
    trained = _train(project, spec, train_sae, "SAE")
    held = trained.metrics["held_out"]
    typer.echo(f"Saved {trained.path} ({trained.metrics['wall_time_s']} s).")
    explained = held["variance_explained"]
    typer.echo(
        f"  On {held['tokens']:,} held-out tokens: variance explained "
        f"{'—' if explained is None else f'{explained:.1%}'} · {held['l0']:.1f} features per "
        f"token · {held['dead_share']:.1%} of features never fire"
    )
    loss = held.get("loss")
    if loss:
        recovered = loss["recovered"]
        typer.echo(
            f"  Next-token loss: clean {loss['clean']:.3f} · with the SAE {loss['spliced']:.3f} · "
            f"with the site zeroed {loss['zero']:.3f} · loss recovered "
            f"{'—' if recovered is None else f'{recovered:.1%}'}"
        )
    ref = trained.ref().model_dump(mode="json")
    typer.echo(f'  Specs name it "sae": {_json(ref)}')


@sae_app.command("list")
def sae_list(project_dir: Annotated[Path | None, ProjectOption] = None) -> None:
    """List the SAEs trained in the project, with what their training measured."""
    from logogram.sae_training import list_project_saes

    project = _open_project(project_dir)
    saes = list_project_saes(project)
    if not saes:
        typer.echo("No SAE has been trained in this project. Train one: logogram sae train --help")
        return
    for s in saes:
        if s["error"]:
            typer.echo(f"{s['name']}  can't be read: {s['error']}")
            continue
        held = s.get("held_out") or {}
        explained = held.get("variance_explained")
        typer.echo(
            f"{s['name']}  {s['site']} of layer {s['layer']} · {s['d_sae']:,} features, top "
            f"{s['k']} · {(s.get('model') or {}).get('id')} · variance explained "
            f"{'—' if explained is None else f'{explained:.1%}'} · {str(s['sha256'])[:12]}"
        )


@lens_app.command("train")
def lens_train(
    spec_path: Annotated[Path | None, SpecArgument] = None,
    name: Annotated[str | None, typer.Option(help="Its name: it is saved as lenses/NAME.")] = None,
    model: Annotated[
        str | None, typer.Option(help="A Hugging Face id, or the name of a local model.")
    ] = None,
    revision: Annotated[
        str | None,
        typer.Option(help="The model's commit, tag or branch, or none (the current main)."),
    ] = None,
    dtype: Annotated[str | None, typer.Option(help="float32, float16 or bfloat16.")] = None,
    device: Annotated[str | None, typer.Option(help="auto, cpu, cuda, cuda:N or mps.")] = None,
    process_weights: Annotated[
        bool | None,
        typer.Option(
            "--process-weights/--no-process-weights",
            help="Load the model with TransformerLens's weight processing, or without.",
        ),
    ] = None,
    corpus: Annotated[str | None, typer.Option(help="The corpus's name, in corpora/.")] = None,
    layers: Annotated[
        str | None,
        typer.Option(help="The layers that get a translator, such as 0,1,2, or all-but-last."),
    ] = None,
    steps: Annotated[int | None, typer.Option(help="Steps of the optimizer.")] = None,
    batch_tokens: Annotated[int | None, typer.Option(help="Tokens per step.")] = None,
    lr: Annotated[float | None, typer.Option(help="The learning rate.")] = None,
    betas: Annotated[str | None, typer.Option(help="Adam's betas, such as 0.9,0.999.")] = None,
    eps: Annotated[float | None, typer.Option(help="Adam's epsilon, such as 1e-8.")] = None,
    weight_decay: Annotated[
        str | None, typer.Option(help="AdamW's weight decay, such as 0.001, or none.")
    ] = None,
    seed: Annotated[int | None, typer.Option(help="The seed of everything random.")] = None,
    held_out: Annotated[
        float | None, typer.Option(help="The share of texts held out and measured on.")
    ] = None,
    log_every: Annotated[
        int | None, typer.Option(help="Steps per point of the loss curve.")
    ] = None,
    prepend_bos: Annotated[
        bool | None,
        typer.Option("--prepend-bos/--no-prepend-bos", help="Begin each text with BOS, or not."),
    ] = None,
    max_tokens: Annotated[int | None, typer.Option(help="The most tokens read of a text.")] = None,
    model_batch: Annotated[int | None, typer.Option(help="Texts per forward pass.")] = None,
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Train a tuned lens (an affine translator per layer, read through the model's final
    normalization and unembedding) on a corpus of the project, and save it as lenses/NAME. The
    same spec on the same machine gives the same translators, bit for bit."""
    from logogram.lenses import LensTrainingSpec, load_training_spec, train_lens

    options = {
        "name": name,
        "model": model,
        "revision": revision,
        "dtype": dtype,
        "device": device,
        "process_weights": process_weights,
        "corpus": corpus,
        "layers": layers,
        "steps": steps,
        "batch_tokens": batch_tokens,
        "lr": lr,
        "betas": betas,
        "eps": eps,
        "weight_decay": weight_decay,
        "seed": seed,
        "held_out": held_out,
        "log_every": log_every,
        "prepend_bos": prepend_bos,
        "max_tokens": max_tokens,
        "model_batch": model_batch,
    }

    def build(o: dict[str, Any]) -> LensTrainingSpec:
        chosen = (
            None
            if str(o["layers"]).lower() == "all-but-last"
            else _list_value(o["layers"], "--layers", int)
        )
        decay = None if str(o["weight_decay"]).lower() == "none" else float(o["weight_decay"])
        return LensTrainingSpec.model_validate(
            {
                "logogram_lens_training": 1,
                "name": o["name"],
                "model": _model_option(
                    o["model"], o["revision"], o["dtype"], o["device"], o["process_weights"]
                ),
                "corpus": {"name": o["corpus"], "sha256": None},
                "tokenization": {"prepend_bos": o["prepend_bos"], "max_tokens": o["max_tokens"]},
                "layers": chosen,
                "steps": o["steps"],
                "batch_tokens": o["batch_tokens"],
                "lr": o["lr"],
                "betas": _list_value(o["betas"], "--betas"),
                "eps": o["eps"],
                "weight_decay": decay,
                "seed": o["seed"],
                "held_out": o["held_out"],
                "log_every": o["log_every"],
                "model_batch": o["model_batch"],
            }
        )

    project, spec = _training_spec(spec_path, project_dir, options, build, load_training_spec)
    which = "every layer but the last" if spec.layers is None else f"layers {spec.layers}"
    typer.echo(f"Training the lens {spec.name} on {spec.model.id}: {which}")
    typer.echo(
        f"  {spec.steps:,} steps of {spec.batch_tokens:,} tokens · corpus {spec.corpus.name}"
    )
    trained = _train(project, spec, train_lens, "lens")
    held = trained.metrics["held_out"]
    typer.echo(f"Saved {trained.path} ({trained.metrics['wall_time_s']} s).")
    typer.echo(
        f"  KL divergence from the model's prediction on {held['tokens']:,} held-out tokens, "
        "logit lens → tuned lens:"
    )
    for row in held["layers"]:
        tuned = row["tuned_lens"]
        after = "not trained" if tuned is None else f"{tuned:.4f}"
        typer.echo(f"    layer {row['layer']:>3}  {row['logit_lens']:.4f} → {after}")
    ref = trained.ref().model_dump(mode="json")
    typer.echo(
        f'  Specs read it with "predictions": {{"method": "tuned_lens", "lens": {_json(ref)}, ...}}'
    )


@lens_app.command("list")
def lens_list(project_dir: Annotated[Path | None, ProjectOption] = None) -> None:
    """List the tuned lenses trained in the project, with what their training measured."""
    from logogram.lenses import list_lenses

    project = _open_project(project_dir)
    found = list_lenses(project)
    if not found:
        typer.echo(
            "No lens has been trained in this project. Train one: logogram lens train --help"
        )
        return
    for x in found:
        if x["error"]:
            typer.echo(f"{x['name']}  can't be read: {x['error']}")
            continue
        # The held-out KL divergence over the layers it trained, through each lens.
        rows = [
            row
            for row in (x.get("held_out") or {}).get("layers") or []
            if isinstance(row, dict) and isinstance(row.get("tuned_lens"), int | float)
        ]
        kl = (
            f"held-out KL {sum(r['logit_lens'] for r in rows) / len(rows):.4f} with the logit "
            f"lens, {sum(r['tuned_lens'] for r in rows) / len(rows):.4f} with this one · "
            if rows
            else ""
        )
        typer.echo(
            f"{x['name']}  layers {', '.join(map(str, x['layers'] or []))} · "
            f"{(x.get('model') or {}).get('id')} · {kl}{str(x['sha256'])[:12]}"
        )


def _json(value: Any) -> str:
    import json

    return json.dumps(value)


@app.command("pipeline")
def pipeline_run(
    spec_path: Annotated[Path, typer.Argument(help="An activation patching or ablation spec.")],
    devices: Annotated[
        str,
        typer.Option(
            help="Comma-separated stages in layer order, such as cpu,cpu or cuda:0,cuda:1."
        ),
    ],
    project_dir: Annotated[Path | None, ProjectOption] = None,
    microbatch_size: Annotated[
        int | None,
        typer.Option(
            min=1,
            max=4096,
            help="Rows per slice for overlapping stages. Omit to preserve the saved schedule.",
        ),
    ] = None,
) -> None:
    """Execute a raw model across local layer workers."""
    from logogram.api import distributed_run
    from logogram.spec import Spec

    project = _open_project(project_dir, spec_path.parent)
    try:
        spec = Spec.from_path(project.readable(spec_path.absolute()))
        result = distributed_run(
            spec,
            project,
            devices=[s.strip() for s in devices.split(",")],
            microbatch_size=microbatch_size,
        )
        _print_summary(result.summary or {}, 10)
        typer.echo(f"Saved {result.id}")
    except (RuntimeError, ValueError, OSError, EOFError) as exc:
        raise _fail(str(exc)) from exc


@app.command("cross-layer")
def cross_layer(
    spec_path: Annotated[
        Path, typer.Argument(help="A spec with pinned model weights and a pinned prompt file.")
    ],
    output: Annotated[Path, typer.Option(help="A new graph JSON file containing prompt text.")],
    device: Annotated[
        str, typer.Option(help="Fit and trace on cpu or an indexed CUDA device such as cuda:0.")
    ] = "cpu",
    prompt: Annotated[int, typer.Option(min=0, help="The prompt to hold out, counted from 0.")] = 0,
    features: Annotated[int, typer.Option(help="Dictionary width per layer.")] = 32,
    active: Annotated[int, typer.Option(help="Maximum active features per token and layer.")] = 1,
    steps: Annotated[int, typer.Option(help="Joint optimizer updates.")] = 100,
    seed: Annotated[int, typer.Option(help="Initialization and sampling seed.")] = 42,
    fit_pairs: Annotated[
        int, typer.Option(help="Maximum other clean prompts used to fit the dictionary.")
    ] = 31,
    weights: Annotated[
        Path | None, typer.Option(help="Replay a matching safetensors checkpoint.")
    ] = None,
    save_weights: Annotated[
        Path | None, typer.Option(help="Write a new safetensors checkpoint.")
    ] = None,
    project_dir: Annotated[Path | None, ProjectOption] = None,
) -> None:
    """Trace a local cross-layer graph and check the strongest direct decoder contribution."""
    import json

    from logogram.api import cross_layer_graph
    from logogram.fileio import atomic_output
    from logogram.spec import Spec

    project = _open_project(project_dir, spec_path.parent)
    try:
        if output.exists() or output == save_weights:
            raise ValueError("Choose different new output files.")
        spec = Spec.from_path(project.readable(spec_path.absolute()))
        data = cross_layer_graph(
            spec,
            project,
            prompt=prompt,
            device=device,
            features=features,
            active=active,
            steps=steps,
            seed=seed,
            fit_pairs=fit_pairs,
            weights=weights,
            save_weights=save_weights,
        )
        with atomic_output(output, replace=False) as stream:
            stream.write(json.dumps(data, allow_nan=False).encode())
        typer.echo(
            f"Saved {len(data['nodes'])} nodes and {len(data['links'])} links. Open the JSON in Evidence, Graphs."
        )
    except (RuntimeError, ValueError, OSError) as exc:
        raise _fail(str(exc)) from exc


def main() -> None:
    _quiet_environment()
    app()


if __name__ == "__main__":
    main()
