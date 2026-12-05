"""Start the TM1 desktop GUI or a command-line mode (see USAGE).

Each mode imports its modules after dispatch. The GUI imports Qt, VTK and
Matplotlib. A BO study loads Torch in the optimize CLI or in a worker job child.
Spawned processes import this file as ``__mp_main__``. The main guard prevents
them from starting the selected mode again.
"""
import multiprocessing
import sys

STAGES = ('prepare', 'solve', 'postprocess', 'run', 'resume')
MODES = ('gui', 'worker', 'mcp', *STAGES, 'summary', 'design', 'optimize')
# A constant, not the docstring: "python -OO" removes docstrings.
USAGE = """Start TM1: the desktop GUI (default) or one command-line mode.

Usage from the repository root:

    python main.py [gui] [GUI options]
    python main.py worker --job-store DIR [--native-library PATH] [--native-table-directory DIR] [--example-records DIR]
    python main.py mcp [--help]
    python main.py {prepare,solve,postprocess,run,resume} ...
    python main.py summary CONFIG [--dry-run] [--json]
    python main.py design ...
    python main.py optimize INPUT OUTPUT_DIR ...

Use MODE --help for the arguments of a mode."""


def _mcp(args):
    import argparse
    import os
    from pathlib import Path

    stages = ('geometry', 'preparation', 'solver', 'result')
    parser = argparse.ArgumentParser(prog='main.py mcp', allow_abbrev=False, add_help=False,
                                     exit_on_error=False, description='Serve the two TM1 read-only model tools over stdio.')
    parser.add_argument('--help', action='store_true', help='show these options and exit')
    for stage in stages:
        parser.add_argument(f'--{stage}-extension', metavar='ABS', type=Path)
    parser.add_argument('--native-table-directory', metavar='ABS', type=Path)
    if args == ['--help']:
        parser.print_help()
        return 0
    try:
        options, extra = parser.parse_known_args(args)
        images = {stage: getattr(options, f'{stage}_extension') for stage in stages}
        paths = (*images.values(), options.native_table_directory)
        if extra or options.help or any(path is not None and not path.is_absolute() for path in paths):
            raise ValueError
    except (argparse.ArgumentError, ValueError):
        print('Invalid MCP host option. Use main.py mcp --help for absolute path options.', file=sys.stderr)
        return 2

    install = 'Start MCP from a TM1 source checkout with engineering/requirements/agent.txt installed.'
    if getattr(sys, 'frozen', False):
        print(install, file=sys.stderr)
        return 2
    root = Path(__file__).resolve().parent
    cache = root / '.cache/agent-mcp'
    for name in tuple(os.environ):
        if name.upper().startswith(('TPMSHX_', 'OTEL_')):
            del os.environ[name]
    os.environ.update(OTEL_SDK_DISABLED='true', OTEL_TRACES_EXPORTER='none', OTEL_METRICS_EXPORTER='none',
                      OTEL_LOGS_EXPORTER='none', XDG_CACHE_HOME=str(cache / 'xdg'), MPLCONFIGDIR=str(cache / 'mpl'))
    try:
        from tm1.applications.mcp_server import run
    except ImportError:
        print(install, file=sys.stderr)
        return 2
    return run(root, images, options.native_table_directory)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] in (['-h'], ['--help']):
        print(USAGE)
        return 0
    if not args or args[0].startswith('-'):
        args.insert(0, 'gui')
    mode = args.pop(0)
    if mode == 'worker':
        from tm1.applications.worker.stdio import main as run_worker
        return run_worker(args)
    if mode == 'mcp':
        return _mcp(args)
    if mode != 'gui':
        # Help, results and errors can contain Chinese text. On Windows, a pipe or a
        # file uses the legacy code page (for example cp1252), which cannot encode it.
        # A closed stream is None, and a text buffer such as StringIO takes Unicode.
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, 'reconfigure'):
                stream.reconfigure(encoding='utf-8')
    if mode in STAGES:
        from tm1.applications.cli.stages import main as run_stage
        return run_stage([mode, *args])
    if mode == 'summary':
        from tm1.applications.cli.main import main as run_summary
        return run_summary(args)
    if mode == 'design':
        from tm1.applications.cli.design import main as run_design
        return run_design(args)
    if mode == 'optimize':
        from tm1.applications.cli.optimize import run as run_optimization
        return run_optimization(args)
    if mode == 'gui':
        from tm1.applications.gui.main import main as run_gui
        return run_gui(args)
    print(f"main.py: unknown mode '{mode}'; use one of: {', '.join(MODES)}", file=sys.stderr)
    return 2


if __name__ == '__main__':
    # A frozen application starts its spawned children through this call.
    multiprocessing.freeze_support()
    raise SystemExit(main())
