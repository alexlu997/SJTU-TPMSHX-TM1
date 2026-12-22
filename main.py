import multiprocessing
from pathlib import Path
import sys

_SRC = str(Path(__file__).resolve().parent / 'src')
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

STAGES = ('prepare', 'solve', 'postprocess', 'run', 'resume')
MODES = ('gui', 'worker', *STAGES, 'summary', 'design', 'optimize')
USAGE = """Start TM1: the desktop GUI (default) or one command-line mode.

Usage from the repository root:

    python main.py [gui] [GUI options]
    python main.py worker --job-store DIR [--native-library PATH] [--native-table-directory DIR]
    python main.py {prepare,solve,postprocess,run,resume} ...
    python main.py summary CONFIG [--dry-run] [--json]
    python main.py design ...
    python main.py optimize INPUT OUTPUT_DIR ...

Use MODE --help for the arguments of a mode."""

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
    if mode != 'gui':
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
    multiprocessing.freeze_support()
    raise SystemExit(main())
