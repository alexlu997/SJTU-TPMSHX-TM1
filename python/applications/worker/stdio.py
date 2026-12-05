"""Reserve the binary frame pipes before loading the application."""
import argparse
import os
from pathlib import Path
import signal
import sys


def private_pipes(log):
    reader, writer = os.dup(0), os.dup(1)
    for fd in (reader, writer):
        os.set_inheritable(fd, False)
    if os.name == 'nt':
        import msvcrt
        for fd in (reader, writer):
            msvcrt.setmode(fd, os.O_BINARY)
    with open(os.devnull, 'rb') as source, log.open('ab') as output:
        os.dup2(source.fileno(), 0)
        os.dup2(output.fileno(), 1)
        os.dup2(output.fileno(), 2)
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        set_handle = ctypes.WinDLL('kernel32', use_last_error=True).SetStdHandle
        set_handle.argtypes = (wintypes.DWORD, wintypes.HANDLE)
        set_handle.restype = wintypes.BOOL
        for fd, kind in enumerate((-10, -11, -12)):
            if not set_handle(kind, msvcrt.get_osfhandle(fd)):
                raise ctypes.WinError(ctypes.get_last_error())
    sys.stdout = open(1, 'w', encoding='utf-8', buffering=1, closefd=False)
    sys.stderr = open(2, 'w', encoding='utf-8', buffering=1, closefd=False)
    return os.fdopen(reader, 'rb', buffering=0), os.fdopen(writer, 'wb', buffering=0)


def join_job_object():
    """Assign this job child to the Job Object of its worker, then close the inherited handle (Windows).

    This is the first step of the child, before it starts a process. A failure ends the child before
    child.ready, and the worker records worker.child_not_started.
    """
    import ctypes
    from ctypes import wintypes
    handle = int(os.environ.pop('TM1_JOB_OBJECT'))
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    api.AssignProcessToJobObject.restype = wintypes.BOOL
    api.GetCurrentProcess.restype = wintypes.HANDLE
    api.CloseHandle.argtypes = (wintypes.HANDLE,)
    try:
        if not api.AssignProcessToJobObject(handle, api.GetCurrentProcess()):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        api.CloseHandle(handle)


def main(argv):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parser = argparse.ArgumentParser(description='Start the TM1 worker.')
    entry = parser.add_mutually_exclusive_group(required=True)
    entry.add_argument('--job-store', type=Path)
    entry.add_argument('--job-child', type=Path)
    parser.add_argument('--example-records', type=Path, metavar='DIR',
                        help='read the fixed publication from DIR/manifest.json')
    parser.add_argument('--native-library')
    parser.add_argument('--native-table-directory')
    args = parser.parse_args(argv)
    if args.job_child is not None:
        if os.name == 'nt':
            join_job_object()
        reader, writer = private_pipes(args.job_child / 'child.log')
        from .job_child import run
        with writer:
            return run(reader, writer, args.job_child)
    args.job_store.mkdir(parents=True, exist_ok=True)
    reader, writer = private_pipes(args.job_store / 'worker.log')
    from .control import serve
    with writer:
        return serve(reader, writer, args)
