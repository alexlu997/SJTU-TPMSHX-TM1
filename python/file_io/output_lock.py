"""Lock a new run or an existing plain CLI output during publication."""
from contextlib import contextmanager, ExitStack
import errno
import os
from pathlib import Path


class LockBusy(BlockingIOError):
    """Another process holds the file lock."""


class OutputDirectoryBusy(FileExistsError):
    """A writer already owns or has published this new output directory."""


class SavedRunDirectory(ValueError):
    """A CLI output belongs to a saved run."""


@contextmanager
def hold_lock(path):
    """Hold a non-blocking exclusive lock on byte zero until the file closes."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0), 0o600)
    with os.fdopen(fd, 'r+b', buffering=0) as stream:
        try:
            if os.fstat(fd).st_size == 0:
                stream.write(b'\0')
            stream.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            raise LockBusy(str(path)) from error
        try:
            yield
        finally:
            if os.name == 'nt':
                stream.seek(0)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


def check_saved_run(directory):
    directory = Path(directory).resolve()
    for ancestor in (directory, *directory.parents):
        for name in ('run.json', 'checkpoint.h5'):
            marker = ancestor / name
            if marker.exists() or marker.is_symlink():
                raise SavedRunDirectory(f'output belongs to a saved run; use a new directory: {ancestor}')


@contextmanager
def hold_output_dir(directory, *, new=False, cli=False):
    directory = Path(directory)
    lock = directory / '.tm1-writer.lock'
    with ExitStack() as stack:
        try:
            stack.enter_context(hold_lock(lock))
        except LockBusy as error:
            raise OutputDirectoryBusy(f'output directory is in use: {directory}') from error
        if cli:
            check_saved_run(directory)
        if new and any(entry != lock for entry in directory.iterdir()):
            raise OutputDirectoryBusy(f'output directory is in use: {directory}')
        yield
