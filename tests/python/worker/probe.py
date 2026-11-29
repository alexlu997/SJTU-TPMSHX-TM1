"""Run descriptor probes inside the test worker and its test child."""
import os
import subprocess
import sys


def win_handles():
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    for name, inputs, output in (
        ('GetStdHandle', [wintypes.DWORD], wintypes.HANDLE),
        ('GetCurrentProcess', [], wintypes.HANDLE),
        ('OpenProcess', [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
        ('DuplicateHandle', [wintypes.HANDLE, wintypes.HANDLE, wintypes.HANDLE,
                             ctypes.POINTER(wintypes.HANDLE), wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.BOOL),
        ('GetHandleInformation', [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL),
        ('CloseHandle', [wintypes.HANDLE], wintypes.BOOL),
        ('WriteFile', [wintypes.HANDLE, wintypes.LPCVOID, wintypes.DWORD,
                       ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID], wintypes.BOOL),
    ):
        func = getattr(kernel, name)
        func.argtypes, func.restype = inputs, output
    return kernel


def check_child(parent, handles):
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        api = win_handles()
        owner = api.OpenProcess(0x40, False, parent)  # PROCESS_DUP_HANDLE
        assert owner
        compare = ctypes.WinDLL('kernelbase', use_last_error=True).CompareObjectHandles
        compare.argtypes, compare.restype = (wintypes.HANDLE, wintypes.HANDLE), wintypes.BOOL
        for h in handles:
            if not api.GetHandleInformation(h, ctypes.byref(wintypes.DWORD())):
                assert ctypes.get_last_error() == 6  # ERROR_INVALID_HANDLE
                continue
            imported = wintypes.HANDLE()
            assert api.DuplicateHandle(owner, h, api.GetCurrentProcess(), ctypes.byref(imported), 0, False, 2)
            # A child can reuse a numeric handle for an unrelated object.
            assert not compare(h, imported)
            api.CloseHandle(imported)
        api.CloseHandle(owner)
    else:
        for fd in handles:
            try:
                stat = os.fstat(fd)
            except OSError:
                continue
            assert (stat.st_dev, stat.st_ino) not in [tuple(map(int, item.split(':')))
                                                     for item in os.environ['TM1_TEST_PIPE_IDS'].split(',')]


def main():
    from unittest.mock import patch
    from tm1.applications.worker import query, stdio
    from tm1.applications.worker.stdio import private_pipes
    from tm1.applications.worker.query import geometry
    handles = []
    def reserve(log):
        streams = private_pipes(log)
        fds = [file.fileno() for file in streams]
        assert not any(os.get_inheritable(fd) for fd in fds)
        if os.name == 'nt':
            import msvcrt
            handles.extend(msvcrt.get_osfhandle(fd) for fd in fds)
        else:
            handles.extend(fds)
            os.environ['TM1_TEST_PIPE_IDS'] = ','.join(f'{os.fstat(fd).st_dev}:{os.fstat(fd).st_ino}' for fd in fds)
        return streams

    def noisy(**params):
        for fd in (1, 2):
            os.write(fd, f'fd-{fd}\n'.encode())
        if os.name == 'nt':
            import ctypes
            from ctypes import wintypes
            api = win_handles()
            for key in (-11, -12):
                written = wintypes.DWORD()
                text = f'handle-{key}\n'.encode()
                assert api.WriteFile(api.GetStdHandle(key), text, len(text), ctypes.byref(written), None)
                assert written.value == len(text)
        subprocess.run([sys.executable, '-m', __spec__.name, 'inspect', str(os.getpid()), *map(str, handles)],
                       close_fds=False, check=True)
        return geometry(**params)

    with patch.object(stdio, 'private_pipes', reserve), patch.object(query, 'geometry', noisy):
        import main as entry
        return entry.main(['worker', *sys.argv[1:]])


def close_window(store):
    """Close the last visible window in its own application event loop."""
    import faulthandler
    from pathlib import Path
    from unittest.mock import patch
    from PySide6.QtCore import QProcess
    from PySide6.QtWidgets import QApplication
    from tm1.applications.gui.controllers import main_thread_gc, user_storage
    from tm1.applications.gui.controllers.session_manager import SessionManager
    from tm1.applications.gui.ui.main_window import Main_Menu

    app = QApplication([])
    main_thread_gc.install(app)
    init = SessionManager.__init__
    with (patch.object(SessionManager, '__init__', lambda manager, parent=None: init(manager, Path(store), parent)),
          patch.object(user_storage, '_appearance_dir', return_value=Path(store))):
        window = Main_Menu()
        outcomes = []
        window.worker_link.process.finished.connect(lambda code, state: outcomes.append((code, state)))

        def close():
            faulthandler.dump_traceback_later(30, exit=True)
            window.close()

        window.show()
        window.compute_tpms(on_ready=close)
        try:
            assert app.exec() == 0
        finally:
            faulthandler.cancel_dump_traceback_later()
        assert outcomes == [(0, QProcess.ExitStatus.NormalExit)]


if __name__ == '__main__':
    if sys.argv[1] == 'inspect':
        check_child(int(sys.argv[2]), list(map(int, sys.argv[3:])))
    elif sys.argv[1] == 'close-window':
        close_window(sys.argv[2])
    else:
        raise SystemExit(main())
