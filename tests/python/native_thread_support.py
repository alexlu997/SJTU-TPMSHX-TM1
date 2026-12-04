"""Verify Python thread execution during a native extension call."""
import dis
import sys
from threading import Lock, Thread, get_ident
import time

import pytest


def _call_native(function, args):
    return function(*args)


def _native_call_on_stack(frame, call_offset):
    while frame is not None:
        if frame.f_code is _call_native.__code__ and frame.f_lasti == call_offset:
            return True
        frame = frame.f_back
    return False


def with_python_thread(exercise, *, attempts=100):
    """Run the native call until another Python thread observes its frame."""
    caller = get_ident()
    call_offset = next(instruction.offset for instruction in dis.get_instructions(_call_native)
                       if instruction.opname == 'CALL_FUNCTION_EX')
    step, sampled = Lock(), Lock()
    step.acquire()
    sampled.acquire()
    in_call = observed = finished = False

    def observe():
        nonlocal observed
        sampled.release()
        while True:
            step.acquire()
            if finished:
                return
            while True:
                frame = sys._current_frames()[caller]
                # Count only the native call itself. Python callbacks have another top frame.
                if frame.f_code is _call_native.__code__ and frame.f_lasti == call_offset:
                    observed = True
                    break
                if not in_call or not _native_call_on_stack(frame.f_back, call_offset):
                    break
                time.sleep(0)
            sampled.release()

    def call(function, *args):
        nonlocal in_call
        in_call = True
        step.release()
        try:
            return _call_native(function, args)
        finally:
            in_call = False
            assert sampled.acquire(timeout=5), 'The observer did not sample the native call'

    thread = Thread(target=observe)
    thread.start()
    previous = sys.getswitchinterval()
    try:
        assert sampled.acquire(timeout=5), 'The observer did not start'
        sys.setswitchinterval(10.)
        for _ in range(attempts):
            value = exercise(call)
            if observed:
                return value
        pytest.fail('The observer did not run Python inside the native call')
    finally:
        sys.setswitchinterval(previous)
        finished = True
        try:
            step.release()
        except RuntimeError:
            pass
        thread.join()
