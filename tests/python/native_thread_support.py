"""Verify Python thread execution during a native extension call."""
import dis
import sys
from threading import Event, Thread, get_ident

import pytest


def _call_native(function, args):
    return function(*args)


def with_python_thread(exercise, *, attempts=100):
    """Run the native call until another Python thread observes its frame."""
    caller = get_ident()
    call_offset = next(instruction.offset for instruction in dis.get_instructions(_call_native)
                       if instruction.opname == 'CALL_FUNCTION_EX')
    step, sampled, observed, finished = Event(), Event(), Event(), Event()

    def observe():
        sampled.set()
        while True:
            step.wait()
            step.clear()
            if finished.is_set():
                return
            frame = sys._current_frames()[caller]
            # Count only the native call itself. Python callbacks have another top frame.
            if frame.f_code is _call_native.__code__ and frame.f_lasti == call_offset:
                observed.set()
            sampled.set()

    def call(function, *args):
        sampled.clear()
        step.set()
        try:
            return _call_native(function, args)
        finally:
            assert sampled.wait(5), 'The observer did not sample the native call'

    thread = Thread(target=observe)
    thread.start()
    previous = sys.getswitchinterval()
    try:
        assert sampled.wait(5), 'The observer did not start'
        sys.setswitchinterval(10.)
        for _ in range(attempts):
            value = exercise(call)
            if observed.is_set():
                return value
        pytest.fail('The observer did not run Python inside the native call')
    finally:
        sys.setswitchinterval(previous)
        finished.set()
        step.set()
        thread.join()
