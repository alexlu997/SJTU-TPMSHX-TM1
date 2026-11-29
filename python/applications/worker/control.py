"""Own the client channel. Run native queries in arrival order on one thread."""
import json
from pathlib import Path
from queue import Queue
from threading import Thread
import traceback

from tm1._version import __version__
from tm1.applications.protocol import VERSION
from tm1.applications.protocol.catalog import Catalog
from tm1.applications.protocol.envelope import request
from tm1.applications.protocol.framing import ProtocolError, encode, error_reply, read_frames


def hello(catalog, args, client, protocols):
    from tm1.cpp_interface import _native_geometry
    from tm1.cpp_interface.quick_design import QuickSolver
    from tm1.cpp_interface.stage_libraries import preparation_library, result_library
    from tm1.run_control.module_ports import RunControl, resolve_control

    geometry = _native_geometry._library()
    solver_path = resolve_control(RunControl(native_library=args.native_library,
                                             native_table_directory=args.native_table_directory)).native_library
    images = [('geometry', geometry.path, geometry.library.tpmshx_geometry_abi_version_v1()),
              ('solver', solver_path, QuickSolver(solver_path).abi)]
    for stage in (preparation_library, result_library):
        bound = stage.get()  # Checks the selected image against the required ABI.
        images.append((stage.name, bound.path, stage.version))
    libraries = []
    for name, path, abi in images:
        record = Path(path).with_name('build.json' if name == 'solver' else name + '-build.json')
        revision = None
        if record.is_file():
            published = json.loads(record.read_text(encoding='utf-8'))
            if Path(published['target_library']).resolve() == Path(path).resolve():
                revision = published['source_commit']
        libraries.append(dict(name=name, abi_version=abi, source_commit=revision))
    return dict(protocol=VERSION, package_version=__version__, operations=catalog.operations,
                routes=catalog.routes, native_libraries=libraries)


def _read(reader, catalog, events):
    # The reader owns its descriptor. A Windows CRT close waits for a blocked read.
    status, final_frame = 1, None
    try:
        with reader:
            for message in read_frames(reader):
                identifier, method, params = request(message)
                try:
                    if method not in catalog.operations and method != 'sys.shutdown':
                        raise ProtocolError(-32601, 'protocol.invalid_arguments', 'Unknown method', path='method')
                    catalog.validate(method, 'params', params)
                except ProtocolError as exc:
                    events.put(('reply', encode(exc.reply(identifier))))
                    continue
                if method == 'sys.shutdown':
                    final_frame = encode(dict(jsonrpc='2.0', id=identifier, result={}))
                    break
                if method == 'protocol.hello' and VERSION not in params['protocols']:
                    error = ProtocolError(-32000, 'protocol.version_unsupported', 'No common protocol version')
                    status, final_frame = 2, encode(error.reply(identifier))
                    return
                events.put(('request', (identifier, method, params)))
        status = 0
    except ProtocolError as exc:
        status, final_frame = 2, encode(exc.reply(None))
    except OSError:
        status = 0
    finally:
        events.put(('eof', (status, final_frame)))


def _exception_reply(identifier, exc):
    if isinstance(exc, ProtocolError):
        return exc.reply(identifier)
    diagnostic = getattr(exc, 'diagnostic', None)
    if diagnostic is not None:
        return error_reply(identifier, -32000, diagnostic)
    traceback.print_exception(exc)
    return ProtocolError(-32603, 'internal.error', str(exc), exception=type(exc).__name__,
                         notes=getattr(exc, '__notes__', [])).reply(identifier)


def _queries(catalog, args, queries, events):
    from .query import warm_geometry
    while item := queries.get():
        identifier, method, params = item
        try:
            handler = catalog.handler(method)
            result = handler(catalog, args, **params) if method == 'protocol.hello' else handler(**params)
            message = dict(jsonrpc='2.0', id=identifier, result=result)
        except Exception as exc:
            message = _exception_reply(identifier, exc)
        try:
            frame = encode(message)
        except (TypeError, ValueError) as exc:
            # A handler can return an invalid value or an oversized result or diagnostic.
            frame = encode(ProtocolError(-32603, 'internal.error', str(exc),
                                         exception=type(exc).__name__, notes=[]).reply(identifier))
        events.put(('reply', frame))
        if method == 'protocol.hello':
            try:
                warm_geometry()
            except Exception:
                traceback.print_exc()


def _write(writer, data):
    remaining = memoryview(data)
    while remaining:
        remaining = remaining[writer.write(remaining):]


def serve(reader, writer, args):
    catalog = Catalog()
    events, queries = Queue(), Queue()
    Thread(target=_read, args=(reader, catalog, events), name='client-reader', daemon=True).start()
    Thread(target=_queries, args=(catalog, args, queries, events), name='query', daemon=True).start()
    try:
        while True:
            kind, value = events.get()
            if kind == 'eof':
                status, final_frame = value
                if final_frame is not None:
                    _write(writer, final_frame)
                return status
            if kind == 'reply':
                _write(writer, value)
            else:
                queries.put(value)
    except OSError:
        return 0
    finally:
        queries.put(None)
