"""Select and bind the remaining C entries inside the preparation extension image."""
import ctypes as ct
import threading

from . import extensions


class StageLibrary:
    def __init__(self, name, version, error):
        self.name, self.version, self.error = name, version, error
        self.variable = f'TPMSHX_{name.upper()}_EXTENSION'
        self._lock = threading.Lock()
        self._bound = None

    def path(self):
        selected = extensions._path(self.name, None)
        if not selected.is_file():
            raise FileNotFoundError(f'prebuilt native {self.name} extension is missing: {selected}')
        return str(selected)

    def open(self, path):
        loaded = extensions.load(self.name, path)
        owner = BoundLibrary(self, loaded)
        abi = owner.bind(f'tpmshx_{self.name}_abi_version_v1', [], ct.c_uint32)()
        if abi != self.version:
            raise self.error(f'unsupported native {self.name} ABI {abi} in {loaded.path}; expected {self.version}')
        return owner

    def load(self, path):
        # Always verify file identity and digest through the shared extension loader first.
        loaded = extensions.load(self.name, path)
        with self._lock:
            if self._bound is not None and self._bound.loaded is loaded:
                return self._bound
        owner = self.open(path)
        with self._lock:
            if self._bound is not None and self._bound.loaded is owner.loaded:
                return self._bound
            self._bound = owner
            return owner

    def get(self):
        return self.load(self.path())


class BoundLibrary:
    def __init__(self, stage, loaded):
        self.stage = stage
        self.loaded = loaded
        self.path = str(loaded.path)
        self.functions = {}
        cdll = getattr(loaded, 'cdll', None)
        if cdll is None:
            raise OSError(f'native {stage.name} extension {self.path} has no C entry handle')
        self.library = cdll

    def bind(self, name, arguments, result=ct.c_int):
        key = name, tuple(arguments), result
        if key not in self.functions:
            try:
                # Indexing gives each signature its own ctypes function.
                function = self.library[name]
            except AttributeError as error:
                raise self.stage.error(f'prebuilt native {self.stage.name} extension {self.path} lacks {name}') from error
            function.argtypes, function.restype = arguments, result
            self.functions[key] = function
        return self.functions[key]


preparation_library = StageLibrary('preparation', 5, ValueError)
