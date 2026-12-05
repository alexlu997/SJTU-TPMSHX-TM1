"""Load the local Draft 2020-12 schemas and resolve operation handlers on demand."""
from importlib import import_module
from importlib.resources import files
import json
from math import isfinite

from jsonschema import Draft202012Validator, validators
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from tm1.data_types.solver_fields import FULL_SOLVER_FIELDS

from .framing import ProtocolError

HANDLER_PACKAGES = tuple('tm1.' + name + '.' for name in (
    'applications.execution', 'applications.design', 'applications.optimization',
    'applications.worker', 'preprocess', 'physical_models'))


def _finite_number(checker, value):
    if not Draft202012Validator.TYPE_CHECKER.is_type(value, 'number'):
        return False
    try:
        return isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


# JSON Schema accepts 2.0 as an integer. The worker requires a Python int.
Validator = validators.extend(Draft202012Validator, type_checker=Draft202012Validator.TYPE_CHECKER.redefine(
    'integer', lambda checker, value: isinstance(value, int) and not isinstance(value, bool)))
# A directly called tool must reject nonfinite values before it writes a worker frame.
_ToolValidator = validators.extend(Validator, type_checker=Validator.TYPE_CHECKER.redefine('number', _finite_number))


def validate_value(validator, part, value):
    error = next(validator.iter_errors(value), None)
    if error is not None:
        path = '.'.join(map(str, (part, *error.absolute_path)))
        # A validation message can contain the complete input (up to 16 MiB).
        raise ProtocolError(-32602, 'protocol.invalid_arguments', f'{path}: failed {error.validator}', path=path)


class Catalog:
    def __init__(self):
        root = files(__package__).joinpath('schemas', 'v1')
        resources = []
        self.schemas = {}
        self.validators = {}
        self.handlers = {}
        self._loaded = {}
        self.operations = []
        self.routes = []
        for folder in sorted(root.iterdir(), key=lambda p: p.name):
            for file in sorted(folder.iterdir(), key=lambda p: p.name):
                schema = json.loads(file.read_text(encoding='utf-8'))
                resources.append((schema['$id'], Resource.from_contents(schema)))
                name = file.name.removesuffix('.json')
                self.schemas[name] = schema
                if handler := schema.get('x-tm1-handler'):
                    if not handler.startswith(HANDLER_PACKAGES):
                        raise ValueError(f'Invalid handler for {name}: {handler}')
                    self.handlers[name] = handler
                    if folder.name == 'public':
                        self.operations.append(name)
                    elif folder.name == 'routes':
                        self.routes.append(name)
        field_names = DRAFT202012.create_resource({'type': 'string', 'enum': list(FULL_SOLVER_FIELDS)})
        self.registry = Registry().with_resources(resources).with_resource('tm1:result/1/full_field_name', field_names)
        for identifier, resource in resources:
            validator_type = _ToolValidator if resource.contents.get('x-tm1-tool') else Validator
            validator = validator_type(resource.contents, registry=self.registry)
            name = identifier.rsplit('/', 1)[1]
            for part in resource.contents['$defs']:
                self.validators[name, part] = validator.evolve(schema={'$ref': identifier + '#/$defs/' + part})

    def validate(self, name, part, value):
        validate_value(self.validators[name, part], part, value)

    def handler(self, name):
        if name not in self._loaded:
            module, function = self.handlers[name].rsplit('.', 1)
            self._loaded[name] = getattr(import_module(module), function)
        return self._loaded[name]
