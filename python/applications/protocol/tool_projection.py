"""Project the live operations in the host scope into public tool schemas."""
from dataclasses import dataclass

from .catalog import Catalog, Validator, validate_value


@dataclass
class ToolScope:
    visible: tuple[str, ...]
    hidden: dict


def _public_schema(node, resolver):
    if isinstance(node, list):
        return [_public_schema(item, resolver) for item in node]
    if not isinstance(node, dict):
        return node
    schema = {key: _public_schema(value, resolver) for key, value in node.items()
              if key not in ('$id', '$ref', '$defs', '$schema') and not key.startswith('x-')}
    if unit := node.get('x-unit'):
        schema['description'] = f"{schema.get('description', '')} [{unit}]".strip()
    elif unit_field := node.get('x-unit-from'):
        schema['description'] = f"{schema.get('description', '')} Use the {unit_field} field in this row.".strip()
    if '$ref' in node:
        resolved = resolver.lookup(node['$ref'])
        target = _public_schema(resolved.contents, resolved.resolver)
        if not schema:
            return target
        schema.setdefault('allOf', []).append(target)
    return schema


@dataclass
class ProjectedTool:
    method: str
    description: str
    read_only: bool
    input_schema: dict
    output_schema: dict
    _hidden: dict
    _validator: Validator
    _catalog: Catalog

    def parameters(self, arguments):
        """Check the visible input before adding the trusted host settings."""
        validate_value(self._validator, 'params', arguments)
        params = {**arguments, **self._hidden}
        self._catalog.validate(self.method, 'params', params)
        return params

    async def call(self, arguments, worker_call):
        result = await worker_call(self.method, self.parameters(arguments))
        self._catalog.validate(self.method, 'result', result)
        return result


def project_tools(catalog, operations, scope):
    """Index declared tools by public name in discovery order."""
    tools = {}
    names = set()
    for method in catalog.operations:
        owner = catalog.schemas[method]
        if not (name := owner.get('x-tm1-tool')):
            continue
        if name in names:
            raise ValueError(f'Duplicate public tool name: {name}')
        names.add(name)
        if method not in operations or method not in scope:
            continue
        selected = scope[method]
        resolver = catalog.registry.resolver(owner['$id'])
        params = _public_schema(owner['$defs']['params'], resolver)
        properties = params['properties']
        visible = set(selected.visible)
        if len(visible) != len(selected.visible):
            raise ValueError(f'Duplicate visible field in tool scope for {method}')
        if visible & selected.hidden.keys() or visible | selected.hidden.keys() != properties.keys():
            raise ValueError(f'Incomplete or overlapping tool scope for {method}')
        params.update(properties={key: properties[key] for key in selected.visible},
                      required=list(selected.visible), additionalProperties=False)
        validator = catalog.validators[method, 'params'].evolve(schema=params)
        tools[name] = ProjectedTool(method, owner['description'], owner['x-tm1-kind'] == 'query',
                                    params, _public_schema(owner['$defs']['result'], resolver),
                                    selected.hidden, validator, catalog)
    return dict(sorted(tools.items()))
