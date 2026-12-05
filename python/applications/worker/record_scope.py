"""Hold public record references and pagination in one worker process."""
from uuid import UUID, uuid4

from tm1.applications.protocol.framing import ProtocolError, json_bytes
from tm1.file_io.public_records import read_publication


RECORD_BYTES = 64 * 1024
# The remaining fixed labels come from the reviewed synthetic record fixtures.
_PUBLIC_LABELS = frozenset({'air-2d', 'synthetic', 'case', 'physical', 'run', 'study'})


def _public_id(value, condition):
    if isinstance(value, dict):
        return value.get('status') == 'not_recorded'
    if not isinstance(value, str):
        return False
    if value in _PUBLIC_LABELS:
        return True
    prefix, separator, suffix = value.partition(':')
    if separator and (not condition or suffix != condition):
        return False
    try:
        return str(UUID(prefix)) == prefix
    except ValueError:
        return False


def _summary(detail):
    claims = detail['claims']
    if 'design' in claims:
        summary = {key: claims[key] for key in ('screening', 'extrapolated', 'experimental_validation')}
        summary.update(design=claims['design']['status'], optimization=claims['optimization']['status'])
        if 'study' in claims:
            summary['study'] = {key: claims['study'][key] for key in ('accepted', 'strict_passed')}
    else:
        summary = claims
    return {key: detail[key] for key in ('ref', 'kind', 'identity', 'state')} | {'claims': summary}


def _release(detail, entry, catalog):
    # The manifest explicitly approves its condition label. Other saved IDs must be public labels or UUIDs.
    for key, value in detail['identity'].items():
        if key in ('case_id', 'result_id', 'run_id', 'study_id') and not _public_id(value, entry.condition_id):
            return False
    policy = catalog.schemas['record_evidence']['$defs']
    metrics = detail['metrics']
    if isinstance(metrics, list):
        detail['metrics'] = [row for row in metrics if row['name'] in policy['metric_name']['enum']]
        for row in detail['metrics']:
            if row['reason'] and row['reason'] != 'nonfinite':
                row['reason'] = 'diagnostic_withheld'
    claims = detail['claims']
    if 'design' in claims:
        allowed = policy['reason']['enum']
        for group, key in (('design', 'reasons'), ('optimization', 'reasons'), ('optimization', 'deferred')):
            claims[group][key] = [value if value in allowed else 'diagnostic_withheld' for value in claims[group][key]]
    # If an essential identity, verdict or range is outside the release schema, omit the whole item.
    return catalog.validators['record.read', 'result'].is_valid(detail)


def _fits(identifier, result):
    return len(json_bytes(dict(jsonrpc='2.0', id=identifier, result=result))) <= RECORD_BYTES


def _not_found():
    return ProtocolError(-32602, 'protocol.invalid_arguments', 'The reference or cursor is unavailable in this session.',
                         reason='unknown_reference')


def _too_large():
    return ProtocolError(-32000, 'protocol.frame_too_large', 'The complete public evidence item exceeds the size limit.')


class RecordScope:
    def __init__(self, directory, catalog):
        self.records = {}
        self.summaries = []
        entries = read_publication(directory)
        if entries:
            from tm1.applications.records import read_selected_record

            for entry in entries:
                ref = uuid4().hex
                detail = dict(ref=ref, **read_selected_record(entry))
                if _release(detail, entry, catalog):
                    self.records[ref] = detail
                    self.summaries.append(_summary(detail))
        # A cursor denotes the first unread public item. Its random value is stable in this snapshot.
        self.positions = [uuid4().hex for _ in self.summaries]
        self.cursors = {cursor: index for index, cursor in enumerate(self.positions)}


def list_records(scope, identifier, limit=10, cursor=None):
    start = 0 if cursor is None else scope.cursors.get(cursor)
    if start is None:
        raise _not_found()
    items = []
    end = start
    for candidate in scope.summaries[start:start + limit]:
        following = end + 1
        next_cursor = scope.positions[following] if following < len(scope.positions) else None
        if not _fits(identifier, dict(items=[*items, candidate], next_cursor=next_cursor)):
            if not items:
                raise _too_large()
            break
        items.append(candidate)
        end = following
    page = dict(items=items, next_cursor=scope.positions[end] if end < len(scope.positions) else None)
    if not _fits(identifier, page):
        raise _too_large()
    return page


def read_record(scope, identifier, ref):
    record = scope.records.get(ref)
    if record is None:
        raise _not_found()
    if not _fits(identifier, record):
        raise _too_large()
    return record
