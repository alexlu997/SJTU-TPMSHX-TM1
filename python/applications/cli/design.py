"""Run the CLI design mode through the quick_design.search route handler."""
from contextlib import ExitStack


def main(argv=None):
    """Write the workbook of a completed search and return 0. Raise the original error of a stopped search."""
    from tm1.applications.design.cli import route_values
    from tm1.applications.protocol.catalog import Catalog
    from tm1.applications.worker.job_child import RouteContext
    values, control = route_values(argv)
    with ExitStack() as stack:
        context = RouteContext(control, None, None, stack, cli=True)
        outcome = Catalog().handler('quick_design.search')(values, context)
    if outcome['state'] != 'completed':
        raise context.cause
    return 0
