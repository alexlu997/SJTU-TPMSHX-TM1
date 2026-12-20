from contextlib import ExitStack

def main(argv=None):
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
