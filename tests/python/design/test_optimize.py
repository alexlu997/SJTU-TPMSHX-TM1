"""Check bounded warm-start refinement with a known minimum volume."""

import pytest

from tm1.applications.design import optimize
from tm1.applications.design.sizing import Design


def test_warmstart_not_worse_than_baseline(monkeypatch):
    def size(cases, topo, l, t, arrangement="cross", **kwargs):
        assert 4.0 <= l <= 8.0 and 0.3 <= t <= 0.5
        if l > 6.0:
            return Design(False, topo=topo, l=l, t=t)  # Infeasible designs have zero volume.
        volume = 0.001 * (1.0 + (l - 5.5) ** 2 + (10.0 * (t - 0.45)) ** 2)
        return Design(True, topo=topo, l=l, t=t, V=volume)

    monkeypatch.setattr(optimize, "size_fixed_cell", size)
    baseline = size([], "Diamond", 6.0, 0.4)
    minimum = size([], "Diamond", 5.5, 0.45)
    refined = optimize.warm_start_joint([], baseline)
    assert refined.feasible and refined.V < baseline.V
    assert refined.V == pytest.approx(minimum.V, abs=1e-6)

    assert optimize.warm_start_joint([], minimum) is minimum
    monkeypatch.setattr(optimize, "size_fixed_cell", lambda *args, **kwargs: Design(False))
    assert optimize.warm_start_joint([], baseline) is baseline
