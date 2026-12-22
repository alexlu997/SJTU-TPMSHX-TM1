import pytest

from tm1.preprocess.preflight import FluidCfg, compute_preflight

def _shanghai_A():
    return FluidCfg(dir=0, in_ctr=0.021, in_w=0.042,
                    out_ctr=0.021, out_w=0.042)

def _shanghai_B_partial():
    return FluidCfg(dir=3, in_ctr=0.154, in_w=0.042,
                    out_ctr=0.028, out_w=0.042)

def test_shanghai_3d_reports_the_uniform_grid_and_short_stream_axis():
    report = compute_preflight(L=.182, H=.042, Lz=.042, Nx=92, Ny=14, Nz=10,
        is_3d=True, fluid_A=_shanghai_A(), fluid_B=_shanghai_B_partial())
    assert not report.errors, report.errors
    assert any('92 × 14 × 10 = 12,880 cells (uniform)' in s for s in report.info)
    assert any('stream axis y has only 14 cells' in s for s in report.warnings)

def test_failed_port_grid_keeps_bounds_checks_without_coverage_claims():
    A = _shanghai_A()
    A.z_in_ctr = A.z_out_ctr = .015
    A.z_in_w = A.z_out_w = .03
    B = _shanghai_B_partial()
    B.in_ctr = .19
    report = compute_preflight(
        L=.182, H=.042, Lz=.042, Nx=92, Ny=14, Nz=10,
        is_3d=True, fixed_port_x_cells=(2, 22, 44, 22, 2),
        fluid_A=A, fluid_B=B, T_inA=300., T_inB=422.)

    assert any('fixed' in s for s in report.errors)
    assert any('exceeds x domain' in s for s in report.errors)
    assert any('B is the hot side' in s for s in report.info)
    assert not any('Effective grid' in s or 'covers' in s
                   for s in report.info + report.warnings + report.errors)

def test_shanghai_2d_partial_ports():
    r = compute_preflight(
        L=0.182, H=0.042, Lz=0.0,
        Nx=100, Ny=50, Nz=1, is_3d=False,
        fluid_A=_shanghai_A(), fluid_B=_shanghai_B_partial())
    assert not r.errors, f"unexpected errors: {r.errors}"
    assert any("port-aligned" in s for s in r.info), r.info
    assert any(f"{100} × {50}" in s for s in r.info), r.info

def test_full_width_2d_keeps_requested_counts():
    A = FluidCfg(dir=0, in_ctr=0.021, in_w=0.042,
                 out_ctr=0.021, out_w=0.042)
    B = FluidCfg(dir=3, in_ctr=0.091, in_w=0.182,
                 out_ctr=0.091, out_w=0.182)
    r = compute_preflight(
        L=0.182, H=0.042, Lz=0.0,
        Nx=100, Ny=50, Nz=1, is_3d=False,
        fluid_A=A, fluid_B=B)
    assert not r.errors, r.errors
    assert any('100 × 50 = 5,000 cells (uniform)' in s for s in r.info)

def test_3d_uniform_grid_keeps_requested_counts():
    r = compute_preflight(
        L=0.182, H=0.042, Lz=0.042,
        Nx=30, Ny=20, Nz=5, is_3d=True,
        fluid_A=_shanghai_A(), fluid_B=_shanghai_B_partial())
    assert not r.errors, r.errors
    assert any("30 × 20 × 5" in s for s in r.info), r.info
    print("test_3d_uniform_grid_keeps_requested_counts PASS")

def test_3d_small_domain_keeps_requested_counts():
    r = compute_preflight(
        L=0.004, H=0.004, Lz=0.004,
        Nx=10, Ny=10, Nz=10, is_3d=True,
        fluid_A=FluidCfg(dir=0, in_ctr=0.002, in_w=0.004,
                         out_ctr=0.002, out_w=0.004),
        fluid_B=None)
    assert not r.errors, r.errors
    assert any('10 × 10 × 10 = 1,000 cells (uniform)' in s for s in r.info)

def test_inlet_outside_domain_errors():
    bad_A = FluidCfg(dir=0, in_ctr=0.03, in_w=0.040,
                     out_ctr=0.03, out_w=0.040)  # H = 42 mm, so top = 50 mm
    r = compute_preflight(
        L=0.182, H=0.042, Lz=0.0,
        Nx=100, Ny=50, Nz=1, is_3d=False,
        fluid_A=bad_A, fluid_B=None)
    assert r.errors, "expected an out-of-domain error"
    assert any("exceeds y domain" in s for s in r.errors), r.errors
    print("test_inlet_outside_domain_errors PASS")

def test_inlet_too_narrow_warns():
    r = compute_preflight(
        L=0.182, H=0.042, Lz=0.0,
        Nx=10, Ny=10, Nz=1, is_3d=False,
        fluid_A=FluidCfg(dir=0, in_ctr=0.021, in_w=0.0042,
                         out_ctr=0.021, out_w=0.0042),
        fluid_B=None)
    assert not r.errors, r.errors
    assert any("covers only" in s and "y axis" in s for s in r.warnings), r.warnings
    print("test_inlet_too_narrow_warns PASS")

def test_richardson_huge_grid_warns():
    r = compute_preflight(
        L=0.182, H=0.042, Lz=0.0,
        Nx=500, Ny=400, Nz=1, is_3d=False,
        fluid_A=_shanghai_A(), fluid_B=_shanghai_B_partial())
    assert any("Richardson" in s for s in r.warnings), r.warnings
    print("test_richardson_huge_grid_warns PASS")

def test_stream_axis_too_coarse_warns():
    r = compute_preflight(
        L=0.182, H=0.042, Lz=0.0,
        Nx=10, Ny=50, Nz=1, is_3d=False,
        fluid_A=_shanghai_A(), fluid_B=_shanghai_B_partial())
    assert any("stream axis x" in s and "under-resolved" in s
               for s in r.warnings), r.warnings
    print("test_stream_axis_too_coarse_warns PASS")

def test_clean_pass_no_dialog():
    r = compute_preflight(
        L=0.182, H=0.042, Lz=0.042,
        Nx=60, Ny=40, Nz=20, is_3d=True,
        fluid_A=_shanghai_A(),
        fluid_B=FluidCfg(dir=3, in_ctr=0.091, in_w=0.182,
                         out_ctr=0.091, out_w=0.182))
    assert r.ok(), (r.errors, r.warnings)
    print("test_clean_pass_no_dialog PASS")

def test_t_in_swap_infos():
    r = compute_preflight(
        L=0.182, H=0.042, Lz=0.042,
        Nx=30, Ny=20, Nz=5, is_3d=True,
        fluid_A=_shanghai_A(), fluid_B=_shanghai_B_partial(),
        T_inA=300.0, T_inB=422.0)
    assert any("hot side" in s and "T_inA" in s for s in r.info), r.info
    assert not any("hot side" in s for s in r.warnings), r.warnings
    print("test_t_in_swap_infos PASS")

def test_t_in_normal_no_warn():
    r = compute_preflight(
        L=0.182, H=0.042, Lz=0.042,
        Nx=30, Ny=20, Nz=5, is_3d=True,
        fluid_A=_shanghai_A(), fluid_B=_shanghai_B_partial(),
        T_inA=422.0, T_inB=300.0)
    assert not any("hot side" in s for s in r.warnings), r.warnings
    assert not any("hot side" in s for s in r.info), r.info
    print("test_t_in_normal_no_warn PASS")

if __name__ == '__main__':
    test_shanghai_2d_partial_ports()
    test_full_width_2d_keeps_requested_counts()
    test_3d_uniform_grid_keeps_requested_counts()
    test_3d_small_domain_keeps_requested_counts()
    test_inlet_outside_domain_errors()
    test_inlet_too_narrow_warns()
    test_richardson_huge_grid_warns()
    test_stream_axis_too_coarse_warns()
    test_clean_pass_no_dialog()
    test_t_in_swap_infos()
    test_t_in_normal_no_warn()
    print("\nAll tests PASS")

@pytest.mark.parametrize('direction', range(6))
@pytest.mark.parametrize('end', ['in', 'out'])
@pytest.mark.parametrize('second_axis', [False, True])
@pytest.mark.parametrize('failure', ['outside', 'empty', 'narrow'])
def test_each_port_span_is_checked(direction, end, second_axis, failure):
    from tm1.data_types.validator import cross_axes_for_dir
    axes = [axis.lower() for axis in cross_axes_for_dir(direction)]
    cfg = FluidCfg(direction, .021, .02, .021, .02,
                   z_in_ctr=.021, z_in_w=.02, z_out_ctr=.021, z_out_w=.02)
    prefix = 'z_' if second_axis else ''
    if failure == 'outside':
        setattr(cfg, f'{prefix}{end}_ctr', .8)
    else:
        setattr(cfg, f'{prefix}{end}_w', 0. if failure == 'empty' else .0001)
    report = compute_preflight(.182, .042, .042, 30, 30, 30, True, cfg)
    label = 'inlet' if end == 'in' else 'outlet'
    axis = axes[int(second_axis)]
    messages = report.warnings if failure == 'narrow' else report.errors
    assert any(f'Fluid A {label}' in m and
               (f'exceeds {axis} domain' if failure == 'outside' else f'{axis} axis') in m
               for m in messages), (report.errors, report.warnings)

@pytest.mark.parametrize('direction', [0, 4])
@pytest.mark.parametrize('end', ['in', 'out'])
@pytest.mark.parametrize('missing', ['ctr', 'w', 'both'])
def test_second_transverse_span_requires_a_complete_pair(direction, end, missing):
    cfg = FluidCfg(direction, .021, .02, .021, .02,
                   z_in_ctr=.021, z_in_w=.02, z_out_ctr=.021, z_out_w=.02)
    for field in (('ctr', 'w') if missing == 'both' else (missing,)):
        setattr(cfg, f'z_{end}_{field}', None)
    report = compute_preflight(.182, .042, .042, 30, 30, 30, True, cfg)
    if missing == 'both':
        assert not report.errors, report.errors
    else:
        label = 'inlet' if end == 'in' else 'outlet'
        axis = 'y' if direction == 4 else 'z'
        assert any(f'Fluid A {label} {axis} centre and width must be set together' in error
                   for error in report.errors)
        assert not any(f'Fluid A {label} covers' in info and f'{axis} axis' in info
                       for info in report.info)

def test_small_full_face_grid_keeps_requested_counts():
    report = compute_preflight(
        .06, .03, .03, 8, 6, 1, False,
        FluidCfg(0, .015, .03, .015, .03),
        FluidCfg(2, .03, .06, .03, .06))
    assert not report.errors, report.errors
    assert any('8 × 6 = 48 cells' in info for info in report.info)

def test_port_coverage_uses_actual_uniform_cells():
    report = compute_preflight(
        .06, .042, .042, 10, 22, 10, True,
        FluidCfg(0, .003, .006, .003, .006))
    assert not report.errors, report.errors
    assert any('Fluid A inlet covers 4 cells on y axis' in info for info in report.info)

def test_near_full_face_port_keeps_formal_segment_boundaries():
    width = .03 * .995
    report = compute_preflight(
        .06, .03, .03, 8, 6, 1, False,
        FluidCfg(0, .015, width, .015, width))
    assert not report.errors, report.errors
    assert any('8 × 6 = 48 cells' in info for info in report.info)

def test_partial_port_coverage_uses_aligned_cells():
    report = compute_preflight(
        .06, .03, .03, 8, 6, 1, False,
        FluidCfg(0, .014, .002, .014, .002))
    assert not report.errors, report.errors
    assert any('Fluid A inlet covers only 2 cell(s) on y axis' in warning
               for warning in report.warnings)

def test_insufficient_aligned_grid_has_no_effective_grid_or_coverage():
    report = compute_preflight(
        .06, .03, .03, 8, 4, 1, False,
        FluidCfg(0, .014, .002, .014, .002))
    assert any('Increase N to at least 6' in error for error in report.errors)
    assert not any('Effective grid' in message or 'covers' in message
                   for message in report.info + report.warnings + report.errors)

def test_2d_small_domain_uses_uniform_cells():
    import numpy as np
    from tm1.physical_models.grid import build_grid_2d

    dx, dy, x_breaks, y_breaks = build_grid_2d(.004, .004, 8, 6, ())
    np.testing.assert_array_equal(dx, np.full(8, .004 / 8))
    np.testing.assert_array_equal(dy, np.full(6, .004 / 6))
    assert x_breaks == y_breaks == ()
    report = compute_preflight(.004, .004, .03, 8, 6, 1, False)
    assert not report.errors
    assert any('8 × 6 = 48 cells (uniform)' in s for s in report.info)
