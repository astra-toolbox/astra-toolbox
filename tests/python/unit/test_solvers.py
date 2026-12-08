import astra
import astra.solvers
import pytest
import numpy as np

DET_SPACING_X = 1.0
DET_SPACING_Y = 1.0
DET_ROW_COUNT = 20
DET_COL_COUNT = 45
N_ANGLES = 180
ANGLES = np.linspace(0, 2 * np.pi, N_ANGLES, endpoint=False)
N_ROWS = 40
N_COLS = 30
N_SLICES = 50
N_ITERATIONS = 10


@pytest.fixture
def op_tomo(operator_type):
    if operator_type == '3d':
        vol_geom = astra.create_vol_geom(N_ROWS, N_COLS, N_SLICES)
        proj_geom = astra.create_proj_geom('parallel3d', DET_SPACING_X, DET_SPACING_Y,
                                           DET_ROW_COUNT, DET_COL_COUNT, ANGLES)
        projector_id = astra.create_projector('cuda3d', proj_geom, vol_geom)
        projector_module = astra.projector3d
    else:
        vol_geom = astra.create_vol_geom(N_ROWS, N_COLS)
        proj_geom = astra.create_proj_geom('parallel', DET_SPACING_Y, DET_COL_COUNT, ANGLES)
        projector_type = 'linear' if operator_type == '2d_cpu' else 'cuda'
        projector_id = astra.create_projector(projector_type, proj_geom, vol_geom)
        projector_module = astra.projector
    try:
        yield astra.OpTomo(projector_id)
    finally:
        projector_module.delete(projector_id)


@pytest.fixture
def phantom(op_tomo):
    data = np.zeros(op_tomo.vshape, dtype=np.float32)
    if data.ndim == 3:
        data[15:35, 10:30, 5:25] = 1.0
    else:
        data[10:30, 5:25] = 1.0
    return data


@pytest.fixture
def projections(op_tomo, phantom):
    return op_tomo.FP(phantom)


@pytest.fixture
def algorithm(operator_type, solver):
    suffix = {'2d_cpu': '', '2d': '_CUDA', '3d': '3D_CUDA'}[operator_type]
    return solver.__name__ + suffix


@pytest.mark.parametrize('operator_type', ['2d_cpu', '2d', '3d'])
@pytest.mark.parametrize('solver', [astra.solvers.SIRT, astra.solvers.CGLS])
class TestAll:
    def test_matches_astra_algorithm(self, solver, algorithm, op_tomo, projections):
        rec = solver(op_tomo, projections, N_ITERATIONS)
        expected = op_tomo.reconstruct(algorithm, projections, N_ITERATIONS)
        assert not np.allclose(rec, 0.0)
        assert np.allclose(rec, expected, rtol=1e-2, atol=1e-3)

    def test_initial_guess(self, solver, op_tomo, projections, phantom):
        x0 = phantom.copy()
        x0_orig = x0.copy()
        rec = solver(op_tomo, projections, N_ITERATIONS, x0=x0)
        assert np.allclose(rec, phantom, atol=1e-3)
        assert np.array_equal(x0, x0_orig)

    def test_out(self, solver, op_tomo, projections, phantom):
        out = np.full_like(phantom, np.nan)
        rec = solver(op_tomo, projections, N_ITERATIONS, out=out)
        assert rec is out
        assert np.allclose(out, solver(op_tomo, projections, N_ITERATIONS))


@pytest.mark.parametrize('operator_type', ['2d_cpu', '2d', '3d'])
def test_sirt_constraints(op_tomo, projections):
    rec = astra.solvers.SIRT(op_tomo, projections, N_ITERATIONS,
                             min_constraint=0.1, max_constraint=0.5)
    assert rec.min() >= 0.1
    assert rec.max() <= 0.5
