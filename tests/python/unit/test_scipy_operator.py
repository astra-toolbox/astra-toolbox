import astra
import astra.scipy
import pytest
import numpy as np
import scipy

DET_SPACING_X = 1.0
DET_SPACING_Y = 1.0
DET_ROW_COUNT = 20
DET_COL_COUNT = 45
N_ANGLES = 180
ANGLES = np.linspace(0, 2 * np.pi, N_ANGLES, endpoint=False)
N_ROWS = 40
N_COLS = 30
N_SLICES = 50


@pytest.fixture
def operator(dimensionality):
    if dimensionality == '2d':
        vol_geom = astra.create_vol_geom(N_ROWS, N_COLS)
        proj_geom = astra.create_proj_geom('parallel', DET_SPACING_Y, DET_COL_COUNT, ANGLES)
        projector_id = astra.create_projector('cuda', proj_geom, vol_geom)
    elif dimensionality == '3d':
        vol_geom = astra.create_vol_geom(N_ROWS, N_COLS, N_SLICES)
        proj_geom = astra.create_proj_geom('parallel3d', DET_SPACING_X, DET_SPACING_Y,
                                           DET_ROW_COUNT, DET_COL_COUNT, ANGLES)
        projector_id = astra.create_projector('cuda3d', proj_geom, vol_geom)
    yield astra.scipy.ProjectionOperator(projector_id)
    if dimensionality == '2d':
        astra.projector.delete(projector_id)
    elif dimensionality == '3d':
        astra.projector3d.delete(projector_id)


@pytest.fixture
def vol_data(dimensionality):
    if dimensionality == '2d':
        return np.ones(N_ROWS * N_COLS, dtype=np.float32)
    elif dimensionality == '3d':
        return np.ones(N_SLICES * N_ROWS * N_COLS, dtype=np.float32)


@pytest.fixture
def proj_data(dimensionality):
    if dimensionality == '2d':
        return np.ones(N_ANGLES * DET_COL_COUNT, dtype=np.float32)
    elif dimensionality == '3d':
        return np.ones(DET_ROW_COUNT * N_ANGLES * DET_COL_COUNT, dtype=np.float32)


@pytest.mark.parametrize('dimensionality', ['2d', '3d'])
class TestAll:
    def test_shape(self, dimensionality, operator, vol_data, proj_data):
        assert operator.shape == (proj_data.size, vol_data.size)
        assert operator.T.shape == (vol_data.size, proj_data.size)

    def test_matvec(self, dimensionality, operator, vol_data):
        fp = operator.matvec(vol_data)
        assert fp.shape == (operator.shape[0],)
        assert not np.allclose(fp, 0.0)

    def test_matvec_column(self, dimensionality, operator, vol_data):
        fp = operator.matvec(vol_data[:, None])
        assert fp.shape == (operator.shape[0], 1)
        assert not np.allclose(fp, 0.0)

    def test_matmul(self, dimensionality, operator, vol_data):
        fp = operator @ vol_data
        assert not np.allclose(fp, 0.0)

    def test_rmatvec(self, dimensionality, operator, proj_data):
        bp = operator.rmatvec(proj_data)
        assert bp.shape == (operator.shape[1],)
        assert not np.allclose(bp, 0.0)

    def test_rmatvec_column(self, dimensionality, operator, proj_data):
        bp = operator.rmatvec(proj_data[:, None])
        assert bp.shape == (operator.shape[1], 1)
        assert not np.allclose(bp, 0.0)

    def test_transpose(self, dimensionality, operator, proj_data):
        bp = operator.T @ proj_data
        assert not np.allclose(bp, 0.0)

    def test_adjoint(self, dimensionality, operator, vol_data, proj_data):
        lhs = np.dot(operator @ vol_data, proj_data)
        rhs = np.dot(vol_data, operator.T @ proj_data)
        assert np.isclose(lhs, rhs, rtol=1e-2)

    def test_scipy_solver(self, dimensionality, operator, proj_data):
        result = scipy.sparse.linalg.lsqr(operator, proj_data, iter_lim=2)
        rec = result[0]
        assert not np.allclose(rec, 0.0)
