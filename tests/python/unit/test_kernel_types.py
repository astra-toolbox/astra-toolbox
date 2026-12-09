import astra
import numpy as np
import pytest

DET_SPACING_X = 1.0
DET_SPACING_Y = 1.0
DET_ROW_COUNT = 20
DET_COL_COUNT = 45
N_ANGLES = 180
ANGLES = np.linspace(0, 2 * np.pi, N_ANGLES, endpoint=False)
SOURCE_ORIGIN = 100
ORIGIN_DET = 100
DET_CURVATURE = 200
N_ROWS = 40
N_COLS = 30
N_SLICES = 50
VOL_SHIFT = 1, 2, 3
VOL_GEOM = astra.create_vol_geom(
    N_ROWS, N_COLS, N_SLICES,
    -N_COLS/2 + VOL_SHIFT[0], N_COLS/2 + VOL_SHIFT[0],
    -N_ROWS/2 + VOL_SHIFT[1], N_ROWS/2 + VOL_SHIFT[1],
    -N_SLICES/2 + VOL_SHIFT[2], N_SLICES/2 + VOL_SHIFT[2]
)

GEOMETRY_TYPES = ['parallel3d', 'parallel3d_vec', 'cone', 'cone_vec', 'cyl_cone_vec']
FLAT_GEOMETRY_TYPES = ['parallel3d', 'parallel3d_vec', 'cone', 'cone_vec']
DERIVATIVE_KERNELS = ['dfdx', 'dfdy', 'dfdz', 'dfdxs', 'dfdys', 'dfdzs']
KERNELS = ['default', 'sum_square_weights', '2d_weighting', 'matched_bp', *DERIVATIVE_KERNELS]
OPTIONS = {
    'no_options': None,
    'voxel_supersampling': {'VoxelSuperSampling': 2},
    'detector_supersampling': {'DetectorSuperSampling': 2},
    'gpu_index': {'GPUIndex': 0},
}

# Geometry types for which each ProjectionKernel is implemented
FP_SUPPORT = {
    'default': GEOMETRY_TYPES,
    'sum_square_weights': ['parallel3d', 'parallel3d_vec'],
    '2d_weighting': FLAT_GEOMETRY_TYPES,
    'matched_bp': GEOMETRY_TYPES,  # FP uses the default kernel
    **{kernel: FLAT_GEOMETRY_TYPES for kernel in DERIVATIVE_KERNELS},
}
BP_SUPPORT = {
    'default': GEOMETRY_TYPES,
    '2d_weighting': FLAT_GEOMETRY_TYPES,
    'matched_bp': ['cyl_cone_vec'],
}


def is_supported(operation, geometry_type, kernel, options):
    options = options or {}
    if operation == 'FP':
        if 'DetectorSuperSampling' in options and kernel in ['sum_square_weights', *DERIVATIVE_KERNELS]:
            return False
        return geometry_type in FP_SUPPORT[kernel]
    elif operation == 'BP':
        if 'VoxelSuperSampling' in options and geometry_type == 'cyl_cone_vec' and kernel == 'default':
            return False
        return geometry_type in BP_SUPPORT.get(kernel, [])


@pytest.fixture(scope='module')
def proj_geom(request):
    if request.param == 'parallel3d':
        return astra.create_proj_geom('parallel3d', DET_SPACING_X, DET_SPACING_Y,
                                      DET_ROW_COUNT, DET_COL_COUNT, ANGLES)
    elif request.param == 'parallel3d_vec':
        geom = astra.create_proj_geom('parallel3d', DET_SPACING_X, DET_SPACING_Y,
                                      DET_ROW_COUNT, DET_COL_COUNT, ANGLES)
        return astra.geom_2vec(geom)
    elif request.param == 'cone':
        return astra.create_proj_geom('cone', DET_SPACING_X, DET_SPACING_Y,
                                      DET_ROW_COUNT, DET_COL_COUNT, ANGLES,
                                      SOURCE_ORIGIN, ORIGIN_DET)
    elif request.param == 'cone_vec':
        geom = astra.create_proj_geom('cone', DET_SPACING_X, DET_SPACING_Y,
                                      DET_ROW_COUNT, DET_COL_COUNT, ANGLES,
                                      SOURCE_ORIGIN, ORIGIN_DET)
        return astra.geom_2vec(geom)
    elif request.param == 'cyl_cone_vec':
        geom = astra.create_proj_geom('cone', DET_SPACING_X, DET_SPACING_Y,
                                      DET_ROW_COUNT, DET_COL_COUNT, ANGLES,
                                      SOURCE_ORIGIN, ORIGIN_DET)
        geom = astra.geom_2vec(geom)
        vectors = np.hstack([
            geom['Vectors'],
            np.full([geom['Vectors'].shape[0], 1], DET_CURVATURE)
        ])
        return astra.create_proj_geom('cyl_cone_vec', DET_ROW_COUNT, DET_COL_COUNT, vectors)


def create_projector(proj_geom, kernel, options=None):
    projector_cfg = astra.astra_dict('cuda3d')
    projector_cfg['ProjectionGeometry'] = proj_geom
    projector_cfg['VolumeGeometry'] = VOL_GEOM
    projector_cfg['ProjectionKernel'] = kernel
    if options is not None:
        projector_cfg['options'] = options
    return astra.projector3d.create(projector_cfg)


@pytest.fixture
def projector(proj_geom, kernel, options):
    projector_id = create_projector(proj_geom, kernel, OPTIONS[options])
    yield projector_id
    astra.projector3d.delete(projector_id)


@pytest.fixture
def vol_data():
    # Non-constant, so that derivative kernels give a non-zero result
    return np.random.default_rng(seed=123).random([N_SLICES, N_ROWS, N_COLS], dtype=np.float32)


@pytest.fixture
def vol_buffer():
    return np.zeros([N_SLICES, N_ROWS, N_COLS], dtype=np.float32)


@pytest.fixture
def proj_data():
    return np.ones([DET_ROW_COUNT, N_ANGLES, DET_COL_COUNT], dtype=np.float32)


@pytest.fixture
def proj_buffer():
    return np.zeros([DET_ROW_COUNT, N_ANGLES, DET_COL_COUNT], dtype=np.float32)


@pytest.mark.parametrize('proj_geom', GEOMETRY_TYPES, indirect=True)
@pytest.mark.parametrize('kernel', KERNELS)
@pytest.mark.parametrize('options', OPTIONS.keys())
class TestAll:
    def test_FP(self, proj_geom, kernel, options, projector, vol_data, proj_buffer):
        if not is_supported('FP', proj_geom['type'], kernel, OPTIONS[options]):
            with pytest.raises(astra.log.AstraError):
                astra.projector3d.direct_FP(projector, vol_data, out=proj_buffer)
            return
        astra.projector3d.direct_FP(projector, vol_data, out=proj_buffer)
        assert not np.allclose(proj_buffer, 0.0)

    def test_BP(self, proj_geom, kernel, options, projector, proj_data, vol_buffer):
        if not is_supported('BP', proj_geom['type'], kernel, OPTIONS[options]):
            with pytest.raises(astra.log.AstraError):
                astra.projector3d.direct_BP(projector, proj_data, out=vol_buffer)
            return
        astra.projector3d.direct_BP(projector, proj_data, out=vol_buffer)
        assert not np.allclose(vol_buffer, 0.0)


def test_unknown_kernel():
    proj_geom = astra.create_proj_geom('parallel3d', DET_SPACING_X, DET_SPACING_Y,
                                       DET_ROW_COUNT, DET_COL_COUNT, ANGLES)
    with pytest.raises(astra.log.AstraError):
        create_projector(proj_geom, 'unknown')
