import astra
import numpy as np
import pytest

# Check the cuda3d derivative projection kernels (dfdx, dfdy, dfdz and the
# s-weighted dfdxs, dfdys, dfdzs) against the default forward projection of
# the analytic gradient of a smooth Gaussian volume

DET_ROW_COUNT = 128
DET_COL_COUNT = 128
DET_SPACING = 0.8
N_ANGLES = 6
MAX_TILT = 0.3
SECONDARY_TILT = 0.15
SOURCE_ORIGIN = 200
ORIGIN_DET = 50
GAUSS_CENTER = np.array([3.0, -2.0, 4.0])
GAUSS_SIGMA = 8.0
TOL = 3e-2

# voxel counts (x, y, z), voxel sizes (x, y, z), volume centre
# Voxel counts are chosen so that several (and partial) slice blocks occur
VOLUMES = {
    'isotropic': ((72, 72, 72), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0)),
    'anisotropic': ((70, 110, 45), (1.0, 0.6, 1.5), (1.0, -1.0, 2.0)),
}

DERIVATIVE_AXIS = {
    'dfdx': 0, 'dfdy': 1, 'dfdz': 2,
    'dfdxs': 0, 'dfdys': 1, 'dfdzs': 2,
}


def create_vol_geom(volume):
    (nx, ny, nz), (sx, sy, sz), (cx, cy, cz) = VOLUMES[volume]
    return astra.create_vol_geom(ny, nx, nz,
                                 cx - nx*sx/2, cx + nx*sx/2,
                                 cy - ny*sy/2, cy + ny*sy/2,
                                 cz - nz*sz/2, cz + nz*sz/2)


def voxel_coordinates(volume):
    # Physical coordinates of voxel centres, as arrays indexed [z, y, x]
    n, s, c = (np.array(v) for v in VOLUMES[volume])
    x, y, z = ((np.arange(n[i]) - n[i]/2 + 0.5) * s[i] + c[i] for i in range(3))
    Z, Y, X = np.meshgrid(z, y, x, indexing='ij')
    return np.stack([X, Y, Z], axis=-1)


def create_vectors(geom_type, major_axis):
    # Rays mostly along major_axis, so each majordim code path is exercised
    e = np.eye(3)
    vectors = np.zeros((N_ANGLES, 12))
    for i, t in enumerate(np.linspace(-MAX_TILT, MAX_TILT, N_ANGLES)):
        ray = e[major_axis] * np.cos(t) + e[(major_axis + 1) % 3] * np.sin(t)
        # Also tilt towards the third axis, so rays cross voxel boundaries in both
        # transverse directions
        ray = ray * np.cos(SECONDARY_TILT) + e[(major_axis + 2) % 3] * np.sin(SECONDARY_TILT)
        u = np.cross(ray, e[(major_axis + 2) % 3])
        u *= DET_SPACING / np.linalg.norm(u)
        v = np.cross(ray, u)
        v *= DET_SPACING / np.linalg.norm(v)
        if geom_type == 'cone_vec':
            vectors[i] = np.r_[-SOURCE_ORIGIN * ray, ORIGIN_DET * ray, u, v]
        elif geom_type == 'parallel3d_vec':
            vectors[i] = np.r_[ray, ORIGIN_DET * ray, u, v]
    return vectors


def distance_to_detector(geom_type, vector, P):
    # Distance s along the ray from each point P to the detector.
    # s = 0 at the detector and s increases along the ray direction.
    det = vector[3:6]
    normal = np.cross(vector[6:9], vector[9:12])
    if geom_type == 'cone_vec':
        ray = P - vector[0:3]
        start = vector[0:3]
    elif geom_type == 'parallel3d_vec':
        ray = np.broadcast_to(vector[0:3], P.shape)
        start = P
    t = np.dot(det - start, normal) / np.dot(ray, normal)
    ray_length = np.linalg.norm(ray, axis=-1)
    if geom_type == 'cone_vec':
        return (1 - t) * ray_length
    elif geom_type == 'parallel3d_vec':
        return -t * ray_length


def forward_project(vol, vol_geom, proj_geom, kernel):
    projector_cfg = astra.astra_dict('cuda3d')
    projector_cfg['ProjectionGeometry'] = proj_geom
    projector_cfg['VolumeGeometry'] = vol_geom
    projector_cfg['ProjectionKernel'] = kernel
    projector_id = astra.projector3d.create(projector_cfg)
    proj = np.zeros(astra.geom_size(proj_geom), dtype=np.float32)
    vol = np.ascontiguousarray(vol, dtype=np.float32)
    astra.projector3d.direct_FP(projector_id, vol, out=proj)
    astra.projector3d.delete(projector_id)
    return proj


@pytest.mark.parametrize('geom_type', ['parallel3d_vec', 'cone_vec'])
@pytest.mark.parametrize('major_axis', [0, 1, 2])
@pytest.mark.parametrize('volume', VOLUMES.keys())
@pytest.mark.parametrize('kernel', DERIVATIVE_AXIS.keys())
def test_derivative_kernel(geom_type, major_axis, volume, kernel):
    vol_geom = create_vol_geom(volume)
    vectors = create_vectors(geom_type, major_axis)
    proj_geom = astra.create_proj_geom(geom_type, DET_ROW_COUNT, DET_COL_COUNT, vectors)

    P = voxel_coordinates(volume)
    f = np.exp(-np.sum((P - GAUSS_CENTER)**2, axis=-1) / (2 * GAUSS_SIGMA**2))
    axis = DERIVATIVE_AXIS[kernel]
    grad = -2 * (P[..., axis] - GAUSS_CENTER[axis]) / (2 * GAUSS_SIGMA**2) * f

    proj = forward_project(f, vol_geom, proj_geom, kernel)

    if kernel.endswith('s'):
        # The s weighting depends on the angle, so project each angle separately
        ref = np.zeros_like(proj)
        for i in range(N_ANGLES):
            pg = astra.create_proj_geom(geom_type, DET_ROW_COUNT, DET_COL_COUNT, vectors[i:i+1])
            s = distance_to_detector(geom_type, vectors[i], P)
            ref[:, i:i+1, :] = forward_project(s * grad, vol_geom, pg, 'default')
    else:
        ref = forward_project(grad, vol_geom, proj_geom, 'default')

    err = np.linalg.norm(proj - ref) / np.linalg.norm(ref)
    assert err < TOL
