# -----------------------------------------------------------------------
# Copyright: 2010-2022, imec Vision Lab, University of Antwerp
#            2013-2022, CWI, Amsterdam
#
# Contact: astra@astra-toolbox.com
# Website: http://www.astra-toolbox.com/
#
# This file is part of the ASTRA Toolbox.
#
#
# The ASTRA Toolbox is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# The ASTRA Toolbox is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with the ASTRA Toolbox. If not, see <http://www.gnu.org/licenses/>.
#
# -----------------------------------------------------------------------


import numpy as np

EPS = 1e-6
 

def SIRT(
    operator,
    projections,
    n_iterations,
    x0=None,
    out=None,
    relaxation=1.0,
    min_constraint=None,
    max_constraint=None,
):
    """Reconstruct a volume using the simultaneous iterative reconstruction technique.

    :param operator: Operator for forward projection and backprojection.
    :type operator: astra.OpTomo
    :param projections: Projection data with shape ``operator.sshape``.
    :type projections: numpy.ndarray
    :param n_iterations: Number of SIRT iterations.
    :type n_iterations: int
    :param x0: Initial guess with shape ``operator.vshape``.
        Defaults to zeros.
    :type x0: numpy.ndarray, optional
    :param out: Output array with shape ``operator.vshape``. By default,
        allocate a new array.
    :type out: numpy.ndarray, optional
    :param relaxation: Factor multiplying each SIRT update. Defaults to 1.0.
    :type relaxation: float, optional
    :param min_constraint: Optional lower bound applied after each update.
    :type min_constraint: float, optional
    :param max_constraint: Optional upper bound applied after each update.
    :type max_constraint: float, optional
    :returns: The reconstructed volume, either ``out`` or a newly allocated
        ``float32`` array with shape ``operator.vshape``.
    :rtype: numpy.ndarray
    """
    W, s = operator, projections
    v = np.empty(operator.vshape, dtype=np.float32) if out is None else out
    v[:] = 0 if x0 is None else x0

    R = W.FP(np.ones(v.shape, dtype=np.float32))
    R[R < EPS] = np.inf
    np.reciprocal(R, out=R)

    mrC = W.BP(np.ones(s.shape, dtype=np.float32))
    mrC[mrC < EPS] = np.inf
    np.divide(-relaxation, mrC, out=mrC)

    tv = np.zeros(v.shape, dtype=np.float32)
    ts = np.zeros(s.shape, dtype=np.float32)
    for _ in range(n_iterations):
        W.FP(v, out=ts)
        ts -= s
        ts *= R  # ts = R * (W*v - s)

        W.BP(ts, out=tv)
        tv *= mrC

        v += tv  # v = v - rel * C * W' * ts

        if min_constraint is not None or max_constraint is not None:
            v.clip(min=min_constraint, max=max_constraint, out=v)

    return v


def CGLS(operator, projections, n_iterations, x0=None, out=None):
    """Reconstruct a volume using conjugate gradient least squares.

    :param operator: Operator for forward projection and backprojection.
    :type operator: astra.OpTomo
    :param projections: Projection data with shape ``operator.sshape``.
    :type projections: numpy.ndarray
    :param n_iterations: Number of CGLS iterations.
    :type n_iterations: int
    :param x0: Initial guess with shape ``operator.vshape``.
        Defaults to zeros.
    :type x0: numpy.ndarray, optional
    :param out: Output array with shape ``operator.vshape``. By default,
        allocate a new array.
    :type out: numpy.ndarray, optional
    :returns: The reconstructed volume, either ``out`` or a newly allocated
        ``float32`` array with shape ``operator.vshape``.
    :rtype: numpy.ndarray
    """
    W, s = operator, projections
    v = np.empty(operator.vshape, dtype=np.float32) if out is None else out
    v[:] = 0 if x0 is None else x0

    z = np.zeros(v.shape, dtype=np.float32)
    p = np.zeros(v.shape, dtype=np.float32)
    r = np.zeros(s.shape, dtype=np.float32)
    w = np.zeros(s.shape, dtype=np.float32)

    # r = s - W*v
    W.FP(v, out=w)
    r[:] = s
    r -= w

    # p = W'*r
    W.BP(r, out=p)

    # gamma = <p,p>
    gamma = np.dot(p.ravel(), p.ravel())

    for _ in range(n_iterations):
        # w = W * p
        W.FP(p, out=w)

        # alpha = gamma / <w,w>
        alpha = gamma / np.dot(w.ravel(), w.ravel())
        if not np.isfinite(alpha):
            break

        # v += alpha * p
        np.multiply(p, alpha, out=z)
        v += z

        # r -= alpha * w
        w *= -alpha
        r += w

        # z = W' * r
        W.BP(r, out=z)

        # beta = <z,z> / gamma
        newgamma = np.dot(z.ravel(), z.ravel())
        beta = newgamma / gamma
        if not np.isfinite(beta):
            break

        # gamma = <z,z>
        gamma = newgamma

        # p = z + beta * p
        p *= beta
        p += z

    return v
