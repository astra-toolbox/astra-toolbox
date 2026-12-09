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

import math

import numpy as np

from . import astra, projector, projector3d
from .log import AstraError

try:
    import scipy
except ModuleNotFoundError:
    raise AstraError("Make sure scipy is installed to use this functionality.")


class ProjectionOperator(scipy.sparse.linalg.LinearOperator):
    """SciPy LinearOperator wrapping an ASTRA projector.

    It can for example be used in minimization methods of the :mod:`scipy.sparse.linalg` module::

        W = astra.scipy.ProjectionOperator(proj_id)
        output = scipy.sparse.linalg.lsqr(W, sinogram)

    :param proj_id: ID to a projector.
    :type proj_id: :class:`int`
    """

    def __init__(self, proj_id):
        if astra.get_type(proj_id) == "projector2d":
            self.projector_mod = projector
        elif astra.get_type(proj_id) == "projector3d":
            self.projector_mod = projector3d
        else:
            raise AstraError("Invalid projector object")

        self.vshape = self.projector_mod.volume_shape(proj_id)
        self.vsize = math.prod(self.vshape)
        self.sshape = self.projector_mod.projection_shape(proj_id)
        self.ssize = math.prod(self.sshape)

        super().__init__(np.float32, (self.ssize, self.vsize))

        self.proj_id = proj_id

    def _checkArray(self, arr, shp):
        # TODO: make this use the array api instead of numpy
        arr = arr.reshape(shp)
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        if not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr)
        return arr

    def _matvec(self, v):
        """Implements the forward operator.

        :param v: Volume to forward project.
        :type v: :class:`numpy.ndarray`
        """
        v = self._checkArray(v, self.vshape)
        out = np.zeros(self.sshape, dtype=np.float32)

        self.projector_mod.direct_FP(self.proj_id, v, out=out)

        return out.ravel()


    def _rmatvec(self, s):
        """Implements the transpose operator.

        :param s: The projection data.
        :type s: :class:`numpy.ndarray`
        """
        s = self._checkArray(s, self.sshape)
        out = np.zeros(self.vshape, dtype=np.float32)

        self.projector_mod.direct_BP(self.proj_id, s, out=out)

        return out.ravel()
