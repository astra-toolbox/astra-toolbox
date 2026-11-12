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
#
# distutils: language = c++
from __future__ import print_function

include "config.pxi"
from .utils import wrap_from_bytes, wrap_to_bytes
from .log import AstraError

from libcpp.string cimport string
from libcpp.vector cimport vector
from libcpp cimport bool
from . cimport PyIndexManager
from .PyIndexManager cimport CAstraObjectManagerBase

cdef extern from "astra/Globals.h" namespace "astra":
    bool cudaEnabled()
    bool cudaAvailable()

cdef extern from "astra/Features.h" namespace "astra":
    bool hasFeature(string)

IF HAVE_CUDA==True:
  cdef extern from "astra/cuda/2d/astra.h" namespace "astraCUDA":
      bool setGPUIndex(int)
      string getCudaDeviceString(int)
ELSE:
  def setGPUIndex():
    pass
  def getCudaDeviceString(idx):
    pass

cdef extern from "astra/CompositeGeometryManager.h" namespace "astra":
    cdef cppclass SGPUParams:
        vector[int] GPUIndices
        size_t memory
cdef extern from "astra/CompositeGeometryManager.h" namespace "astra::CCompositeGeometryManager":
    void setGlobalGPUParams(SGPUParams&)


def credits():
    print("""The ASTRA Toolbox has been developed at the University of Antwerp and CWI, Amsterdam by
 * Prof. dr. Joost Batenburg
 * Prof. dr. Jan Sijbers
 * Dr. Jeroen Bedorf
 * Dr. Folkert Bleichrodt
 * Dr. Andrei Dabravolski
 * Dr. Willem Jan Palenstijn
 * Dr. Daniel Pelt
 * Dr. Tom Roelandts
 * Dr. Alexander Skorikov
 * Dr. Wim van Aarle
 * Dr. Gert Van Gompel
 * Sander van der Maar, MSc.
 * Gert Merckx, MSc.""")


def use_cuda():
    return cudaAvailable()

IF HAVE_CUDA==True:
  def set_gpu_index(idx, memory=0):
    try:
      import collections.abc as abc
    except:
      import collections as abc
    cdef SGPUParams params
    if (not isinstance(idx, abc.Iterable)) or isinstance(idx, (str, bytes)):
        idx = (idx,)
    if memory != 0 and memory < 1024*1024:
        raise AstraError("Setting GPU memory lower than 1MB is not supported")
    params.memory = memory

    # We let Cython convert idx into a std::vector<int>
    params.GPUIndices = idx

    if not params.GPUIndices.empty():
        ret = setGPUIndex(params.GPUIndices[0])
    else:
        ret = True

    # If a single GPU is specified, we clear the globally set GPUIndices in
    # CompositeGeometryManager, and instead rely on the fact that this GPU
    # will be set as the active CUDA device. This lets separate threads
    # set different active GPUs, without the global CompositeGeometryManager
    # state overriding that.
    if params.GPUIndices.size() == 1:
        params.GPUIndices.clear()

    setGlobalGPUParams(params)
    if not ret:
        print("Failed to set GPU " + str(params.GPUIndices[0]))
  def get_gpu_info(idx=-1):
    return wrap_from_bytes(getCudaDeviceString(idx))
ELSE:
  def set_gpu_index(idx, memory=0):
    raise AstraError("CUDA support is not enabled in ASTRA")
  def get_gpu_info(idx=-1):
    raise AstraError("CUDA support is not enabled in ASTRA")

def delete(ids):
    try:
      import collections.abc as abc
    except:
      import collections as abc
    cdef CAstraObjectManagerBase* ptr
    if (not isinstance(ids, abc.Iterable)) or isinstance(ids, (str, bytes)):
        ids = (ids,)
    for i in ids:
        ptr = PyIndexManager.getSingletonPtr().get(i)
        if ptr:
            ptr.remove(i)

def get_type(idx):
    ptr = PyIndexManager.getSingletonPtr().get(idx)
    if ptr:
        return wrap_from_bytes(ptr.getType())
    else:
        return None

def info(ids):
    try:
      import collections.abc as abc
    except:
      import collections as abc
    cdef CAstraObjectManagerBase* ptr
    if (not isinstance(ids, abc.Iterable)) or isinstance(ids, (str, bytes)):
        ids = (ids,)
    for i in ids:
        ptr = PyIndexManager.getSingletonPtr().get(i)
        if ptr:
            s = ptr.getType() + b"\t" + ptr.getInfo(i)
            print(wrap_from_bytes(s))

def has_feature(feature):
    return hasFeature(wrap_to_bytes(feature))
