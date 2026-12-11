#!/bin/bash

set -e

. util.sh

setup_download $CUDA129
setup_download $CUDA133

podman pull quay.io/pypa/manylinux_2_28_x86_64

ctr=$(buildah from quay.io/pypa/manylinux_2_28_x86_64:latest)

setup_cuda $CUDA129
setup_cuda $CUDA133

buildah run $ctr manylinux-interpreters ensure cp311-cp311 cp312-cp312 cp313-cp313 cp314-cp314 cp314-cp314t cp315-cp315 cp315-cp315t
#buildah run $ctr pipx upgrade auditwheel
setup_pip_install python3.11 setuptools wheel numpy six Cython scipy
setup_pip_install python3.12 setuptools wheel numpy six Cython scipy
setup_pip_install python3.13 setuptools wheel numpy six Cython scipy
setup_pip_install python3.14 setuptools wheel numpy six Cython scipy
setup_pip_install python3.14t setuptools wheel numpy six Cython scipy
setup_pip_install python3.15 setuptools wheel numpy six Cython scipy
setup_pip_install python3.15t setuptools wheel numpy six Cython scipy

buildah commit $ctr astra-build-manylinux

buildah rm $ctr
