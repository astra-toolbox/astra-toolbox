#!/bin/sh

set -e

BRANCH=master
URL=https://github.com/astra-toolbox/astra-toolbox
CUDA_RPATHS='$ORIGIN/../nvidia/cuda_runtime/lib:$ORIGIN/../nvidia/cufft/lib'

echo "Cloning from ${URL}"
echo "        branch: ${BRANCH}"

cd /root
git clone --depth 1 --branch ${BRANCH} ${URL}

cd astra-toolbox/build/linux

./autogen.sh
for PYTHON_VERSION in 3.11 3.12 3.13 3.14 3.14t 3.15 3.15t ; do
    ./configure --with-python=python${PYTHON_VERSION} \
                --with-cuda=/usr/local/cuda-12.9 \
                --with-install-type=module
    make -j 20 ASTRA_CONFIG=pypi_linux_cuda libastra.la
    patchelf --set-rpath $CUDA_RPATHS .libs/$(source libastra.la; echo $dlname)
    make -j 20 ASTRA_CONFIG=pypi_linux_cuda py
    auditwheel repair --plat manylinux_2_28_x86_64 --exclude "libcudart.so.*" --exclude "libcufft.so.*" python/dist/*.whl
    mv wheelhouse/*.whl /out
    make clean
done
