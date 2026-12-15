#!/bin/bash

set -e

. util.sh

setup_download $MINICONDA $CUDA130 $CUDA131 $CUDA132 $CUDA133 $CUDA134 $CUDA135

podman pull docker.io/library/debian:12

ctr=$(buildah from debian:12)

setup_base
setup_conda
setup_cuda $CUDA130 $CUDA131 $CUDA132 $CUDA133 $CUDA134 $CUDA135
setup_cache_conda cuda-cudart 13.0 13.1 13.2 13.3 13.4 13.5
setup_cache_conda libcufft 12.0.0 12.1.0 12.2.0 12.3.0 12.4.0 12.5.0

buildah commit $ctr astra-build-cuda13

buildah rm $ctr
