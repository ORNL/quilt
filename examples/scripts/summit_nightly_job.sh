#/bin/bash
#BSUB -P CHM203
#BSUB -J quilt
#BSUB -o /ccs/proj/chm203/quilt_master/workspace/summit_nightly.o%J.txt
#BSUB -W 60
#BSUB -nnodes 1
#BSUB -alloc_flags gpumps

module purge
module load DefApps
module swap xl gcc/11.4.0
module load cuda/11.7.1
module load git
module load cmake/3.27.7
module load hdf5/1.14.3
module load zlib-ng/2.1.4

module list

set -x
date
NEXTRUNTIME=`date --date="tomorrow 1AM" +%m:%d:%H:%M`
bsub -b $NEXTRUNTIME /ccs/proj/chm203/quilt_master/examples/scripts/summit_nightly_job.sh

export HOSTNAME=summit

export  CC=gcc
export CXX=g++

export  BOOST_ROOT=/ccs/home/rsankar/mysw/summit_gcc1140/boost-1.74.0
export  KOKKOS_DIR=/ccs/home/rsankar/mysw/summit_gcc1140/kokkosCuda11.7.1_3.6.01
export    SILO_DIR=/ccs/home/rsankar/mysw/summit_gcc1140/silo-4.11.1

export    HOSTNAME="summit"
export  CTEST_SITE="summit"

ctest -S /ccs/proj/chm203/quilt_master/examples/scripts/summit_nightly_cuda.cmake -VV

date
