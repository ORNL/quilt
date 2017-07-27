#!/bin/bash
#PBS -N buildtest
#PBS -A STF006
#PBS -j oe
#PBS -o /ccs/home/rsankar/quilt/workspace/$PBS_JOBID.txt
#PBS -q titan
#PBS -l nodes=2
#PBS -l walltime=1:00:00

set -x 

date
source /opt/modules/default/init/bash

module load cmake3/3.2.3
export CTEST_SITE="titan.ccs.ornl.gov"

module swap PrgEnv-pgi PrgEnv-gnu
module swap gcc gcc/4.9.3
module load cray-hdf5
export   BOOST_DIR=$HOME/mysw/chester_gcc493/boost-1.61.0
export  KOKKOS_DIR=$HOME/mysw/chester_gcc493/kokkosOMP_9afaa87
export    SILO_DIR=/sw/xk6/silo/4.8/sles11.1_gnu4.5.3
ctest -S $HOME/quilt/examples/scripts/cray_nightly_gnu_openmp.cmake -VV

date
