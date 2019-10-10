#!/bin/bash
#PBS -N quiltn
#PBS -A CMB132
#PBS -j oe
#PBS -o /ccs/home/rsankar/quilt/workspace/eos_nightly.$PBS_JOBID.txt
#PBS -q eos
#PBS -l nodes=2
#PBS -l walltime=1:00:00

source /sw/xc30/environment-modules/3.2.10.5/sles11.3_gnu4.9.0/init/bash
module list
module swap PrgEnv-intel PrgEnv-gnu
module swap gcc gcc/6.3.0
module load cray-hdf5
module load cmake3/3.2.3
module list

set -x 

date
export CTEST_SITE="eos.ccs.ornl.gov"
export OMP_PROC_BIND=true
export   BOOST_DIR=$HOME/mysw/eos_gcc630/boost-1.61.0
export  KOKKOS_DIR=$HOME/mysw/eos_gcc630/kokkosOMP_d3a9419
export    SILO_DIR=$HOME/mysw/eos_gcc630/silo-4.10.2
export  Eigen3_DIR=$HOME/mysw/eos_gcc630/Eigen3.3.4
ctest -S $HOME/quilt/examples/scripts/cray_nightly_gnu_openmp.cmake -VV

date
