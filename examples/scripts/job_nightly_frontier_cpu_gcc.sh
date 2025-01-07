#!/bin/bash
#SBATCH -A ENG154
#SBATCH -J quilt_nightly_cpu_gcc
#SBATCH -o /ccs/proj/eng154/quilt_master_nightly/cpu/gcc/log/%x-%j.out
#SBATCH -t 00:50:00
#SBATCH -p batch
#SBATCH -N 1

# This will print all commands to output for help with debugging
set -x

date

# Print node
hostname

# Submit the next nightly
NEXTRUNTIME="$(date --date="tomorrow 3AM" +%Y-%m-%dT%H:%M:%S)"
sbatch -b ${NEXTRUNTIME} /ccs/proj/eng154/quilt_master_nightly/job_nightly_frontier_cpu_gcc.sh

# Load modules
module purge
module load PrgEnv-gnu-amd/8.5.0 Core/24.00 cmake/3.23.1
module load kokkos/3.6.00-omp
module load zlib/1.2.11 hdf5/1.14.3-mpi
module list

echo "Other TPLs"
# Paths from available modules, but through ums
# Remove after all boost options are made available. 
# Then, use 
# module load boost/1.85.0 
export BOOST_ROOT=/autofs/nccs-svm1_sw/frontier/ums/ums002/E4S/23.05/PrgEnv-gnu/spack/opt/spack/linux-sles15-zen3/gcc-11.2.0/boost-1.82.0-y6jl7m6lmlboxczd3jzbenkastvrmelg

# Path from user built TPLs
export Eigen3_DIR=/ccs/home/var9668/opt/sw/Eigen/INSTALL

# Use silo path from nightly build until it becomes available
#export SILO_DIR=/ccs/home/var9668/opt/sw/Silo/gcc/INSTALL
export SILO_DIR=/ccs/proj/eng154/opt/sw/silo_nightly/gcc/INSTALL

# echo ${HOSTNAME} on frontier node returns login instead of
# frontier. Hence, set it manually.
export   HOSTNAME=frontier
export CTEST_SITE=frontier

ctest -S /ccs/proj/eng154/quilt_master_nightly/nightly_frontier_cpu_gcc.cmake -VV

############# Test silo TPL build here until it becomes available #########
#SILO_SRC_DIR=/ccs/home/var9668/opt/sw/Silo/silo-4.11.1
#SILO_NIGHTLY_DIR=/ccs/proj/eng154/opt/sw/silo_nightly/gcc
#
## Clean up previous build and INSTALL dirs
#rm -r ${SILO_NIGHTLY_DIR}/build/* ${SILO_NIGHTLY_DIR}/INSTALL/*
#
#cd ${SILO_NIGHTLY_DIR}/build
#${SILO_SRC_DIR}/configure CC=cc CXX=CC Fc=ftn --with-hdf5=${OLCF_HDF5_ROOT}/include,${OLCF_HDF5_ROOT}/lib --prefix=${SILO_NIGHTLY_DIR}/INSTALL
#make install
############################################################################

date 
