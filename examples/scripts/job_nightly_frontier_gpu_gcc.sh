#!/bin/bash
#SBATCH -A ENG154
#SBATCH -J quilt_nightly_gpu_gcc
#SBATCH -o /ccs/proj/eng154/quilt_master_nightly/gpu/gcc/log/%x-%j.out
#SBATCH -t 00:30:00
#SBATCH -p batch
#SBATCH -N 1

# This will print all commands to output for help with debugging
set -x

date

# Print node
hostname

# Submit the next nightly
NEXTRUNTIME="$(date --date="tomorrow 4AM" +%Y-%m-%dT%H:%M:%S)"
sbatch -b ${NEXTRUNTIME} /ccs/proj/eng154/quilt_master_nightly/job_nightly_frontier_gpu_gcc.sh

# Load modules
module purge
module load PrgEnv-gnu/8.5.0 Core/24.00 rocm/5.7.1 
module swap gcc-native gcc-native/12.3
module swap cray-mpich cray-mpich/8.1.28
module load cmake/3.23.1
module load boost/1.85.0-mpi
module load kokkos/3.6.00-gpu
module load zlib/1.2.11 hdf5/1.14.3-mpi
module list

echo "Other TPLs"

# Path from user built TPLs
export Eigen3_DIR=/ccs/home/var9668/opt/sw/Eigen/INSTALL

# Use silo path from nightly build until it becomes available
#export SILO_DIR=/ccs/home/var9668/opt/sw/Silo/gcc/INSTALL
export SILO_DIR=/ccs/proj/eng154/opt/sw/silo_nightly/gcc/INSTALL
# For build example, see build.sh under ${SILO_DIR}../build

# ${HOSTNAME} may be login, so set it manually.
export   HOSTNAME=frontier
export CTEST_SITE=frontier

ctest -S /ccs/proj/eng154/quilt_master_nightly/nightly_frontier_gpu_gcc.cmake -VV

date 
