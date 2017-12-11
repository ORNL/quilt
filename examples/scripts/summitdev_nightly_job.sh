#/bin/bash
#BSUB -P STF006SUMMITDEV
#BSUB -J qnightly
#BSUB -o /ccs/home/rsankar/quilt/workspace/nightly.o%J.txt
#BSUB -W 60
#BSUB -nnodes 1
#BSUB -alloc_flags gpudefault
####BSUB -env "all,JOB_FEATURE=gpudefault"

module purge
module load DefApps
module unload xalt
module swap xl gcc/5.4.0
module load git
module load cmake
#module load hdf5
module load cuda
module list

set -x
date
NEXTRUNTIME=`date --date="tomorrow 1AM" +%m:%d:%H:%M`
bsub -b $NEXTRUNTIME /ccs/home/rsankar/quilt/examples/scripts/summitdev_nightly_job.sh

export CTEST_SITE="summitdev.ccs.ornl.gov"
export   BOOST_DIR=$HOME/mysw/summitdev_gcc540/boost-1.61.0
export  KOKKOS_DIR=$HOME/mysw/summitdev_gcc540/kokkosCuda8.0.54_da31444
export    SILO_DIR=$HOME/mysw/summitdev_gcc540/silo-4.10.2
export    HDF5_DIR=$HOME/mysw/summitdev_gcc540/hdf5-1.10.1

EXE=$LS_SUBCWD/Usr/DTMS.out
LAUNCHER=$LS_SUBCWD/run.sh
SIZE=$LSB_DJOB_NUMPROC

ctest -S $HOME/quilt/examples/scripts/summitdev_nightly_cuda.cmake -VV

date
