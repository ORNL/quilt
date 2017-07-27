#!/bin/bash
source /sw/dtn/environment-modules/3.2.10/rhel7_gcc4.8.2/Modules/3.2.10/init/bash
module load /sw/rhea/modulefiles/cmake/3.6.1
ctest -S /ccs/home/rsankar/quilt/examples/scripts/summitdev_nightly_submit.cmake
