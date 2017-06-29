cmake_minimum_required (VERSION 2.8)

project (QUILT)
include (CTest)

#----------------------------------------------------------------------
enable_language(Fortran)

#----------------------------------------------------------------------
set(PROJECT_TPL_DIR ${CMAKE_SOURCE_DIR}/../TPLs)
set(PROJECT_EXAMPLE_DIR ${CMAKE_SOURCE_DIR}/../examples)

#----------------------------------------------------------------------
set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} ${PROJECT_TPL_DIR}/cmake/Modules)
find_package(kokkos REQUIRED)
include_directories(${KOKKOS_INCLUDE_DIRS})
find_package(BLAS)
find_package(LAPACK)
find_package(Boost COMPONENTS system mpi serialization program_options REQUIRED)
include_directories(${Boost_INCLUDE_DIRS})
find_package(MPI REQUIRED)
find_package(silo)
include_directories(${SILO_INCLUDE_DIRS})
find_package(HDF5)
include_directories(${HDF5_INCLUDE_DIRS})

#----------------------------------------------------------------------
if(QUILT_USE_CUDA)
  set(CMAKE_CXX_COMPILER ${KOKKOS_DIR}/bin/nvcc_wrapper)
endif()

include_directories(${MPI_CXX_INCLUDE_PATH})
set(CMAKE_CXX_COMPILE_FLAGS ${CMAKE_CXX_COMPILE_FLAGS} ${MPI_CXX_COMPILE_FLAGS})

if(CMAKE_COMPILER_IS_GNUCXX)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pedantic -std=c++11 -fopenmp")
  set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -ffast-math")
elseif("${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++11")
elseif("${CMAKE_CXX_COMPILER_ID}" STREQUAL "Intel")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++11 -fopenmp")
  set(CMAKE_Fortran_FLAGS "${CMAKE_Fortran_FLAGS} -fopenmp")
endif()

#----------------------------------------------------------------------
set(HOSTNAME $ENV{HOSTNAME})
if(NOT HOSTNAME)
  SITE_NAME(HOSTNAME)
endif()
if(${HOSTNAME} MATCHES "^eos")
  set(SERIALEXEC "aprun")
  set(MPIEXEC "aprun")
  set(MPIEXEC_NUMPROC_FLAG "-n")
  set(LAPACK_LIBRARIES "") #Compiler brings this in
elseif(${HOSTNAME} MATCHES "^cori$")
  set(SERIALEXEC "srun")
  set(MPIEXEC "srun")
  set(MPIEXEC_NUMPROC_FLAG "-n")
  set(LAPACK_LIBRARIES "") #Compiler brings this in
endif()

#----------------------------------------------------------------------
set(LIBRARIESLIST ${LAPACK_LIBRARIES} ${Boost_LIBRARIES} ${KOKKOS_LIBRARIES} ${MPI_CXX_LIBRARIES}
                  ${SILO_LIBRARIES} ${HDF5_LIBRARIES} ${CMAKE_DL_LIBS})
include_directories(${CMAKE_SOURCE_DIR})

#----------------------------------------------------------------------
message(STATUS "HOSTNAME is " ${HOSTNAME})
message(STATUS "CMAKE_BUILD_TYPE is " ${CMAKE_BUILD_TYPE})

#----------------------------------------------------------------------
add_subdirectory(FDM)
add_subdirectory(init)
add_subdirectory(IO)
add_subdirectory(analysis)

#----------------------------------------------------------------------
add_library(Limestone Utils.C RunParams.C)

add_executable(LevelSetTest LevelSet.C)
target_link_libraries(LevelSetTest Init CollectiveSingleFile Limestone ${LIBRARIESLIST})
set_property(TARGET LevelSetTest APPEND PROPERTY COMPILE_DEFINITIONS BLOCKNX=33 BLOCKNY=33 BLOCKNZ=1)
add_test(LevelSetTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 4 LevelSetTest -i ${PROJECT_EXAMPLE_DIR}/inputs/cvi_p4.txt)

add_executable(SingleVortexTest SingleVortexTest.C)
target_link_libraries(SingleVortexTest Init CollectiveSingleFile Limestone ${LIBRARIESLIST})
add_test(SingleVortexNightlyTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 16 SingleVortexTest -i ${PROJECT_EXAMPLE_DIR}/inputs/shearfieldinput128.txt)
set_tests_properties(SingleVortexNightlyTest PROPERTIES TIMEOUT 3600)

add_test(SingleVortexCITest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 16 SingleVortexTest -i ${PROJECT_EXAMPLE_DIR}/inputs/shearfieldinput128_10steps.txt)

