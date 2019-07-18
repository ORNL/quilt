cmake_minimum_required (VERSION 3.2)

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
include_directories(SYSTEM ${KOKKOS_INCLUDE_DIRS})
find_package(BLAS)
find_package(LAPACK)
find_package(Boost COMPONENTS system filesystem mpi serialization program_options REQUIRED)
include_directories(SYSTEM ${Boost_INCLUDE_DIRS})
find_package(MPI REQUIRED)
find_package(silo REQUIRED)
include_directories(${SILO_INCLUDE_DIRS})
find_package(HDF5 REQUIRED)
include_directories(${HDF5_INCLUDE_DIRS})
find_package(Eigen3 3.3)
include_directories(SYSTEM ${EIGEN3_INCLUDE_DIRS})

add_definitions(-DBOOST_NO_AUTO_PTR)

#----------------------------------------------------------------------
if(QUILT_USE_CUDA)
  set(CMAKE_CXX_COMPILER ${KOKKOS_DIR}/bin/nvcc_wrapper)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Xcudafe --diag_suppress=esa_on_defaulted_function_ignored")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Xcudafe --diag_suppress=initialization_not_reachable")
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
if(${HOSTNAME} MATCHES "^(titan|eos|percival)")
  set(SERIALEXEC "aprun")
  set(SERIALEXEC_PREFLAGS "-n1")
  set(MPIEXEC "aprun")
  set(MPIEXEC_NUMPROC_FLAG "-n")
  set(LAPACK_LIBRARIES "") #Compiler brings this in
elseif(${HOSTNAME} MATCHES "^summitdev")
  set(SERIALEXEC "jsrun")
  set(SERIALEXEC_PREFLAGS "-p1")
  set(MPIEXEC "jsrun -n1 -g1 -c ALL_CPUS")
  set(MPIEXEC_NUMPROC_FLAG "-a")
elseif(${HOSTNAME} MATCHES "^summit")
  set(SERIALEXEC "jsrun")
  set(SERIALEXEC_PREFLAGS -n1 -g1 --smpiargs none)
  set(MPIEXEC "jsrun")
  set(MPIEXEC_PREFLAGS -n1 -g1 -c ALL_CPUS)
  set(MPIEXEC_NUMPROC_FLAG "-a")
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
add_subdirectory(IBM)
add_subdirectory(init)
add_subdirectory(IO)
add_subdirectory(analysis)

#----------------------------------------------------------------------
add_library(Limestone Utils.C RunParams.C)

add_executable(LevelSetTest LevelSet.C)
target_link_libraries(LevelSetTest Init CollectiveSingleFile Limestone ${LIBRARIESLIST})
set_property(TARGET LevelSetTest APPEND PROPERTY COMPILE_DEFINITIONS BLOCKNX=33 BLOCKNY=33 BLOCKNZ=1)
add_test(LevelSetTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS} LevelSetTest -i ${PROJECT_EXAMPLE_DIR}/inputs/cvi_p4.txt)

add_executable(SingleVortexTest SingleVortexTest.C)
target_link_libraries(SingleVortexTest Init CollectiveSingleFile Limestone ${LIBRARIESLIST})
add_test(SingleVortexCITest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS} SingleVortexTest -i ${PROJECT_EXAMPLE_DIR}/inputs/shearfieldinput128_10steps.txt)

add_executable(PotentialFlow PotentialFlow.C)
target_link_libraries(PotentialFlow Init CollectiveSingleFile Limestone ${LIBRARIESLIST})

add_executable(Grow Grow.C)
target_link_libraries(Grow CollectiveSingleFile Limestone ${LIBRARIESLIST})

add_executable(Diffuse Diffuse.C)
target_link_libraries(Diffuse CollectiveSingleFile Limestone ${LIBRARIESLIST})

add_executable(ChoppTest ChoppTest.C)
target_link_libraries(ChoppTest Init Limestone ${LIBRARIESLIST})
add_test(ChoppTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS} ChoppTest)

add_executable(calcArea calcArea.C)
target_link_libraries(calcArea Init Limestone ${LIBRARIESLIST})
#add_test(calcArea ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS} calcArea -i)

add_executable(StationaryDropTest StationaryDropTest.C)
target_link_libraries(StationaryDropTest Init CollectiveSingleFile Limestone ${LIBRARIESLIST})
add_test(StationaryDropTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS} StationaryDropTest -i ${PROJECT_EXAMPLE_DIR}/inputs/stationarydrop.txt)

add_executable(OscillatingDropTest OscillatingDrop.C)
target_link_libraries(OscillatingDropTest Init CollectiveSingleFile Limestone ${LIBRARIESLIST})
add_test(OscillatingDropTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS} OscillatingDropTest -i ${PROJECT_EXAMPLE_DIR}/inputs/oscillatingdrop.txt)

add_executable(PorousMediaTest PorousMediaTest.C)
target_link_libraries(PorousMediaTest Init CollectiveSingleFile Limestone ${LIBRARIESLIST})
add_test(PorousMediaTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS} PorousMediaTest -i ${PROJECT_EXAMPLE_DIR}/inputs/porousmedia.txt)

add_executable(DendriteTest DendriteTest.C)
target_link_libraries(DendriteTest Init CollectiveSingleFile Limestone ${LIBRARIESLIST})
add_test(DendriteTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS} DendriteTest -i ${PROJECT_EXAMPLE_DIR}/inputs/dendritetestCI.txt)
