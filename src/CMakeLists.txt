cmake_minimum_required (VERSION 3.11)

project (QUILT)
include (CTest)

set(HOSTNAME $ENV{HOSTNAME})
if(NOT HOSTNAME)
  SITE_NAME(HOSTNAME)
endif()

#----------------------------------------------------------------------
#enable_language(Fortran)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

#----------------------------------------------------------------------
set(PROJECT_TPL_DIR ${CMAKE_SOURCE_DIR}/../TPLs)
set(PROJECT_EXAMPLE_DIR ${CMAKE_SOURCE_DIR}/../examples)

#----------------------------------------------------------------------
set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} ${PROJECT_TPL_DIR}/cmake/Modules)
find_package(Kokkos REQUIRED)
link_libraries(Kokkos::kokkos)
find_package(Boost COMPONENTS system mpi serialization program_options REQUIRED)
link_libraries(Boost::system Boost::mpi Boost::serialization Boost::program_options)
find_package(MPI REQUIRED)
link_libraries(MPI::MPI_CXX)
find_package(SILO REQUIRED)
link_libraries(SILO::silo)
find_package(Eigen3 3.3 QUIET)
if(EIGEN3_FOUND)
  link_libraries(Eigen3::Eigen)
endif()
include_directories(SYSTEM ${EIGEN3_INCLUDE_DIRS})

if(${HOSTNAME} MATCHES "^(summit|frontier)")
  find_package(HDF5 REQUIRED)
  link_libraries(hdf5::hdf5)
  find_package(ZLIB REQUIRED)
  link_libraries(ZLIB::ZLIB)
endif()

#----------------------------------------------------------------------
if(CMAKE_COMPILER_IS_GNUCXX)
  set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -ffast-math")
elseif("${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unknown-cuda-version")
endif()

#----------------------------------------------------------------------
if(${HOSTNAME} MATCHES "^(titan|eos|percival)")
  set(SERIALEXEC "aprun")
  set(SERIALEXEC_PREFLAGS "-n1")
  set(MPIEXEC "aprun")
  set(MPIEXEC_NUMPROC_FLAG "-n")
elseif(${HOSTNAME} MATCHES "^summitdev")
  set(SERIALEXEC "jsrun")
  set(SERIALEXEC_PREFLAGS "-p1")
  set(MPIEXEC "jsrun -n1 -g1 -c ALL_CPUS")
  set(MPIEXEC_NUMPROC_FLAG "-a")
elseif(${HOSTNAME} MATCHES "^summit")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} --expt-relaxed-constexpr")
  set(SERIALEXEC "jsrun")
  set(SERIALEXEC_PREFLAGS -n1 -g1 --smpiargs none)
  set(MPIEXEC "jsrun")
  set(MPIEXEC_PREFLAGS -n1 -g1 -c ALL_CPUS)
  set(MPIEXEC_NUMPROC_FLAG "-a")
elseif(${HOSTNAME} MATCHES "^frontier")
  set(SERIALEXEC "srun")
  set(SERIALEXEC_PREFLAGS --gpus 1)
  set(MPIEXEC "srun")
  set(MPIEXEC_PREFLAGS --gpus 1)
  set(MPIEXEC_NUMPROC_FLAG "-n")
endif()

#----------------------------------------------------------------------
link_libraries(${CMAKE_DL_LIBS})
set(LIBRARIESLIST "") #Need to remove this throughout
include_directories(${CMAKE_SOURCE_DIR})

#----------------------------------------------------------------------
message(STATUS "HOSTNAME is " ${HOSTNAME})
message(STATUS "CMAKE_BUILD_TYPE is " ${CMAKE_BUILD_TYPE})
message(STATUS "CMAKE_CXX_FLAGS is " ${CMAKE_CXX_FLAGS})

#----------------------------------------------------------------------
add_subdirectory(TPLtest)
add_subdirectory(FDM)
add_subdirectory(LSM)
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
