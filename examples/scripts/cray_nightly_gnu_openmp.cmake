get_filename_component(QUILT_TEST_ROOT_DIRECTORY "$ENV{HOME}/quilt/workspace/nightly-gnu-openmp" REALPATH)
set(CTEST_SOURCE_DIRECTORY "${QUILT_TEST_ROOT_DIRECTORY}/quilt/src")
set(CTEST_BINARY_DIRECTORY "${QUILT_TEST_ROOT_DIRECTORY}/build")

set(CTEST_SITE $ENV{CTEST_SITE})
set(CTEST_BUILD_NAME "cray-gnu-openmp")
set(CTEST_CMAKE_GENERATOR "Unix Makefiles")
set(CTEST_BUILD_FLAGS "-j1")

SET(ENV{FC} "ftn")

find_program(CTEST_GIT_COMMAND NAMES git)
set(CTEST_UPDATE_COMMAND "${CTEST_GIT_COMMAND}")
set(CTEST_CONFIGURE_COMMAND "${CMAKE_COMMAND} -DCMAKE_BUILD_TYPE:STRING=Release -DBOOST_ROOT=$ENV{BOOST_DIR} -DKOKKOS_DIR=$ENV{KOKKOS_DIR} -DBoost_USE_STATIC_LIBS:BOOL=ON -DSILO_DIR=$ENV{SILO_DIR} -DEigen3_DIR=$ENV{Eigen3_DIR} ${CTEST_SOURCE_DIRECTORY}")

ctest_empty_binary_directory(${CTEST_BINARY_DIRECTORY})
ctest_start("Nightly")
ctest_update()
ctest_configure()
ctest_build()
ctest_test()
ctest_submit()
