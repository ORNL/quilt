get_filename_component(QUILT_TEST_ROOT_DIRECTORY "/ccs/proj/eng154/quilt_master_nightly" REALPATH)
set(CTEST_SOURCE_DIRECTORY "${QUILT_TEST_ROOT_DIRECTORY}/quilt/src")
set(CTEST_BINARY_DIRECTORY "${QUILT_TEST_ROOT_DIRECTORY}/gpu/gcc/build")

set(CTEST_SITE $ENV{CTEST_SITE})
set(CTEST_BUILD_NAME "frontier-gpu-gcc")
set(CTEST_CMAKE_GENERATOR "Unix Makefiles")
set(CTEST_BUILD_FLAGS "-j8")

find_program(CTEST_GIT_COMMAND NAMES git)
set(CTEST_UPDATE_COMMAND "${CTEST_GIT_COMMAND}")

# Configure command
set(CTEST_CONFIGURE_COMMAND "${CMAKE_COMMAND} ${CTEST_SOURCE_DIRECTORY} \
-DCMAKE_BUILD_TYPE:STRING=Release \
-DSILO_DIR=$ENV{SILO_DIR} \
-DBOOST_ROOT=$ENV{BOOST_ROOT} \
-DEigen3_DIR=$ENV{Eigen3_DIR} \
-DCMAKE_CXX_COMPILER=hipcc \
")

ctest_empty_binary_directory(${CTEST_BINARY_DIRECTORY})
ctest_start("Nightly")
ctest_update()
ctest_configure()
ctest_build()
ctest_test()
ctest_submit()
