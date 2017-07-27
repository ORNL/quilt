get_filename_component(QUILT_TEST_ROOT_DIRECTORY "$ENV{HOME}/quilt/workspace/nightly-summitdev-cuda" REALPATH)
set(CTEST_SOURCE_DIRECTORY "${QUILT_TEST_ROOT_DIRECTORY}/quilt/src")
set(CTEST_BINARY_DIRECTORY "${QUILT_TEST_ROOT_DIRECTORY}/build")

set(CTEST_SITE $ENV{CTEST_SITE})
set(CTEST_BUILD_NAME "summitdev-cuda")
set(CTEST_CMAKE_GENERATOR "Unix Makefiles")
set(CTEST_BUILD_FLAGS "-j4")

ctest_start("Nightly")
ctest_submit(PARTS Update Configure Build Test)
