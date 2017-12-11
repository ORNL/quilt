# module for Eigen3
include(FindPackageHandleStandardArgs)

IF(NOT Eigen3_DIR)
   SET(Eigen3_DIR "${CMAKE_SOURCE_DIR}/../TPLs/Eigen3")
ENDIF()

find_path(
    EIGEN3_INCLUDE_DIR signature_of_eigen3_matrix_library
    HINTS ${Eigen3_DIR}
    PATH_SUFFIXES include/eigen3
)

find_package_handle_standard_args(
    EIGEN3  DEFAULT_MSG
    EIGEN3_INCLUDE_DIR
)

IF(EIGEN3_FOUND)
  SET(EIGEN3_INCLUDE_DIRS
      ${EIGEN3_INCLUDE_DIR}
  )
  mark_as_advanced(EIGEN3_INCLUDE_DIRS)
ELSE()
  SET(Eigen3_DIR "" CACHE PATH
    "An optional hint to the Eigen3 installation directory"
    )
ENDIF()
