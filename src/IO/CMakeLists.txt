file (MAKE_DIRECTORY "${PROJECT_BINARY_DIR}/data")

add_library(CollectiveSingleFile CollectiveSingleFile.C)

add_executable(CollectiveSingleFileTest CollectiveSingleFileTest.C)
target_link_libraries(CollectiveSingleFileTest Init CollectiveSingleFile ${LIBRARIESLIST})
add_test(CollectiveSingleFileTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 6 ${MPIEXEC_PREFLAGS} CollectiveSingleFileTest)

if(EIGEN3_FOUND)
  add_executable(distanceSTL distanceSTL.C Steel.C)
  target_link_libraries(distanceSTL Limestone CollectiveSingleFile ${LIBRARIESLIST})
  add_test(distanceSTL ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS} distanceSTL
                -i ${PROJECT_EXAMPLE_DIR}/inputs/distanceSTL.txt -s ${PROJECT_EXAMPLE_DIR}/inputs/plain.stl)
ENDIF()

