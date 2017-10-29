file (MAKE_DIRECTORY "${PROJECT_BINARY_DIR}/data")

add_library(CollectiveSingleFile CollectiveSingleFile.C)

add_executable(CollectiveSingleFileTest CollectiveSingleFileTest.C)
target_link_libraries(CollectiveSingleFileTest Init CollectiveSingleFile ${LIBRARIESLIST})

add_test(CollectiveSingleFileTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 6 ${MPIEXEC_PREFLAGS} CollectiveSingleFileTest)

