add_executable(DraugrTest DraugrTest.C)
target_link_libraries(DraugrTest Init CollectiveSingleFile ${LIBRARIESLIST})
add_test(DraugrTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 12 ${MPIEXEC_PREFLAGS} DraugrTest)
