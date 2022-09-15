add_executable(MottleTest MottleTest.C)
target_link_libraries(MottleTest Init CollectiveSingleFile ${LIBRARIESLIST})
add_test(MottleTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 12 ${MPIEXEC_PREFLAGS} MottleTest)
