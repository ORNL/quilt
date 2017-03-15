add_executable(TricotTest TricotTest.C)
target_link_libraries(TricotTest Init CollectiveSingleFile ${LIBRARIESLIST})

add_test(TricotTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 18 TricotTest)

