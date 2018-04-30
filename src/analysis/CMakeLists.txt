add_executable(TricotTest TricotTest.C)
target_link_libraries(TricotTest Init CollectiveSingleFile ${LIBRARIESLIST})
add_test(TricotTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 18 ${MPIEXEC_PREFLAGS} TricotTest)

add_executable(HedronTest HedronTest.C)
target_link_libraries(HedronTest Init CollectiveSingleFile Limestone ${LIBRARIESLIST})
add_test(HedronTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 8 ${MPIEXEC_PREFLAGS} HedronTest)

add_executable(TricotAreaTest TricotAreaTest.C)
target_link_libraries(TricotAreaTest Init CollectiveSingleFile Limestone ${LIBRARIESLIST})
add_test(TricotAreaTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 8 ${MPIEXEC_PREFLAGS} TricotAreaTest)
