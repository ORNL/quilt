add_executable(DenimTest DenimTest.C)
target_link_libraries(DenimTest ${LIBRARIESLIST})

add_test(DenimPeriodicTest    ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 8 ${MPIEXEC_PREFLAGS} DenimTest --mx 3 --my 5 --mz 3 --permerr 1e-3)
add_test(DenimNonPeriodicTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 8 ${MPIEXEC_PREFLAGS} DenimTest --mx 3.4 --my 3.9 --mz 2.2 --permerr 1e-2)

#add_executable(PiqueTest PiqueTest.F90 PiqueTest_interface.C)
#target_compile_definitions(PiqueTest PRIVATE STRX=1 STRY=1 STRZ=1 ENDX=21 ENDY=39 ENDZ=19 STRV=1 ENDV=4)
#target_link_libraries(PiqueTest ${LIBRARIESLIST})
#add_test(PiqueTest ${SERIALEXEC} ${SERIALEXEC_PREFLAGS} PiqueTest)

add_executable(GossamerTest GossamerTest.C)
target_link_libraries(GossamerTest Init ${LIBRARIESLIST})
add_test(GossamerTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 8 ${MPIEXEC_PREFLAGS} GossamerTest)

add_executable(IkatTest IkatTest.C)
target_link_libraries(IkatTest Init CollectiveSingleFile ${LIBRARIESLIST})
add_test(IkatTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 18 ${MPIEXEC_PREFLAGS} IkatTest)

add_executable(BurlapTest BurlapTest.C)
target_link_libraries(BurlapTest Init CollectiveSingleFile ${LIBRARIESLIST})
add_test(BurlapTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 8 ${MPIEXEC_PREFLAGS} BurlapTest)

add_executable(LegranditeTest LegranditeTest.C)
target_link_libraries(LegranditeTest ${LIBRARIESLIST})
add_test(LegranditeTest ${SERIALEXEC} ${SERIALEXEC_PREFLAGS} LegranditeTest)

add_executable(ScorzaliteTest ScorzaliteTest.C)
target_link_libraries(ScorzaliteTest Init CollectiveSingleFile ${LIBRARIESLIST})
add_test(ScorzaliteTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 8 ${MPIEXEC_PREFLAGS} ScorzaliteTest)

add_executable(HopsackTest HopsackTest.C)
target_link_libraries(HopsackTest Init CollectiveSingleFile ${LIBRARIESLIST})
add_test(HopsackTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 8 ${MPIEXEC_PREFLAGS} HopsackTest)

add_executable(BauxiteTest BauxiteTest.C)
target_link_libraries(BauxiteTest Limestone ${LIBRARIESLIST})
add_test(BauxiteTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 8 ${MPIEXEC_PREFLAGS} BauxiteTest)

add_executable(PearliteTest PearliteTest.C)
target_link_libraries(PearliteTest Limestone ${LIBRARIESLIST})
add_test(PearliteTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 8 ${MPIEXEC_PREFLAGS} PearliteTest)

add_executable(FazeTest FazeTest.C)
target_link_libraries(FazeTest Init ${LIBRARIESLIST})
add_test(FazeTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS} FazeTest)

add_executable(SuedeTest SuedeTest.C)
target_link_libraries(SuedeTest Init ${LIBRARIESLIST})
add_test(SuedeTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS} SuedeTest)

add_executable(GothamTest GothamTest.C)
target_link_libraries(GothamTest Init ${LIBRARIESLIST})
add_test(GothamTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS} GothamTest)

add_executable(HaegherTest HaegherTest.C)
target_link_libraries(HaegherTest Init ${LIBRARIESLIST})
add_test(HaegherTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS} HaegherTest)
