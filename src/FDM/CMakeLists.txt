add_executable(PiqueTest PiqueTest.F90 PiqueTest_interface.C)
target_compile_definitions(PiqueTest PRIVATE STRX=1 STRY=1 STRZ=1 ENDX=21 ENDY=39 ENDZ=19 STRV=1 ENDV=4)
target_link_libraries(PiqueTest ${LIBRARIESLIST})
add_test(PiqueTest ${SERIALEXEC} PiqueTest)

add_executable(GossamerTest GossamerTest.C)
target_link_libraries(GossamerTest Init ${LIBRARIESLIST})
add_test(GossamerTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 8 GossamerTest)

add_executable(IkatTest IkatTest.C)
target_link_libraries(IkatTest Init CollectiveSingleFile ${LIBRARIESLIST})
add_test(IkatTest ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 18 IkatTest)
