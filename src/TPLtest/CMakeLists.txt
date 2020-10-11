add_executable(KokkosLambdaTest KokkosLambdaTest.C)
target_link_libraries(KokkosLambdaTest ${LIBRARIESLIST})
add_test(KokkosLambdaTest ${SERIALEXEC} ${SERIALEXEC_PREFLAGS} KokkosLambdaTest)

add_executable(KokkosSubviewTest KokkosSubviewTest.C)
target_link_libraries(KokkosSubviewTest ${LIBRARIESLIST})
add_test(KokkosSubviewTest ${SERIALEXEC} ${SERIALEXEC_PREFLAGS} KokkosSubviewTest)
