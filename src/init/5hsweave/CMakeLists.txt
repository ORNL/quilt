add_executable(AssembleSingleLayer AssembleSingleLayer.C)
target_link_libraries(AssembleSingleLayer ${LIBRARIESLIST})

add_executable(TranslateLayers TranslateLayers.C)
target_link_libraries(TranslateLayers ${LIBRARIESLIST})

add_executable(AssembleLayers AssembleLayers.C)
target_link_libraries(AssembleLayers CollectiveSingleFile ${LIBRARIESLIST})

