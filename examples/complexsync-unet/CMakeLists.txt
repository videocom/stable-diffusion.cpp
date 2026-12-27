set(TARGET complexsync-unet)

add_executable(${TARGET} main.cpp)
target_link_libraries(${TARGET} PRIVATE ggml)
target_compile_features(${TARGET} PUBLIC c_std_11 cxx_std_17)

include(cs_kernels.cmake)
cs_add_kernels(${TARGET})
