include("${CMAKE_CURRENT_SOURCE_DIR}/../complexsync-unet/cs_kernels.cmake")

# The networks and the pipeline, linked into the test programs and into the DLL.
add_library(lipsync-core STATIC
    lsg_core.cpp
    lsg_convnet.cpp
    lsg_fixer.cpp
    lsg_image.cpp
    lsg_ops.cpp
    lsg_pipeline.cpp
    lsg_unet.cpp
    lsg_whisper.cpp)
target_link_libraries(lipsync-core PUBLIC ggml)
target_include_directories(lipsync-core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}" "${CS_KERNELS_DIR}")
target_compile_features(lipsync-core PUBLIC c_std_11 cxx_std_17)
set_target_properties(lipsync-core PROPERTIES POSITION_INDEPENDENT_CODE ON)
cs_add_kernels(lipsync-core)

if (SD_VULKAN)
    set(LSG_GEN "${CMAKE_CURRENT_BINARY_DIR}/shaders")
    set(LSG_HEADERS)
    foreach(NAME lsg_bias_act lsg_blur lsg_warp)
        add_custom_command(OUTPUT "${LSG_GEN}/${NAME}.h"
            COMMAND "${Vulkan_GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -O
                    "${CMAKE_CURRENT_SOURCE_DIR}/vulkan/${NAME}.comp" -o "${LSG_GEN}/${NAME}.spv"
            COMMAND "${CMAKE_COMMAND}" "-DINPUT=${LSG_GEN}/${NAME}.spv" "-DOUTPUT=${LSG_GEN}/${NAME}.h" "-DNAME=${NAME}"
                    -P "${PROJECT_SOURCE_DIR}/cmake/embed_spirv.cmake"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/vulkan/${NAME}.comp" "${PROJECT_SOURCE_DIR}/cmake/embed_spirv.cmake"
            BYPRODUCTS "${LSG_GEN}/${NAME}.spv" VERBATIM)
        list(APPEND LSG_HEADERS "${LSG_GEN}/${NAME}.h")
    endforeach()
    add_custom_target(lipsync-core-lsg-shaders DEPENDS ${LSG_HEADERS})
    add_dependencies(lipsync-core lipsync-core-lsg-shaders)
    target_sources(lipsync-core PRIVATE vulkan/lsg_vulkan.cpp)
endif()

add_executable(lipsync-bench bench.cpp)
target_link_libraries(lipsync-bench PRIVATE lipsync-core)

# The pipeline as one library with a C interface, and a program that drives it.
add_library(lipsync_ggml SHARED lipsync_ggml.cpp)
target_link_libraries(lipsync_ggml PRIVATE lipsync-core)
target_compile_definitions(lipsync_ggml PRIVATE LSG_BUILD)

add_executable(lipsync-cli cli.cpp)
target_link_libraries(lipsync-cli PRIVATE lipsync_ggml)
