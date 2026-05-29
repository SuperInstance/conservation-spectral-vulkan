cmake_minimum_required(VERSION 3.16)
project(conservation-spectral-vulkan VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Find Vulkan (optional — SDK has CPU fallback)
find_package(Vulkan QUIET)

# Find shaderc for runtime GLSL compilation
find_package(PkgConfig)
if(PkgConfig_FOUND)
    pkg_check_modules(SHADERC libshaderc_combined)
endif()

# Compile shaders at build time
set(SHADER_SOURCES
    shaders/laplacian.comp
    shaders/power_iteration.comp
    shaders/conservation.comp
    shaders/fiedler.comp
)

set(SHADER_SPIRV "")
foreach(SHADER ${SHADER_SOURCES})
    get_filename_component(SHADER_NAME ${SHADER} NAME_WE)
    set(SPIRV_FILE "${CMAKE_CURRENT_BINARY_DIR}/${SHADER_NAME}.spv")
    add_custom_command(
        OUTPUT ${SPIRV_FILE}
        COMMAND glslangValidator -V ${CMAKE_CURRENT_SOURCE_DIR}/${SHADER} -o ${SPIRV_FILE}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${SHADER}
        COMMENT "Compiling ${SHADER_NAME}.comp -> ${SHADER_NAME}.spv"
    )
    list(APPEND SHADER_SPIRV ${SPIRV_FILE})
endforeach()

add_custom_target(shaders ALL DEPENDS ${SHADER_SPIRV})

# Library
add_library(conservation_spectral STATIC
    src/vulkan_engine.cpp
)
target_include_directories(conservation_spectral PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
if(Vulkan_FOUND)
    target_link_libraries(conservation_spectral PUBLIC Vulkan::Vulkan)
    target_compile_definitions(conservation_spectral PUBLIC HAS_VULKAN=1)
else()
    message(WARNING "Vulkan not found — building with CPU-only fallback")
endif()
target_compile_definitions(conservation_spectral PRIVATE $<$<CONFIG:Debug>:DEBUG>)

# Test executable
add_executable(test_chord tests/test_chord.cpp)
target_link_libraries(test_chord PRIVATE conservation_spectral)
add_dependencies(test_chord shaders)

# Install
install(TARGETS conservation_spectral test_chord
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)
install(DIRECTORY include/ DESTINATION include)
install(FILES ${SHADER_SPIRV} DESTINATION share/shaders)
