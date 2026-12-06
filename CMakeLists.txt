cmake_minimum_required(VERSION 3.20)

if(APPLE)
    if(NOT DEFINED CMAKE_OSX_DEPLOYMENT_TARGET OR CMAKE_OSX_DEPLOYMENT_TARGET STREQUAL "")
        if(DEFINED ENV{MACOSX_DEPLOYMENT_TARGET} AND NOT "$ENV{MACOSX_DEPLOYMENT_TARGET}" STREQUAL "")
            set(CMAKE_OSX_DEPLOYMENT_TARGET "$ENV{MACOSX_DEPLOYMENT_TARGET}"
                CACHE STRING "Minimum macOS deployment target" FORCE)
        else()
            set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0"
                CACHE STRING "Minimum macOS deployment target" FORCE)
        endif()
    endif()
endif()

project(metalcv VERSION 0.1.1 LANGUAGES CXX OBJCXX)

if(NOT APPLE)
    message(FATAL_ERROR "metalcv requires macOS on Apple Silicon (Metal + VideoToolbox).")
endif()

if(CMAKE_OSX_DEPLOYMENT_TARGET VERSION_LESS "14.0")
    message(FATAL_ERROR
        "metalcv requires macOS 14.0+ (got CMAKE_OSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}).")
endif()

if(CMAKE_OSX_ARCHITECTURES)
    foreach(_arch IN LISTS CMAKE_OSX_ARCHITECTURES)
        if(NOT _arch STREQUAL "arm64")
            message(FATAL_ERROR
                "metalcv requires Apple Silicon (arm64); unsupported CMAKE_OSX_ARCHITECTURES entry '${_arch}'.")
        endif()
    endforeach()
else()
    string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _metalcv_proc)
    if(NOT (_metalcv_proc STREQUAL "arm64" OR _metalcv_proc STREQUAL "aarch64"))
        message(FATAL_ERROR
            "metalcv requires Apple Silicon (arm64); detected processor '${CMAKE_SYSTEM_PROCESSOR}'.")
    endif()
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_OBJCXX_STANDARD 17)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(METALCV_BUILD_PYTHON "Build the _metalcv nanobind Python extension" ON)
option(METALCV_ENABLE_WARNINGS "Enable -Wall -Wextra compiler warnings" ON)

# ---------------------------------------------------------------------------
# Compile Metal shader into .metallib and embed as C++ header byte array
# ---------------------------------------------------------------------------
find_program(XCRUN_EXECUTABLE xcrun REQUIRED)
find_program(XXD_EXECUTABLE xxd REQUIRED)

set(METAL_SHADER_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/fused_preprocess.metal")
set(METAL_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${METAL_GEN_DIR}")

set(METAL_AIR "${METAL_GEN_DIR}/fused_preprocess.air")
set(METAL_LIB "${METAL_GEN_DIR}/metalcv.metallib")
set(METAL_HDR "${METAL_GEN_DIR}/metalcv_metallib.h")
set(EMBED_SCRIPT "${METAL_GEN_DIR}/embed_metallib.cmake")

file(WRITE "${EMBED_SCRIPT}" [=[
file(SIZE "${INPUT}" FILE_SIZE)
execute_process(
    COMMAND "${XXD}" -i
    INPUT_FILE "${INPUT}"
    OUTPUT_VARIABLE HEX_BYTES
    RESULT_VARIABLE XXD_RES
)
if(NOT XXD_RES EQUAL 0)
    message(FATAL_ERROR "xxd failed converting ${INPUT} to C byte array (exit ${XXD_RES})")
endif()
file(WRITE "${OUTPUT}"
"#pragma once\n\n"
"#include <cstddef>\n"
"#include <cstdint>\n\n"
"namespace metalcv {\n"
"namespace embedded {\n\n"
"inline constexpr uint8_t kFusedPreprocessMetallib[] = {\n"
"${HEX_BYTES}\n"
"};\n\n"
"inline constexpr size_t kFusedPreprocessMetallibSize = ${FILE_SIZE}u;\n\n"
"}  // namespace embedded\n"
"}  // namespace metalcv\n"
)
]=])

add_custom_command(
    OUTPUT "${METAL_AIR}"
    COMMAND "${XCRUN_EXECUTABLE}" -sdk macosx metal "-mmacosx-version-min=${CMAKE_OSX_DEPLOYMENT_TARGET}" -O2 -c "${METAL_SHADER_SRC}" -o "${METAL_AIR}"
    DEPENDS "${METAL_SHADER_SRC}"
    COMMENT "Compiling Metal shader fused_preprocess.metal -> fused_preprocess.air"
    VERBATIM
)

add_custom_command(
    OUTPUT "${METAL_LIB}"
    COMMAND "${XCRUN_EXECUTABLE}" -sdk macosx metallib "${METAL_AIR}" -o "${METAL_LIB}"
    DEPENDS "${METAL_AIR}"
    COMMENT "Linking Metal library fused_preprocess.air -> metalcv.metallib"
    VERBATIM
)

add_custom_command(
    OUTPUT "${METAL_HDR}"
    COMMAND "${CMAKE_COMMAND}"
        "-DXXD=${XXD_EXECUTABLE}"
        "-DINPUT=${METAL_LIB}"
        "-DOUTPUT=${METAL_HDR}"
        -P "${EMBED_SCRIPT}"
    DEPENDS "${METAL_LIB}" "${EMBED_SCRIPT}"
    COMMENT "Embedding metalcv.metallib -> generated/metalcv_metallib.h"
    VERBATIM
)

add_custom_target(metalcv_shaders DEPENDS "${METAL_HDR}")

# ---------------------------------------------------------------------------
# Core C++ / Obj-C++ static library (metalcv::metalcv)
# ---------------------------------------------------------------------------
add_library(metalcv_core STATIC
    src/metal/buffer_pool.mm
    src/metal/metal_processor.mm
    src/decoder/vp9_init.mm
    src/decoder/stream_decoder.mm
    src/decoder/random_decoder.mm
    src/decoder/metalcv_api.mm
    "${METAL_HDR}"
)
add_dependencies(metalcv_core metalcv_shaders)
add_library(metalcv::metalcv ALIAS metalcv_core)

target_include_directories(metalcv_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        "${METAL_GEN_DIR}"
)

target_compile_features(metalcv_core PUBLIC cxx_std_17)

target_compile_options(metalcv_core
    PRIVATE
        $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
        $<$<BOOL:${METALCV_ENABLE_WARNINGS}>:-Wall;-Wextra>
)

target_link_libraries(metalcv_core
    PUBLIC
        "-framework AVFoundation"
        "-framework CoreMedia"
        "-framework CoreVideo"
        "-framework VideoToolbox"
        "-framework Metal"
        "-framework Foundation"
        "-framework CoreFoundation"
        "-framework IOSurface"
)

set_target_properties(metalcv_core PROPERTIES
    EXPORT_NAME metalcv
    OUTPUT_NAME metalcv
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    OBJCXX_STANDARD 17
    OBJCXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)

# ---------------------------------------------------------------------------
# Python nanobind extension module (_metalcv)
# ---------------------------------------------------------------------------
if(METALCV_BUILD_PYTHON)
    find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)

    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE nanobind_ROOT
        RESULT_VARIABLE _nb_cmake_res
    )
    if(NOT _nb_cmake_res EQUAL 0)
        message(FATAL_ERROR "Failed to locate nanobind cmake_dir via ${Python_EXECUTABLE} -m nanobind --cmake_dir")
    endif()
    find_package(nanobind CONFIG REQUIRED)

    nanobind_add_module(
        _metalcv
        NB_STATIC
        NOMINSIZE
        src/bindings/dlpack_export.mm
        src/bindings/module.mm
    )

    target_link_libraries(_metalcv PRIVATE metalcv_core)

    target_compile_options(_metalcv
        PRIVATE
            $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
            $<$<BOOL:${METALCV_ENABLE_WARNINGS}>:-Wall;-Wextra>
    )

    set_target_properties(_metalcv PROPERTIES
        OBJCXX_STANDARD 17
        OBJCXX_STANDARD_REQUIRED ON
        OBJCXX_VISIBILITY_PRESET hidden
    )

    install(TARGETS _metalcv LIBRARY DESTINATION metalcv)
endif()

# ---------------------------------------------------------------------------
# Standalone C++ CMake package install / export (skipped during Python wheel builds)
# ---------------------------------------------------------------------------
if(NOT SKBUILD)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)

    install(TARGETS metalcv_core
        EXPORT metalcvTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    )

    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/metalcv"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    )

    install(EXPORT metalcvTargets
        FILE metalcvTargets.cmake
        NAMESPACE metalcv::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/metalcv"
    )

    set(_cfg_in "${CMAKE_CURRENT_BINARY_DIR}/metalcvConfig.cmake.in")
    file(WRITE "${_cfg_in}"
"@PACKAGE_INIT@\n"
"include(\"\${CMAKE_CURRENT_LIST_DIR}/metalcvTargets.cmake\")\n"
"check_required_components(metalcv)\n"
    )

    configure_package_config_file(
        "${_cfg_in}"
        "${CMAKE_CURRENT_BINARY_DIR}/metalcvConfig.cmake"
        INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/metalcv"
    )

    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/metalcvConfigVersion.cmake"
        VERSION "${PROJECT_VERSION}"
        COMPATIBILITY SameMajorVersion
    )

    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/metalcvConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/metalcvConfigVersion.cmake"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/metalcv"
    )
endif()
