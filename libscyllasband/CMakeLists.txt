cmake_minimum_required(VERSION 3.20)
project(libscyllasband VERSION 3.4.0 LANGUAGES CXX)

set(SCYLLASBAND_BACKEND "litert" CACHE STRING "Graph runtime linked into libscyllasband: litert, onnx or apple (Core ML and Core AI)")
set_property(CACHE SCYLLASBAND_BACKEND PROPERTY STRINGS litert onnx apple)
option(SCYLLASBAND_BUILD_TOOLS "Build the scyllasband_speak command-line tool" ON)
option(SCYLLASBAND_BUILD_TESTS "Build the native unit tests" ON)

set(SCYLLASBAND_LITERT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/litert/include" CACHE PATH "LiteRT C API headers")
set(SCYLLASBAND_ONNXRUNTIME_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include" CACHE PATH "ONNX Runtime C/C++ headers")

# Staged SDK platform directory: third_party/<sdk>/lib/<platform>/. The lookups below ignore CMAKE_FIND_ROOT_PATH,
# which cross-compiling toolchains (the Android NDK) restrict to their sysroot.
if(ANDROID)
    if(ANDROID_ABI STREQUAL "arm64-v8a")
        set(_scyllasband_platform "android-arm64")
    else()
        set(_scyllasband_platform "android-${ANDROID_ABI}")
    endif()
elseif(APPLE)
    if(CMAKE_OSX_SYSROOT MATCHES "iphonesimulator")
        set(_scyllasband_platform "ios-sim-arm64")
    elseif(CMAKE_SYSTEM_NAME STREQUAL "iOS")
        set(_scyllasband_platform "ios-arm64")
    else()
        set(_scyllasband_platform "macos-arm64")
    endif()
elseif(WIN32)
    set(_scyllasband_platform "windows-x86_64")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    set(_scyllasband_platform "linux-arm64")
else()
    set(_scyllasband_platform "linux-x86_64")
endif()

if(SCYLLASBAND_BACKEND STREQUAL "litert")
    set(_scyllasband_backend_source src/scyllasband_graph_litert.cpp)
    # Pass SCYLLASBAND_LITERT_LIBRARY to use a libLiteRt outside the staged SDK.
    find_library(SCYLLASBAND_LITERT_LIBRARY NAMES LiteRt libLiteRt
        PATHS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/litert/lib/${_scyllasband_platform}" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
    if(NOT EXISTS "${SCYLLASBAND_LITERT_INCLUDE_DIR}/litert/c/litert_compiled_model.h")
        message(FATAL_ERROR "LiteRT headers not found in ${SCYLLASBAND_LITERT_INCLUDE_DIR}.")
    endif()
    if(NOT SCYLLASBAND_LITERT_LIBRARY)
        message(FATAL_ERROR "libLiteRt not found. Stage it under third_party/litert/lib/${_scyllasband_platform} "
                            "(scripts/stage_litert_sdk.py) or pass SCYLLASBAND_LITERT_LIBRARY.")
    endif()
    set(_scyllasband_sdk_include "${SCYLLASBAND_LITERT_INCLUDE_DIR}")
    set(_scyllasband_sdk_library "${SCYLLASBAND_LITERT_LIBRARY}")
    set(_scyllasband_backend_define SCYLLASBAND_WITH_LITERT=1)
elseif(SCYLLASBAND_BACKEND STREQUAL "onnx")
    set(_scyllasband_backend_source src/scyllasband_graph_onnx.cpp)
    # Pass SCYLLASBAND_ONNXRUNTIME_LIBRARY to use an ONNX Runtime outside the staged SDK.
    find_library(SCYLLASBAND_ONNXRUNTIME_LIBRARY NAMES onnxruntime
        PATHS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/lib/${_scyllasband_platform}" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
    if(NOT EXISTS "${SCYLLASBAND_ONNXRUNTIME_INCLUDE_DIR}/onnxruntime_cxx_api.h")
        message(FATAL_ERROR "ONNX Runtime headers not found in ${SCYLLASBAND_ONNXRUNTIME_INCLUDE_DIR}.")
    endif()
    if(NOT SCYLLASBAND_ONNXRUNTIME_LIBRARY)
        message(FATAL_ERROR "libonnxruntime not found. Stage it under third_party/onnxruntime/lib/${_scyllasband_platform} "
                            "or pass SCYLLASBAND_ONNXRUNTIME_LIBRARY.")
    endif()
    set(_scyllasband_sdk_include "${SCYLLASBAND_ONNXRUNTIME_INCLUDE_DIR}")
    set(_scyllasband_sdk_library "${SCYLLASBAND_ONNXRUNTIME_LIBRARY}")
    set(_scyllasband_backend_define SCYLLASBAND_WITH_ONNXRUNTIME=1)
elseif(SCYLLASBAND_BACKEND STREQUAL "apple")
    # Core ML (macOS 15 / iOS 18) and Core AI (macOS 27 / iOS 27, through a Swift bridge; weak-linked so the library
    # still loads on earlier systems). Swift sources need the Ninja or Xcode generator.
    if(NOT APPLE)
        message(FATAL_ERROR "SCYLLASBAND_BACKEND=apple builds only for macOS and iOS.")
    endif()
    enable_language(OBJCXX)
    enable_language(Swift)
    set(_scyllasband_backend_source src/scyllasband_graph_apple.mm apple/Sources/ScyllasBandCoreAI.swift)
    set(_scyllasband_sdk_include "")
    set(_scyllasband_sdk_library "-framework CoreML" "-framework Foundation")
    set(_scyllasband_backend_define SCYLLASBAND_WITH_APPLE=1)
else()
    message(FATAL_ERROR "SCYLLASBAND_BACKEND must be litert, onnx or apple (got '${SCYLLASBAND_BACKEND}').")
endif()
if(SCYLLASBAND_BACKEND STREQUAL "apple")
    set(_scyllasband_sdk_library_dir "")
else()
    get_filename_component(_scyllasband_sdk_library_dir "${_scyllasband_sdk_library}" DIRECTORY)
endif()
message(STATUS "libscyllasband backend: ${SCYLLASBAND_BACKEND} (${_scyllasband_sdk_library})")

option(SCYLLASBAND_SANITIZE "Build everything with AddressSanitizer and UndefinedBehaviorSanitizer (test builds)" OFF)
if(SCYLLASBAND_SANITIZE)
    add_compile_options($<$<COMPILE_LANGUAGE:C,CXX,OBJCXX>:-fsanitize=address,undefined> $<$<COMPILE_LANGUAGE:C,CXX,OBJCXX>:-fno-omit-frame-pointer>)
    add_link_options(-fsanitize=address,undefined)
endif()

# The frontend: text, events, JSON, noise, scores, the song timeline and tone previews. No graph runtime, so it builds and is tested without any SDK.
add_library(scyllasband_frontend STATIC
    src/scyllasband_events.cpp
    src/scyllasband_json.cpp
    src/scyllasband_noise.cpp
    src/scyllasband_score.cpp
    src/scyllasband_song_preview.cpp
    src/scyllasband_song_timeline.cpp
    src/scyllasband_text.cpp
    src/scyllasband_unicode.cpp
)
target_compile_features(scyllasband_frontend PUBLIC cxx_std_17)
target_include_directories(scyllasband_frontend PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src")
set_target_properties(scyllasband_frontend PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # Keep float arithmetic in source order (no fused multiply-add) so results match across platforms.
    target_compile_options(scyllasband_frontend PUBLIC $<$<COMPILE_LANGUAGE:C,CXX,OBJCXX>:-ffp-contract=off>)
endif()

# The engine (graphs through the linked backend), G2P, and the speech and singing orchestration over it; the shared
# library and the engine tests link it.
add_library(scyllasband_core STATIC
    src/scyllasband_engine.cpp
    src/scyllasband_g2p.cpp
    src/scyllasband_song_plan.cpp
    src/scyllasband_song_render.cpp
    src/scyllasband_speech_plan.cpp
    src/scyllasband_speech_stream.cpp
    ${_scyllasband_backend_source}
)
target_compile_features(scyllasband_core PUBLIC cxx_std_17)
target_link_libraries(scyllasband_core PUBLIC scyllasband_frontend)
target_include_directories(scyllasband_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src")
if(SCYLLASBAND_BACKEND STREQUAL "apple")
    target_compile_options(scyllasband_core PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
    set_target_properties(scyllasband_core PROPERTIES Swift_MODULE_NAME ScyllasBandCoreAI)
    target_link_options(scyllasband_core PUBLIC "LINKER:-weak_framework,CoreAI")
endif()
if(_scyllasband_sdk_include)
    target_include_directories(scyllasband_core SYSTEM PRIVATE "${_scyllasband_sdk_include}")
endif()
# C and C++ only: swiftc takes neither NAME=value definitions nor clang's floating-point flags.
target_compile_definitions(scyllasband_core PUBLIC $<$<COMPILE_LANGUAGE:C,CXX,OBJCXX>:${_scyllasband_backend_define};SCYLLASBAND_BUILDING>)
target_link_libraries(scyllasband_core PUBLIC "${_scyllasband_sdk_library}" ${CMAKE_DL_LIBS})
set_target_properties(scyllasband_core PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # Keep float arithmetic in source order (no fused multiply-add) so results match across platforms.
    target_compile_options(scyllasband_core PUBLIC $<$<COMPILE_LANGUAGE:C,CXX,OBJCXX>:-ffp-contract=off>)
endif()

add_library(scyllasband_native SHARED src/scyllasband.cpp src/scyllasband_abi_sing.cpp)
add_library(scyllasband::native ALIAS scyllasband_native)
target_link_libraries(scyllasband_native PRIVATE scyllasband_core)
target_include_directories(scyllasband_native PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
set_target_properties(scyllasband_native PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
)
if(NOT ANDROID)
    set_target_properties(scyllasband_native PROPERTIES
        BUILD_RPATH "${_scyllasband_sdk_library_dir}"
        INSTALL_RPATH "${_scyllasband_sdk_library_dir}"
    )
endif()

if(SCYLLASBAND_BUILD_TOOLS)
    add_executable(scyllasband_speak tools/scyllasband_speak.cpp)
    target_compile_features(scyllasband_speak PRIVATE cxx_std_17)
    target_link_libraries(scyllasband_speak PRIVATE scyllasband::native)
    set_target_properties(scyllasband_speak PROPERTIES BUILD_RPATH "${_scyllasband_sdk_library_dir}")
endif()

if(SCYLLASBAND_BUILD_TESTS)
    include(CTest)
    if(BUILD_TESTING)
        add_executable(scyllasband_unit_test tests/scyllasband_unit_test.cpp)
        target_link_libraries(scyllasband_unit_test PRIVATE scyllasband_core)
        set_target_properties(scyllasband_unit_test PROPERTIES BUILD_RPATH "${_scyllasband_sdk_library_dir}")
        foreach(_scyllasband_suite events durations context delivery sentences segments normalizer unicode targets singing records v5 v5_2 v5_3)
            add_test(NAME scyllasband_${_scyllasband_suite}
                     COMMAND scyllasband_unit_test ${_scyllasband_suite} "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
        endforeach()

        # ABI compatibility with 3.0.0: layouts of the 3.0.0 types and every 3.0.0 symbol exported (POSIX: dlopen).
        if(NOT WIN32)
            enable_language(C)
            add_executable(scyllasband_abi_test tests/scyllasband_abi_test.c)
            target_include_directories(scyllasband_abi_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
            target_link_libraries(scyllasband_abi_test PRIVATE ${CMAKE_DL_LIBS})
            add_test(NAME scyllasband_abi
                     COMMAND scyllasband_abi_test "$<TARGET_FILE:scyllasband_native>" "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
        endif()

        # Frontend modules alone (no SDK): configure with -DSCYLLASBAND_SANITIZE=ON to run them under ASan and UBSan.
        add_executable(scyllasband_frontend_test tests/scyllasband_frontend_test.cpp)
        target_link_libraries(scyllasband_frontend_test PRIVATE scyllasband_frontend)
        foreach(_scyllasband_suite noise score timeline preview gate)
            add_test(NAME scyllasband_frontend_${_scyllasband_suite}
                     COMMAND scyllasband_frontend_test ${_scyllasband_suite} "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
        endforeach()

        # Native vs Python reference on a real bundle: configure with SCYLLASBAND_PARITY_BUNDLE (a bundle of this
        # build's flavor) and SCYLLASBAND_PARITY_PYTHON (an interpreter with numpy and onnxruntime or ai-edge-litert).
        set(SCYLLASBAND_PARITY_BUNDLE "" CACHE PATH "Bundle for the parity test")
        set(SCYLLASBAND_PARITY_PYTHON "" CACHE FILEPATH "Python for the parity test")
        if(SCYLLASBAND_PARITY_BUNDLE AND SCYLLASBAND_PARITY_PYTHON)
            add_test(NAME scyllasband_parity
                     COMMAND "${SCYLLASBAND_PARITY_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/parity_harness.py"
                             --library "$<TARGET_FILE:scyllasband_native>" --bundle "${SCYLLASBAND_PARITY_BUNDLE}")
            set_tests_properties(scyllasband_parity PROPERTIES
                ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/.."
                TIMEOUT 3600)
        endif()
    endif()
endif()
