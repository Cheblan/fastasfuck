cmake_minimum_required(VERSION 3.28)

# --- toolchain -----------------------------------------------------------------
# Everything here runs before project(): that runs CMake's compiler ABI check, which already compiles and links a
# trivial C++ program with the compiler and flags chosen below.
#
# FAF_ROCM_ROOT: the ROCm install. Its clang compiles host and device alike. Set it with
# -DFAF_ROCM_ROOT=PATH or the FAF_ROCM_ROOT environment variable; defaults to Arch Linux native /opt/rocm.
# The compiler follows from it (lib/llvm/bin/clang++) unless CMAKE_CXX_COMPILER is given.
if(NOT "$ENV{FAF_ROCM_ROOT}" STREQUAL "")
    set(faf_rocm_default "$ENV{FAF_ROCM_ROOT}")
    set(faf_rocm_from "the FAF_ROCM_ROOT environment variable")
elseif(EXISTS "/opt/rocm/include/hip/hip_runtime.h")
    set(faf_rocm_default "/opt/rocm")
    set(faf_rocm_from "native system /opt/rocm")
else()
    set(faf_rocm_default "$ENV{HOME}/tools/therock-tarball/install")
    set(faf_rocm_from "the default")
endif()
set(FAF_ROCM_ROOT "${faf_rocm_default}" CACHE PATH "ROCm install (its clang builds everything)")
if(NOT EXISTS "${FAF_ROCM_ROOT}/include/hip/hip_runtime.h")
    message(FATAL_ERROR "FAF_ROCM_ROOT=${FAF_ROCM_ROOT} (from ${faf_rocm_from} or the cache) has no "
                        "include/hip/hip_runtime.h. Install native Arch Linux packages (pacman -S rocm-hip-sdk) or point at yours with "
                        "-DFAF_ROCM_ROOT=PATH or the FAF_ROCM_ROOT environment variable.")
endif()
# C (only the vendored libwebp decoder, third_party/libwebp): the same clang, never the system cc.
if(NOT DEFINED CACHE{CMAKE_C_COMPILER})
    set(CMAKE_C_COMPILER "${FAF_ROCM_ROOT}/lib/llvm/bin/clang")
endif()
if(NOT DEFINED CACHE{CMAKE_CXX_COMPILER})
    set(CMAKE_CXX_COMPILER "${FAF_ROCM_ROOT}/lib/llvm/bin/clang++")
    if(NOT EXISTS "${CMAKE_CXX_COMPILER}")
        message(FATAL_ERROR "FAF_ROCM_ROOT=${FAF_ROCM_ROOT} has no lib/llvm/bin/clang++")
    endif()
endif()

# Host C++ stdlib: The ROCm clang uses native GCC install libstdc++.
#   FAF_GCC_INSTALL_DIR: the GCC install to use instead (clang --gcc-install-dir), e.g.
#     /usr/lib/gcc/x86_64-pc-linux-gnu/14 - the directory holding that GCC's crtbegin.o.
#   On Arch Linux: native GCC / libstdc++ headers are used directly.
# $CXXFLAGS is kept: a normal CMAKE_CXX_FLAGS set here shadows the cache entry project() fills from it.
set(FAF_GCC_INSTALL_DIR "" CACHE PATH "GCC install whose C++ stdlib clang uses (--gcc-install-dir); empty = clang's choice")
set(FAF_BREW_GCC_ROOT "/home/linuxbrew/.linuxbrew" CACHE PATH "Linuxbrew prefix providing gcc-15's C++ stdlib")
set(FAF_BREW_CXX_INCLUDE "${FAF_BREW_GCC_ROOT}/include/c++/15")
if(FAF_GCC_INSTALL_DIR)
    if(NOT EXISTS "${FAF_GCC_INSTALL_DIR}/crtbegin.o")
        message(FATAL_ERROR "FAF_GCC_INSTALL_DIR=${FAF_GCC_INSTALL_DIR} has no crtbegin.o - expected a GCC "
                            "install directory such as /usr/lib/gcc/x86_64-pc-linux-gnu/14 (g++-14 -print-libgcc-file-name "
                            "prints a file in it)")
    endif()
    set(CMAKE_CXX_FLAGS "$ENV{CXXFLAGS} --gcc-install-dir=${FAF_GCC_INSTALL_DIR}")
    set(faf_stdlib_from "FAF_GCC_INSTALL_DIR=${FAF_GCC_INSTALL_DIR}")
elseif(EXISTS "${FAF_BREW_CXX_INCLUDE}/vector")
    set(CMAKE_CXX_FLAGS "$ENV{CXXFLAGS} -isystem${FAF_BREW_CXX_INCLUDE} -isystem${FAF_BREW_CXX_INCLUDE}/x86_64-pc-linux-gnu")
    set(CMAKE_EXE_LINKER_FLAGS "-L${FAF_BREW_GCC_ROOT}/lib/gcc/15")
    set(faf_stdlib_from "Linuxbrew gcc-15 at ${FAF_BREW_GCC_ROOT}")
else()
    set(faf_stdlib_from "the GCC install clang found")
endif()

project(faf LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)   # no C++20 modules; CMake 3.28 would otherwise want clang-scan-deps
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# --- ROCm --------------------------------------------------------------------
# No hipcc, no CMake HIP language: HIP sources are plain CXX sources compiled
# with `-x hip --offload-arch=...`. Host-only files that call the HIP runtime
# API only need the headers and __HIP_PLATFORM_AMD__. gfx1151 is the only
# shipping target; gfx1100 exists only as a local dev-loop build for
# correctness checks (xtx-dev preset).
set(FAF_GPU_ARCH "gfx1151" CACHE STRING "Device code target (gfx1151 ships; gfx1100 = local dev only)")
string(FIND "${CMAKE_CXX_COMPILER}" "${FAF_ROCM_ROOT}/" faf_compiler_at)
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR NOT faf_compiler_at EQUAL 0)
    message(FATAL_ERROR "CMAKE_CXX_COMPILER must be the ROCm clang under FAF_ROCM_ROOT=${FAF_ROCM_ROOT} "
                        "(got ${CMAKE_CXX_COMPILER}, ${CMAKE_CXX_COMPILER_ID}). If you changed FAF_ROCM_ROOT, "
                        "delete the build directory (${CMAKE_BINARY_DIR}): it keeps the compiler of its first configure.")
endif()
message(STATUS "ROCm at ${FAF_ROCM_ROOT}")

# The host C++ stdlib must parse with this clang the way host-only files use it - after HIP's headers (see "Host C++
# stdlib" above and common/hip_runtime.hpp): fail here, with the remedy, rather than 20 files into the build.
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_INCLUDES "${CMAKE_SOURCE_DIR}" "${FAF_ROCM_ROOT}/include")
set(CMAKE_REQUIRED_DEFINITIONS -D__HIP_PLATFORM_AMD__)
unset(FAF_HOST_STDLIB_OK CACHE)   # re-checked every configure, so a fix (FAF_GCC_INSTALL_DIR) is seen
check_cxx_source_compiles("#include \"common/hip_runtime.hpp\"
#include <chrono>
#include <memory>
#include <string>
#include <thread>
int main() { return 0; }" FAF_HOST_STDLIB_OK)
unset(CMAKE_REQUIRED_INCLUDES)
unset(CMAKE_REQUIRED_DEFINITIONS)
if(NOT FAF_HOST_STDLIB_OK)
    separate_arguments(faf_flags UNIX_COMMAND "${CMAKE_CXX_FLAGS}")
    execute_process(COMMAND ${CMAKE_COMMAND} -E echo "#include <version>\n_GLIBCXX_RELEASE"
                    COMMAND ${CMAKE_CXX_COMPILER} ${faf_flags} -std=c++20 -x c++ -E -P -
                    OUTPUT_VARIABLE faf_glibcxx ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
    string(REGEX MATCH "[0-9]+$" faf_glibcxx "${faf_glibcxx}")
    message(FATAL_ERROR "The ROCm clang (${CMAKE_CXX_COMPILER}) can't compile the HIP headers followed by <chrono>, "
                        "<memory>, <string>, <thread> from the host C++ stdlib it uses (${faf_stdlib_from}; "
                        "libstdc++ release '${faf_glibcxx}'). GCC 13-16 are known to work; a newer one may not yet. "
                        "Install an older GCC next to your system's and point at it, e.g. "
                        "-DFAF_GCC_INSTALL_DIR=/usr/lib/gcc/x86_64-pc-linux-gnu/15 (the directory of "
                        "`g++-15 -print-libgcc-file-name`). The compiler errors are in "
                        "${CMAKE_BINARY_DIR}/CMakeFiles/CMakeConfigureLog.yaml.")
endif()

find_library(FAF_HIP_LIB amdhip64 PATHS "${FAF_ROCM_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)

add_library(faf_rocm INTERFACE)
target_include_directories(faf_rocm SYSTEM INTERFACE "${FAF_ROCM_ROOT}/include")
target_compile_definitions(faf_rocm INTERFACE __HIP_PLATFORM_AMD__)
target_link_libraries(faf_rocm INTERFACE "${FAF_HIP_LIB}")
target_link_options(faf_rocm INTERFACE "-Wl,-rpath,${FAF_ROCM_ROOT}/lib")

# Mark a target's .hip sources for device compilation.
function(faf_hip_sources target)
    foreach(src IN LISTS ARGN)
        set_source_files_properties(${src} PROPERTIES
            LANGUAGE CXX
            COMPILE_OPTIONS "-x;hip;--offload-arch=${FAF_GPU_ARCH};--rocm-path=${FAF_ROCM_ROOT}")
    endforeach()
    target_sources(${target} PRIVATE ${ARGN})
endfunction()

# --- host flags ----------------------------------------------------------------
# The engine's machine is Zen 5 (Strix Halo); the xtx-dev user preset overrides this for the gfx1100 dev box.
set(FAF_HOST_ARCH "znver5" CACHE STRING "Host -march (default znver5: every shipped target is Zen 5)")
add_compile_options(-Wall -Wextra -Wno-unused-parameter)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=${FAF_HOST_ARCH} -flto -DNDEBUG")
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-O3 -march=${FAF_HOST_ARCH} -flto -g -DNDEBUG")
add_link_options(-fuse-ld=lld)
if(CMAKE_BUILD_TYPE MATCHES "Rel")
    add_link_options(-flto)
endif()

# --- targets -------------------------------------------------------------------
find_package(Threads REQUIRED)
add_library(faf_formats STATIC
    formats/safetensors.cpp
    formats/q4.cpp
    formats/q5.cpp
    formats/q6.cpp
    formats/q8.cpp
    formats/merge_plan.cpp
    formats/faf.cpp
    formats/ngram_table.cpp
    formats/convert_common.cpp
    formats/convert_qwen4exp.cpp
    formats/convert_qwen4moe.cpp
    formats/convert_mistral5.cpp)
target_include_directories(faf_formats PUBLIC "${CMAKE_SOURCE_DIR}")
target_link_libraries(faf_formats PUBLIC Threads::Threads)

add_executable(convert_qwen4exp tools/convert_qwen4exp.cpp)
target_sources(convert_qwen4exp PRIVATE serve/json.cpp)  # --vision: config.json's vision_config (json.cpp is self-contained)
target_link_libraries(convert_qwen4exp PRIVATE faf_formats)

add_executable(convert_qwen4moe tools/convert_qwen4moe.cpp)
target_sources(convert_qwen4moe PRIVATE serve/json.cpp)
target_link_libraries(convert_qwen4moe PRIVATE faf_formats)

add_executable(convert_mistral5 tools/convert_mistral5.cpp)
target_sources(convert_mistral5 PRIVATE serve/json.cpp)
target_link_libraries(convert_mistral5 PRIVATE faf_formats)

add_executable(convert_ngram_table tools/convert_ngram_table.cpp)
target_link_libraries(convert_ngram_table PRIVATE faf_formats)

add_executable(inspect_faf tools/inspect_faf.cpp)
target_link_libraries(inspect_faf PRIVATE faf_formats)

add_executable(extract_faf_experts tools/extract_faf_experts.cpp)
target_link_libraries(extract_faf_experts PRIVATE faf_formats)



add_library(faf_runtime STATIC
    runtime/kv_page_pool.cpp
    runtime/ple_hash.cpp)
target_include_directories(faf_runtime PUBLIC "${CMAKE_SOURCE_DIR}")
target_link_libraries(faf_runtime PUBLIC faf_formats faf_rocm Threads::Threads)


# The int8 n-gram table from convert_ngram_table's BF16 one (the published table is made this way).
add_executable(transcode_ngram_table tools/transcode_ngram_table.cpp)
target_link_libraries(transcode_ngram_table PRIVATE faf_model)

add_library(faf_kernels STATIC)
faf_hip_sources(faf_kernels kernels/norm.hip kernels/embedding.hip kernels/linear.hip kernels/linear_q4.hip kernels/linear_q5.hip kernels/linear_q6.hip kernels/linear_q8.hip
    kernels/swiglu.hip kernels/rope.hip kernels/attention_gqa.hip kernels/gdn.hip
    kernels/residual.hip kernels/ablit.hip kernels/moe_router.hip
    kernels/moe_grouped.hip
    kernels/moe_grouped_q4_gather.hip kernels/moe_grouped_q4_swiglu.hip kernels/moe_grouped_q4_combine.hip
    kernels/moe_grouped_q5_gather.hip kernels/moe_grouped_q5_swiglu.hip kernels/moe_grouped_q5_combine.hip
    kernels/moe_grouped_q8_gather.hip kernels/moe_grouped_q8_swiglu.hip kernels/moe_grouped_q8_combine.hip
    kernels/panel16.hip
    kernels/linear_wmma.hip
    kernels/linear_wmma_q4.hip kernels/linear_wmma_q5.hip kernels/linear_wmma_q6.hip kernels/linear_wmma_q8.hip
    kernels/hc_wmma.hip
    kernels/hc_wmma_q4_down.hip kernels/hc_wmma_q4_up.hip kernels/hc_wmma_q8_down.hip kernels/hc_wmma_q8_up.hip
    kernels/hc.hip kernels/ple.hip kernels/qsa_indexer.hip
    kernels/mtp_pick.hip kernels/logits_topk.hip kernels/logits_bias.hip kernels/logits_lora.hip kernels/draft2s.hip kernels/vision.hip kernels/kv8.hip
    kernels/fwht.hip kernels/linear_ht4.hip kernels/moe_ht4.hip
    kernels/moe_mxfp4.hip kernels/wide_residual.hip kernels/dsa_indexer.hip kernels/attention_mqa.hip
    kernels/clamped_relu2.hip kernels/gdp.hip)
target_include_directories(faf_kernels PUBLIC "${CMAKE_SOURCE_DIR}")
target_link_libraries(faf_kernels PUBLIC faf_rocm faf_formats)

# QTIP HT4 trellis encoders (tools/quantize_qwen_ht4.py's backend; never linked into the engine). The HIP
# encoder's byte-exactness contract with the CPU reference rests on libstdc++ 16 nth_element permutation and
# strict IEEE FP, so this target carries -fno-fast-math -ffp-contract=off (the file #errors otherwise). Device
# code ships for both hosts: the quantizer runs on gfx1100, verification on gfx1151.
set(FAF_HT4_ARCH "gfx1100;gfx1151" CACHE STRING "Device code(s) for the HT4 trellis encoder libraries")
set(ht4_offload_flags "")
foreach(a IN LISTS FAF_HT4_ARCH)
    list(APPEND ht4_offload_flags "--offload-arch=${a}")
endforeach()
add_library(ht_trellis_hip SHARED EXCLUDE_FROM_ALL tools/ht_trellis/ht_trellis_hip.hip)
set_source_files_properties(tools/ht_trellis/ht_trellis_hip.hip PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "-x;hip;${ht4_offload_flags};--rocm-path=${FAF_ROCM_ROOT}")
target_link_libraries(ht_trellis_hip PRIVATE faf_rocm)
target_compile_options(ht_trellis_hip PRIVATE -fno-fast-math -ffp-contract=off)
add_library(ht_trellis_cpu SHARED EXCLUDE_FROM_ALL tools/ht_trellis/ht_trellis.cpp)
target_compile_options(ht_trellis_cpu PRIVATE -ffp-contract=off -fopenmp)
target_link_options(ht_trellis_cpu PRIVATE -fopenmp)

add_library(faf_model STATIC runtime/qwen4exp.cpp runtime/qwen4moe.cpp runtime/mistral5.cpp runtime/vision_tower.cpp
    runtime/head_build.cpp
    runtime/faf_loader.cpp runtime/ngram_rows.cpp runtime/ngram_table.cpp runtime/act_pca.cpp)
target_link_libraries(faf_model PUBLIC faf_kernels faf_formats faf_runtime)
# ROCTX ranges (common/trace.hpp) for profiler timelines - off in every shipping build.
option(FAF_ROCTX "Compile in ROCTX ranges (forward / layer / sublayer) for rocprofv3 --marker-trace" OFF)
if(FAF_ROCTX)
    find_package(rocprofiler-sdk-roctx REQUIRED PATHS "${FAF_ROCM_ROOT}/lib/cmake" NO_DEFAULT_PATH)
    target_link_libraries(faf_model PUBLIC rocprofiler-sdk-roctx::rocprofiler-sdk-roctx)
    target_compile_definitions(faf_model PUBLIC FAF_ROCTX=1)
endif()


# Serving: host-only pieces - JSON, tokenizer, chat template, ...
add_library(faf_serve STATIC
    serve/json.cpp
    serve/grammar.cpp
    serve/json_schema.cpp
    serve/token_mask.cpp
    serve/structured_output.cpp
    serve/grammar_cache.cpp
    serve/unicode.cpp
    serve/tokenizer.cpp
    serve/chat_template.cpp
    serve/sampler.cpp
    serve/output_parser.cpp
    serve/engine.cpp
    serve/seq_backend.cpp
    serve/think_nudge.cpp
    serve/server_config.cpp
    serve/openai.cpp
    serve/response_store.cpp
    serve/responses_api.cpp
    serve/http_server.cpp
    serve/memory_plan.cpp
    serve/prompt_cache.cpp
    serve/resume_loss.cpp
    serve/capture.cpp
    serve/host_buffer.cpp
    serve/vision_preprocess.cpp
    serve/vision_request.cpp
    serve/vocab_filter.cpp
    serve/lm_head_lora.cpp
    serve/anthropic_api.cpp
    serve/mtp_calib.cpp)
target_include_directories(faf_serve PUBLIC "${CMAKE_SOURCE_DIR}")
target_include_directories(faf_serve SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/third_party/cpp-httplib"
                                             "${CMAKE_SOURCE_DIR}/third_party/stb")
target_link_libraries(faf_serve PUBLIC faf_formats Threads::Threads faf_stb_impl faf_webp)

# The vendored stb implementations, compiled once (third_party/stb/README.md). The test-only define
# additionally compiles stb_image_write's (the tests' encode side; the engine never links it).
add_library(faf_stb_impl STATIC third_party/stb_impl/stb_impl.cpp)
target_include_directories(faf_stb_impl PUBLIC "${CMAKE_SOURCE_DIR}/third_party/stb")
target_compile_definitions(faf_stb_impl PRIVATE FAF_STB_IMPL_TEST_ONLY)
set_source_files_properties(third_party/stb_impl/stb_impl.cpp PROPERTIES COMPILE_OPTIONS
    "-Wno-missing-field-initializers")  # the vendored headers' own designated-init style (unmodified)

# The vendored libwebp decoder (third_party/libwebp/README.faf.md): exactly the decoder subset of libwebp 1.6.0's
# own makefile.unix lists, x86 only, unmodified, built as C11.
file(GLOB faf_webp_sources CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/third_party/libwebp/src/*/*.c")
add_library(faf_webp STATIC ${faf_webp_sources})
target_include_directories(faf_webp SYSTEM PUBLIC "${CMAKE_SOURCE_DIR}/third_party/libwebp")
set_target_properties(faf_webp PROPERTIES C_STANDARD 11 C_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
target_compile_options(faf_webp PRIVATE -O2 -w)  # third-party code kept unmodified, warnings included

# Embedded uncensor presets (single source of truth stays in presets/).
set(FAF_BUILTIN_ABLIT_PRESETS
    qwen-uncensor-think
    qwen4-35b-a3b-uncensor
    mistral5-nano-uncensor
)
set(FAF_BUILTIN_ABLIT_DEPS "${CMAKE_SOURCE_DIR}/tools/embed_presets.py")
foreach(_p ${FAF_BUILTIN_ABLIT_PRESETS})
    list(APPEND FAF_BUILTIN_ABLIT_DEPS
        "${CMAKE_SOURCE_DIR}/presets/${_p}/uncensor_spec.json"
        "${CMAKE_SOURCE_DIR}/presets/${_p}/uncensor_direction.st"
    )
endforeach()
set(FAF_BUILTIN_ABLIT_CPP "${CMAKE_BINARY_DIR}/generated/builtin_ablit_presets.cpp")
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_custom_command(
    OUTPUT "${FAF_BUILTIN_ABLIT_CPP}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tools/embed_presets.py"
            --presets-dir "${CMAKE_SOURCE_DIR}/presets"
            --out "${FAF_BUILTIN_ABLIT_CPP}"
            ${FAF_BUILTIN_ABLIT_PRESETS}
    DEPENDS ${FAF_BUILTIN_ABLIT_DEPS}
    COMMENT "Embedding built-in uncensor presets"
    VERBATIM
)

# The server on the real model (HIP runtime via faf_model).
add_library(faf_serve_model STATIC
    serve/qwen_session_backend.cpp
    serve/mistral5_backend.cpp
    "${FAF_BUILTIN_ABLIT_CPP}"
)
target_link_libraries(faf_serve_model PUBLIC faf_serve faf_model)


# Streamed tool calls against the buffered parser, host only (no model, no GPU; the model's tokenizer.json):
function(faf_add_exe name)
    add_executable(${name} tools/${name}.cpp)
    target_link_libraries(${name} PRIVATE ${ARGN})
endfunction()

# check_stream_calls <tokenizer.json> [random cases] [seed].
faf_add_exe(check_stream_calls faf_serve)
faf_add_exe(test_token_mask faf_serve)
faf_add_exe(test_tokenizer faf_serve)
faf_add_exe(bench_token_mask faf_serve)
faf_add_exe(test_online_mtp_lut faf_serve)
faf_add_exe(test_leviathan_sampler faf_serve)
faf_add_exe(bench_logprob faf_serve)
faf_add_exe(test_vocab_filter faf_serve)
# test_lm_head_lora --adapter <peft dir> --d <hidden size> [--ref <tools/lm_head_lora_ref.py's file>].
faf_add_exe(test_lm_head_lora faf_serve)
faf_add_exe(test_prompt_cache faf_serve)
faf_add_exe(test_arbiter_prefill faf_serve)
faf_add_exe(bench_arbiter_prefill faf_serve)
faf_add_exe(test_server_config faf_serve)
target_compile_definitions(test_server_config PRIVATE FAF_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
faf_add_exe(test_log faf_serve)
faf_add_exe(test_think_nudge faf_serve)
faf_add_exe(test_chat_template faf_serve)
faf_add_exe(test_anthropic_api faf_serve)
faf_add_exe(test_suffix_draft faf_serve)
faf_add_exe(test_suffix_engine faf_serve)
faf_add_exe(bench_suffix_replay faf_serve)
faf_add_exe(test_responses_api faf_serve)
target_include_directories(test_responses_api SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/third_party/cpp-httplib")
faf_add_exe(test_messages_api faf_serve)
target_include_directories(test_messages_api SYSTEM PRIVATE "${CMAKE_SOURCE_DIR}/third_party/cpp-httplib")
faf_add_exe(faf-server faf_serve_model)
faf_add_exe(test_split_invariance faf_serve_model)
faf_add_exe(test_vision_batchable_edge_cases faf_serve_model)
faf_add_exe(eval_ppl_kld faf_serve_model)
faf_add_exe(eval_href_faf faf_serve_model)
faf_add_exe(test_linear_q6 faf_kernels faf_formats)
faf_add_exe(test_linear_wmma_packed faf_kernels faf_formats)
add_executable(test_wmma_decode_order)  # has its own device kernels
faf_hip_sources(test_wmma_decode_order tools/test_wmma_decode_order.hip)
target_link_libraries(test_wmma_decode_order PRIVATE faf_kernels faf_formats)
faf_add_exe(bench_wmma_packed faf_kernels faf_formats)
faf_add_exe(bench_ht4_prefill faf_kernels faf_formats)
faf_add_exe(bench_dsa_idx faf_kernels faf_formats)
faf_add_exe(bench_dsa_attn faf_kernels faf_formats)
faf_add_exe(bench_hc faf_kernels faf_formats)
faf_add_exe(test_mistral5_kernels faf_kernels faf_formats)
faf_add_exe(test_mistral5_paged_kv faf_serve_model)
faf_add_exe(test_mistral5_runtime faf_serve_model)
faf_add_exe(test_mistral5_serve faf_serve_model)
faf_add_exe(extract_mistral5_uncensor faf_serve_model)
faf_add_exe(bench_linear_m faf_kernels faf_formats faf_runtime)
faf_add_exe(bench_moe_uniq faf_kernels faf_formats faf_runtime)
faf_add_exe(test_q8_experts faf_kernels faf_formats faf_runtime)
faf_add_exe(test_ngram_cache faf_model faf_formats faf_runtime)
faf_add_exe(test_ngram_in_ram faf_serve faf_model faf_formats faf_runtime)
faf_add_exe(test_draft2s faf_model faf_kernels faf_formats faf_runtime)
faf_add_exe(test_logits_lora faf_model faf_kernels faf_formats faf_runtime)
faf_add_exe(test_ablit faf_serve_model)
faf_add_exe(test_kv_page_pool faf_kernels faf_formats faf_runtime)
faf_add_exe(test_kv_eviction faf_serve)
faf_add_exe(test_moe_hybrid faf_kernels faf_formats faf_runtime)
faf_add_exe(bench_moe_small_t faf_kernels faf_formats faf_runtime)
faf_add_exe(bench_ht4 faf_kernels faf_formats faf_runtime)

add_custom_target(tools DEPENDS
    convert_qwen4exp
    convert_qwen4moe
    convert_mistral5
    convert_ngram_table
    inspect_faf
    extract_faf_experts
    transcode_ngram_table
)

add_custom_target(tests DEPENDS
    check_stream_calls
    check_text_end_guard
    test_log
    test_online_mtp_lut
    test_leviathan_sampler
    test_token_mask
    test_tokenizer
    test_vocab_filter
    test_prompt_cache
    test_arbiter_prefill
    test_chat_template
    test_server_config
    test_think_nudge
    test_suffix_draft
    test_suffix_engine
    test_responses_api
    test_anthropic_api
    test_messages_api
    test_split_invariance
    test_vision_batchable_edge_cases
    test_linear_q6
    test_wmma_decode_order
    test_mistral5_kernels
    test_q8_experts
    test_ngram_cache
    test_ngram_in_ram
    test_draft2s
    test_lm_head_lora
    test_logits_lora
    test_ablit
    test_kv_page_pool
    test_kv_eviction
    test_moe_hybrid
)




