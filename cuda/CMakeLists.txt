# CUDA backend: the cucountlib.cuda extension and, when jax provides its
# FFI headers, the cucountlib.ffi_cuda module. Mirrors cpu/. The shared
# code (the headers of include/ and src/logger.cpp) lives at the repository root.

# Overridable with -DCMAKE_CUDA_ARCHITECTURES. The default depends on the
# toolkit, so it has to be found before enable_language, whose first act is a
# test compile for these very architectures: CUDA 13 dropped compute_70
# (Volta), and nvcc refuses the whole list if it names one.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    find_package(CUDAToolkit REQUIRED)
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13)
        set(CMAKE_CUDA_ARCHITECTURES 75 80)
    else()
        set(CMAKE_CUDA_ARCHITECTURES 70 75 80)
    endif()
    message(STATUS "CUDA ${CUDAToolkit_VERSION}: building for architectures ${CMAKE_CUDA_ARCHITECTURES}")
endif()
enable_language(CUDA)

# Everything but the bindings, compiled once and linked into both modules
# (cucountlib.cuda and cucountlib.ffi_cuda), as cpu/ does with its kernels.
# Objects are linked, not shared, so each module still gets its own copy of
# the module-local state (global_log_level in ../src/logger.cpp).
# No relocatable device code: no device code refers to a function or
# __constant__ variable of another file, so there is nothing to device-link
# (count3close.cu launches count2.cu's reduce_add_kernel from host code).
add_library(cucount_cuda_kernels OBJECT
    src/common.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/logger.cpp
    src/mesh.cu
    src/group.cu
    src/count2.cu
    src/count3close.cu
    src/count3.cu
    src/countn.cu
    src/gemm.cu)
target_include_directories(cucount_cuda_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/../include)
# As pybind11_add_module sets for the modules the objects end up in
set_target_properties(cucount_cuda_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON
                      CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

pybind11_add_module(cucount_cuda src/bind.cu)
target_link_libraries(cucount_cuda PRIVATE cucount_cuda_kernels)
set_target_properties(cucount_cuda PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/cucountlib)
set_target_properties(cucount_cuda PROPERTIES OUTPUT_NAME cuda)

# Try to get XLA_DIR and set BUILD_FFI_CUCOUNT accordingly
execute_process(
  COMMAND "${Python_EXECUTABLE}"
          "-c" "from jax import ffi; print(ffi.include_dir())"
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE XLA_DIR
  RESULT_VARIABLE XLA_RESULT
)
if(XLA_RESULT EQUAL 0)
    message(STATUS "XLA include directory: ${XLA_DIR}")
else()
    message(STATUS "XLA include directory not found")
endif()

# Set BUILD_FFI_CUCOUNT default: ON if XLA_RESULT is 0 (success), else OFF
if(DEFINED ENV{BUILD_FFI_CUCOUNT})
    set(BUILD_FFI_CUCOUNT $ENV{BUILD_FFI_CUCOUNT})
else()
    if(XLA_RESULT EQUAL 0)
        set(BUILD_FFI_CUCOUNT ON)
    else()
        set(BUILD_FFI_CUCOUNT OFF)
    endif()
endif()

if(BUILD_FFI_CUCOUNT)
    message(STATUS "Compilation of the JAX FFI module")
    pybind11_add_module(cucount_ffi_cuda src/ffi_bind.cu)
    target_include_directories(cucount_ffi_cuda PUBLIC ${XLA_DIR})
    target_link_libraries(cucount_ffi_cuda PRIVATE cucount_cuda_kernels)
    set_target_properties(cucount_ffi_cuda PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/cucountlib)
    set_target_properties(cucount_ffi_cuda PROPERTIES OUTPUT_NAME ffi_cuda)
endif()
