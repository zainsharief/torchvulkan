set(SHADER_GENERATOR "${CMAKE_SOURCE_DIR}/scripts/build_shaders.py")
set(SHADER_PACKER "${CMAKE_SOURCE_DIR}/scripts/pack_shaders.py")
set(SHADER_SPLICER "${CMAKE_SOURCE_DIR}/scripts/splice_coop_dims.py")

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${SHADER_GENERATOR}"
    "${CMAKE_SOURCE_DIR}/scripts/config.py")

set(SHADER_OUT_DIR "${CMAKE_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY ${SHADER_OUT_DIR} ${TORCHVULKAN_GENERATED_DIR})

message(STATUS "Running shader generator: ${SHADER_GENERATOR}")
execute_process(
    COMMAND ${Python3_EXECUTABLE} ${SHADER_GENERATOR}
        --out ${SHADER_OUT_DIR}
        --kernels-header ${TORCHVULKAN_GENERATED_DIR}/shader_kernels.h
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    RESULT_VARIABLE SHADER_GENERATOR_RESULT
)

if (NOT SHADER_GENERATOR_RESULT EQUAL 0)
    message(FATAL_ERROR "Shader generator failed (exit ${SHADER_GENERATOR_RESULT})")
endif()

file(GLOB_RECURSE SHADER_MODULES CONFIGURE_DEPENDS
     "${CMAKE_SOURCE_DIR}/src/shaders/core/*.slang"
     "${CMAKE_SOURCE_DIR}/src/shaders/dtype/*.slang"
     "${CMAKE_SOURCE_DIR}/src/shaders/helpers/*.slang"
     "${CMAKE_SOURCE_DIR}/src/shaders/ops/*.slang")

set(SPV_FILES "")

# SPIR-V is the same on every platform, so CI compiles it once and points every build at the .spv files
set(SPV_DIR ${SHADER_OUT_DIR})
set(SPV_PREBUILT OFF)
if (NOT "$ENV{TORCHVULKAN_PREBUILT_SHADERS}" STREQUAL "")
    file(TO_CMAKE_PATH "$ENV{TORCHVULKAN_PREBUILT_SHADERS}" SPV_DIR)
    set(SPV_PREBUILT ON)
    message(STATUS "Using prebuilt shaders from ${SPV_DIR}")
endif()

function(torchvulkan_add_shader NAME SOURCE ENTRY)
    if (SPV_PREBUILT)
        foreach(EXT spv json)
            if (NOT EXISTS "${SPV_DIR}/${NAME}.${EXT}")
                message(FATAL_ERROR "Prebuilt shader ${SPV_DIR}/${NAME}.${EXT} is missing")
            endif()
        endforeach()
        set(SPV_FILES ${SPV_FILES} "${SPV_DIR}/${NAME}.spv" "${SPV_DIR}/${NAME}.json" PARENT_SCOPE)
        return()
    endif()

    cmake_parse_arguments(SHADER "" "CAPABILITIES" "COOP_DIMS;SPECIALIZE" ${ARGN})
    set(SPECIALIZE_ARGS "")
    foreach(ARG ${SHADER_SPECIALIZE})
        list(APPEND SPECIALIZE_ARGS -specialize ${ARG})
    endforeach()

    set(SPV_OUT "${SHADER_OUT_DIR}/${NAME}.spv")
    # the variant's specialization constants and push constants, which the host's builders are checked against
    set(LAYOUT_OUT "${SHADER_OUT_DIR}/${NAME}.json")

    set(CAPABILITY SPV_KHR_cooperative_matrix+SPV_EXT_physical_storage_buffer)
    if (SHADER_CAPABILITIES)
        set(CAPABILITY ${CAPABILITY}+${SHADER_CAPABILITIES})
    endif()

    # cooperative-matrix kernels compile to a raw .spv that scripts/splice_coop_dims.py finishes
    set(SLANG_OUT ${SPV_OUT})
    set(SPLICE "")
    if (SHADER_COOP_DIMS)
        # (spec id, placeholder) pairs
        set(SPLICE_ARGS "")
        list(LENGTH SHADER_COOP_DIMS COOP_DIMS_COUNT)
        math(EXPR COOP_DIMS_LAST "${COOP_DIMS_COUNT} - 1")
        foreach(I RANGE 0 ${COOP_DIMS_LAST} 2)
            math(EXPR J "${I} + 1")
            list(GET SHADER_COOP_DIMS ${I} COOP_SPEC_ID)
            list(GET SHADER_COOP_DIMS ${J} COOP_PLACEHOLDER)
            list(APPEND SPLICE_ARGS --spec-id ${COOP_SPEC_ID} --placeholder ${COOP_PLACEHOLDER})
        endforeach()
        set(SLANG_OUT "${SHADER_OUT_DIR}/${NAME}.raw.spv")
        set(SPLICE COMMAND ${Python3_EXECUTABLE} ${SHADER_SPLICER} ${SLANG_OUT} ${SPV_OUT} ${SPLICE_ARGS})
    endif()

    add_custom_command(
        OUTPUT ${SPV_OUT} ${LAYOUT_OUT}
        COMMAND ${SLANGC_EXE} ${SOURCE} -entry ${ENTRY} ${SPECIALIZE_ARGS} -target spirv -capability ${CAPABILITY} -I ${CMAKE_SOURCE_DIR}/src/shaders -g0 -Wno-39001 -o ${SLANG_OUT} -reflection-json ${LAYOUT_OUT}
        ${SPLICE}
        DEPENDS ${SOURCE} ${SHADER_MODULES} ${SHADER_SPLICER}
        COMMENT "Compiling shader ${NAME}"
    )

    set(SPV_FILES ${SPV_FILES} ${SPV_OUT} ${LAYOUT_OUT} PARENT_SCOPE)
endfunction()

include("${SHADER_OUT_DIR}/variants.cmake")

add_custom_command(
    OUTPUT ${TORCHVULKAN_SHADER_REGISTRY_CPP} ${TORCHVULKAN_GENERATED_DIR}/shader_registry.h ${TORCHVULKAN_GENERATED_DIR}/shader_structs.h
    COMMAND ${Python3_EXECUTABLE} ${SHADER_PACKER}
        --build ${SPV_DIR}
        --variants ${SHADER_OUT_DIR}/variants.json
        --out ${TORCHVULKAN_SHADER_REGISTRY_CPP}
        --header ${TORCHVULKAN_GENERATED_DIR}/shader_registry.h
        --structs ${TORCHVULKAN_GENERATED_DIR}/shader_structs.h
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    DEPENDS ${SPV_FILES} ${SHADER_PACKER} "${SHADER_OUT_DIR}/variants.json"
    COMMENT "Packing shaders into ${TORCHVULKAN_SHADER_REGISTRY_CPP}"
)

add_custom_target(compile_shaders ALL DEPENDS ${TORCHVULKAN_SHADER_REGISTRY_CPP})
