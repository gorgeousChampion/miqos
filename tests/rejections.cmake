function(expect_failure directory context message)
    execute_process(COMMAND "${CLI}" run --engine-dir "${directory}" --task completion
        --context "${context}" --tokens 7 --ram-mib 1536 --prompt "Once upon a time" "${STORIES}"
        RESULT_VARIABLE code ERROR_VARIABLE error OUTPUT_VARIABLE output TIMEOUT 30)
    if(NOT code EQUAL 1 OR NOT error MATCHES "${message}" OR output MATCHES "generation_tok_s=")
        message(FATAL_ERROR "Unexpected failure path ${code} ${error}")
    endif()
endfunction()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bad engine")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/bad engine/libomp.dll" "not a trusted library")
expect_failure("${CMAKE_CURRENT_BINARY_DIR}/bad engine" 128 "SHA-256 mismatch")
expect_failure("${ENGINE}" 8 "exceeds context")
expect_failure("${ENGINE}" 129 "exceeds the model")
