foreach(i RANGE 1 10)
    execute_process(COMMAND "${CLI}" --ram-mib 4096
        RESULT_VARIABLE status OUTPUT_VARIABLE report ERROR_VARIABLE errors TIMEOUT 10)
    if(NOT status STREQUAL "0" OR NOT report MATCHES "^miqos - Hardware Profiler"
       OR NOT report MATCHES "RAM BUDGET" OR NOT report MATCHES "Snapshot only")
        message(FATAL_ERROR "Incomplete redirected report on run ${i}, exit ${status}, ${errors}")
    endif()
endforeach()
