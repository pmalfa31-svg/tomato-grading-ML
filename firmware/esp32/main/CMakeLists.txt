set(EMBEDDED ../../../embedded)
idf_component_register(
    SRCS main.c display.c ${EMBEDDED}/tomato_grader.c ${EMBEDDED}/tomato_sorter.c
    INCLUDE_DIRS . ${EMBEDDED}
    REQUIRES driver esp_timer)
target_compile_options(${COMPONENT_LIB} PRIVATE -Wall -Wextra -Wconversion)
