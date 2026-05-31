cmake_minimum_required(VERSION 4.1)
project(LLM_transformer)

set(CMAKE_CXX_STANDARD 20)

add_executable(LLM_transformer main.cpp
        llm/CppLLM.h
        llm/model_io.cpp
        llm/train/functions.cpp
        llm/train/Preprocessing.cpp
        llm/train/train_transformer.cpp
        llm/trained_model.cpp
        llm/train/attention/attention.cpp
        llm/train/forward/feedforward.cpp
        llm/train/backward/back_propagation.cpp
)

if (CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(LLM_transformer PRIVATE
            $<$<CONFIG:Release>:-O3>
            $<$<CONFIG:Release>:-ffast-math>
            $<$<CONFIG:RelWithDebInfo>:-O3>
            $<$<CONFIG:RelWithDebInfo>:-ffast-math>
    )
endif()
