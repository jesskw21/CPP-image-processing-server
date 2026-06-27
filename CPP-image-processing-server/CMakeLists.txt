cmake_minimum_required(VERSION 3.16)
project(face_server CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ── Dependencies ──────────────────────────────────────────────────────────────
find_package(OpenCV REQUIRED COMPONENTS core imgproc objdetect videoio highgui)
find_package(Boost REQUIRED)
find_package(Threads REQUIRED)

# ── Sources ───────────────────────────────────────────────────────────────────
add_executable(face_server
    main.cpp
    RtspCapture.cpp
    FrameProcessor.cpp
    TcpServer.cpp
)

target_include_directories(face_server PRIVATE ${OpenCV_INCLUDE_DIRS})

target_link_libraries(face_server
    PRIVATE
        ${OpenCV_LIBS}
        Boost::headers
        Threads::Threads
)

# ── Integration test ──────────────────────────────────────────────────────────
add_executable(test_integration
    test_integration.cpp
    FrameProcessor.cpp
    TcpServer.cpp
)

target_include_directories(test_integration PRIVATE ${OpenCV_INCLUDE_DIRS})

target_link_libraries(test_integration
    PRIVATE
        ${OpenCV_LIBS}
        Boost::headers
        Threads::Threads
)

# Release build gives ~2-3× speed vs Debug for cascade detection.
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

target_compile_options(face_server PRIVATE
    $<$<CONFIG:Release>:-O3 -march=native>
    $<$<CONFIG:Debug>:-g -fsanitize=address>
)
target_link_options(face_server PRIVATE
    $<$<CONFIG:Debug>:-fsanitize=address>
)
