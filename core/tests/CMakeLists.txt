cmake_minimum_required(VERSION 3.21)

include(FetchContent)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.14.0
    GIT_SHALLOW    TRUE
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(cg_tests
    test_types.cpp
    test_gesture_registry.cpp
    # Stage 4: GestureModel unit tests (preprocessor parity + PoseManifest JSON)
    test_gesture_model.cpp
    # Session capture Stage 1: frame telemetry + decision events
    test_telemetry.cpp
    # Session capture Stage 2: recorder, manifest, reader
    test_session.cpp
    # Motion energy Stage 2: hand slots and the film buffer
    test_hand_tracker.cpp
    # Motion energy Stage 3: energy per second and the session converter
    test_motion_energy.cpp
    test_session_convert.cpp
    # Motion energy Stage 7: the cooldown between reported gestures
    test_cooldown.cpp
    replay_rig/SessionConvert.cpp
)

target_link_libraries(cg_tests PRIVATE
    CameraGestures
    GTest::gtest_main
)

target_include_directories(cg_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/third_party/nlohmann_json
    ${CMAKE_SOURCE_DIR}/src/gesture_model
    ${CMAKE_SOURCE_DIR}/src/hand_gesture_recognizing
    ${CMAKE_SOURCE_DIR}/src/session
    ${CMAKE_CURRENT_SOURCE_DIR}/replay_rig
)

include(GoogleTest)
# Run tests from the source tests/ directory so "fixtures/" is a valid relative path.
gtest_discover_tests(cg_tests WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

# ---- Stage 5: replay rig (standalone CLI, not a gtest target) ---------------

add_executable(replay_rig replay_rig/replay_main.cpp replay_rig/SessionConvert.cpp)

target_link_libraries(replay_rig PRIVATE CameraGestures)

target_include_directories(replay_rig PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/third_party/nlohmann_json
    ${CMAKE_SOURCE_DIR}/src/gesture_model
    ${CMAKE_SOURCE_DIR}/src/hand_gesture_recognizing
    ${CMAKE_SOURCE_DIR}/src/session
)

# ---- Session capture Stage 4: video alignment check (standalone CLI) --------

add_executable(session_video_check session_video_check/main.cpp)

target_link_libraries(session_video_check PRIVATE CameraGestures)

target_include_directories(session_video_check PRIVATE ${CMAKE_SOURCE_DIR}/include)
