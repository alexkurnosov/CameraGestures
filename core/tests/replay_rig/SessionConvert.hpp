#pragma once
#include "CameraGestures/CameraGestures.h"
#include <string>

// Runs a recorded session through this library again and writes the result as a
// new session of the current format version. Used by replay_rig --convert; the
// rules are described there.

enum class FrameDrop {
    none,
    keep_1_of_2, // every second frame
    keep_2_of_3,
    random_25,   // drops each frame with a chance of 25 %, with a fixed seed
};

struct ConvertOptions {
    std::string            in;
    std::string            out;         // must not exist
    std::string            config_json; // overrides, in the manifest's "config" layout; "" = none
    FrameDrop              drop = FrameDrop::none;
    cg_session_model_files models{};
};

// Returns false with *error set, and leaves no bundle at options.out.
// *warning is set when the models differ from the recorded ones.
bool convertSession(const ConvertOptions& options, std::string* error, std::string* warning);
