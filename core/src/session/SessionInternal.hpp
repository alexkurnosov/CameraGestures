#pragma once
#include "CameraGestures/SessionCapture.h"
#include <cmath>
#include <string>

// Session functions that are not public API, for the replay and for the
// converter in replay_rig.

namespace cgsession {

// Like cg_session_reader_open, without the minimum version check. The config
// of a session from before the current version is not readable through
// cg_session_reader_get_config. Returns NULL with *error set on failure.
cg_session_reader_ref openAnyVersion(const std::string& bundle_path, std::string* error);

// The last tick before a shot. A timer due at the shot's own time fires after it.
inline double justBefore(double t) { return std::nextafter(t, 0.0); }

// Loads the gesture model, and the pose model when given. NULL with an empty
// *error means that files names no gesture model.
cg_gesture_model_ref loadModel(const cg_session_model_files* files, std::string* error);

} // namespace cgsession
