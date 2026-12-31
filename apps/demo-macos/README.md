# Demo App — macOS

Minimal SwiftUI app: camera preview, hand skeletons and the recognised gesture. Apple Vision
finds the hands, so there is no MediaPipe. Vision gives no depth, which the models
learned with, so the demo may recognise gestures less often than the iPhone.

## Prerequisites

1. **Build the macOS library** (once, and after every change in `core/`):
   ```sh
   # Vendor TFLite (requires TensorFlowLiteC pod to be in CocoaPods cache)
   ./core/scripts/vendor-tflite-macos.sh

   # Build CameraGestures.framework
   ./core/scripts/build-macos.sh
   ```

2. **Models.** The files of the current model are in `DemoMac/DemoMac/`:
   `gesture_model.tflite`, `gesture_ids.json`, `pose_model.tflite` and `pose_manifest.json`.
   After a retrain, replace all four together.

## Setting up the Xcode project

The Xcode project is not in git. In a new clone, create a "macOS › App" project named
`DemoMac` in `apps/demo-macos/DemoMac/` and:

1. Use the `DemoMac/DemoMac/` folder as the target's folder. Xcode adds every file in it.
2. Add the Swift files from `bindings/macos/Sources/` to the target, without copying them.
3. Under **Build Settings**:
   - `Other Linker Flags`: add
     `-L$(REPO_ROOT)/bindings/macos/CameraGestures.framework/Versions/Current`  
     `-L$(REPO_ROOT)/core/third_party/tflite/macos`  
     `-lTensorFlowLiteC -lc++`
   - `Import Paths` (`SWIFT_INCLUDE_PATHS`):
     `$(SRCROOT)/../../../bindings/macos/CameraGestures.framework/Headers`
4. Under **Build Phases → Link Binary With Libraries**, add `CameraGestures.framework` from
   `bindings/macos/`.
5. In **Signing & Capabilities**, enable **Camera** in App Sandbox. Set
   `NSCameraUsageDescription` in the target's Info settings.

## What the demo does

- Opens the built-in camera and finds up to two hands in each frame.
- Runs the gesture recognition pipeline for each hand and shows the reported gesture.
- Shows the model's best guess for the last movement, also when it was rejected.
- Shows the gate state of each hand and the measured frame rate.
- Locks the camera to the chosen Target FPS, or shows an error if the camera can't do it. The
  built-in camera of a Mac usually supports only 30.
- Writes every decision of the library to the system log:
  ```sh
  log show --last 5m --predicate 'subsystem == "com.cameragestures"'
  ```
- No server contact at runtime.
