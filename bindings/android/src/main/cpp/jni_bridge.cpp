// JNI bridge — exposes the C ABI to Kotlin.
//
// Stage 3: cg_hands_recognizer_* (HandsRecognizing film buffer)
// Stage 6: cg_gesture_model_* (GestureModel) + cg_recognizer_* (HandGestureRecognizing)
//
// The Kotlin layer calls MediaPipe tasks-vision for landmark detection and then
// pushes the hands of each frame here; the C++ side gives them slots and runs
// GestureModel + 3-phase recognizer.

#include <jni.h>
#include <android/log.h>
#include <deque>
#include <cstdio>
#include "CameraGestures/HandsRecognizing.h"
#include "CameraGestures/GestureModel.h"
#include "CameraGestures/HandGestureRecognizing.h"
#include <vector>

#define TAG "CameraGestures"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  TAG, __VA_ARGS__)

// ---- Helpers ----------------------------------------------------------------

// The film buffer and the hand tracker of one HandsRecognizing.
struct HandsHandle {
    cg_hands_recognizer_ref film    = cg_hands_recognizer_create();
    cg_hand_tracker_ref     tracker = cg_hand_tracker_create();

    ~HandsHandle() {
        cg_hands_recognizer_destroy(film);
        cg_hand_tracker_destroy(tracker);
    }
};

static inline HandsHandle* fromHsHandle(jlong h) {
    return reinterpret_cast<HandsHandle*>(static_cast<uintptr_t>(h));
}

// points: 63 floats, 21 landmarks of {x,y,z}.
static cg_handshot makeShot(const jfloat* points, double timestamp, jint handedness) {
    cg_handshot shot{};
    shot.timestamp  = timestamp;
    shot.handedness = static_cast<cg_handedness>(handedness);
    for (int i = 0; i < 21; ++i) {
        shot.landmarks[i] = {points[i * 3], points[i * 3 + 1], points[i * 3 + 2]};
    }
    return shot;
}

static inline cg_gesture_model_ref fromModelHandle(jlong h) {
    return reinterpret_cast<cg_gesture_model_ref>(static_cast<uintptr_t>(h));
}

// ---- Recognizer wrapper (Stage 6) ------------------------------------------
// Wraps cg_recognizer_ref and keeps the reported gestures for polling from
// Kotlin. Kotlin's lock serialises every call, and the callbacks run inside
// those calls.

struct RecognizerHandle {
    cg_recognizer_ref                 recognizer = nullptr;
    std::deque<cg_gesture_prediction> gestures;
    bool                              gate_open[CG_MAX_HANDS] = {};

    static void onGesture(void* ctx, const cg_gesture_prediction* pred, cg_handfilm_ref, int, int) {
        static_cast<RecognizerHandle*>(ctx)->gestures.push_back(*pred);
    }

    static void onGateUpdate(void* ctx, int slot, int gate_open, int) {
        static_cast<RecognizerHandle*>(ctx)->gate_open[slot] = gate_open != 0;
    }

    // Every decision goes to logcat, to check the timing of a gesture.
    static void onDecision(void*, const cg_decision_event* e) {
        const char* id = e->gesture_id && e->gesture_id[0] ? e->gesture_id
                       : e->top_gesture_id ? e->top_gesture_id : "";
        LOGI("t=%.3f slot=%d %s %s gesture=%s confidence=%.2f pose=%d commit_deadline=%.3f",
             e->timestamp, e->slot, cg_decision_event_kind_name(e->kind),
             cg_decision_event_reason_name(e->kind, e->reason), id,
             static_cast<double>(e->confidence), e->pose_id, e->commit_deadline);
    }
};

static inline RecognizerHandle* fromRecHandle(jlong h) {
    return reinterpret_cast<RecognizerHandle*>(static_cast<uintptr_t>(h));
}

// ---- JNI exports ------------------------------------------------------------

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_cameragestures_HandsRecognizerNative_create(JNIEnv*, jobject) {
    return static_cast<jlong>(reinterpret_cast<uintptr_t>(new HandsHandle{}));
}

JNIEXPORT void JNICALL
Java_com_cameragestures_HandsRecognizerNative_destroy(JNIEnv*, jobject, jlong handle) {
    delete fromHsHandle(handle);
}

// Push the hands of one camera frame. landmarks: 63 floats per hand,
// handedness: one entry per hand, 0=left 1=right 2=unknown. Empty arrays are a
// frame with no hand. Returns each hand's slot, -1 for one that is not tracked.
JNIEXPORT jintArray JNICALL
Java_com_cameragestures_HandsRecognizerNative_pushFrame(
    JNIEnv*  env,
    jobject,
    jlong    handle,
    jfloatArray landmarks,
    jintArray   handedness,
    jdouble  timestamp)
{
    const jsize n = env->GetArrayLength(handedness);
    std::vector<jint> slots(static_cast<size_t>(n), -1);
    if (auto* h = fromHsHandle(handle)) {
        std::vector<jfloat> points(static_cast<size_t>(n) * 63);
        std::vector<jint>   hands(static_cast<size_t>(n));
        env->GetFloatArrayRegion(landmarks, 0, n * 63, points.data());
        env->GetIntArrayRegion(handedness, 0, n, hands.data());

        std::vector<cg_handshot> shots;
        for (jsize i = 0; i < n; ++i) {
            shots.push_back(makeShot(points.data() + i * 63, timestamp, hands[i]));
        }
        if (n > 0) cg_hand_tracker_assign(h->tracker, shots.data(), n, slots.data());
        cg_hands_recognizer_push_frame(h->film, shots.data(), slots.data(), n, timestamp);
    }
    jintArray out = env->NewIntArray(n);
    if (out) env->SetIntArrayRegion(out, 0, n, slots.data());
    return out;
}

// Harvest the film into a flat double array: [startTime, shotCount, shot0…].
// Each shot: [ts, handedness, isAbsent, lm0x, lm0y, lm0z, …, lm20z] = 3 + 63 = 66 doubles.
// Doubles, because a 32-bit float rounds a current date to about two minutes.
// Caller converts to Kotlin data classes.
JNIEXPORT jdoubleArray JNICALL
Java_com_cameragestures_HandsRecognizerNative_harvest(
    JNIEnv* env,
    jobject,
    jlong   handle)
{
    auto* h = fromHsHandle(handle);
    cg_handfilm_ref film = h ? cg_hands_recognizer_harvest(h->film) : nullptr;
    if (!film) {
        return env->NewDoubleArray(0);
    }

    size_t count   = cg_handfilm_shot_count(film);
    double startTs = cg_handfilm_start_time(film);

    // Layout: [startTime, shotCount, shot0…shotN]  shot = 66 doubles
    jsize  total   = static_cast<jsize>(2 + count * 66);
    jdoubleArray arr = env->NewDoubleArray(total);
    if (!arr) { cg_handfilm_destroy(film); return env->NewDoubleArray(0); }

    jdouble* buf = env->GetDoubleArrayElements(arr, nullptr);
    buf[0] = startTs;
    buf[1] = static_cast<jdouble>(count);

    for (size_t i = 0; i < count; ++i) {
        cg_handshot shot{};
        if (!cg_handfilm_get_shot(film, i, &shot)) continue;
        jdouble* base = buf + 2 + i * 66;
        base[0] = shot.timestamp;
        base[1] = shot.handedness;
        base[2] = shot.is_absent;
        for (int j = 0; j < 21; ++j) {
            base[3 + j * 3 + 0] = shot.landmarks[j].x;
            base[3 + j * 3 + 1] = shot.landmarks[j].y;
            base[3 + j * 3 + 2] = shot.landmarks[j].z;
        }
    }

    env->ReleaseDoubleArrayElements(arr, buf, 0);
    cg_handfilm_destroy(film);
    return arr;
}

JNIEXPORT void JNICALL
Java_com_cameragestures_HandsRecognizerNative_reset(JNIEnv*, jobject, jlong handle) {
    if (auto* h = fromHsHandle(handle)) cg_hands_recognizer_reset(h->film);
}

// ============================================================================
// GestureModel JNI (Stage 6)
// ============================================================================

JNIEXPORT jlong JNICALL
Java_com_cameragestures_GestureModelNative_load(
    JNIEnv* env, jobject, jstring jtflite, jstring jregistry)
{
    const char* tflite   = env->GetStringUTFChars(jtflite,   nullptr);
    const char* registry = env->GetStringUTFChars(jregistry, nullptr);
    LOGI("GestureModel: loading tflite=%s registry=%s", tflite, registry);

    // Step 1: check registry parses
    cg_registry_ref reg = cg_registry_create(registry);
    if (!reg) {
        LOGE("GestureModel: cg_registry_create failed — bad gestures.json at %s", registry);
        env->ReleaseStringUTFChars(jtflite,   tflite);
        env->ReleaseStringUTFChars(jregistry, registry);
        return 0L;
    }
    int reg_count = (int)cg_registry_count(reg);
    LOGI("GestureModel: registry loaded ok, %d gestures", reg_count);
    cg_registry_destroy(reg);

    auto* ref = cg_gesture_model_load(tflite, registry);
    env->ReleaseStringUTFChars(jtflite,   tflite);
    env->ReleaseStringUTFChars(jregistry, registry);
    if (!ref) LOGE("GestureModel: cg_gesture_model_load failed (TFLite alloc or dim mismatch)");
    return static_cast<jlong>(reinterpret_cast<uintptr_t>(ref));
}

JNIEXPORT jlong JNICALL
Java_com_cameragestures_GestureModelNative_loadWithIds(
    JNIEnv* env, jobject, jstring jtflite, jobjectArray jids)
{
    const char* tflite = env->GetStringUTFChars(jtflite, nullptr);
    const jsize count  = jids ? env->GetArrayLength(jids) : 0;
    LOGI("GestureModel: loading tflite=%s with %d server-supplied class ids", tflite, (int)count);

    // Hold the UTF chars alive across the call; the core copies them.
    std::vector<jstring>     jstrs(static_cast<size_t>(count));
    std::vector<const char*> ids(static_cast<size_t>(count));
    for (jsize i = 0; i < count; ++i) {
        jstrs[i] = (jstring)env->GetObjectArrayElement(jids, i);
        ids[i]   = jstrs[i] ? env->GetStringUTFChars(jstrs[i], nullptr) : nullptr;
    }

    cg_gesture_model_ref ref = nullptr;
    if (count > 0) {
        ref = cg_gesture_model_load_with_ids(tflite, ids.data(), (int)count);
    } else {
        LOGE("GestureModel: loadWithIds called with an empty class list");
    }

    for (jsize i = 0; i < count; ++i) {
        if (jstrs[i]) {
            if (ids[i]) env->ReleaseStringUTFChars(jstrs[i], ids[i]);
            env->DeleteLocalRef(jstrs[i]);
        }
    }
    env->ReleaseStringUTFChars(jtflite, tflite);

    if (!ref) LOGE("GestureModel: cg_gesture_model_load_with_ids failed "
                   "(TFLite alloc, or class count != model output width)");
    return static_cast<jlong>(reinterpret_cast<uintptr_t>(ref));
}

JNIEXPORT void JNICALL
Java_com_cameragestures_GestureModelNative_destroy(JNIEnv*, jobject, jlong handle) {
    cg_gesture_model_destroy(fromModelHandle(handle));
}

JNIEXPORT jint JNICALL
Java_com_cameragestures_GestureModelNative_loadPose(
    JNIEnv* env, jobject, jlong handle, jstring jtflite, jstring jmanifest)
{
    const char* tflite   = env->GetStringUTFChars(jtflite,   nullptr);
    const char* manifest = env->GetStringUTFChars(jmanifest, nullptr);
    int ok = cg_gesture_model_load_pose(fromModelHandle(handle), tflite, manifest);
    env->ReleaseStringUTFChars(jtflite,   tflite);
    env->ReleaseStringUTFChars(jmanifest, manifest);
    return ok;
}

// ============================================================================
// HandGestureRecognizing JNI (Stage 6)
// ============================================================================

JNIEXPORT jlong JNICALL
Java_com_cameragestures_RecognizerNative_create(
    JNIEnv*, jobject, jlong modelHandle, jdouble cooldownMs,
    jint cooldownSameHand, jint cooldownOtherHand, jint cooldownDifferent)
{
    auto* model = fromModelHandle(modelHandle);
    auto  cfg   = cg_recognizer_default_config();
    cfg.gate_enabled  = 1;
    cfg.holds_enabled = 1; // used only when the model has a pose model
    // A negative value keeps the default.
    auto& gate = cfg.motion_gate;
    if (cooldownMs >= 0)        gate.cooldown_ms         = cooldownMs;
    if (cooldownSameHand >= 0)  gate.cooldown_same_hand  = static_cast<cg_cooldown_repeat>(cooldownSameHand);
    if (cooldownOtherHand >= 0) gate.cooldown_other_hand = static_cast<cg_cooldown_repeat>(cooldownOtherHand);
    if (cooldownDifferent >= 0) gate.cooldown_different  = static_cast<cg_cooldown_different>(cooldownDifferent);

    auto* w = new RecognizerHandle{};
    w->recognizer = cg_recognizer_create(&cfg, model);
    if (!w->recognizer) {
        LOGE("Recognizer: cg_recognizer_create failed");
        delete w;
        return 0L;
    }
    cg_recognizer_set_gesture_callback(w->recognizer, RecognizerHandle::onGesture, w);
    cg_recognizer_set_gate_update_callback(w->recognizer, RecognizerHandle::onGateUpdate, w);
    cg_recognizer_set_decision_event_callback(w->recognizer, RecognizerHandle::onDecision, w);
    return static_cast<jlong>(reinterpret_cast<uintptr_t>(w));
}

JNIEXPORT void JNICALL
Java_com_cameragestures_RecognizerNative_destroy(JNIEnv*, jobject, jlong handle) {
    auto* w = fromRecHandle(handle);
    if (!w) return;
    cg_recognizer_destroy(w->recognizer);
    delete w;
}

// One hand of a frame with its slot. Slot -1 is a frame with no hand, whose
// landmarks are ignored.
JNIEXPORT void JNICALL
Java_com_cameragestures_RecognizerNative_processShot(
    JNIEnv*     env,
    jobject,
    jlong       handle,
    jfloatArray landmarks,
    jdouble     timestamp,
    jint        handedness,
    jint        slot)
{
    auto* w = fromRecHandle(handle);
    if (!w) return;

    cg_handshot shot{};
    if (slot < 0) {
        shot.timestamp  = timestamp;
        shot.handedness = CG_HAND_UNKNOWN;
        shot.is_absent  = 1;
    } else {
        jfloat points[63];
        env->GetFloatArrayRegion(landmarks, 0, 63, points);
        shot = makeShot(points, timestamp, handedness);
    }
    cg_recognizer_process_shot(w->recognizer, &shot, slot);
}

JNIEXPORT jint JNICALL
Java_com_cameragestures_RecognizerNative_tickTimers(JNIEnv*, jobject, jlong handle, jdouble now) {
    auto* w = fromRecHandle(handle);
    if (!w) return 0;
    return cg_recognizer_tick_timers(w->recognizer, now);
}

JNIEXPORT void JNICALL
Java_com_cameragestures_RecognizerNative_reset(JNIEnv*, jobject, jlong handle) {
    auto* w = fromRecHandle(handle);
    if (w) cg_recognizer_reset_gate(w->recognizer);
}

JNIEXPORT void JNICALL
Java_com_cameragestures_RecognizerNative_resetCooldown(JNIEnv*, jobject, jlong handle) {
    auto* w = fromRecHandle(handle);
    if (w) cg_recognizer_reset_cooldown(w->recognizer);
}

JNIEXPORT jboolean JNICALL
Java_com_cameragestures_RecognizerNative_isGateOpen(JNIEnv*, jobject, jlong handle, jint slot) {
    auto* w = fromRecHandle(handle);
    return w && slot >= 0 && slot < CG_MAX_HANDS && w->gate_open[slot];
}

// Returns the next reported gesture as "gesture_name|confidence", or null.
JNIEXPORT jstring JNICALL
Java_com_cameragestures_RecognizerNative_pollGesture(JNIEnv* env, jobject, jlong handle) {
    auto* w = fromRecHandle(handle);
    if (!w || w->gestures.empty()) return nullptr;

    char buf[400];
    snprintf(buf, sizeof(buf), "%s|%.4f",
             w->gestures.front().gesture_name,
             static_cast<double>(w->gestures.front().confidence));
    w->gestures.pop_front();
    return env->NewStringUTF(buf);
}

} // extern "C"
