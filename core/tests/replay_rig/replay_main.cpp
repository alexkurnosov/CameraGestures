// Replay rig for Stage 5 parity testing.
//
// Reads recorded HandFilm JSONs produced by the iOS Training App (stored under
// apps/training-ios/ModelTraining/trainingData/), runs each film through the
// C++ HandGestureRecognizing pipeline, and writes the resulting DetectedGesture
// stream to stdout as JSON (one object per line).
//
// Usage:
//   replay_rig --model   <path/to/gesture_model.tflite>
//              (--gesture-ids <path/to/gesture_ids.json>   # server sidecar, preferred
//               | --registry  <path/to/gestures.json>)     # legacy class list
//              [--pose-model   <path/to/pose_model.tflite>]
//              [--pose-manifest <path/to/pose_manifest.json>]
//              [--holds]           # enable Phase-2 holds mode
//              [--bypass-phase2]   # run Phase-3 unrestricted
//              [--telemetry <path>] # write the per-shot decision record (see below)
//              [--session-out <bundle.cgsession>]  # also record a session (see below)
//              [--pair-tracks]     # with --session-out: two films at a time as hands 0 and 1
//              <handfilm.json> [<handfilm.json> ...]
//   replay_rig --replay <bundle.cgsession>
//              [--model <tflite> --gesture-ids <json>] [--pose-model <tflite> --pose-manifest <json>]
//   replay_rig --convert <old.cgsession> --out <new.cgsession>
//              [--model <tflite> --gesture-ids <json>] [--pose-model <tflite> --pose-manifest <json>]
//              [--config <overrides.json>] [--drop keep_1_of_2|keep_2_of_3|random_25]
//   replay_rig --track <bundle.cgsession> [<bundle.cgsession> ...]
//
// Output format (JSON Lines):
//   {"film_path":"...", "gesture_id":"...", "gesture_name":"...",
//    "confidence":0.92, "candidate_set_size":3}
//
// If no gesture is detected for a film, a JSON object with gesture_id="" is emitted.
//
// --telemetry writes a second JSON Lines file, in emission order: one
//   {"film_path":..., "type":"frame", "t":..., "gate_open":..., "raw_energy":..., ...}
// row per processed shot, preceded by that shot's decision events
//   {"film_path":..., "type":"event", "event":"cycle_ended", "reason":"low_energy", "t":..., ...}
// Events fired by timer ticks appear between the shots they fall after. The
// gesture output on stdout is unchanged by the flag.
//
// --session-out records the whole run as one .cgsession bundle through the
//   library's session recorder, then reads it back and checks every shot,
//   telemetry row and event count bit-for-bit (exit 5 on a mismatch). Films are
//   laid end to end on one timeline: each is shifted by a whole number of
//   seconds so it starts ~1.5 s after the previous one ended. A whole-second
//   shift is exact in double precision, so every frame interval, and with it
//   every decision, is unchanged. The flush tick after each film is at +1 s
//   rather than +10 s, well past any T_commit / T_min_buffer deadline, so it
//   stays before the next film. Non-absent shots go to track 0. After that
//   tick the rig resets the gate and records the reset as a binding event
//   {"event": "gate_reset", "reason": "film_end"} at the same time, so a
//   replay of the session (cg_session_replay_run) ticks and resets where the
//   rig did.
//
// --pair-tracks takes the films two at a time and plays both at once through
//   the one recognizer, as hands 0 and 1 of a two-hand session: both are
//   shifted to the same start and merged by time. The stdout line for a pair
//   names both films, "a.json + b.json". An odd last film plays alone.
//   Absent frames from either film are recorded as absent frames — an
//   approximation of the device, which reports absence only when no hand is
//   in view.
//
// --replay replays a recorded session with the given models through
//   cg_session_replay_run and writes to stdout, as JSON Lines, in order:
//   every replayed event (events.jsonl format), every replayed row
//   {"type": "row", ...}, and every divergence {"type": "divergence", ...}.
//   A summary goes to stderr. Exit status: 0 = the replay matches, 6 = it
//   diverges, 7 = the models differ from the recording (divergence is then
//   expected), 2 = the replay could not run.
//
// --convert runs a recorded session through this library and writes the result
//   as a session of the current format version. It reads outdated versions too.
//   - The settings are the recorded ones. A setting that the session does not
//     have, such as the cooldown rules before version 3, takes the library's
//     default. --config overrides any of them, in the layout of "config" in
//     manifest.json, e.g. {"motion_gate": {"t_open": 20}, "gesture_buffer_ms": 1500}.
//   - Version 1 only: shot times are computed again from the PTS, as the first
//     shot's time plus the difference in PTS, and a session without PTS is
//     refused. The energy thresholds, the run durations and the buffer limit
//     are the library's defaults.
//   - Binding events are kept, at the same place between the shots around them,
//     except cooldown and suppressed gesture events. The iOS binding wrote
//     those before the library had a cooldown. The library and the recorder write
//     their own events again.
//   - The video is copied. The manifest names the original in
//     provenance.extra.converted_from.
//   - --drop removes whole frames before the hands get their slots, to compare
//     frame rates on the same movement. random_25 has a fixed seed.
//   A session recorded with models needs models. Different ones give a warning.
//   Exit status: 0 = converted, 2 = not converted.
//
// Every feed gives its hands slots the way the binding does: shots with the
//   same timestamp are one frame, and its present hands go to the hand tracker
//   together. A film that repeats a timestamp therefore counts as two hands.
//
// --track runs the hand tracker over recorded sessions and prints one JSON line
//   per session and a "total" line. A frame is the set of shots with one
//   timestamp. It reports:
//   - leaves: frames with one hand right after a frame with two. The hand that
//     stayed is the one of the two nearest to it; index_changed counts the
//     leaves where its MediaPipe index changed, slot_changed those where its
//     slot changed;
//   - steps: the distance a slot's hand moves between its consecutive frames
//     (mean of the landmarks' x and y), as max, p99 and the count above 0.1,
//     where a takeover by another hand would show;
//   - same_label_close: two-hand frames with the same label on both hands and
//     less than 0.05 between them, where MediaPipe may report one hand twice.
//
// Compare two runs with:
//   diff <(replay_rig --model m.tflite --gesture-ids ids.json films/*.json) \
//        <expected_output.jsonl>

#include "CameraGestures/CameraGestures.h"
#include "SessionConvert.hpp"
#include "SessionInternal.hpp"
#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

using json = nlohmann::json;

// ---------------------------------------------------------------------------
// JSON → cg_handshot
// ---------------------------------------------------------------------------

static cg_handshot shot_from_json(const json& j) {
    cg_handshot s{};
    s.timestamp   = j.value("timestamp", 0.0);
    s.is_absent   = j.value("isAbsent", false) ? 1 : 0;
    std::string hand = j.value("leftOrRight", "unknown");
    if (hand == "left")       s.handedness = CG_HAND_LEFT;
    else if (hand == "right") s.handedness = CG_HAND_RIGHT;
    else                      s.handedness = CG_HAND_UNKNOWN;

    const auto& lms = j["landmarks"];
    for (int i = 0; i < 21 && i < static_cast<int>(lms.size()); ++i) {
        s.landmarks[i].x = lms[i].value("x", 0.0f);
        s.landmarks[i].y = lms[i].value("y", 0.0f);
        s.landmarks[i].z = lms[i].value("z", 0.0f);
    }
    return s;
}

// ---------------------------------------------------------------------------
// Load HandFilm JSON → cg_handfilm_ref
// ---------------------------------------------------------------------------

static cg_handfilm_ref film_from_file(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) throw std::runtime_error("cannot open: " + path);
    json j = json::parse(f);

    double start = j.value("startTime", 0.0);
    cg_handfilm_ref film = cg_handfilm_create(start);

    for (const auto& frame : j["frames"]) {
        cg_handshot shot = shot_from_json(frame);
        cg_handfilm_add_shot(film, &shot);
    }
    return film;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

struct Args {
    std::string              model_path;
    std::string              registry_path;
    std::string              gesture_ids_path;
    std::string              pose_model_path;
    std::string              pose_manifest_path;
    bool                     holds          = false;
    bool                     bypass_phase2  = false;
    std::string              telemetry_path;
    std::string              session_path;
    bool                     pair_tracks    = false;
    std::string              replay_path;
    std::string              convert_path;
    std::string              out_path;
    std::string              config_path;
    std::string              drop;
    bool                     track          = false;
    std::vector<std::string> film_paths;
};

// Slots for shots in feed order, as the binding assigns them (see above).
static std::vector<int> assign_slots(const std::vector<cg_handshot>& shots) {
    std::vector<int> slots(shots.size(), -1);
    cg_hand_tracker_ref tracker = cg_hand_tracker_create();
    for (size_t first = 0; first < shots.size();) {
        size_t end = first + 1;
        while (end < shots.size() && shots[end].timestamp == shots[first].timestamp) ++end;
        std::vector<cg_handshot> hands;
        std::vector<size_t>      at;
        for (size_t i = first; i < end; ++i) {
            if (shots[i].is_absent) continue;
            hands.push_back(shots[i]);
            at.push_back(i);
        }
        std::vector<int> frame_slots(hands.size());
        cg_hand_tracker_assign(tracker, hands.data(), static_cast<int>(hands.size()), frame_slots.data());
        for (size_t h = 0; h < hands.size(); ++h) slots[at[h]] = frame_slots[h];
        first = end;
    }
    cg_hand_tracker_destroy(tracker);
    return slots;
}

// ---------------------------------------------------------------------------
// --telemetry output, and forwarding to the --session-out recorder
// ---------------------------------------------------------------------------

struct TelemetrySink {
    std::ofstream out;
    std::string   film_path;

    // --session-out: the recorder, and what the rig handed it, kept for the
    // read-back check.
    cg_session_recorder_ref         recorder = nullptr;
    int                             track    = CG_SESSION_ABSENT_TRACK; // last recorded shot's
    std::vector<cg_session_shot>    shots;
    std::vector<cg_frame_telemetry> rows;
    size_t                          events   = 0;
};

static json row_json(const cg_frame_telemetry* r) {
    json j;
    j["t"]                = r->timestamp;
    j["handedness"]       = r->handedness;
    j["is_absent"]        = r->is_absent != 0;
    j["track_index"]      = r->track_index;
    j["slot"]             = r->slot;
    j["gate_enabled"]     = r->gate_enabled != 0;
    j["gate_open"]        = r->gate_open != 0;
    j["buffer_count"]     = r->buffer_count;
    j["raw_energy"]       = r->raw_energy_valid ? json(r->raw_energy) : json(nullptr);
    if (r->smoothed_energy_valid) {
        j["smoothed_energy"] = r->smoothed_energy;
        j["hold_run_frames"] = r->hold_run_frames;
        j["hold_run_ms"]     = r->hold_run_ms;
    } else {
        j["smoothed_energy"] = nullptr;
    }
    j["commit_deadline"]     = r->commit_deadline;
    j["min_buffer_deadline"] = r->min_buffer_deadline;
    return j;
}

static void on_frame_telemetry(void* ctx, const cg_frame_telemetry* r) {
    auto* sink = static_cast<TelemetrySink*>(ctx);
    if (sink->recorder) {
        cg_frame_telemetry row = *r;
        row.track_index = sink->track; // the stamp the recorder applies
        sink->rows.push_back(row);
        cg_session_recorder_append_telemetry(sink->recorder, r);
    }
    if (!sink->out.is_open()) return;
    json j = row_json(r);
    j["film_path"] = sink->film_path;
    j["type"]      = "frame";
    sink->out << j.dump() << "\n";
}

static json candidate_list(const cg_decision_event* e) {
    json ids = json::array();
    for (int i = 0; i < e->n_candidates; ++i) ids.push_back(e->candidate_ids[i]);
    return ids;
}

static void on_decision_event(void* ctx, const cg_decision_event* e) {
    auto* sink = static_cast<TelemetrySink*>(ctx);
    if (sink->recorder) {
        cg_session_recorder_append_decision_event(sink->recorder, e);
        ++sink->events;
    }
    if (!sink->out.is_open()) return;
    json j;
    j["film_path"] = sink->film_path;
    j["type"]      = "event";
    j["event"]     = cg_decision_event_kind_name(e->kind);
    j["reason"]    = cg_decision_event_reason_name(e->kind, e->reason);
    j["t"]         = e->timestamp;
    j["slot"]      = e->slot;
    switch (e->kind) {
    case CG_EVENT_CYCLE_ENDED:
    case CG_EVENT_CYCLE_SKIPPED:
        j["buffer_count"] = e->buffer_count;
        break;
    case CG_EVENT_HOLD_COMPLETED:
        j["pose_id"]         = e->pose_id;
        j["confidence"]      = e->confidence;
        j["accepted"]        = e->accepted != 0;
        j["hold_start_time"] = e->hold_start_time;
        j["rep_shot_time"]   = e->rep_shot_time;
        j["observed_seq"]    = std::vector<int>(e->observed_seq, e->observed_seq + e->n_observed);
        break;
    case CG_EVENT_PHASE3_PREDICTION:
        j["buffer_count"] = e->buffer_count;
        j["restricted"]   = e->restricted != 0;
        j["accepted"]     = e->accepted != 0;
        j["gesture_id"]   = e->gesture_id ? e->gesture_id : "";
        j["top_gesture_id"] = e->top_gesture_id ? e->top_gesture_id : "";
        j["confidence"]   = e->confidence;
        if (e->restricted) j["candidates"] = candidate_list(e);
        break;
    case CG_EVENT_COMMIT_FIRED:
        j["candidates"]          = candidate_list(e);
        j["commit_deadline"]     = e->commit_deadline;
        j["min_buffer_deadline"] = e->min_buffer_deadline;
        break;
    default:
        break;
    }
    sink->out << j.dump() << "\n";
}

// ---------------------------------------------------------------------------
// --session-out
// ---------------------------------------------------------------------------

static std::string base_name(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

static cg_session_model_files model_files(const Args& a) {
    auto opt = [](const std::string& s) { return s.empty() ? nullptr : s.c_str(); };
    cg_session_model_files files{};
    files.gesture_model = opt(a.model_path);
    files.gesture_ids   = opt(a.gesture_ids_path);
    files.pose_model    = opt(a.pose_model_path);
    files.pose_manifest = opt(a.pose_manifest_path);
    return files;
}

// Creates and starts the recorder; the manifest carries the rig's model files,
// the recognizer config, and the film list.
static cg_session_recorder_ref start_session(const Args& a, cg_recognizer_ref rec) {
    cg_session_recorder_ref r = cg_session_recorder_create(a.session_path.c_str());
    if (!r) {
        std::cerr << "Cannot create session recorder for " << a.session_path << "\n";
        return nullptr;
    }
    std::string films;
    for (const auto& p : a.film_paths) films += (films.empty() ? "" : ",") + base_name(p);
    const std::string film_count = std::to_string(a.film_paths.size());
    const std::string mode = std::string(a.holds ? "holds" : "plain")
                           + (a.bypass_phase2 ? "+bypass_phase2" : "")
                           + (a.pair_tracks ? "+pair_tracks" : "");
    cg_session_kv extra[] = {
        {"generator",  "replay_rig"},
        {"mode",       mode.c_str()},
        {"film_count", film_count.c_str()},
        {"films",      films.c_str()},
    };
    cg_session_provenance prov{};
    prov.app_version = "replay_rig";
    prov.extra       = extra;
    prov.n_extra     = 4;

    const cg_session_model_files files = model_files(a);

    if (!cg_session_recorder_start(r, rec, &prov, &files)) {
        std::cerr << "Cannot start session: " << cg_session_recorder_last_error(r) << "\n";
        cg_session_recorder_destroy(r);
        return nullptr;
    }
    return r;
}

template <typename T>
static bool same_bits(const T& a, const T& b) { return std::memcmp(&a, &b, sizeof(T)) == 0; }

static bool same_shot(const cg_session_shot& a, const cg_session_shot& b) {
    if (!same_bits(a.shot.timestamp, b.shot.timestamp) || !same_bits(a.pts, b.pts)
            || a.shot.handedness != b.shot.handedness || a.shot.is_absent != b.shot.is_absent
            || a.track_index != b.track_index || a.has_pts != b.has_pts) {
        return false;
    }
    for (int i = 0; i < 21; ++i) {
        if (!same_bits(a.shot.landmarks[i].x, b.shot.landmarks[i].x)
                || !same_bits(a.shot.landmarks[i].y, b.shot.landmarks[i].y)
                || !same_bits(a.shot.landmarks[i].z, b.shot.landmarks[i].z)) {
            return false;
        }
    }
    return true;
}

static bool same_row(const cg_frame_telemetry& a, const cg_frame_telemetry& b) {
    return same_bits(a.timestamp, b.timestamp) && same_bits(a.commit_deadline, b.commit_deadline)
        && same_bits(a.min_buffer_deadline, b.min_buffer_deadline)
        && same_bits(a.raw_energy, b.raw_energy) && same_bits(a.smoothed_energy, b.smoothed_energy)
        && same_bits(a.hold_run_ms, b.hold_run_ms) && a.hold_run_frames == b.hold_run_frames
        && a.track_index == b.track_index && a.buffer_count == b.buffer_count
        && a.handedness == b.handedness && a.is_absent == b.is_absent
        && a.gate_enabled == b.gate_enabled && a.gate_open == b.gate_open
        && a.raw_energy_valid == b.raw_energy_valid
        && a.smoothed_energy_valid == b.smoothed_energy_valid;
}

// Reads the bundle back and compares it with what the rig recorded.
static bool verify_session(const std::string& path, const TelemetrySink& sink) {
    char err[512];
    cg_session_reader_ref rd = cg_session_reader_open(path.c_str(), err, sizeof(err));
    if (!rd) {
        std::cerr << "Session read-back failed to open: " << err << "\n";
        return false;
    }
    std::string problem;
    if (!cg_session_reader_is_complete(rd))  problem = "manifest not complete";
    if (cg_session_reader_is_truncated(rd))  problem = "truncated";

    std::map<int, std::vector<cg_session_shot>> by_track;
    for (const auto& s : sink.shots) by_track[s.track_index].push_back(s);
    if (problem.empty() && cg_session_reader_track_count(rd) != static_cast<int>(by_track.size())) {
        problem = "track count differs";
    }
    for (const auto& [track, expected] : by_track) {
        if (!problem.empty()) break;
        std::vector<cg_session_shot> got(expected.size());
        if (cg_session_reader_shot_count(rd, track) != expected.size()
                || cg_session_reader_read_shots(rd, track, 0, got.size(), got.data()) != got.size()) {
            problem = "shot count differs on track " + std::to_string(track);
            break;
        }
        for (size_t i = 0; i < got.size(); ++i) {
            if (!same_shot(got[i], expected[i])) {
                problem = "shot " + std::to_string(i) + " differs on track " + std::to_string(track);
                break;
            }
        }
    }
    if (problem.empty()) {
        std::vector<cg_frame_telemetry> rows(sink.rows.size());
        if (cg_session_reader_telemetry_count(rd) != rows.size()
                || cg_session_reader_read_telemetry(rd, 0, rows.size(), rows.data()) != rows.size()) {
            problem = "telemetry row count differs";
        } else {
            for (size_t i = 0; i < rows.size(); ++i) {
                if (!same_row(rows[i], sink.rows[i])) {
                    problem = "telemetry row " + std::to_string(i) + " differs";
                    break;
                }
            }
        }
    }
    if (problem.empty() && cg_session_reader_event_count(rd) != sink.events) {
        problem = "event count differs";
    }

    if (problem.empty()) {
        std::cerr << "Session " << path << ": " << sink.shots.size() << " shots on "
                  << by_track.size() << " tracks, " << sink.rows.size() << " telemetry rows, "
                  << sink.events << " events; read back bit-for-bit: OK\n";
    } else {
        std::cerr << "Session " << path << " read-back MISMATCH: " << problem << "\n";
    }
    cg_session_reader_close(rd);
    return problem.empty();
}

// ---------------------------------------------------------------------------
// --replay
// ---------------------------------------------------------------------------

static json divergence_json(const cg_session_divergence& d) {
    static const std::pair<int, const char*> names[] = {
        {CG_DIVERGENCE_GATE, "gate"},             {CG_DIVERGENCE_BUFFER, "buffer"},
        {CG_DIVERGENCE_RAW_ENERGY, "raw_energy"}, {CG_DIVERGENCE_HOLD, "hold"},
        {CG_DIVERGENCE_DEADLINES, "deadlines"},   {CG_DIVERGENCE_EVENTS, "events"},
    };
    json fields = json::array();
    for (const auto& [bit, name] : names) if (d.fields & bit) fields.push_back(name);
    return {{"type", "divergence"}, {"first_row", d.first_row}, {"row_count", d.row_count},
            {"start", d.start}, {"end", d.end}, {"track", d.track_index}, {"fields", fields}};
}

static int run_replay(const Args& a) {
    char err[512] = "";
    cg_session_reader_ref rd = cg_session_reader_open(a.replay_path.c_str(), err, sizeof(err));
    if (!rd) {
        std::cerr << "Cannot open session: " << err << "\n";
        return 2;
    }
    const cg_session_model_files files = model_files(a);
    cg_session_replay_ref rp = cg_session_replay_run(rd, &files, err, sizeof(err));
    if (!rp) {
        std::cerr << "Replay failed: " << err << "\n";
        cg_session_reader_close(rd);
        return 2;
    }

    for (size_t i = 0; i < cg_session_replay_event_count(rp); ++i) {
        std::cout << cg_session_replay_event_json(rp, i) << "\n";
    }
    std::vector<cg_frame_telemetry> rows(cg_session_replay_telemetry_count(rp));
    rows.resize(cg_session_replay_read_telemetry(rp, 0, rows.size(), rows.data()));
    for (const auto& r : rows) {
        json j = row_json(&r);
        j["type"] = "row";
        std::cout << j.dump() << "\n";
    }
    const size_t n_div = cg_session_replay_divergence_count(rp);
    size_t diverging_rows = 0;
    for (size_t i = 0; i < n_div; ++i) {
        cg_session_divergence d{};
        cg_session_replay_get_divergence(rp, i, &d);
        diverging_rows += d.row_count;
        std::cout << divergence_json(d).dump() << "\n";
    }

    const int mismatch = cg_session_replay_model_mismatch(rp);
    std::string differ;
    static const std::pair<int, const char*> files_named[] = {
        {CG_REPLAY_GESTURE_MODEL, "gesture_model"}, {CG_REPLAY_GESTURE_IDS, "gesture_ids"},
        {CG_REPLAY_POSE_MODEL, "pose_model"},       {CG_REPLAY_POSE_MANIFEST, "pose_manifest"},
    };
    for (const auto& [bit, name] : files_named) {
        if (mismatch & bit) differ += std::string(differ.empty() ? "" : ", ") + name;
    }
    std::cerr << "Replay " << a.replay_path << ": " << rows.size() << " rows, "
              << cg_session_replay_event_count(rp) << " events, " << n_div << " divergences over "
              << diverging_rows << " rows";
    if (!differ.empty()) std::cerr << "; models differ from the recording: " << differ;
    std::cerr << "\n";

    cg_session_replay_destroy(rp);
    cg_session_reader_close(rd);
    if (mismatch) return 7;
    return n_div == 0 ? 0 : 6;
}

// ---------------------------------------------------------------------------
// --convert
// ---------------------------------------------------------------------------

static int run_convert(const Args& a) {
    ConvertOptions o;
    o.in     = a.convert_path;
    o.out    = a.out_path;
    o.models = model_files(a);
    if (o.out.empty()) {
        std::cerr << "--convert needs --out\n";
        return 2;
    }
    if      (a.drop == "keep_1_of_2") o.drop = FrameDrop::keep_1_of_2;
    else if (a.drop == "keep_2_of_3") o.drop = FrameDrop::keep_2_of_3;
    else if (a.drop == "random_25")   o.drop = FrameDrop::random_25;
    else if (!a.drop.empty()) {
        std::cerr << "Unknown --drop: " << a.drop << "\n";
        return 2;
    }
    if (!a.config_path.empty()) {
        std::ifstream f(a.config_path);
        std::stringstream text;
        text << f.rdbuf();
        if (!f || text.str().empty()) {
            std::cerr << "Cannot read --config file: " << a.config_path << "\n";
            return 2;
        }
        o.config_json = text.str();
    }
    std::string error, warning;
    if (!convertSession(o, &error, &warning)) {
        std::cerr << "Cannot convert " << o.in << ": " << error << "\n";
        return 2;
    }
    if (!warning.empty()) std::cerr << "Warning: " << warning << "\n";
    std::cerr << "Converted " << o.in << " to " << o.out << "\n";
    return 0;
}

// ---------------------------------------------------------------------------
// --track
// ---------------------------------------------------------------------------

namespace {

struct TrackStats {
    size_t frames = 0, two_hand_frames = 0;
    size_t leaves = 0, index_changed = 0, slot_changed = 0;
    size_t same_label_close = 0;
    std::vector<double> steps;

    void add(const TrackStats& o) {
        frames += o.frames; two_hand_frames += o.two_hand_frames;
        leaves += o.leaves; index_changed += o.index_changed; slot_changed += o.slot_changed;
        same_label_close += o.same_label_close;
        steps.insert(steps.end(), o.steps.begin(), o.steps.end());
    }

    json toJson() const {
        std::vector<double> sorted = steps;
        std::sort(sorted.begin(), sorted.end());
        const double max = sorted.empty() ? 0.0 : sorted.back();
        const double p99 = sorted.empty() ? 0.0 : sorted[std::min(sorted.size() - 1, sorted.size() * 99 / 100)];
        size_t above = 0;
        for (double d : sorted) above += d > 0.1 ? 1 : 0;
        return {{"frames", frames}, {"two_hand_frames", two_hand_frames},
                {"leaves", leaves}, {"index_changed", index_changed}, {"slot_changed", slot_changed},
                {"steps", {{"count", sorted.size()}, {"max", max}, {"p99", p99}, {"above_0_1", above}}},
                {"same_label_close", same_label_close}};
    }
};

struct FrameHand { double x, y; int index; int slot; cg_handedness label; };

FrameHand frame_hand(const cg_handshot& s, int index, int slot) {
    double x = 0.0, y = 0.0;
    for (const auto& p : s.landmarks) { x += p.x; y += p.y; }
    return {x / 21.0, y / 21.0, index, slot, s.handedness};
}

bool track_session(const std::string& path, TrackStats* out) {
    char err[512] = "";
    cg_session_reader_ref rd = cg_session_reader_open(path.c_str(), err, sizeof(err));
    if (!rd) {
        std::cerr << "Cannot open session " << path << ": " << err << "\n";
        return false;
    }
    // Shots in the order they were fed: the order of the telemetry rows.
    std::vector<cg_frame_telemetry> rows(cg_session_reader_telemetry_count(rd));
    rows.resize(cg_session_reader_read_telemetry(rd, 0, rows.size(), rows.data()));
    std::map<int, size_t> next;
    std::vector<cg_handshot> shots;
    std::vector<int>         index; // MediaPipe index (the session track)
    for (const auto& row : rows) {
        cg_session_shot s{};
        if (cg_session_reader_read_shots(rd, row.track_index, next[row.track_index]++, 1, &s) != 1) break;
        shots.push_back(s.shot);
        index.push_back(s.track_index);
    }
    cg_session_reader_close(rd);

    const std::vector<int> slots = assign_slots(shots);
    TrackStats st;
    std::vector<FrameHand> prev;
    std::map<int, std::pair<double, FrameHand>> last_of_slot; // slot -> (time, hand)
    for (size_t first = 0; first < shots.size();) {
        size_t end = first + 1;
        while (end < shots.size() && shots[end].timestamp == shots[first].timestamp) ++end;
        const double t = shots[first].timestamp;
        std::vector<FrameHand> hands;
        for (size_t i = first; i < end; ++i) {
            if (!shots[i].is_absent && slots[i] >= 0) hands.push_back(frame_hand(shots[i], index[i], slots[i]));
        }
        ++st.frames;
        if (hands.size() == 2) {
            ++st.two_hand_frames;
            const double d = std::hypot(hands[0].x - hands[1].x, hands[0].y - hands[1].y);
            if (hands[0].label == hands[1].label && d < 0.05) ++st.same_label_close;
        }
        if (hands.size() == 1 && prev.size() == 2) {
            const FrameHand& h = hands[0];
            auto dist = [&](const FrameHand& p) { return std::hypot(p.x - h.x, p.y - h.y); };
            const FrameHand& stayed = dist(prev[0]) <= dist(prev[1]) ? prev[0] : prev[1];
            ++st.leaves;
            if (stayed.index != h.index) ++st.index_changed;
            if (stayed.slot != h.slot) ++st.slot_changed;
        }
        for (const auto& h : hands) {
            auto it = last_of_slot.find(h.slot);
            if (it != last_of_slot.end() && t - it->second.first <= 0.2) {
                st.steps.push_back(std::hypot(h.x - it->second.second.x, h.y - it->second.second.y));
            }
            last_of_slot[h.slot] = {t, h};
        }
        prev = hands;
        first = end;
    }
    *out = st;
    return true;
}

} // namespace

static int run_track(const std::vector<std::string>& paths) {
    if (paths.empty()) {
        std::cerr << "Usage: replay_rig --track <bundle.cgsession> [<bundle.cgsession> ...]\n";
        return 2;
    }
    TrackStats total;
    int status = 0;
    for (const auto& path : paths) {
        TrackStats st;
        if (!track_session(path, &st)) { status = 2; continue; }
        json j = st.toJson();
        j["session"] = path;
        std::cout << j.dump() << "\n";
        total.add(st);
    }
    json j = total.toJson();
    j["session"] = "total";
    std::cout << j.dump() << "\n";
    return status;
}

static Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model"        && i+1 < argc) { a.model_path        = argv[++i]; }
        else if (arg == "--registry"  && i+1 < argc) { a.registry_path     = argv[++i]; }
        else if (arg == "--gesture-ids" && i+1 < argc) { a.gesture_ids_path = argv[++i]; }
        else if (arg == "--pose-model"   && i+1 < argc) { a.pose_model_path   = argv[++i]; }
        else if (arg == "--pose-manifest" && i+1 < argc) { a.pose_manifest_path = argv[++i]; }
        else if (arg == "--holds")        { a.holds         = true; }
        else if (arg == "--bypass-phase2") { a.bypass_phase2 = true; }
        else if (arg == "--telemetry" && i+1 < argc) { a.telemetry_path = argv[++i]; }
        else if (arg == "--session-out" && i+1 < argc) { a.session_path = argv[++i]; }
        else if (arg == "--pair-tracks")  { a.pair_tracks = true; }
        else if (arg == "--replay" && i+1 < argc) { a.replay_path = argv[++i]; }
        else if (arg == "--convert" && i+1 < argc) { a.convert_path = argv[++i]; }
        else if (arg == "--out" && i+1 < argc)     { a.out_path = argv[++i]; }
        else if (arg == "--config" && i+1 < argc)  { a.config_path = argv[++i]; }
        else if (arg == "--drop" && i+1 < argc)    { a.drop = argv[++i]; }
        else if (arg == "--track")        { a.track = true; }
        else if (arg[0] != '-')           { a.film_paths.push_back(arg); }
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
        }
    }
    return a;
}

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);
    if (!args.replay_path.empty()) return run_replay(args);
    if (!args.convert_path.empty()) return run_convert(args);
    if (args.track) return run_track(args.film_paths);

    // Exactly one class-list source.
    if (args.model_path.empty() || args.film_paths.empty()
            || args.registry_path.empty() == args.gesture_ids_path.empty()) {
        std::cerr <<
            "Usage: replay_rig --model <tflite> (--gesture-ids <json> | --registry <json>)\n"
            "                  [--pose-model <tflite>] [--pose-manifest <json>]\n"
            "                  [--holds] [--bypass-phase2] [--telemetry <path>]\n"
            "                  <film.json>...\n"
            "       replay_rig --replay <bundle.cgsession> [--model <tflite> --gesture-ids <json>]\n"
            "                  [--pose-model <tflite> --pose-manifest <json>]\n"
            "       replay_rig --convert <old.cgsession> --out <new.cgsession> [models as above]\n"
            "                  [--config <json>] [--drop keep_1_of_2|keep_2_of_3|random_25]\n"
            "       replay_rig --track <bundle.cgsession>...\n";
        return 1;
    }

    // Load gesture model. --gesture-ids is the server's sidecar, a JSON array in
    // the model's output order, passed through verbatim; --registry derives the
    // list locally (legacy, see cg_gesture_model_load).
    cg_gesture_model_ref model = nullptr;
    if (!args.gesture_ids_path.empty()) {
        std::vector<std::string> ids;
        try {
            std::ifstream f(args.gesture_ids_path);
            if (!f.is_open()) throw std::runtime_error("cannot open");
            ids = json::parse(f).get<std::vector<std::string>>();
        } catch (const std::exception& e) {
            std::cerr << "Bad --gesture-ids file " << args.gesture_ids_path
                      << " (expected a JSON array of strings): " << e.what() << "\n";
            return 2;
        }
        std::vector<const char*> id_ptrs;
        for (const auto& id : ids) id_ptrs.push_back(id.c_str());
        model = cg_gesture_model_load_with_ids(
            args.model_path.c_str(), id_ptrs.data(), static_cast<int>(id_ptrs.size()));
    } else {
        model = cg_gesture_model_load(
            args.model_path.c_str(), args.registry_path.c_str());
    }
    if (!model) {
        std::cerr << "Failed to load gesture model from: " << args.model_path << "\n";
        return 2;
    }

    // Load pose model (optional).
    if (!args.pose_model_path.empty() && !args.pose_manifest_path.empty()) {
        if (!cg_gesture_model_load_pose(model,
                args.pose_model_path.c_str(),
                args.pose_manifest_path.c_str())) {
            std::cerr << "Warning: failed to load pose model — holds mode disabled.\n";
        }
    }

    // Build recognizer config.
    cg_recognizer_config cfg = cg_recognizer_default_config();
    cfg.gate_enabled          = 1;
    cfg.holds_enabled         = (args.holds && !args.pose_model_path.empty()) ? 1 : 0;
    cfg.motion_gate.cooldown_ms = 0; // report every gesture of a film

    cg_recognizer_ref rec = cg_recognizer_create(&cfg, model);
    if (!rec) {
        std::cerr << "Failed to create recognizer.\n";
        cg_gesture_model_destroy(model);
        return 3;
    }

    if (args.bypass_phase2) cg_recognizer_set_bypass_phase2(rec, 1);

    TelemetrySink sink;
    if (!args.telemetry_path.empty()) {
        sink.out.open(args.telemetry_path);
        if (!sink.out.is_open()) {
            std::cerr << "Cannot open --telemetry file: " << args.telemetry_path << "\n";
            cg_recognizer_destroy(rec);
            cg_gesture_model_destroy(model);
            return 4;
        }
    }

    const bool session = !args.session_path.empty();
    if (args.pair_tracks && !session) {
        std::cerr << "--pair-tracks needs --session-out\n";
        cg_recognizer_destroy(rec);
        cg_gesture_model_destroy(model);
        return 1;
    }
    if (session) {
        sink.recorder = start_session(args, rec);
        if (!sink.recorder) {
            cg_recognizer_destroy(rec);
            cg_gesture_model_destroy(model);
            return 4;
        }
    }
    // Installed after the recorder's own: the rig forwards to it, so it can
    // keep what it handed over for the read-back check.
    if (sink.out.is_open() || session) {
        cg_recognizer_set_frame_telemetry_callback(rec, on_frame_telemetry, &sink);
        cg_recognizer_set_decision_event_callback(rec, on_decision_event, &sink);
    }

    // Per-film (or per-pair) replay: push shots one at a time, then check for a
    // result. Because the replay rig is offline (no timer-based T_commit), we
    // tick timers with synthetic timestamps before each shot.
    const size_t step = args.pair_tracks ? 2 : 1;
    double next_start = 0.0; // --session-out: where the next film starts on the timeline
    for (size_t fi = 0; fi < args.film_paths.size(); fi += step) {
        std::vector<std::string> paths(args.film_paths.begin() + fi,
            args.film_paths.begin() + std::min(fi + step, args.film_paths.size()));

        std::vector<std::vector<cg_handshot>> films;
        bool skipped = false;
        for (const auto& path : paths) {
            try {
                cg_handfilm_ref film = film_from_file(path);
                std::vector<cg_handshot> shots(cg_handfilm_shot_count(film));
                for (size_t i = 0; i < shots.size(); ++i) cg_handfilm_get_shot(film, i, &shots[i]);
                cg_handfilm_destroy(film);
                films.push_back(std::move(shots));
            } catch (const std::exception& e) {
                std::cerr << "Skipping " << path << ": " << e.what() << "\n";
                skipped = true;
            }
        }
        if (skipped) continue;
        const std::string label = paths.size() == 1 ? paths[0] : paths[0] + " + " + paths[1];

        // Shots in feed order with their track: film i's hand is track i.
        if (session) {
            double base = next_start;
            if (base == 0.0) {
                for (const auto& f : films) {
                    if (!f.empty() && (base == 0.0 || f.front().timestamp < base)) base = f.front().timestamp;
                }
            }
            for (auto& f : films) {
                if (f.empty()) continue;
                const double shift = std::ceil(base - f.front().timestamp); // whole seconds: exact
                for (auto& shot : f) shot.timestamp += shift;
            }
        }
        std::vector<std::pair<cg_handshot, int>> feed;
        for (size_t t = 0; t < films.size(); ++t) {
            for (const auto& shot : films[t]) feed.push_back({shot, static_cast<int>(t)});
        }
        if (films.size() > 1) { // merge a pair by time; a single film keeps its order
            std::stable_sort(feed.begin(), feed.end(), [](const auto& a, const auto& b) {
                return a.first.timestamp < b.first.timestamp;
            });
        }

        // Detected results for this film.
        struct Result {
            std::string gesture_id;
            std::string gesture_name;
            float       confidence     = 0.0f;
            int         candidate_size = -1;
        };
        std::vector<Result> results;

        auto gesture_cb = [](void* ctx,
                              const cg_gesture_prediction* pred,
                              cg_handfilm_ref /*film*/,
                              int cand_size,
                              int /*slot*/) {
            auto* v = reinterpret_cast<std::vector<Result>*>(ctx);
            v->push_back({pred->gesture_id, pred->gesture_name,
                          pred->confidence, cand_size});
        };
        cg_recognizer_set_gesture_callback(rec, gesture_cb, &results);

        // Reset gate state between films. A cycle still open from the previous
        // film ends here, so its event is attributed to that film.
        cg_recognizer_reset_gate(rec);
        cg_recognizer_set_gate_enabled(rec, 1);
        sink.film_path = label;

        std::vector<cg_handshot> feed_shots;
        for (const auto& entry : feed) feed_shots.push_back(entry.first);
        const std::vector<int> slots = assign_slots(feed_shots);

        double last_ts = 0.0;
        for (size_t k = 0; k < feed.size(); ++k) {
            const auto& [shot, track] = feed[k];
            if (k == 0 || shot.timestamp != last_ts) {
                cg_recognizer_tick_timers(rec, cgsession::justBefore(shot.timestamp));
            }
            last_ts = shot.timestamp;
            if (sink.recorder) {
                cg_session_shot ss{};
                ss.shot        = shot;
                ss.track_index = shot.is_absent ? CG_SESSION_ABSENT_TRACK : track;
                cg_session_recorder_record_shot(sink.recorder, &ss);
                sink.shots.push_back(ss);
                sink.track = ss.track_index;
            }
            cg_recognizer_process_shot(rec, &shot, slots[k]);
        }
        // Final tick after the film to flush pending commits: far future
        // normally, +1 s on a session timeline (see --session-out).
        const double flush_ts = last_ts + (session ? 1.0 : 10.0);
        cg_recognizer_tick_timers(rec, flush_ts);
        if (sink.recorder) {
            // Recorded, so a replay resets where the rig did (see --session-out).
            cg_session_recorder_append_binding_event(sink.recorder, flush_ts, "gate_reset",
                                                     "{\"reason\":\"film_end\"}");
            ++sink.events;
            cg_recognizer_reset_gate(rec);
        }
        next_start = last_ts + 1.5;

        // Emit one JSON line per result (or one empty-result line if none).
        if (results.empty()) {
            json out;
            out["film_path"]          = label;
            out["gesture_id"]         = "";
            out["gesture_name"]       = "";
            out["confidence"]         = 0.0;
            out["candidate_set_size"] = -1;
            std::cout << out.dump() << "\n";
        } else {
            for (const auto& r : results) {
                json out;
                out["film_path"]          = label;
                out["gesture_id"]         = r.gesture_id;
                out["gesture_name"]       = r.gesture_name;
                out["confidence"]         = r.confidence;
                out["candidate_set_size"] = r.candidate_size;
                std::cout << out.dump() << "\n";
            }
        }
    }

    int status = 0;
    if (sink.recorder) {
        if (!cg_session_recorder_stop(sink.recorder)) {
            std::cerr << "Session stop failed: " << cg_session_recorder_last_error(sink.recorder) << "\n";
            status = 5;
        }
        cg_session_recorder_destroy(sink.recorder);
        sink.recorder = nullptr;
        if (status == 0 && !verify_session(args.session_path, sink)) status = 5;
    }

    cg_recognizer_destroy(rec);
    cg_gesture_model_destroy(model);
    return status;
}
