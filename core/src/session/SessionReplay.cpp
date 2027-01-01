#include "CameraGestures/CameraGestures.h"
#include "SessionInternal.hpp"
#include "SessionManifest.hpp"
#include "Sha256.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

using json = nlohmann::json;
using namespace cgsession;

struct cg_session_replay_s {
    int                                mismatch = 0;
    std::vector<cg_frame_telemetry>    rows;
    std::vector<std::string>           events;
    std::vector<cg_session_divergence> divergences;
};

namespace {

void setError(char* buf, size_t len, const std::string& message) {
    if (!buf || len == 0) return;
    std::snprintf(buf, len, "%s", message.c_str());
}

template <typename T>
bool sameBits(const T& a, const T& b) { return std::memcmp(&a, &b, sizeof(T)) == 0; }

uint32_t rowDifference(const cg_frame_telemetry& a, const cg_frame_telemetry& b) {
    uint32_t d = 0;
    if (a.gate_open != b.gate_open || a.gate_enabled != b.gate_enabled) d |= CG_DIVERGENCE_GATE;
    if (a.buffer_count != b.buffer_count) d |= CG_DIVERGENCE_BUFFER;
    if (a.raw_energy_valid != b.raw_energy_valid
            || (a.raw_energy_valid && !sameBits(a.raw_energy, b.raw_energy))) {
        d |= CG_DIVERGENCE_RAW_ENERGY;
    }
    // The hold run is meaningful only with a smoothed value (cg_frame_telemetry).
    if (a.smoothed_energy_valid != b.smoothed_energy_valid
            || (a.smoothed_energy_valid
                && (!sameBits(a.smoothed_energy, b.smoothed_energy)
                    || !sameBits(a.hold_run_ms, b.hold_run_ms)
                    || a.hold_run_frames != b.hold_run_frames))) {
        d |= CG_DIVERGENCE_HOLD;
    }
    if (!sameBits(a.commit_deadline, b.commit_deadline)
            || !sameBits(a.min_buffer_deadline, b.min_buffer_deadline)) {
        d |= CG_DIVERGENCE_DEADLINES;
    }
    return d;
}

// An event as compared: everything but its time, which for a timer-fired
// event is the tick's clock (wall time live, shot time in the replay).
json comparable(const std::string& line) {
    json j = json::parse(line, nullptr, false);
    if (j.is_object()) j.erase("t");
    return j;
}

bool loadIds(const char* path, std::vector<std::string>* ids) {
    std::ifstream f(path);
    if (!f.is_open()) return false;
    json j = json::parse(f, nullptr, false);
    if (!j.is_array()) return false;
    for (const auto& v : j) {
        if (!v.is_string()) return false;
        ids->push_back(v.get<std::string>());
    }
    return true;
}

// Bits of the model files that differ from the recording.
bool modelMismatch(cg_session_reader_ref reader, const cg_session_model_files* files,
                   int* mismatch, std::string* error) {
    cg_session_file_records rec{};
    cg_session_reader_get_model_files(reader, &rec);
    const struct { const char* path; const cg_session_file_record* recorded; int bit; } roles[] = {
        {files ? files->gesture_model : nullptr, &rec.gesture_model, CG_REPLAY_GESTURE_MODEL},
        {files ? files->gesture_ids   : nullptr, &rec.gesture_ids,   CG_REPLAY_GESTURE_IDS},
        {files ? files->pose_model    : nullptr, &rec.pose_model,    CG_REPLAY_POSE_MODEL},
        {files ? files->pose_manifest : nullptr, &rec.pose_manifest, CG_REPLAY_POSE_MANIFEST},
    };
    *mismatch = 0;
    for (const auto& r : roles) {
        const bool recorded = r.recorded->name != nullptr;
        if (!r.path || !recorded) {
            if (r.path || recorded) *mismatch |= r.bit;
            continue;
        }
        std::string hex;
        uint64_t    size = 0;
        if (!Sha256::hashFile(r.path, &hex, &size)) {
            *error = std::string("cannot read model file: ") + r.path;
            return false;
        }
        if (!r.recorded->sha256 || hex != r.recorded->sha256) *mismatch |= r.bit;
    }
    return true;
}

// Events are compared per unit: a run of consecutive rows with the same
// timestamp and track. Recorded events are placed by timestamp and track, so
// rows that share both (corpus films repeat a frame time) cannot be told
// apart. On a device a unit is almost always one row.
std::vector<size_t> unitsOf(const std::vector<cg_frame_telemetry>& rows) {
    std::vector<size_t> unit(rows.size());
    for (size_t i = 1; i < rows.size(); ++i) {
        const bool same = sameBits(rows[i].timestamp, rows[i - 1].timestamp)
                       && rows[i].track_index == rows[i - 1].track_index;
        unit[i] = unit[i - 1] + (same ? 0 : 1);
    }
    return unit;
}

// The core events of one unit, as compared.
struct UnitEvents {
    std::vector<json> hand;     // in order
    std::vector<json> cooldown; // in order among themselves only
};

// Cooldown events belong to no hand. The one that ends the cooldown is made by
// the next shot, and carries the time at which the cooldown ended. So they are
// placed by time alone, and compared apart from the events around them.
bool isCooldownEvent(const std::string& name) {
    return name == cg_decision_event_kind_name(CG_EVENT_COOLDOWN_STARTED)
        || name == cg_decision_event_kind_name(CG_EVENT_COOLDOWN_EXPIRED)
        || name == cg_decision_event_kind_name(CG_EVENT_GESTURE_SUPPRESSED);
}

size_t lastRowAt(const std::vector<cg_frame_telemetry>& rows, double t) {
    const auto after = std::upper_bound(rows.begin(), rows.end(), t,
        [](double time, const cg_frame_telemetry& row) { return time < row.timestamp; });
    return after == rows.begin() ? 0 : after - rows.begin() - 1;
}

json comparableCooldown(json j) {
    j.erase("t");
    j.erase("track");
    return j;
}

// The replay's recognizer callbacks. An event made by a shot belongs to that
// shot's row; one fired by a timer or a reset belongs to the row before it.
struct Sink {
    cg_session_replay_s*                   out;
    const std::vector<cg_frame_telemetry>* recorded;
    const std::vector<size_t>*             unit_of;
    std::vector<UnitEvents>                units;
    int                                    track   = CG_SESSION_ABSENT_TRACK; // last fed shot's
    bool                                   in_shot = false;
};

void onRow(void* ctx, const cg_frame_telemetry* row) {
    auto* s = static_cast<Sink*>(ctx);
    cg_frame_telemetry r = *row;
    r.track_index = s->track; // as the recorder stamps it
    s->out->rows.push_back(r);
}

void onEvent(void* ctx, const cg_decision_event* event) {
    auto* s = static_cast<Sink*>(ctx);
    std::string line = decisionEventLine(*event, s->track);
    if (isCooldownEvent(cg_decision_event_kind_name(event->kind))) {
        const size_t row = lastRowAt(*s->recorded, event->timestamp);
        s->units[(*s->unit_of)[row]].cooldown.push_back(
            comparableCooldown(json::parse(line, nullptr, false)));
    } else {
        const size_t rows = s->out->rows.size();
        const size_t row  = s->in_shot ? rows : (rows > 0 ? rows - 1 : 0);
        s->units[(*s->unit_of)[std::min(row, s->unit_of->size() - 1)]].hand.push_back(comparable(line));
    }
    s->out->events.push_back(std::move(line));
}

struct BindingReset {
    double t;
    bool   cooldown; // or else the gate
};

// Recorded core events, placed into the units of the recorded rows (see the
// rules in SessionCapture.h).
std::vector<UnitEvents> placeRecordedEvents(cg_session_reader_ref reader,
                                            const std::vector<cg_frame_telemetry>& rows,
                                            const std::vector<size_t>& unit_of,
                                            std::vector<BindingReset>* resets) {
    const size_t n = rows.size();
    std::vector<UnitEvents> units(n > 0 ? unit_of.back() + 1 : 0);

    // Shot-made events come in row order, so each one's row is at or after the
    // previous one's. Events fired outside a shot are placed by time, which
    // does not move that search start: live, a timer fires on the wall clock,
    // ahead of the shots still being processed.
    size_t shot_row = 0;

    bool   in_timer_group = false; // the events a timer-fired commit emits share its t and track
    double group_t = 0.0;
    int    group_track = 0;

    // The wall clock behind shot timestamps can step back a little, so the
    // search for a shot's row runs a second past its time.
    constexpr double kShotSearchSlack = 1.0;

    const size_t count = cg_session_reader_event_count(reader);
    for (size_t i = 0; i < count; ++i) {
        json j = json::parse(cg_session_reader_event_json(reader, i), nullptr, false);
        if (!j.is_object()) continue;
        const std::string source = j.value("source", "");
        const std::string event  = j.value("event", "");
        const double      t      = j.value("t", 0.0);
        if (source == "binding") {
            if (event == "gate_reset")     resets->push_back({t, false});
            if (event == "cooldown_reset") resets->push_back({t, true});
            continue;
        }
        if (source != "core" || n == 0) continue;
        if (isCooldownEvent(event)) {
            units[unit_of[lastRowAt(rows, t)]].cooldown.push_back(comparableCooldown(std::move(j)));
            continue;
        }
        const int         track  = j.value("track", CG_SESSION_ABSENT_TRACK);
        const std::string reason = j.value("reason", "");

        const bool timer_commit = event == "commit_fired" && reason != "immediate";
        const bool same_group   = in_timer_group && t == group_t && track == group_track;
        const bool detached     = timer_commit || same_group
                               || (event == "cycle_ended" && reason == "external_reset");
        if (timer_commit) {
            in_timer_group = true;
            group_t        = t;
            group_track    = track;
        } else if (!same_group) {
            in_timer_group = false;
        }

        auto matches = [&](size_t r) {
            return rows[r].timestamp == t && rows[r].track_index == track;
        };
        size_t row = shot_row;
        if (detached) {
            size_t r = shot_row;
            while (r < n && rows[r].timestamp <= t && !matches(r)) ++r;
            if (r < n && matches(r)) {
                row = r;
            } else {
                while (row + 1 < n && rows[row + 1].timestamp <= t) ++row;
            }
        } else {
            for (size_t r = shot_row; r < n && rows[r].timestamp <= t + kShotSearchSlack; ++r) {
                if (matches(r)) { row = r; break; }
            }
            shot_row = row;
        }
        j.erase("t");
        units[unit_of[row]].hand.push_back(std::move(j));
    }
    return units;
}

} // namespace

cg_gesture_model_ref cgsession::loadModel(const cg_session_model_files* files, std::string* error) {
    if (!files || !files->gesture_model) return nullptr;
    std::vector<std::string> ids;
    if (!files->gesture_ids || !loadIds(files->gesture_ids, &ids)) {
        *error = "the gesture model needs gesture_ids, a JSON array of strings";
        return nullptr;
    }
    std::vector<const char*> ptrs;
    for (const auto& id : ids) ptrs.push_back(id.c_str());
    cg_gesture_model_ref model = cg_gesture_model_load_with_ids(
        files->gesture_model, ptrs.data(), static_cast<int>(ptrs.size()));
    if (!model) {
        *error = std::string("cannot load gesture model: ") + files->gesture_model;
        return nullptr;
    }
    if (files->pose_model || files->pose_manifest) {
        if (!files->pose_model || !files->pose_manifest
                || !cg_gesture_model_load_pose(model, files->pose_model, files->pose_manifest)) {
            cg_gesture_model_destroy(model);
            *error = "cannot load the pose model and its manifest";
            return nullptr;
        }
    }
    return model;
}

extern "C" {

cg_session_replay_ref cg_session_replay_run(cg_session_reader_ref         reader,
                                            const cg_session_model_files* files,
                                            char*                         error_buf,
                                            size_t                        error_buf_len) {
    if (!reader) { setError(error_buf, error_buf_len, "no session"); return nullptr; }

    cg_recognizer_config cfg{};
    int bypass = 0;
    if (!cg_session_reader_get_config(reader, &cfg, &bypass)) {
        setError(error_buf, error_buf_len, "the session was recorded without a recognizer config");
        return nullptr;
    }

    auto result = std::make_unique<cg_session_replay_s>();
    std::string error;
    if (!modelMismatch(reader, files, &result->mismatch, &error)) {
        setError(error_buf, error_buf_len, error);
        return nullptr;
    }
    cg_gesture_model_ref model = loadModel(files, &error);
    if (!model && !error.empty()) {
        setError(error_buf, error_buf_len, error);
        return nullptr;
    }

    std::vector<cg_frame_telemetry> recorded(cg_session_reader_telemetry_count(reader));
    recorded.resize(cg_session_reader_read_telemetry(reader, 0, recorded.size(), recorded.data()));

    const std::vector<size_t> unit_of = unitsOf(recorded);
    std::vector<BindingReset> resets;
    std::vector<UnitEvents> recorded_units = placeRecordedEvents(reader, recorded, unit_of, &resets);
    if (recorded.empty()) return result.release(); // nothing to replay

    cg_recognizer_ref rec = cg_recognizer_create(&cfg, model);
    if (!rec) {
        if (model) cg_gesture_model_destroy(model);
        setError(error_buf, error_buf_len, "cannot create a recognizer");
        return nullptr;
    }
    cg_recognizer_set_bypass_phase2(rec, bypass);
    Sink sink{result.get(), &recorded, &unit_of, std::vector<UnitEvents>(recorded_units.size())};
    cg_recognizer_set_frame_telemetry_callback(rec, onRow, &sink);
    cg_recognizer_set_decision_event_callback(rec, onEvent, &sink);

    size_t next_reset = 0;
    auto applyReset = [&](const BindingReset& reset) {
        cg_recognizer_tick_timers(rec, reset.t);
        if (reset.cooldown) cg_recognizer_reset_cooldown(rec);
        else                cg_recognizer_reset_gate(rec);
    };

    // The recorded shots, one per row, in row order.
    std::vector<cg_session_shot> shots;
    shots.reserve(recorded.size());
    std::map<int, size_t> next_shot; // per track
    for (const auto& row : recorded) {
        cg_session_shot s{};
        size_t& idx = next_shot[row.track_index];
        if (cg_session_reader_read_shots(reader, row.track_index, idx, 1, &s) != 1) break; // truncated
        if (!sameBits(s.shot.timestamp, row.timestamp)) {
            cg_recognizer_destroy(rec);
            if (model) cg_gesture_model_destroy(model);
            setError(error_buf, error_buf_len,
                     "telemetry row " + std::to_string(shots.size())
                     + " does not match the next shot of track " + std::to_string(row.track_index));
            return nullptr;
        }
        ++idx;
        shots.push_back(s);
    }

    // Slots, as the binding assigns them: the rows of one frame share its
    // timestamp, and its present hands go to the tracker together.
    std::vector<int> slots(shots.size(), -1);
    cg_hand_tracker_ref tracker = cg_hand_tracker_create();
    for (size_t first = 0; first < shots.size();) {
        size_t end = first + 1;
        while (end < shots.size() && sameBits(shots[end].shot.timestamp, shots[first].shot.timestamp)) ++end;
        std::vector<cg_handshot> hands;
        std::vector<size_t>      rows_of;
        for (size_t i = first; i < end; ++i) {
            if (shots[i].shot.is_absent) continue;
            hands.push_back(shots[i].shot);
            rows_of.push_back(i);
        }
        std::vector<int> frame_slots(hands.size());
        cg_hand_tracker_assign(tracker, hands.data(), static_cast<int>(hands.size()), frame_slots.data());
        for (size_t h = 0; h < hands.size(); ++h) slots[rows_of[h]] = frame_slots[h];
        first = end;
    }
    cg_hand_tracker_destroy(tracker);

    size_t fed = 0;
    for (size_t i = 0; i < shots.size(); ++i) {
        const cg_session_shot& s = shots[i];
        while (next_reset < resets.size() && resets[next_reset].t <= s.shot.timestamp) {
            applyReset(resets[next_reset++]);
        }
        // Once per frame, before its shots, as on a device: the timers run ahead
        // of the shots there, and not between the hands of one frame.
        if (i == 0 || !sameBits(s.shot.timestamp, shots[i - 1].shot.timestamp)) {
            cg_recognizer_tick_timers(rec, justBefore(s.shot.timestamp));
        }
        sink.track   = recorded[i].track_index;
        sink.in_shot = true;
        cg_recognizer_process_shot(rec, &s.shot, slots[i]);
        sink.in_shot = false;
        ++fed;
    }
    while (next_reset < resets.size()) applyReset(resets[next_reset++]);

    cg_recognizer_destroy(rec);
    if (model) cg_gesture_model_destroy(model);
    if (fed == 0) return result.release();

    // Rows the replay did not reach (a truncated shot stream) are not compared;
    // events placed on them fold into the last compared unit.
    const size_t last_unit = unit_of[fed - 1];
    for (size_t u = last_unit + 1; u < recorded_units.size(); ++u) {
        auto& last = recorded_units[last_unit];
        const auto& unit = recorded_units[u];
        last.hand.insert(last.hand.end(), unit.hand.begin(), unit.hand.end());
        last.cooldown.insert(last.cooldown.end(), unit.cooldown.begin(), unit.cooldown.end());
    }

    for (size_t i = 0; i < fed; ++i) {
        uint32_t d = rowDifference(result->rows[i], recorded[i]);
        const size_t u = unit_of[i];
        if ((i == 0 || unit_of[i - 1] != u)
                && (sink.units[u].hand != recorded_units[u].hand
                    || sink.units[u].cooldown != recorded_units[u].cooldown)) {
            d |= CG_DIVERGENCE_EVENTS;
        }
        if (d == 0) continue;
        auto& divs = result->divergences;
        if (!divs.empty() && divs.back().first_row + divs.back().row_count == i) {
            divs.back().row_count += 1;
            divs.back().end        = recorded[i].timestamp;
            divs.back().fields    |= d;
        } else {
            divs.push_back({i, 1, recorded[i].timestamp, recorded[i].timestamp,
                            recorded[i].track_index, d});
        }
    }
    return result.release();
}

void cg_session_replay_destroy(cg_session_replay_ref replay) { delete replay; }

int cg_session_replay_model_mismatch(cg_session_replay_ref replay) {
    return replay ? replay->mismatch : 0;
}

size_t cg_session_replay_telemetry_count(cg_session_replay_ref replay) {
    return replay ? replay->rows.size() : 0;
}

size_t cg_session_replay_read_telemetry(cg_session_replay_ref replay,
                                        size_t first, size_t count,
                                        cg_frame_telemetry* out) {
    if (!replay || !out || first >= replay->rows.size()) return 0;
    const size_t n = std::min(count, replay->rows.size() - first);
    std::copy_n(replay->rows.begin() + static_cast<long>(first), n, out);
    return n;
}

size_t cg_session_replay_event_count(cg_session_replay_ref replay) {
    return replay ? replay->events.size() : 0;
}

const char* cg_session_replay_event_json(cg_session_replay_ref replay, size_t i) {
    if (!replay || i >= replay->events.size()) return nullptr;
    return replay->events[i].c_str();
}

size_t cg_session_replay_divergence_count(cg_session_replay_ref replay) {
    return replay ? replay->divergences.size() : 0;
}

int cg_session_replay_get_divergence(cg_session_replay_ref replay, size_t i,
                                     cg_session_divergence* out) {
    if (!replay || !out || i >= replay->divergences.size()) return 0;
    *out = replay->divergences[i];
    return 1;
}

} // extern "C"
