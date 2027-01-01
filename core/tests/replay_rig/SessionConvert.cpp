#include "SessionConvert.hpp"
#include "SessionInternal.hpp"
#include "SessionManifest.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

// Internally every failure is an exception; convertSession turns it into *error.
[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }

struct ReaderClose { void operator()(cg_session_reader_s* r) const { cg_session_reader_close(r); } };
struct RecorderDestroy { void operator()(cg_session_recorder_s* r) const { cg_session_recorder_destroy(r); } };
struct RecognizerDestroy { void operator()(cg_recognizer_s* r) const { cg_recognizer_destroy(r); } };
struct ModelDestroy { void operator()(cg_gesture_model_s* m) const { cg_gesture_model_destroy(m); } };
struct TrackerDestroy { void operator()(cg_hand_tracker_s* t) const { cg_hand_tracker_destroy(t); } };

json readJson(const fs::path& path) {
    std::ifstream f(path);
    json j = json::parse(f, nullptr, false);
    if (j.is_discarded()) fail("cannot read " + path.string());
    return j;
}

// The recorded shots in the order they were fed: the order of the telemetry
// rows. A session cut off by a kill ends at its last complete row.
std::vector<cg_session_shot> readShots(cg_session_reader_ref reader, bool needs_pts) {
    std::vector<cg_frame_telemetry> rows(cg_session_reader_telemetry_count(reader));
    rows.resize(cg_session_reader_read_telemetry(reader, 0, rows.size(), rows.data()));
    std::vector<cg_session_shot> shots;
    std::map<int, size_t> next; // per track
    for (const auto& row : rows) {
        cg_session_shot s{};
        if (cg_session_reader_read_shots(reader, row.track_index, next[row.track_index]++, 1, &s) != 1) break;
        if (s.shot.timestamp != row.timestamp) fail("telemetry rows and shots do not line up");
        shots.push_back(s);
    }
    if (shots.empty()) fail("the session has no shots");
    for (size_t i = 0; needs_pts && i < shots.size(); ++i) {
        if (!shots[i].has_pts) {
            fail("shot " + std::to_string(i) + " has no capture time (PTS), so its clock cannot be corrected");
        }
        if (i > 0 && shots[i].pts < shots[i - 1].pts) fail("the capture times go backwards");
    }
    return shots;
}

// Where an event of the old clock falls on the new one: at the same place
// between the shots around it. Outside the shots it keeps its distance to the
// nearest one.
double newTime(double t, const std::vector<cg_session_shot>& shots, const std::vector<double>& corrected) {
    size_t i = 0;
    while (i < shots.size() && shots[i].shot.timestamp < t) ++i;
    if (i == 0) return corrected.front() + (t - shots.front().shot.timestamp);
    if (i == shots.size()) return corrected.back() + (t - shots.back().shot.timestamp);
    if (t == shots[i].shot.timestamp) return corrected[i];
    const double a = shots[i - 1].shot.timestamp, b = shots[i].shot.timestamp;
    return corrected[i - 1] + (corrected[i] - corrected[i - 1]) * (t - a) / (b - a);
}

struct BindingEvent {
    double t;
    json   fields;
};

std::vector<BindingEvent> bindingEvents(cg_session_reader_ref reader, bool version1,
                                        const std::vector<cg_session_shot>& shots,
                                        const std::vector<double>& corrected) {
    std::vector<BindingEvent> out;
    for (size_t i = 0; i < cg_session_reader_event_count(reader); ++i) {
        const json j = json::parse(cg_session_reader_event_json(reader, i), nullptr, false);
        // The library and the recorder write their own events again.
        if (!j.is_object() || j.value("source", "") != "binding") continue;
        // From before the library had a cooldown. It writes its own.
        const std::string name = j.value("event", "");
        if (name == "cooldown_started" || name == "cooldown_expired" || name == "gesture_suppressed") continue;
        const double t = j.value("t", 0.0);
        out.push_back({version1 ? newTime(t, shots, corrected) : t, j});
    }
    std::stable_sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.t < b.t; });
    return out;
}

// Overrides may only name parameters that exist, so a typo is not ignored.
void applyOverrides(json* base, const json& overrides, const std::string& path) {
    if (!overrides.is_object()) fail("config overrides are not a JSON object");
    for (const auto& [key, value] : overrides.items()) {
        if (!base->contains(key)) fail("unknown config parameter: " + path + key);
        json& target = (*base)[key];
        if (target.is_object()) {
            applyOverrides(&target, value, path + key + ".");
        } else if (target.is_number() != value.is_number() || target.is_boolean() != value.is_boolean()) {
            fail("wrong type for config parameter: " + path + key);
        } else {
            target = value;
        }
    }
}

// The recorded settings, and the library's defaults for the ones that the
// session does not have. In version 1 the energy thresholds, the run durations
// and the buffer limit had other units, so they take the defaults too.
// Overrides come last.
json newConfig(const json& manifest, bool version1, const std::string& overrides) {
    if (!manifest.contains("config") || !manifest["config"].is_object()) {
        fail("the session was recorded without a recognizer config");
    }
    json config = cgsession::configToJson(cg_recognizer_default_config(), false);
    json recorded = manifest["config"];
    if (version1) {
        recorded.erase("gesture_buffer_size");
        for (const char* key : {"t_open", "k_open_ms", "t_close", "k_close_ms"}) recorded["motion_gate"].erase(key);
        for (const char* key : {"t_hold", "k_hold_ms", "smooth_k_ms"}) recorded["holds"].erase(key);
    }
    applyOverrides(&config, recorded, "");
    if (!overrides.empty()) {
        const json o = json::parse(overrides, nullptr, false);
        applyOverrides(&config, o, "");
    }
    return config;
}

// Which frames stay. All hands of a frame share its answer.
std::vector<bool> keptFrames(size_t n, FrameDrop drop) {
    std::vector<bool> keep(n, true);
    std::mt19937 rng(20261223);
    for (size_t i = 0; i < n; ++i) {
        switch (drop) {
        case FrameDrop::none:        break;
        case FrameDrop::keep_1_of_2: keep[i] = i % 2 == 0;     break;
        case FrameDrop::keep_2_of_3: keep[i] = i % 3 != 2;     break;
        case FrameDrop::random_25:   keep[i] = rng() % 4 != 0; break;
        }
    }
    return keep;
}

const char* dropName(FrameDrop drop) {
    switch (drop) {
    case FrameDrop::none:        break;
    case FrameDrop::keep_1_of_2: return "keep_1_of_2";
    case FrameDrop::keep_2_of_3: return "keep_2_of_3";
    case FrameDrop::random_25:   return "random_25";
    }
    return "none";
}

const std::pair<const char*, const char* cg_session_model_files::*> kModelRoles[] = {
    {"gesture_model", &cg_session_model_files::gesture_model},
    {"gesture_ids",   &cg_session_model_files::gesture_ids},
    {"pose_model",    &cg_session_model_files::pose_model},
    {"pose_manifest", &cg_session_model_files::pose_manifest},
};

void convert(const ConvertOptions& options, std::string* warning) {
    std::string error;
    std::unique_ptr<cg_session_reader_s, ReaderClose> reader(cgsession::openAnyVersion(options.in, &error));
    if (!reader) fail(error);
    const json manifest = json::parse(cg_session_reader_manifest_json(reader.get()));

    // Without the models the new session would have no commits, and nothing
    // would say why.
    const json recorded_models = manifest.value("model_files", json::object());
    for (const auto& [role, path] : kModelRoles) {
        if (recorded_models.value(role, json()).is_object() && !(options.models.*path)) {
            fail(std::string("the session was recorded with a ") + role + "; pass one");
        }
    }

    // Later versions have the right clock.
    const bool version1 = cg_session_reader_format_version(reader.get()) == 1;
    const std::vector<cg_session_shot> shots = readShots(reader.get(), version1);
    // The clock of a live session: one calendar reading plus the capture time.
    const double offset = shots.front().shot.timestamp - shots.front().pts;
    std::vector<double> corrected;
    for (const auto& s : shots) corrected.push_back(version1 ? s.pts + offset : s.shot.timestamp);
    const std::vector<BindingEvent> events = bindingEvents(reader.get(), version1, shots, corrected);

    cg_recognizer_config config{};
    bool bypass = false;
    if (!cgsession::configFromJson(newConfig(manifest, version1, options.config_json), &config, &bypass)) {
        fail("the config is not complete");
    }

    std::unique_ptr<cg_gesture_model_s, ModelDestroy> model(cgsession::loadModel(&options.models, &error));
    if (!model && !error.empty()) fail(error);
    std::unique_ptr<cg_recognizer_s, RecognizerDestroy> recognizer(cg_recognizer_create(&config, model.get()));
    if (!recognizer) fail("cannot create a recognizer");
    cg_recognizer_set_bypass_phase2(recognizer.get(), bypass ? 1 : 0);

    cg_session_provenance provenance{};
    cg_session_reader_get_provenance(reader.get(), &provenance);
    const std::string original = fs::path(options.in).filename().string();
    std::vector<cg_session_kv> extra(provenance.extra, provenance.extra + provenance.n_extra);
    extra.push_back({"converted_from", original.c_str()});
    if (options.drop != FrameDrop::none) extra.push_back({"converted_drop", dropName(options.drop)});
    provenance.extra   = extra.data();
    provenance.n_extra = static_cast<int32_t>(extra.size());

    std::unique_ptr<cg_session_recorder_s, RecorderDestroy> recorder(cg_session_recorder_create(options.out.c_str()));
    if (!recorder) fail("cannot create a recorder");
    auto check = [&](int ok) { if (!ok) fail(cg_session_recorder_last_error(recorder.get())); };
    check(cg_session_recorder_start(recorder.get(), recognizer.get(), &provenance, &options.models));

    if (provenance.video.has_video) {
        fs::copy_file(fs::path(options.in) / "video.mov", fs::path(options.out) / "video.mov");
        if (provenance.video.has_anchor) {
            const auto& video = provenance.video;
            check(cg_session_recorder_set_video_anchor(
                recorder.get(), video.anchor_pts, version1 ? video.anchor_pts + offset : video.anchor_timestamp));
        }
    }

    // Events go before the first shot at or after their time, and the timers
    // tick before each shot, the same as in cg_session_replay_run.
    size_t next_event = 0;
    auto writeEventsUntil = [&](double t) {
        for (; next_event < events.size() && events[next_event].t <= t; ++next_event) {
            const auto& e = events[next_event];
            const std::string name = e.fields.value("event", "");
            if (name == "gate_reset" || name == "cooldown_reset") {
                cg_recognizer_tick_timers(recognizer.get(), e.t);
                if (name == "gate_reset") cg_recognizer_reset_gate(recognizer.get());
                else                      cg_recognizer_reset_cooldown(recognizer.get());
            }
            check(cg_session_recorder_append_binding_event(recorder.get(), e.t, name.c_str(),
                                                           e.fields.dump().c_str()));
        }
    };

    std::vector<size_t> frame_starts; // the hands of one frame share a time
    for (size_t i = 0; i < shots.size(); ++i) {
        if (i == 0 || corrected[i] != corrected[i - 1]) frame_starts.push_back(i);
    }
    const std::vector<bool> keep = keptFrames(frame_starts.size(), options.drop);
    std::unique_ptr<cg_hand_tracker_s, TrackerDestroy> tracker(cg_hand_tracker_create());
    for (size_t f = 0; f < frame_starts.size(); ++f) {
        if (!keep[f]) continue;
        const size_t first = frame_starts[f];
        const size_t end   = f + 1 < frame_starts.size() ? frame_starts[f + 1] : shots.size();
        std::vector<cg_session_shot> frame(shots.begin() + first, shots.begin() + end);
        std::vector<cg_handshot> hands;
        for (auto& s : frame) {
            s.shot.timestamp = corrected[first];
            if (!s.shot.is_absent) hands.push_back(s.shot);
        }
        std::vector<int> slots(hands.size());
        cg_hand_tracker_assign(tracker.get(), hands.data(), static_cast<int>(hands.size()), slots.data());

        writeEventsUntil(corrected[first]);
        cg_recognizer_tick_timers(recognizer.get(), cgsession::justBefore(corrected[first]));
        size_t hand = 0;
        for (const auto& s : frame) {
            check(cg_session_recorder_record_shot(recorder.get(), &s));
            cg_recognizer_process_shot(recognizer.get(), &s.shot, s.shot.is_absent ? -1 : slots[hand++]);
        }
    }
    if (!events.empty()) writeEventsUntil(events.back().t);
    check(cg_session_recorder_stop(recorder.get()));

    // The recording is as old as the original, not as the conversion.
    const fs::path manifest_path = fs::path(options.out) / "manifest.json";
    json converted = readJson(manifest_path);
    converted["created_at"] = manifest.value("created_at", json());
    converted["stopped_at"] = manifest.value("stopped_at", json());
    converted["model_files"]["preprocessor"] = recorded_models.value("preprocessor", json());
    std::ofstream out(manifest_path);
    out << converted.dump(2) << "\n";
    if (!out.flush()) fail("cannot write " + manifest_path.string());

    for (const auto& [role, path] : kModelRoles) {
        const json recorded_file = recorded_models.value(role, json()), new_file = converted["model_files"][role];
        const std::string a = recorded_file.is_object() ? recorded_file.value("sha256", "") : "";
        const std::string b = new_file.is_object() ? new_file.value("sha256", "") : "";
        if (a != b) *warning += (warning->empty() ? "models differ from the recording: " : ", ") + std::string(role);
    }
}

} // namespace

bool convertSession(const ConvertOptions& options, std::string* error, std::string* warning) {
    if (fs::exists(options.out)) {
        *error = options.out + " already exists";
        return false;
    }
    try {
        convert(options, warning);
        return true;
    } catch (const std::exception& e) {
        *error = e.what();
        std::error_code ignored;
        fs::remove_all(options.out, ignored);
        return false;
    }
}
