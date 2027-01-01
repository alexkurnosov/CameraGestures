/*
 * test_session_convert.cpp: replay_rig --convert (motion energy Stage 3).
 */

#include <gtest/gtest.h>
#include "SessionConvert.hpp"
#include <nlohmann/json.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

struct ScratchDir {
    fs::path dir;
    ScratchDir() {
        static int n = 0;
        dir = fs::temp_directory_path() / ("cg_convert_" + std::to_string(std::random_device{}())
                                           + "_" + std::to_string(n++));
        fs::create_directories(dir);
    }
    ~ScratchDir() { fs::remove_all(dir); }
    std::string path(const char* name) const { return (dir / name).string(); }
};

json readJson(const fs::path& p) { std::ifstream f(p); return json::parse(f); }
void writeText(const fs::path& p, const std::string& s) { std::ofstream(p) << s; }

constexpr double kPts0 = 5000.0, kWall0 = 1'700'000'000.0;
constexpr int    kFrames = 600, kResetFrame = 113; // the hands move there, so the gate is open

double ptsOf(int frame) { return kPts0 + frame / 30.0; }

// The calendar clock of an old session: late by up to 30 ms, and stepped back
// by 66 ms once, as recorded in one session.
double wallOf(int frame, std::mt19937& rng) {
    return kWall0 + (frame / 30.0) + std::uniform_real_distribution<double>(0.0, 0.03)(rng)
         - (frame > 300 ? 0.066 : 0.0);
}

cg_handshot hand(double t, float x, std::mt19937& rng, cg_handedness label) {
    std::uniform_real_distribution<float> jitter(-0.02f, 0.02f);
    cg_handshot s{};
    s.timestamp  = t;
    s.handedness = label;
    for (int i = 0; i < 21; ++i) {
        s.landmarks[i].x = x + 0.01f * i + jitter(rng);
        s.landmarks[i].y = 0.5f + 0.02f * i + jitter(rng);
        s.landmarks[i].z = jitter(rng);
    }
    return s;
}

// An old session with two hands: bursts of movement, rests and absences.
void recordOldSession(const std::string& bundle, bool with_pts = true, int version = 1) {
    std::mt19937 rng(3), clock(4);
    cg_recognizer_config cfg = cg_recognizer_default_config();
    cfg.gate_enabled         = 1;
    cfg.confidence_threshold = 0.55f; // a setting that the conversion must keep
    cg_recognizer_ref rec = cg_recognizer_create(&cfg, nullptr);
    cg_session_kv extra[] = {{"note", "kept"}};
    cg_session_provenance prov{};
    prov.extra           = extra;
    prov.n_extra         = 1;
    prov.video.has_video = 1;
    cg_session_recorder_ref r = cg_session_recorder_create(bundle.c_str());
    ASSERT_EQ(cg_session_recorder_start(r, rec, &prov, nullptr), 1);
    writeText(fs::path(bundle) / "video.mov", "video bytes");
    cg_session_recorder_set_video_anchor(r, kPts0 + 0.5, kWall0 + 0.51);

    cg_session_recorder_append_binding_event(r, kWall0 - 1.0, "status_changed", R"({"status":"running"})");
    double before = 0.0;
    for (int f = 0; f < kFrames; ++f) {
        const double t = version == 1 ? wallOf(f, clock) : kWall0 + f / 30.0;
        if (f == kResetFrame) {
            cg_recognizer_reset_gate(rec);
            cg_session_recorder_append_binding_event(r, (before + t) / 2, "gate_reset", R"({"reason":"external"})");
            cg_session_recorder_append_binding_event(r, (before + t) / 2, "cooldown_reset", nullptr);
        }
        if (f % 100 == 50) {
            cg_session_recorder_append_binding_event(r, t, "cooldown_started", "{}");
            cg_session_recorder_append_binding_event(r, t, "gesture_suppressed", "{}");
            cg_session_recorder_append_binding_event(r, t, "cooldown_expired", "{}");
        }
        before = t;
        std::vector<cg_session_shot> shots;
        const int phase = (f / 25) % 4; // move, rest, move, absent for 8 frames
        if (phase == 3 && f % 25 < 8) {
            cg_handshot absent{};
            absent.timestamp = t;
            absent.is_absent = 1;
            shots.push_back({absent, ptsOf(f), CG_SESSION_ABSENT_TRACK, with_pts});
        } else {
            std::mt19937 still(9);
            std::mt19937& g = phase == 1 ? still : rng;
            shots.push_back({hand(t, 0.2f, g, CG_HAND_RIGHT), ptsOf(f), 0, with_pts});
            shots.push_back({hand(t, 0.7f, g, CG_HAND_LEFT), ptsOf(f), 1, with_pts});
        }
        for (const auto& s : shots) {
            cg_session_recorder_record_shot(r, &s);
            cg_recognizer_process_shot(rec, &s.shot, s.shot.is_absent ? -1 : s.track_index);
        }
    }
    ASSERT_EQ(cg_session_recorder_stop(r), 1);
    cg_session_recorder_destroy(r);
    cg_recognizer_destroy(rec);

    const fs::path mf = fs::path(bundle) / "manifest.json";
    json m = readJson(mf);
    m["format_version"] = version;
    m["created_at"]     = kWall0;
    for (const char* key : {"cooldown_same_hand", "cooldown_other_hand", "cooldown_different"}) {
        m["config"]["motion_gate"].erase(key);
    }
    m["config"]["motion_gate"]["t_open"] = 1.0;
    if (version == 1) {
        m["config"].erase("gesture_buffer_ms");
        m["config"]["gesture_buffer_size"] = 30;
    }
    writeText(mf, m.dump());
}

bool convert(const ConvertOptions& o, std::string* error) {
    std::string warning;
    const bool ok = convertSession(o, error, &warning);
    EXPECT_EQ(warning, "");
    return ok;
}

// The replay of a converted session makes the decisions that it recorded.
void expectCleanReplay(cg_session_reader_ref rd) {
    char err[512] = "";
    cg_session_replay_ref rp = cg_session_replay_run(rd, nullptr, err, sizeof(err));
    ASSERT_NE(rp, nullptr) << err;
    EXPECT_EQ(cg_session_replay_divergence_count(rp), 0u);
    EXPECT_GT(cg_session_replay_event_count(rp), 0u);
    cg_session_replay_destroy(rp);
}

std::vector<json> events(cg_session_reader_ref rd) {
    std::vector<json> out;
    for (size_t i = 0; i < cg_session_reader_event_count(rd); ++i) {
        out.push_back(json::parse(cg_session_reader_event_json(rd, i)));
    }
    return out;
}

} // namespace

TEST(SessionConvert, ConvertedSessionReplaysCleanlyOnTheCorrectedClock) {
    ScratchDir tmp;
    recordOldSession(tmp.path("old.cgsession"));
    char err[512] = "";
    ASSERT_EQ(cg_session_reader_open(tmp.path("old.cgsession").c_str(), err, sizeof(err)), nullptr);

    ConvertOptions o;
    o.in  = tmp.path("old.cgsession");
    o.out = tmp.path("new.cgsession");
    std::string error;
    ASSERT_TRUE(convert(o, &error)) << error;
    cg_session_reader_ref rd = cg_session_reader_open(o.out.c_str(), err, sizeof(err));
    ASSERT_NE(rd, nullptr) << err;
    EXPECT_EQ(cg_session_reader_format_version(rd), CG_SESSION_FORMAT_VERSION);
    expectCleanReplay(rd);

    // Every shot is at its PTS plus one constant.
    double offset = 0.0, end = 0.0;
    size_t shots = 0;
    ASSERT_EQ(cg_session_reader_time_range(rd, &offset, &end), 1);
    offset -= kPts0;
    for (int i = 0; i < cg_session_reader_track_count(rd); ++i) {
        const int track = cg_session_reader_track_at(rd, i);
        std::vector<cg_session_shot> s(cg_session_reader_shot_count(rd, track));
        cg_session_reader_read_shots(rd, track, 0, s.size(), s.data());
        for (const auto& x : s) ASSERT_NEAR(x.shot.timestamp - x.pts, offset, 1e-6);
        shots += s.size();
    }
    EXPECT_EQ(shots, json::parse(cg_session_reader_manifest_json(rd))["counts"]["telemetry"].get<size_t>());

    // The kept events, and the reset between the same two shots as before.
    int resets = 0, slot1 = 0;
    for (const json& e : events(rd)) {
        const std::string name = e["event"];
        EXPECT_NE(name, "cooldown_started");
        EXPECT_NE(name, "cooldown_expired");
        EXPECT_NE(name, "gesture_suppressed");
        if (e.value("slot", 0) == 1) ++slot1;
        if (name == "status_changed") {
            EXPECT_EQ(e["status"], "running");
            EXPECT_LT(e["t"].get<double>(), kPts0 + offset);
        }
        if (name != "gate_reset") continue;
        ++resets;
        EXPECT_GT(e["t"].get<double>(), ptsOf(kResetFrame - 1) + offset);
        EXPECT_LT(e["t"].get<double>(), ptsOf(kResetFrame) + offset);
        EXPECT_EQ(e["reason"], "external");
    }
    EXPECT_EQ(resets, 1);
    EXPECT_GT(slot1, 0);

    const json m = json::parse(cg_session_reader_manifest_json(rd));
    EXPECT_EQ(m["created_at"], kWall0);
    EXPECT_EQ(m["provenance"]["extra"]["converted_from"], "old.cgsession");
    EXPECT_EQ(m["provenance"]["extra"]["note"], "kept");
    EXPECT_NEAR(m["provenance"]["video"]["anchor"]["timestamp"].get<double>(), kPts0 + 0.5 + offset, 1e-6);
    EXPECT_EQ(fs::file_size(fs::path(o.out) / "video.mov"), std::string("video bytes").size());
    cg_session_reader_close(rd);
}

TEST(SessionConvert, OnlyTheEnergyParametersTakeTheDefaults) {
    ScratchDir tmp;
    recordOldSession(tmp.path("old.cgsession"));
    ConvertOptions o;
    o.in  = tmp.path("old.cgsession");
    o.out = tmp.path("new.cgsession");
    o.config_json = R"({"motion_gate": {"t_close": 6.5}, "gesture_buffer_ms": 1500})";
    std::string error;
    ASSERT_TRUE(convert(o, &error)) << error;
    const json c = readJson(fs::path(o.out) / "manifest.json")["config"];
    EXPECT_FLOAT_EQ(c["motion_gate"]["t_open"].get<float>(), cg_recognizer_default_config().motion_gate.t_open);
    EXPECT_FLOAT_EQ(c["confidence_threshold"].get<float>(), 0.55f);
    EXPECT_FLOAT_EQ(c["motion_gate"]["t_close"].get<float>(), 6.5f);
    EXPECT_EQ(c["gesture_buffer_ms"], 1500.0);

    for (const char* bad : {R"({"motion_gate": {"t_opn": 6.5}})", R"({"t_open": 6.5})", "[1]", "{",
                            R"({"gesture_buffer_ms": "1500"})"}) {
        o.out         = tmp.path("bad.cgsession");
        o.config_json = bad;
        EXPECT_FALSE(convert(o, &error)) << bad;
        EXPECT_NE(error.find("config"), std::string::npos) << error;
        EXPECT_FALSE(fs::exists(o.out));
    }
}

TEST(SessionConvert, AVersion2SessionKeepsItsTimesAndSettings) {
    ScratchDir tmp;
    recordOldSession(tmp.path("v2.cgsession"), /*with_pts=*/false, /*version=*/2);
    ConvertOptions o;
    o.in  = tmp.path("v2.cgsession");
    o.out = tmp.path("v3.cgsession");
    std::string error;
    ASSERT_TRUE(convert(o, &error)) << error;

    for (const char* file : {"shots/0.bin", "shots/1.bin", "shots/absent.bin"}) {
        EXPECT_EQ(fs::file_size(fs::path(o.in) / file), fs::file_size(fs::path(o.out) / file)) << file;
    }
    const json before = readJson(fs::path(o.in) / "manifest.json");
    const json after  = readJson(fs::path(o.out) / "manifest.json");
    EXPECT_EQ(after["format_version"], CG_SESSION_FORMAT_VERSION);
    EXPECT_EQ(after["time_range"], before["time_range"]);
    EXPECT_EQ(after["provenance"]["video"]["anchor"], before["provenance"]["video"]["anchor"]);
    json config = before["config"];
    config["motion_gate"]["cooldown_same_hand"]  = "restart"; // the library's defaults
    config["motion_gate"]["cooldown_other_hand"] = "restart";
    config["motion_gate"]["cooldown_different"]  = "drop";
    EXPECT_EQ(after["config"], config);

    char err[512] = "";
    cg_session_reader_ref rd = cg_session_reader_open(o.out.c_str(), err, sizeof(err));
    ASSERT_NE(rd, nullptr) << err;
    expectCleanReplay(rd);
    const double reset_time = kWall0 + ((kResetFrame - 1) / 30.0 + kResetFrame / 30.0) / 2;
    int resets = 0;
    for (const json& e : events(rd)) {
        if (e["event"] != "gate_reset" && e["event"] != "cooldown_reset") continue;
        ++resets;
        EXPECT_NEAR(e["t"].get<double>(), reset_time, 1e-6);
    }
    EXPECT_EQ(resets, 2);
    cg_session_reader_close(rd);
}

TEST(SessionConvert, DroppedFramesLeaveACleanSession) {
    ScratchDir tmp;
    recordOldSession(tmp.path("old.cgsession"));
    const std::pair<FrameDrop, double> cases[] = {
        {FrameDrop::none, 1.0}, {FrameDrop::keep_1_of_2, 0.5},
        {FrameDrop::keep_2_of_3, 2.0 / 3.0}, {FrameDrop::random_25, 0.75},
    };
    int n = 0;
    for (const auto& [drop, share] : cases) {
        SCOPED_TRACE(share);
        ConvertOptions o;
        o.in   = tmp.path("old.cgsession");
        o.out  = tmp.path(("drop" + std::to_string(n++) + ".cgsession").c_str());
        o.drop = drop;
        std::string error;
        ASSERT_TRUE(convert(o, &error)) << error;
        char err[512] = "";
        cg_session_reader_ref rd = cg_session_reader_open(o.out.c_str(), err, sizeof(err));
        ASSERT_NE(rd, nullptr) << err;
        expectCleanReplay(rd);
        std::vector<cg_frame_telemetry> rows(cg_session_reader_telemetry_count(rd));
        cg_session_reader_read_telemetry(rd, 0, rows.size(), rows.data());
        std::set<double> frames;
        for (const auto& r : rows) frames.insert(r.timestamp);
        EXPECT_NEAR(static_cast<double>(frames.size()) / kFrames, share, drop == FrameDrop::random_25 ? 0.05 : 1e-9);
        cg_session_reader_close(rd);
    }
}

TEST(SessionConvert, SessionsThatCannotBeConvertedAreRefusedClearly) {
    ScratchDir tmp;
    recordOldSession(tmp.path("no_pts.cgsession"), /*with_pts=*/false);
    ConvertOptions o;
    o.in  = tmp.path("no_pts.cgsession");
    o.out = tmp.path("out.cgsession");
    std::string error;
    EXPECT_FALSE(convert(o, &error));
    EXPECT_NE(error.find("no capture time (PTS)"), std::string::npos) << error;
    EXPECT_FALSE(fs::exists(o.out));

    // An existing bundle is never replaced.
    fs::create_directory(o.out);
    o.in = tmp.path("no_pts.cgsession");
    EXPECT_FALSE(convert(o, &error));
    EXPECT_NE(error.find("already exists"), std::string::npos) << error;
    EXPECT_TRUE(fs::exists(o.out));

    // Recorded with models, converted without: there would be no commits.
    recordOldSession(tmp.path("models.cgsession"));
    const fs::path mf = fs::path(tmp.path("models.cgsession")) / "manifest.json";
    json m = readJson(mf);
    m["model_files"]["gesture_model"] = {{"name", "m.tflite"}, {"sha256", "00"}, {"size", 1}};
    writeText(mf, m.dump());
    o.in  = tmp.path("models.cgsession");
    o.out = tmp.path("out2.cgsession");
    EXPECT_FALSE(convert(o, &error));
    EXPECT_NE(error.find("gesture_model"), std::string::npos) << error;
}
