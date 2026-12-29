#include "PoseManifest.hpp"
#include <nlohmann/json.hpp>
#include <fstream>
#include <algorithm>
#include <map>
#include <set>

using json = nlohmann::json;

static CgClusterKind parseKind(const std::string& s) {
    if (s == "regular")    return CgClusterKind::regular;
    if (s == "idle")       return CgClusterKind::idle;
    return CgClusterKind::unconfirmed;
}

CgClusterKind CgPoseManifest::clusterKind(int id) const {
    auto it = pose_clusters.find(std::to_string(id));
    if (it == pose_clusters.end()) return CgClusterKind::unconfirmed;
    return it->second.kind;
}

std::string CgPoseManifest::clusterLabel(int id) const {
    auto it = pose_clusters.find(std::to_string(id));
    if (it == pose_clusters.end()) return "pose_" + std::to_string(id);
    return it->second.label;
}

std::vector<std::string> CgPoseManifest::sortedClusterIds() const {
    std::vector<std::string> ids;
    ids.reserve(pose_clusters.size());
    for (const auto& kv : pose_clusters) ids.push_back(kv.first);
    std::sort(ids.begin(), ids.end(), [](const std::string& a, const std::string& b) {
        int ia = 0, ib = 0;
        try { ia = std::stoi(a); } catch(...) {}
        try { ib = std::stoi(b); } catch(...) {}
        return ia < ib;
    });
    return ids;
}

std::vector<std::vector<int>> CgPoseManifest::poseGroups() const {
    std::map<std::string, std::set<std::string>> gestures;  // cluster id → gesture ids
    for (const auto& [gesture_id, templates] : gesture_templates) {
        for (const auto& tmpl : templates) {
            for (int id : tmpl) gestures[std::to_string(id)].insert(gesture_id);
        }
    }

    std::vector<std::vector<int>> groups;
    std::map<std::set<std::string>, size_t> group_of;
    for (int i = 0; i < static_cast<int>(class_labels.size()); ++i) {
        auto it = gestures.find(class_labels[i]);
        if (it == gestures.end()) {
            groups.push_back({i});
            continue;
        }
        auto [entry, is_new] = group_of.try_emplace(it->second, groups.size());
        if (is_new) groups.emplace_back();
        groups[entry->second].push_back(i);
    }
    return groups;
}

CgPosePick pickPose(const std::vector<float>& probs,
                    const std::vector<std::vector<int>>& groups) {
    CgPosePick pick;
    float best_sum = -1.0f;
    for (const auto& group : groups) {
        float sum  = 0.0f;
        int   best = group.front();
        for (int i : group) {
            sum += probs[i];
            if (probs[i] > probs[best]) best = i;
        }
        if (sum > best_sum) {
            best_sum = sum;
            pick     = {best, sum};
        }
    }
    return pick;
}

CgPoseManifest CgPoseManifest::loadFromFile(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) throw std::runtime_error("PoseManifest: cannot open " + path);
    json j;
    f >> j;

    CgPoseManifest m;
    m.version = j.value("version", 0);

    if (j.contains("pose_clusters")) {
        for (const auto& [key, val] : j["pose_clusters"].items()) {
            CgPoseCluster c;
            c.label          = val.value("label", "");
            c.kind           = parseKind(val.value("kind", "unconfirmed"));
            c.suspected_idle = val.value("suspected_idle", false);
            c.n_samples      = val.value("n_samples", 0);
            if (val.contains("centroid")) {
                c.centroid = val["centroid"].get<std::vector<float>>();
            }
            m.pose_clusters[key] = std::move(c);
        }
    }

    if (j.contains("idle_poses")) {
        m.idle_poses = j["idle_poses"].get<std::vector<int>>();
    }

    if (j.contains("gesture_templates")) {
        for (const auto& [key, val] : j["gesture_templates"].items()) {
            m.gesture_templates[key] = val.get<std::vector<std::vector<int>>>();
        }
    }

    // class_labels: ordered cluster IDs the MLP was trained on (added by trainer_pose.py).
    // Falls back to sortedClusterIds() below when absent (pre-class_labels manifests).
    if (j.contains("class_labels") && j["class_labels"].is_array()) {
        for (const auto& v : j["class_labels"]) {
            if (v.is_number_integer()) {
                m.class_labels.push_back(std::to_string(v.get<int>()));
            } else if (v.is_string()) {
                m.class_labels.push_back(v.get<std::string>());
            }
        }
    }
    if (m.class_labels.empty()) {
        m.class_labels = m.sortedClusterIds();  // backward compat
    }

    if (j.contains("parameters") && !j["parameters"].is_null()) {
        const auto& p = j["parameters"];
        CgPoseManifestParameters params;
        if (p.contains("t_hold"))             params.t_hold             = p["t_hold"].get<float>();
        if (p.contains("k_hold_frames"))      params.k_hold_frames      = p["k_hold_frames"].get<int>();
        if (p.contains("smooth_k"))           params.smooth_k           = p["smooth_k"].get<int>();
        if (p.contains("edge_trim_fraction")) params.edge_trim_fraction = p["edge_trim_fraction"].get<float>();
        if (p.contains("t_commit_ms"))        params.t_commit_ms        = p["t_commit_ms"].get<double>();
        if (p.contains("epsilon"))            params.epsilon            = p["epsilon"].get<float>();
        if (p.contains("tau_pose_confidence"))params.tau_pose_confidence = p["tau_pose_confidence"].get<float>();
        m.parameters = params;
    }

    return m;
}
