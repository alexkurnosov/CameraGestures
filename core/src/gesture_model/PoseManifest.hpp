#pragma once
#include <string>
#include <unordered_map>
#include <vector>
#include <optional>
#include <stdexcept>

/* Mirror of iOS GestureModel/PoseManifest.swift */

enum class CgClusterKind { regular, idle, unconfirmed };

struct CgPoseCluster {
    std::string         label;
    CgClusterKind       kind         = CgClusterKind::unconfirmed;
    bool                suspected_idle = false;
    int                 n_samples    = 0;
    std::vector<float>  centroid;
};

struct CgPoseManifestParameters {
    std::optional<float>  t_hold;
    std::optional<int>    k_hold_frames;
    std::optional<int>    smooth_k;
    std::optional<float>  edge_trim_fraction;
    std::optional<double> t_commit_ms;
    std::optional<float>  epsilon;
    std::optional<float>  tau_pose_confidence;
};

struct CgPoseManifest {
    int version = 0;
    std::unordered_map<std::string, CgPoseCluster>          pose_clusters;
    std::vector<int>                                         idle_poses;
    std::unordered_map<std::string, std::vector<std::vector<int>>> gesture_templates;
    std::optional<CgPoseManifestParameters>                  parameters;

    /* Ordered list of cluster IDs the MLP was trained on (= model output classes).
     * Set from the manifest's "class_labels" field.  Falls back to sortedClusterIds()
     * when the field is absent (pre-Stage-2 manifests). */
    std::vector<std::string> class_labels;

    CgClusterKind clusterKind(int id) const;
    std::string   clusterLabel(int id) const;

    /* Sorted cluster IDs (matches poseClusterIds logic in iOS GestureModel). */
    std::vector<std::string> sortedClusterIds() const;

    /* Output indices of the clusters whose confidence pickPose() adds up: clusters in the
     * templates of the same gestures. A cluster without a template, e.g. an idle one,
     * stands alone. */
    std::vector<std::vector<int>> poseGroups() const;

    /* Load from a pose_manifest.json file. Throws std::runtime_error on failure. */
    static CgPoseManifest loadFromFile(const std::string& path);
};

struct CgPosePick {
    int   index      = 0;     /* the best cluster of the best group */
    float confidence = 0.0f;  /* sum over that group */
};

/* The model predicts clusters, and one gesture can have many. A hold between two clusters
 * of the same gesture splits its confidence, so neither may reach tau_pose_confidence
 * although the gesture is certain. So the confidence is added up over the group.
 * The server does the same in server/ml/pose_confidence.py. Change both together. */
CgPosePick pickPose(const std::vector<float>& probs,
                    const std::vector<std::vector<int>>& groups);
