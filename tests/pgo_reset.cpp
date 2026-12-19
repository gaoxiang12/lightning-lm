#include "core/localization/pose_graph/pgo.h"

#include <algorithm>
#include <iostream>

using namespace lightning;
using namespace lightning::loc;

int main() {
    PGOImpl graph;
    graph.debug_ = false;
    bool ok = true;
    constexpr int window = PGOImpl::Options::PGO_MAX_FRAMES;
    for (int run = 0; run < 2; ++run) {
        for (int i = 0; i < 3 * window; ++i) {
            auto frame = std::make_shared<PGOFrame>();
            frame->timestamp_ = 100.0 - run * 50.0 + i * 0.1;
            frame->lidar_loc_set_ = frame->lidar_loc_valid_ = true;
            frame->lidar_odom_set_ = frame->lidar_odom_valid_ = true;
            frame->dr_set_ = frame->dr_valid_ = true;
            frame->lidar_odom_pose_.translation().x() = i;
            frame->lidar_loc_pose_.translation().x() = i + run * 20.0;
            frame->opti_pose_ = frame->lidar_loc_pose_;
            const auto before = graph.lidar_odom_edges_.size();
            graph.AddPGOFrame(frame);
            if (graph.lidar_odom_edges_.size() - before != static_cast<size_t>(std::min(i, window - 1))) {
                std::cerr << "Missing odometry factors at frame " << i << '\n';
                ok = false;
            }
            for (const auto& active : graph.frames_) {
                auto it = graph.frames_by_id_.find(active->frame_id_);
                if (it == graph.frames_by_id_.end() || it->second != active) {
                    std::cerr << "Stale frame index at frame " << i << '\n';
                    ok = false;
                    break;
                }
            }
            if (!graph.result_.valid_ || graph.result_.timestamp_ != frame->timestamp_ ||
                !graph.result_.pose_.translation().isApprox(frame->lidar_loc_pose_.translation(), 1e-5)) {
                std::cerr << "Unexpected result at frame " << i << '\n';
                ok = false;
            }
        }
        graph.Reset();
        if (graph.result_.valid_ || !graph.frames_.empty() || !graph.frames_by_id_.empty()) {
            std::cerr << "Stale state after reset\n";
            ok = false;
        }
    }
    // A new session can start at an earlier timestamp. Keep callbacks across Reset().
    PGO pgo;
    pgo.SetDebug(false);
    int outputs = 0;
    pgo.SetGlobalOutputHandleFunction([&](const LocalizationResult& r) {
        if (r.valid_) ++outputs;
    });
    for (double start : {100.0, 10.0}) {
        for (int i = -1; i < 3; ++i) {
            NavState odom;
            odom.timestamp_ = start + 0.1 * i;
            odom.pose_is_ok_ = true;
            odom.confidence_ = 1.0;
            pgo.ProcessDR(odom);
            pgo.ProcessLidarOdom(odom);
            if (i < 0) continue;  // Seed interpolation before the first fix.
            LocalizationResult loc;
            loc.timestamp_ = odom.timestamp_;
            loc.valid_ = loc.lidar_loc_valid_ = true;
            if (!pgo.ProcessLidarLoc(loc)) {
                std::cerr << "Rejected new session at " << start << '\n';
                return 1;
            }
        }
        pgo.Reset();
    }
    return ok && outputs == 6 ? 0 : 1;
}
