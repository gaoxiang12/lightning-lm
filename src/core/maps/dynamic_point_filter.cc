//
// Standalone offline multi-keyframe dynamic point cloud removal (DUFOMap-inspired 3D DDA visibility filter).
//

#include "core/maps/dynamic_point_filter.h"

#include <glog/logging.h>
#include <omp.h>

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <memory>
#include <unordered_map>
#include <vector>

namespace lightning {

namespace {

struct VoxelKey {
    int32_t x = 0;
    int32_t y = 0;
    int32_t z = 0;

    bool operator==(const VoxelKey& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
};

struct VoxelKeyHash {
    size_t operator()(const VoxelKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.x)) * 73856093ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.y)) * 19349663ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.z)) * 83492791ULL;
        h ^= (h >> 33);
        h *= 0xff51afd7ed558ccdULL;
        h ^= (h >> 33);
        return static_cast<size_t>(h);
    }
};

struct GridKey2D {
    int32_t x = 0;
    int32_t y = 0;
    bool operator==(const GridKey2D& o) const noexcept { return x == o.x && y == o.y; }
};

struct GridKey2DHash {
    size_t operator()(const GridKey2D& k) const noexcept {
        uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(k.x)) << 32) ^
                     static_cast<uint64_t>(static_cast<uint32_t>(k.y));
        h ^= (h >> 33);
        h *= 0xff51afd7ed558ccdULL;
        h ^= (h >> 33);
        return static_cast<size_t>(h);
    }
};

inline VoxelKey PointToVoxel(float x, float y, float z, float inv_vs) noexcept {
    return VoxelKey{static_cast<int32_t>(std::floor(x * inv_vs)), static_cast<int32_t>(std::floor(y * inv_vs)),
                    static_cast<int32_t>(std::floor(z * inv_vs))};
}

inline GridKey2D PointToGrid2D(float x, float y, float inv_gs) noexcept {
    return GridKey2D{static_cast<int32_t>(std::floor(x * inv_gs)), static_cast<int32_t>(std::floor(y * inv_gs))};
}

struct ParentAccum {
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    Eigen::Matrix3d sum_sq = Eigen::Matrix3d::Zero();
    uint32_t count = 0;
};

struct SurfaceInfo {
    bool is_planar = false;
    Eigen::Vector3f normal = Eigen::Vector3f::Zero();
};

struct RayTarget {
    Eigen::Vector3f p_w = Eigen::Vector3f::Zero();
    float range_sq = std::numeric_limits<float>::max();
};

}  // namespace

CloudPtr DynamicPointFilter::Filter(const CloudPtr& global_cloud,
                                    const std::vector<Keyframe::Ptr>& keyframes,
                                    const SE3& T_imu_lidar,
                                    bool use_lio_pose,
                                    CloudPtr* removed_cloud_out,
                                    Stats* stats_out) const {
    auto t0 = std::chrono::steady_clock::now();
    Stats st;
    if (!global_cloud || global_cloud->empty()) {
        if (stats_out) *stats_out = st;
        return global_cloud;
    }
    st.input_points = global_cloud->size();

    if (!opt_.enable || keyframes.empty() || opt_.voxel_size <= 1e-4f) {
        st.output_points = st.input_points;
        if (stats_out) *stats_out = st;
        return global_cloud;
    }

    const float vs = opt_.voxel_size;
    const float inv_vs = 1.0f / vs;
    const float pvs = std::max(opt_.planar_voxel_size, vs * 3.0f);
    const float inv_pvs = 1.0f / pvs;
    const float ggs = std::max(opt_.ground_grid_size, 0.5f);
    const float inv_ggs = 1.0f / ggs;
    const size_t n_pts = global_cloud->size();

    // -------------------------------------------------------------------------
    // Step 1: Build fine map voxel index + centroids + 1.0m surface PCA + 2D ground floor
    // -------------------------------------------------------------------------
    std::unordered_map<VoxelKey, uint32_t, VoxelKeyHash> voxel_map;
    voxel_map.reserve(n_pts / 4 + 1024);

    std::unordered_map<VoxelKey, ParentAccum, VoxelKeyHash> parent_accum;
    parent_accum.reserve(n_pts / 32 + 1024);

    // 2D local column ground floor (5th-percentile-like robust min z using 2nd-lowest bin or smoothed min_z)
    std::unordered_map<GridKey2D, float, GridKey2DHash> col_min_z;
    col_min_z.reserve(n_pts / 64 + 1024);

    std::vector<uint32_t> pt_vid(n_pts, UINT32_MAX);
    std::vector<VoxelKey> voxel_keys;
    std::vector<Eigen::Vector3f> voxel_sum;
    std::vector<uint32_t> voxel_cnt;
    voxel_keys.reserve(n_pts / 4 + 1024);
    voxel_sum.reserve(n_pts / 4 + 1024);
    voxel_cnt.reserve(n_pts / 4 + 1024);

    for (size_t i = 0; i < n_pts; ++i) {
        const auto& pt = global_cloud->points[i];
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;

        VoxelKey fk = PointToVoxel(pt.x, pt.y, pt.z, inv_vs);
        auto [it, inserted] = voxel_map.emplace(fk, static_cast<uint32_t>(voxel_keys.size()));
        if (inserted) {
            voxel_keys.push_back(fk);
            voxel_sum.emplace_back(pt.x, pt.y, pt.z);
            voxel_cnt.push_back(1);
        } else {
            const uint32_t vid = it->second;
            voxel_sum[vid] += Eigen::Vector3f(pt.x, pt.y, pt.z);
            voxel_cnt[vid]++;
        }
        pt_vid[i] = it->second;

        VoxelKey pk = PointToVoxel(pt.x, pt.y, pt.z, inv_pvs);
        auto& acc = parent_accum[pk];
        Eigen::Vector3d pd(pt.x, pt.y, pt.z);
        acc.sum += pd;
        acc.sum_sq.noalias() += pd * pd.transpose();
        acc.count++;

        GridKey2D gk = PointToGrid2D(pt.x, pt.y, inv_ggs);
        auto [git, ginserted] = col_min_z.emplace(gk, pt.z);
        if (!ginserted && pt.z < git->second) {
            git->second = pt.z;
        }
    }

    const size_t n_voxels = voxel_keys.size();
    st.total_voxels = n_voxels;
    if (n_voxels == 0) {
        st.output_points = st.input_points;
        if (stats_out) *stats_out = st;
        return global_cloud;
    }

    // Finalize fine voxel centroids
    std::vector<Eigen::Vector3f> voxel_centroid(n_voxels);
    for (size_t vid = 0; vid < n_voxels; ++vid) {
        voxel_centroid[vid] = voxel_sum[vid] / static_cast<float>(voxel_cnt[vid]);
    }
    voxel_sum.clear();
    voxel_cnt.clear();

    // Smooth 2D local ground floor with 3x3 median/min neighbor filter (robust to isolated underground noise points)
    std::unordered_map<GridKey2D, float, GridKey2DHash> col_ground_z;
    col_ground_z.reserve(col_min_z.size());
    std::vector<float> nb_zs;
    nb_zs.reserve(9);
    for (const auto& [gk, z0] : col_min_z) {
        nb_zs.clear();
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                auto it = col_min_z.find(GridKey2D{gk.x + dx, gk.y + dy});
                if (it != col_min_z.end()) nb_zs.push_back(it->second);
            }
        }
        std::sort(nb_zs.begin(), nb_zs.end());
        // Preserve exact local cell height on steep hills while rejecting isolated underground noise points
        const float med_z = nb_zs[nb_zs.size() / 2];
        const float robust_z = (z0 < med_z - 0.30f) ? med_z : z0;
        col_ground_z.emplace(gk, robust_z);
    }
    col_min_z.clear();

    // Compute local planar/surface normals on 1.0m parent voxels (handles sparse VLP-16 & sloped roads/car roofs)
    std::unordered_map<VoxelKey, SurfaceInfo, VoxelKeyHash> parent_surface;
    parent_surface.reserve(parent_accum.size());
    for (const auto& [pk, acc] : parent_accum) {
        if (acc.count < 5) continue;
        const double inv_n = 1.0 / static_cast<double>(acc.count);
        Eigen::Vector3d mean = acc.sum * inv_n;
        Eigen::Matrix3d cov = acc.sum_sq * inv_n - mean * mean.transpose();
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(cov);
        if (eig.info() != Eigen::Success) continue;
        const Eigen::Vector3d ev = eig.eigenvalues();
        // Surface criterion: smallest eigenvalue clearly smaller than middle eigenvalue & std < 15cm
        if (ev[1] > 1e-4 && ev[0] < 0.18 * ev[1] && ev[0] < 0.0225) {
            SurfaceInfo si;
            si.is_planar = true;
            si.normal = eig.eigenvectors().col(0).cast<float>().normalized();
            parent_surface.emplace(pk, si);
        }
    }
    parent_accum.clear();

    // Per-voxel protection flags:
    //   voxel_is_planar: has valid local surface normal -> apply grazing-angle protection
    //   voxel_protected: strictly protected from dynamic removal (ground floor layer OR high canopy/roof > max_dynamic_height)
    std::vector<uint8_t> voxel_is_planar(n_voxels, 0);
    std::vector<uint8_t> voxel_protected(n_voxels, 0);
    std::vector<Eigen::Vector3f> voxel_normal(n_voxels, Eigen::Vector3f::Zero());

    size_t planar_cnt = 0;
    size_t ground_prot_cnt = 0;
    size_t height_prot_cnt = 0;
    const float g_prot_h = opt_.ground_protect_height;
    const float max_dyn_h = opt_.max_dynamic_height;

    for (size_t vid = 0; vid < n_voxels; ++vid) {
        const Eigen::Vector3f& c = voxel_centroid[vid];
        auto pit = parent_surface.find(PointToVoxel(c.x(), c.y(), c.z(), inv_pvs));
        if (pit != parent_surface.end() && pit->second.is_planar) {
            voxel_is_planar[vid] = 1;
            voxel_normal[vid] = pit->second.normal;
            planar_cnt++;
        }

        auto git = col_ground_z.find(PointToGrid2D(c.x(), c.y(), inv_ggs));
        if (git != col_ground_z.end()) {
            const float h_above_ground = c.z() - git->second;
            if (g_prot_h > 0.0f && h_above_ground <= g_prot_h) {
                voxel_protected[vid] = 1;
                ground_prot_cnt++;
            } else if (max_dyn_h > 0.0f && h_above_ground > max_dyn_h) {
                voxel_protected[vid] = 1;
                height_prot_cnt++;
            }
        }
    }
    st.planar_voxels = planar_cnt;
    st.ground_protected_voxels = ground_prot_cnt;
    st.height_protected_voxels = height_prot_cnt;
    parent_surface.clear();
    col_ground_z.clear();

    // -------------------------------------------------------------------------
    // Step 2: Parallel multi-keyframe occupied & 3D DDA free-space voting
    // -------------------------------------------------------------------------
    std::unique_ptr<std::atomic<uint32_t>[]> occ_votes(new std::atomic<uint32_t>[n_voxels]);
    std::unique_ptr<std::atomic<uint32_t>[]> free_votes(new std::atomic<uint32_t>[n_voxels]);
    for (size_t i = 0; i < n_voxels; ++i) {
        occ_votes[i].store(0, std::memory_order_relaxed);
        free_votes[i].store(0, std::memory_order_relaxed);
    }

    std::vector<Keyframe::Ptr> valid_kfs;
    valid_kfs.reserve(keyframes.size());
    for (const auto& kf : keyframes) {
        if (kf && kf->GetCloud() && !kf->GetCloud()->empty()) {
            valid_kfs.push_back(kf);
        }
    }
    st.processed_keyframes = valid_kfs.size();

    const int n_threads = std::max(1, std::min(opt_.max_threads, omp_get_max_threads()));
    const float min_r = opt_.min_range;
    const float max_r = opt_.max_range;
    const float min_r2 = min_r * min_r;
    const float max_r2 = max_r * max_r;
    const float hit_margin_base = opt_.hit_margin_base;
    const float hit_margin_ratio = opt_.hit_margin_ratio;
    const float max_perp2 = opt_.max_ray_perp_dist * opt_.max_ray_perp_dist;
    const float min_inc_sin = opt_.min_incidence_sin;
    const Eigen::Vector3d t_il = T_imu_lidar.translation();

#pragma omp parallel num_threads(n_threads)
    {
        std::vector<uint32_t> occ_stamp(n_voxels, UINT32_MAX);
        std::vector<uint32_t> prot_stamp(n_voxels, UINT32_MAX);
        std::vector<uint32_t> free_stamp(n_voxels, UINT32_MAX);
        std::unordered_map<VoxelKey, RayTarget, VoxelKeyHash> kf_rays;
        kf_rays.reserve(8192);

#pragma omp for schedule(dynamic, 4)
        for (int ki = 0; ki < static_cast<int>(valid_kfs.size()); ++ki) {
            const uint32_t kf_stamp = static_cast<uint32_t>(ki);
            const auto& kf = valid_kfs[ki];
            const SE3 T_w_imu = use_lio_pose ? kf->GetLIOPose() : kf->GetOptPose();
            const Eigen::Matrix3f R_wi = T_w_imu.rotationMatrix().cast<float>();
            const Eigen::Vector3f t_wi = T_w_imu.translation().cast<float>();
            const Eigen::Vector3f o_w = (T_w_imu * t_il).cast<float>();

            const auto& cloud = kf->GetCloud();
            kf_rays.clear();

            // Pass A: Transform scan points to world, deduplicate ray endpoints per fine voxel
            for (const auto& pt : cloud->points) {
                if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
                const Eigen::Vector3f p_w = R_wi * Eigen::Vector3f(pt.x, pt.y, pt.z) + t_wi;
                const Eigen::Vector3f diff = p_w - o_w;
                const float r2 = diff.squaredNorm();
                if (r2 < min_r2 || r2 > max_r2) continue;

                const VoxelKey hk = PointToVoxel(p_w.x(), p_w.y(), p_w.z(), inv_vs);
                auto& rt = kf_rays[hk];
                if (r2 < rt.range_sq) {
                    rt.p_w = p_w;
                    rt.range_sq = r2;
                }
            }

            // Mark occupied voxels & 26-neighbor self-protection for this keyframe
            for (const auto& [hk, rt] : kf_rays) {
                (void)rt;
                auto it_c = voxel_map.find(hk);
                if (it_c != voxel_map.end()) {
                    const uint32_t vid = it_c->second;
                    if (occ_stamp[vid] != kf_stamp) {
                        occ_stamp[vid] = kf_stamp;
                        occ_votes[vid].fetch_add(1, std::memory_order_relaxed);
                    }
                    prot_stamp[vid] = kf_stamp;
                }
                for (int dx = -1; dx <= 1; ++dx) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dz = -1; dz <= 1; ++dz) {
                            if (dx == 0 && dy == 0 && dz == 0) continue;
                            VoxelKey nk{hk.x + dx, hk.y + dy, hk.z + dz};
                            auto it_n = voxel_map.find(nk);
                            if (it_n != voxel_map.end()) {
                                prot_stamp[it_n->second] = kf_stamp;
                            }
                        }
                    }
                }
            }

            // Pass B: 3D Amanatides & Woo DDA traversal for free-space voting
            for (const auto& [hk, rt] : kf_rays) {
                (void)hk;
                const float r = std::sqrt(rt.range_sq);
                const float margin = std::max(hit_margin_base, hit_margin_ratio * r);
                const float t_start = std::max(min_r, 0.5f);
                const float t_end = r - margin;
                if (t_end <= t_start) continue;

                const Eigen::Vector3f dir = (rt.p_w - o_w) / r;
                const Eigen::Vector3f p_start = o_w + dir * t_start;
                const float max_travel = t_end - t_start;

                int32_t ix = static_cast<int32_t>(std::floor(p_start.x() * inv_vs));
                int32_t iy = static_cast<int32_t>(std::floor(p_start.y() * inv_vs));
                int32_t iz = static_cast<int32_t>(std::floor(p_start.z() * inv_vs));

                const int32_t step_x = (dir.x() > 0.0f) ? 1 : ((dir.x() < 0.0f) ? -1 : 0);
                const int32_t step_y = (dir.y() > 0.0f) ? 1 : ((dir.y() < 0.0f) ? -1 : 0);
                const int32_t step_z = (dir.z() > 0.0f) ? 1 : ((dir.z() < 0.0f) ? -1 : 0);

                auto init_axis = [vs](float p0, float d, int32_t i0, int32_t step, float& t_max, float& t_delta) {
                    if (step == 0 || std::abs(d) < 1e-8f) {
                        t_max = 1e30f;
                        t_delta = 1e30f;
                    } else {
                        const float next_b = static_cast<float>(step > 0 ? (i0 + 1) : i0) * vs;
                        t_max = (next_b - p0) / d;
                        t_delta = vs / std::abs(d);
                    }
                };

                float t_max_x = 0.0f, t_max_y = 0.0f, t_max_z = 0.0f;
                float t_del_x = 0.0f, t_del_y = 0.0f, t_del_z = 0.0f;
                init_axis(p_start.x(), dir.x(), ix, step_x, t_max_x, t_del_x);
                init_axis(p_start.y(), dir.y(), iy, step_y, t_max_y, t_del_y);
                init_axis(p_start.z(), dir.z(), iz, step_z, t_max_z, t_del_z);

                const int max_steps = static_cast<int>(max_travel * inv_vs * 3.0f) + 8;
                float t_cur = 0.0f;
                for (int s = 0; s < max_steps && t_cur <= max_travel; ++s) {
                    VoxelKey ck{ix, iy, iz};
                    auto it = voxel_map.find(ck);
                    if (it != voxel_map.end()) {
                        const uint32_t vid = it->second;
                        if (!voxel_protected[vid] && prot_stamp[vid] != kf_stamp && free_stamp[vid] != kf_stamp) {
                            // 1. Ray-to-centroid perpendicular clearance check (reject grazing corner clips)
                            const Eigen::Vector3f v_rel = voxel_centroid[vid] - o_w;
                            const float proj = v_rel.dot(dir);
                            bool allow_vote = (proj > t_start && proj < t_end);
                            if (allow_vote) {
                                const float perp2 = (v_rel - dir * proj).squaredNorm();
                                if (perp2 > max_perp2) {
                                    allow_vote = false;
                                }
                            }
                            // 2. Local surface grazing-angle protection (protects sloped roads, walls & car roofs)
                            if (allow_vote && voxel_is_planar[vid]) {
                                const float sin_inc = std::abs(dir.dot(voxel_normal[vid]));
                                if (sin_inc < min_inc_sin) {
                                    allow_vote = false;
                                }
                            }
                            if (allow_vote) {
                                free_stamp[vid] = kf_stamp;
                                free_votes[vid].fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }

                    if (t_max_x < t_max_y) {
                        if (t_max_x < t_max_z) {
                            t_cur = t_max_x;
                            t_max_x += t_del_x;
                            ix += step_x;
                        } else {
                            t_cur = t_max_z;
                            t_max_z += t_del_z;
                            iz += step_z;
                        }
                    } else {
                        if (t_max_y < t_max_z) {
                            t_cur = t_max_y;
                            t_max_y += t_del_y;
                            iy += step_y;
                        } else {
                            t_cur = t_max_z;
                            t_max_z += t_del_z;
                            iz += step_z;
                        }
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Step 3: Classify dynamic core voxels + optional 1-step non-protected growth
    // -------------------------------------------------------------------------
    std::vector<uint8_t> is_core_dyn(n_voxels, 0);
    std::vector<uint8_t> is_dyn(n_voxels, 0);
    size_t core_cnt = 0;

    for (size_t vid = 0; vid < n_voxels; ++vid) {
        if (voxel_protected[vid]) continue;
        const uint32_t f = free_votes[vid].load(std::memory_order_relaxed);
        const uint32_t o = occ_votes[vid].load(std::memory_order_relaxed);
        if (static_cast<int>(f) < opt_.min_free_votes) continue;

        // Also inspect 6-neighbor max occupancy to protect slightly noisy edges of dense static objects (parked cars)
        uint32_t eff_o = o;
        if (o > 0 && o <= static_cast<uint32_t>(opt_.max_static_occ_votes)) {
            const auto& ck = voxel_keys[vid];
            static constexpr int kDx[6] = {1, -1, 0, 0, 0, 0};
            static constexpr int kDy[6] = {0, 0, 1, -1, 0, 0};
            static constexpr int kDz[6] = {0, 0, 0, 0, 1, -1};
            uint32_t strong_static_nb = 0;
            for (int d = 0; d < 6; ++d) {
                auto it = voxel_map.find(VoxelKey{ck.x + kDx[d], ck.y + kDy[d], ck.z + kDz[d]});
                if (it != voxel_map.end()) {
                    const uint32_t nvid = it->second;
                    const uint32_t no = occ_votes[nvid].load(std::memory_order_relaxed);
                    const uint32_t nf = free_votes[nvid].load(std::memory_order_relaxed);
                    if (no >= 6 && nf == 0) {
                        strong_static_nb++;
                    }
                }
            }
            if (strong_static_nb >= 2) {
                // Sitting flush against a rock-solid static surface -> require stronger free evidence
                eff_o = std::max(eff_o, 4u);
            }
        }

        bool dyn = false;
        if (eff_o == 0) {
            dyn = true;
        } else if (static_cast<int>(eff_o) <= opt_.max_static_occ_votes) {
            dyn = (static_cast<float>(f) >= opt_.free_to_occ_ratio * static_cast<float>(eff_o));
        } else {
            dyn = (static_cast<float>(f) >= 4.0f * static_cast<float>(eff_o));
        }

        if (dyn) {
            is_core_dyn[vid] = 1;
            is_dyn[vid] = 1;
            core_cnt++;
        }
    }
    st.dynamic_core_voxels = core_cnt;

    size_t grown_cnt = 0;
    if (opt_.enable_cluster_grow && core_cnt > 0) {
        for (size_t vid = 0; vid < n_voxels; ++vid) {
            if (!is_core_dyn[vid]) continue;
            const auto& ck = voxel_keys[vid];
            for (int dx = -1; dx <= 1; ++dx) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dz = -1; dz <= 1; ++dz) {
                        if (dx == 0 && dy == 0 && dz == 0) continue;
                        VoxelKey nk{ck.x + dx, ck.y + dy, ck.z + dz};
                        auto it = voxel_map.find(nk);
                        if (it == voxel_map.end()) continue;
                        const uint32_t nvid = it->second;
                        if (is_dyn[nvid] || voxel_protected[nvid] || voxel_is_planar[nvid]) continue;
                        const uint32_t no = occ_votes[nvid].load(std::memory_order_relaxed);
                        const uint32_t nf = free_votes[nvid].load(std::memory_order_relaxed);
                        if (no <= 2 && nf >= 1) {
                            is_dyn[nvid] = 1;
                            grown_cnt++;
                        }
                    }
                }
            }
        }
    }
    st.dynamic_grown_voxels = grown_cnt;

    // -------------------------------------------------------------------------
    // Step 4: Filter global cloud points
    // -------------------------------------------------------------------------
    CloudPtr static_cloud(new PointCloudType);
    static_cloud->points.reserve(n_pts);

    CloudPtr removed_cloud;
    if (removed_cloud_out) {
        removed_cloud.reset(new PointCloudType);
        removed_cloud->points.reserve(n_pts / 20 + 1024);
    }

    for (size_t i = 0; i < n_pts; ++i) {
        const uint32_t vid = pt_vid[i];
        if (vid != UINT32_MAX && is_dyn[vid]) {
            if (removed_cloud) {
                removed_cloud->points.push_back(global_cloud->points[i]);
            }
        } else {
            static_cloud->points.push_back(global_cloud->points[i]);
        }
    }

    static_cloud->is_dense = false;
    static_cloud->height = 1;
    static_cloud->width = static_cloud->points.size();

    st.output_points = static_cloud->points.size();
    st.removed_points = st.input_points - st.output_points;

    if (removed_cloud_out) {
        removed_cloud->is_dense = false;
        removed_cloud->height = 1;
        removed_cloud->width = removed_cloud->points.size();
        *removed_cloud_out = removed_cloud;
    }

    auto t1 = std::chrono::steady_clock::now();
    st.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const double rm_pct =
        (st.input_points > 0) ? (100.0 * static_cast<double>(st.removed_points) / st.input_points) : 0.0;
    LOG(INFO) << "[DynamicPointFilter] Removed " << st.removed_points << " / " << st.input_points << " pts ("
              << std::fixed << std::setprecision(2) << rm_pct << "%) across " << st.processed_keyframes
              << " KFs | voxels=" << st.total_voxels << " (planar=" << st.planar_voxels
              << ", ground_prot=" << st.ground_protected_voxels << ", height_prot=" << st.height_protected_voxels
              << ", dyn_core=" << st.dynamic_core_voxels << ", dyn_grown=" << st.dynamic_grown_voxels << ") in "
              << std::setprecision(1) << st.elapsed_ms << " ms";

    if (stats_out) *stats_out = st;
    return static_cloud;
}

}  // namespace lightning
