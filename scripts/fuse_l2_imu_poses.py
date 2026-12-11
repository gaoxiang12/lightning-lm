#!/usr/bin/env python3
"""Fuse low-rate drift-free L2 SLAM poses (poses_0.db3) with 200Hz IMU gyro
and 50Hz wheel/leg odometry (/odom/mc_odom) via endpoint-anchored Lie-group
Brownian bridges to produce a 100Hz TUM trajectory (T_world_imu).
"""

import argparse
import sqlite3
import struct
import numpy as np
import yaml


def q2R(q):
    qx, qy, qz, qw = q
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def R2q(R):
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        qw, qx, qy, qz = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw, qx, qy, qz = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw, qx, qy, qz = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw, qx, qy, qz = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    return q / np.linalg.norm(q)


def so3_log(R):
    tr = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    th = np.arccos(tr)
    if th < 1e-7:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return (th / (2.0 * np.sin(th))) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def so3_exp(w):
    th = np.linalg.norm(w)
    if th < 1e-7:
        W = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
        return np.eye(3) + W + 0.5 * (W @ W)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--l2_poses_db3", required=True)
    parser.add_argument("--sensor_bag_db3", required=True)
    parser.add_argument("--calib_yaml", required=True)
    parser.add_argument("--output_tum", required=True)
    parser.add_argument("--imu_topic", default="/front_lidar/imu")
    parser.add_argument("--odom_topic", default="/odom/mc_odom")
    parser.add_argument("--l2_time_shift", type=float, default=0.010)
    parser.add_argument("--max_kf_gap", type=float, default=1.0)
    parser.add_argument("--out_hz", type=float, default=100.0)
    args = parser.parse_args()

    with open(args.calib_yaml) as f:
        cal = yaml.safe_load(f)
    T_bi = np.array(cal["extrinsic_transforms"]["imu_front_to_base"], dtype=np.float64)
    U, _, Vt = np.linalg.svd(T_bi[:3, :3])
    R_bi = U @ Vt
    if np.linalg.det(R_bi) < 0:
        R_bi = U @ np.diag([1, 1, -1]) @ Vt
    T_bi[:3, :3] = R_bi

    conn_p = sqlite3.connect(args.l2_poses_db3)
    cur_p = conn_p.cursor()
    cur_p.execute("SELECT data FROM messages ORDER BY timestamp")
    l2_t, l2_pos, l2_R = [], [], []
    for (blob,) in cur_p.fetchall():
        sec, nsec = struct.unpack_from("<II", blob, 4)
        x, y, z, qx, qy, qz, qw = struct.unpack_from("<7d", blob, 12)
        l2_t.append(sec + nsec * 1e-9 + args.l2_time_shift)
        l2_pos.append([x, y, z])
        l2_R.append(q2R([qx, qy, qz, qw]))
    conn_p.close()
    l2_t = np.array(l2_t)
    l2_pos = np.array(l2_pos)
    l2_R = np.array(l2_R)

    conn = sqlite3.connect(args.sensor_bag_db3)
    cur = conn.cursor()
    cur.execute("SELECT id, name FROM topics")
    topics = {n: i for i, n in cur.fetchall()}

    cur.execute("SELECT data FROM messages WHERE topic_id=? ORDER BY timestamp", (topics[args.imu_topic],))
    im_t, im_w = [], []
    for (blob,) in cur.fetchall():
        sec, nsec, slen = struct.unpack_from("<III", blob, 4)
        off_cdr = 4 + (((12 + slen) + 7) & ~7)
        im_t.append(sec + nsec * 1e-9)
        im_w.append(struct.unpack_from("<3d", blob, off_cdr + 13 * 8))
    im_t = np.array(im_t)
    im_w = np.array(im_w)

    cur.execute("SELECT data FROM messages WHERE topic_id=? ORDER BY timestamp", (topics[args.odom_topic],))
    od_t, od_pos, od_R = [], [], []
    for (blob,) in cur.fetchall():
        sec, nsec, slen = struct.unpack_from("<III", blob, 4)
        p = 4 + (((12 + slen) + 3) & ~3)
        cslen = struct.unpack_from("<I", blob, p)[0]
        p = 4 + (((p + 4 + cslen - 4) + 7) & ~7)
        od_t.append(sec + nsec * 1e-9)
        od_pos.append(struct.unpack_from("<3d", blob, p))
        od_R.append(q2R(struct.unpack_from("<4d", blob, p + 24)))
    conn.close()
    od_t = np.array(od_t)
    od_pos = np.array(od_pos)
    od_R = np.array(od_R)

    def interp_odom(t):
        idx = np.clip(np.searchsorted(od_t, t), 1, len(od_t) - 1)
        a = np.clip((t - od_t[idx - 1]) / max(od_t[idx] - od_t[idx - 1], 1e-9), 0.0, 1.0)
        p = (1.0 - a) * od_pos[idx - 1] + a * od_pos[idx]
        R = od_R[idx - 1] @ so3_exp(a * so3_log(od_R[idx - 1].T @ od_R[idx]))
        return p, R

    step_s = 1.0 / args.out_hz
    out_poses = []
    for k in range(len(l2_t) - 1):
        t0, t1 = l2_t[k], l2_t[k + 1]
        dt = t1 - t0
        if dt <= 1e-4 or dt > args.max_kf_gap:
            continue
        R0, R1 = l2_R[k], l2_R[k + 1]
        p0, p1 = l2_pos[k], l2_pos[k + 1]
        n_sub = max(2, int(round(dt / step_s)))
        ts_grid = np.linspace(t0, t1, n_sub, endpoint=False)

        i0 = np.searchsorted(im_t, t0)
        i1 = np.searchsorted(im_t, t1)
        R_cum = [np.eye(3)]
        t_cum = [t0]
        cur_R = np.eye(3)
        prev_t = t0
        prev_w = im_w[np.clip(i0 - 1, 0, len(im_w) - 1)]
        for j in range(i0, min(i1, len(im_t))):
            tj, wj = im_t[j], im_w[j]
            dj = tj - prev_t
            if 0 < dj < 0.1:
                cur_R = cur_R @ so3_exp(0.5 * (prev_w + wj) * dj)
            t_cum.append(tj)
            R_cum.append(cur_R.copy())
            prev_t, prev_w = tj, wj
        if t1 > prev_t:
            w1 = im_w[np.clip(i1, 0, len(im_w) - 1)]
            dj = t1 - prev_t
            if 0 < dj < 0.1:
                cur_R = cur_R @ so3_exp(0.5 * (prev_w + w1) * dj)
            t_cum.append(t1)
            R_cum.append(cur_R.copy())
        t_cum = np.array(t_cum)

        dR_imu_total = R_bi @ R_cum[-1] @ R_bi.T
        err_R = so3_log((R0 @ dR_imu_total).T @ R1)

        po0, Ro0 = interp_odom(t0)
        po1, _ = interp_odom(t1)
        R_w_od = R0 @ Ro0.T
        err_p = (p1 - p0) - R_w_od @ (po1 - po0)

        for ts in ts_grid:
            a = (ts - t0) / dt
            ci = np.clip(np.searchsorted(t_cum, ts), 1, len(t_cum) - 1)
            ca = np.clip((ts - t_cum[ci - 1]) / max(t_cum[ci] - t_cum[ci - 1], 1e-9), 0.0, 1.0)
            R_i_ts = R_cum[ci - 1] @ so3_exp(ca * so3_log(R_cum[ci - 1].T @ R_cum[ci]))
            R_wb = R0 @ (R_bi @ R_i_ts @ R_bi.T) @ so3_exp(a * err_R)
            po_ts, _ = interp_odom(ts)
            p_wb = p0 + R_w_od @ (po_ts - po0) + a * err_p
            T_wb = np.eye(4)
            T_wb[:3, :3] = R_wb
            T_wb[:3, 3] = p_wb
            T_wi = T_wb @ T_bi
            q_wi = R2q(T_wi[:3, :3])
            out_poses.append((ts, T_wi[0, 3], T_wi[1, 3], T_wi[2, 3], q_wi[0], q_wi[1], q_wi[2], q_wi[3]))

    T_wb_last = np.eye(4)
    T_wb_last[:3, :3] = l2_R[-1]
    T_wb_last[:3, 3] = l2_pos[-1]
    T_wi_last = T_wb_last @ T_bi
    ql = R2q(T_wi_last[:3, :3])
    out_poses.append((l2_t[-1], T_wi_last[0, 3], T_wi_last[1, 3], T_wi_last[2, 3], ql[0], ql[1], ql[2], ql[3]))

    with open(args.output_tum, "w") as f:
        f.write("# 100Hz Fused TUM Trajectory (L2 + IMU SO3 bridge + mc_odom pos bridge)\n")
        for r in out_poses:
            f.write(f"{r[0]:.9f} {r[1]:.9f} {r[2]:.9f} {r[3]:.9f} {r[4]:.9f} {r[5]:.9f} {r[6]:.9f} {r[7]:.9f}\n")
    print(f"Exported {len(out_poses)} fused poses to {args.output_tum}")


if __name__ == "__main__":
    main()
