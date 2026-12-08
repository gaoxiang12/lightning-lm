#!/usr/bin/env python3
"""
Convert a ROS1 bag (including livox_ros_driver/CustomMsg) to a ROS2 Humble SQLite3 (.db3) bag
compatible with Lightning-LM (maps livox_ros_driver/msg/CustomMsg -> livox_ros_driver2/msg/CustomMsg).
"""
import argparse
import shutil
import sys
from pathlib import Path

from rosbags.rosbag1 import Reader
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore, get_types_from_msg


LIVOX_CUSTOM_POINT_MSG = """
uint32 offset_time
float32 x
float32 y
float32 z
uint8 reflectivity
uint8 tag
uint8 line
"""

LIVOX_CUSTOM_MSG = """
std_msgs/Header header
uint64 timebase
uint32 point_num
uint8 lidar_id
uint8[3] rsvd
livox_ros_driver2/CustomPoint[] points
"""


def convert_bag(src_bag: Path, dst_dir: Path, overwrite: bool = False, topics: list[str] | None = None) -> None:
    if dst_dir.exists():
        if overwrite:
            shutil.rmtree(dst_dir)
        else:
            raise FileExistsError(f"Destination {dst_dir} already exists (pass --overwrite).")

    src_store = get_typestore(Stores.ROS1_NOETIC)
    dst_store = get_typestore(Stores.ROS2_HUMBLE)

    # Register livox_ros_driver2 types in dst_store
    dst_types = {}
    dst_types.update(get_types_from_msg(LIVOX_CUSTOM_POINT_MSG, "livox_ros_driver2/msg/CustomPoint"))
    dst_types.update(get_types_from_msg(LIVOX_CUSTOM_MSG, "livox_ros_driver2/msg/CustomMsg"))
    dst_store.register(dst_types)

    # Register ROS1 livox_ros_driver types in src_store
    src_types = {}
    src_types.update(get_types_from_msg(LIVOX_CUSTOM_POINT_MSG, "livox_ros_driver/msg/CustomPoint"))
    src_types.update(
        get_types_from_msg(
            LIVOX_CUSTOM_MSG.replace("livox_ros_driver2/", "livox_ros_driver/"),
            "livox_ros_driver/msg/CustomMsg",
        )
    )
    src_store.register(src_types)

    # Also register fast_ros1_to_ros2 converter helper
    Livox2Msg = dst_store.types["livox_ros_driver2/msg/CustomMsg"]
    Livox2Pt = dst_store.types["livox_ros_driver2/msg/CustomPoint"]
    Header2 = dst_store.types["std_msgs/msg/Header"]
    Time2 = dst_store.types["builtin_interfaces/msg/Time"]

    def conv_header(h):
        return Header2(
            stamp=Time2(sec=int(h.stamp.sec), nanosec=int(h.stamp.nanosec)),
            frame_id=h.frame_id,
        )

    def conv_msg(msg, msgtype: str):
        if msgtype == "livox_ros_driver/msg/CustomMsg":
            pts = [
                Livox2Pt(
                    offset_time=int(p.offset_time),
                    x=float(p.x),
                    y=float(p.y),
                    z=float(p.z),
                    reflectivity=int(p.reflectivity),
                    tag=int(p.tag),
                    line=int(p.line),
                )
                for p in msg.points
            ]
            return Livox2Msg(
                header=conv_header(msg.header),
                timebase=int(msg.timebase),
                point_num=int(msg.point_num),
                lidar_id=int(msg.lidar_id),
                rsvd=msg.rsvd,
                points=pts,
            )
        # Standard ROS1 -> ROS2 messages via rosbags direct migrate
        return dst_store.migrate_message(msg, src_store, msgtype)

    topic_filter = set(topics) if topics else None
    with Reader(src_bag) as reader, Writer(dst_dir, version=8) as writer:
        conn_map = {}
        selected_conns = []
        for conn in reader.connections:
            if topic_filter is not None and conn.topic not in topic_filter:
                print(f"Skipping topic {conn.topic} ({conn.msgcount} msgs)")
                continue
            dst_type = (
                "livox_ros_driver2/msg/CustomMsg"
                if conn.msgtype == "livox_ros_driver/msg/CustomMsg"
                else conn.msgtype
            )
            conn_map[conn.id] = (
                conn.msgtype,
                dst_type,
                writer.add_connection(conn.topic, dst_type, typestore=dst_store),
            )
            selected_conns.append(conn)
            print(f"Mapped topic {conn.topic}: {conn.msgtype} -> {dst_type} ({conn.msgcount} msgs)")

        total = sum(c.msgcount for c in selected_conns)
        count = 0
        for conn, timestamp, rawdata in reader.messages(connections=selected_conns):
            src_type, dst_type, wconn = conn_map[conn.id]
            cdr = dst_store.ros1_to_cdr(rawdata, dst_type)
            writer.write(wconn, timestamp, cdr)
            count += 1
            if count % 5000 == 0 or count == total:
                print(f"Converted {count}/{total} messages...", flush=True)

    print(f"Done! ROS2 bag written to: {dst_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path, help="Input ROS1 .bag file")
    parser.add_argument("dst", type=Path, help="Output ROS2 bag directory")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--topics", nargs="+", default=None, help="Optional subset of topics to copy")
    args = parser.parse_args()
    convert_bag(args.src, args.dst, args.overwrite, args.topics)


if __name__ == "__main__":
    main()
