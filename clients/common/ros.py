"""ROS 2 adapters for joint targets or an external Cartesian IK controller."""

import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .interfaces import ArmState, Robot


class RosRobot(Robot):
    def __init__(self, arms, startup_timeout_s, max_state_age_s, *, execute):
        self.arms = arms
        self.startup_timeout = startup_timeout_s
        self.max_age = max_state_age_s
        self.condition = threading.Condition()
        self.messages = {}

    def _receive(self, key, message):
        with self.condition:
            self.messages[key] = (message, time.monotonic())
            self.condition.notify_all()

    def connect(self):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import JointState
        from geometry_msgs.msg import PoseStamped

        self.rclpy = rclpy
        rclpy.init()
        self.node = rclpy.create_node("wrist_policy_client")
        self.publishers = {}
        for name, cfg in self.arms.items():
            for field, message_type in (
                ("joints", JointState),
                ("gripper", JointState),
                ("pose", PoseStamped),
            ):
                self.node.create_subscription(
                    message_type,
                    cfg[f"{field}_topic"],
                    lambda msg, key=(name, field): self._receive(key, msg),
                    qos_profile_sensor_data,
                )
            self.publishers[name] = (
                self.node.create_publisher(
                    self.command_type(), cfg["command_topic"], 10
                ),
                self.node.create_publisher(
                    JointState, cfg["gripper_command_topic"], 10
                ),
            )
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()
        with self.condition:
            ready = self.condition.wait_for(
                lambda: len(self.messages) == 3 * len(self.arms), self.startup_timeout
            )
        if not ready:
            raise TimeoutError(
                "Waiting for joint, tool-pose and gripper feedback on the configured ROS topics"
            )

    def read(self):
        with self.condition:
            packets = dict(self.messages)
        if any(
            time.monotonic() - stamp > self.max_age for _, stamp in packets.values()
        ):
            raise RuntimeError("Robot state feedback is stale")
        states = {}
        for name, cfg in self.arms.items():
            joint = packets[name, "joints"][0]
            q = np.array(
                [joint.position[joint.name.index(key)] for key in cfg["joint_names"]]
            )
            grip = packets[name, "gripper"][0].position[cfg["gripper_index"]]
            opening = (grip - cfg["gripper_closed"]) / (
                cfg["gripper_open"] - cfg["gripper_closed"]
            )
            message = packets[name, "pose"][0]
            if message.header.frame_id != cfg["base_frame"]:
                raise ValueError(
                    f"{name}: pose feedback must be expressed in {cfg['base_frame']}"
                )
            pose = message.pose
            matrix = np.eye(4)
            matrix[:3, 3] = [pose.position.x, pose.position.y, pose.position.z]
            matrix[:3, :3] = Rotation.from_quat(
                [
                    pose.orientation.x,
                    pose.orientation.y,
                    pose.orientation.z,
                    pose.orientation.w,
                ]
            ).as_matrix()
            states[name] = ArmState(q, float(opening), matrix)
        return states

    def send(self, references):
        from sensor_msgs.msg import JointState

        stamp = self.node.get_clock().now().to_msg()
        for name, reference in references.items():
            cfg = self.arms[name]
            command = self.command(reference[:-1], cfg)
            command.header.stamp = stamp
            gripper = JointState()
            gripper.header.stamp = stamp
            gripper.name = [cfg["gripper_name"]]
            gripper.position = [
                float(
                    cfg["gripper_closed"]
                    + reference[-1] * (cfg["gripper_open"] - cfg["gripper_closed"])
                )
            ]
            arm_publisher, gripper_publisher = self.publishers[name]
            arm_publisher.publish(command)
            gripper_publisher.publish(gripper)

    def stop(self):
        self.send(
            {name: self.hold_reference(state) for name, state in self.read().items()}
        )

    def close(self):
        self.executor.shutdown()
        self.thread.join()
        self.node.destroy_node()
        self.rclpy.shutdown()


class RosJointRobot(RosRobot):
    @staticmethod
    def command_type():
        from sensor_msgs.msg import JointState

        return JointState

    def command(self, values, config):
        message = self.command_type()()
        message.name = config["joint_names"]
        message.position = values.tolist()
        return message

    def hold_reference(self, state):
        return np.r_[state.joints, state.opening]


class RosCartesianRobot(RosRobot):
    @staticmethod
    def command_type():
        from geometry_msgs.msg import PoseStamped

        return PoseStamped

    def command(self, values, config):
        message = self.command_type()()
        message.header.frame_id = config["base_frame"]
        message.pose.position.x, message.pose.position.y, message.pose.position.z = map(
            float, values[:3]
        )
        (
            message.pose.orientation.x,
            message.pose.orientation.y,
            message.pose.orientation.z,
            message.pose.orientation.w,
        ) = map(float, values[3:7])
        return message

    def hold_reference(self, state):
        return np.r_[
            state.base_from_tool[:3, 3],
            Rotation.from_matrix(state.base_from_tool[:3, :3]).as_quat(),
            state.opening,
        ]
