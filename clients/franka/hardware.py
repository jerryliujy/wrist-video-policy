"""ManiMux device adapter for Franka and its gripper."""

import time
import numpy as np
from ..common.interfaces import Robot, ArmState


class ManiMuxRobot(Robot):
    """FR3 + gripper through ManiMux's existing absolute-joint control API."""

    def __init__(self, robot_model, hardware, *, execute):
        from manimux.embodiments.robot.franka.robot import FrankaRobot

        self.robot = FrankaRobot.from_config(
            robot_model, component_hardware=hardware, execute=execute
        )

    def connect(self):
        self.robot.connect()

    def read(self):
        state = self.robot.get_state()
        raw = self.robot.arm_components["arm"].controller._raw
        # Franka's raw transforms use column-major storage. Remove the EE tool
        # offset because the hand-eye calibration and IK use flange/link8.
        base_ee = np.asarray(getattr(raw.O_T_EE, "matrix", raw.O_T_EE)).reshape(
            4, 4, order="F"
        )
        flange_ee = np.asarray(getattr(raw.F_T_EE, "matrix", raw.F_T_EE)).reshape(
            4, 4, order="F"
        )
        q = state.groups["arm"]
        return {
            "wrist": ArmState(
                q[:7].copy(), float(q[7]), base_ee @ np.linalg.inv(flange_ee)
            )
        }

    def send(self, references):
        from manimux.types import RobotCommand

        self.robot.send_command(
            RobotCommand(
                {"arm": references["wrist"]}, time.monotonic_ns(), "wrist-policy"
            )
        )

    def stop(self):
        self.robot.stop()

    def close(self):
        self.robot.close()
