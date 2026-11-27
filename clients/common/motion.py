"""Client-side hand-eye conversion and interpolated robot targets."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class ActionSettings:
    """Execution targets derived from the server's camera-local actions."""

    translation_scale: float = 1.0
    gripper_mode: str = "continuous"
    gripper_binary_threshold: float = 0.9

    def apply(self, actions, arm_count):
        actions = np.asarray(actions, dtype=float).copy()
        for arm in range(arm_count):
            offset = 8 * arm
            actions[:, offset : offset + 3] *= self.translation_scale
            if self.gripper_mode == "binary":
                actions[:, offset + 7] = (
                    actions[:, offset + 7] >= self.gripper_binary_threshold
                )
        return actions


def tool_targets(actions, base_from_tool, tool_from_camera):
    current = base_from_tool.copy()
    camera_from_tool = np.linalg.inv(tool_from_camera)
    targets = []
    for action in actions:
        delta = np.eye(4)
        delta[:3, 3] = action[:3]
        delta[:3, :3] = Rotation.from_quat(action[3:7]).as_matrix()
        current = current @ tool_from_camera @ delta @ camera_from_tool
        targets.append(current.copy())
    return np.asarray(targets)


class PoseIK:
    def __init__(
        self,
        urdf_path,
        tool_frame,
        position_tolerance_m,
        rotation_tolerance_rad,
        max_iterations,
        seed_weight,
    ):
        import pinocchio as pin

        self.pin = pin
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()
        self.frame = self.model.getFrameId(tool_frame)
        self.position_tolerance = position_tolerance_m
        self.rotation_tolerance = rotation_tolerance_rad
        self.max_iterations, self.seed_weight = max_iterations, seed_weight

    def _error_jacobian(self, q, desired):
        pin = self.pin
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        error_pose = self.data.oMf[self.frame].actInv(desired)
        jacobian = pin.computeFrameJacobian(
            self.model, self.data, q, self.frame, pin.ReferenceFrame.LOCAL
        )
        return pin.log6(error_pose).vector, -pin.Jlog6(error_pose.inverse()) @ jacobian

    def solve(self, target, seed):
        pin = self.pin
        desired = pin.SE3(target[:3, :3], target[:3, 3])

        def residual(q):
            error, _ = self._error_jacobian(q, desired)
            return np.r_[error, self.seed_weight * (q - seed)]

        def jacobian(q):
            _, jac = self._error_jacobian(q, desired)
            return np.vstack((jac, self.seed_weight * np.eye(len(seed))))

        result = least_squares(
            residual,
            seed,
            jac=jacobian,
            bounds=(self.model.lowerPositionLimit, self.model.upperPositionLimit),
            max_nfev=self.max_iterations,
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
        )
        error, _ = self._error_jacobian(result.x, desired)
        if (
            np.linalg.norm(error[:3]) > self.position_tolerance
            or np.linalg.norm(error[3:]) > self.rotation_tolerance
        ):
            raise RuntimeError(
                "IK did not reach the requested tool pose; chunk rejected"
            )
        return result.x


@dataclass
class MotionPlan:
    tool_targets: dict[str, np.ndarray]
    references: dict[str, np.ndarray]
    period: float

    @property
    def steps(self):
        return len(next(iter(self.references.values())))


class CameraPlanner:
    def __init__(self, arms, trajectory, calibration):
        self.order = tuple(arms)
        self.mounts = {
            name: np.asarray(calibration[name], dtype=float) for name in self.order
        }
        self.trajectory = trajectory

    def targets(self, actions, state):
        return {
            name: tool_targets(
                actions[:, 8 * i : 8 * i + 8],
                state[name].base_from_tool,
                self.mounts[name],
            )
            for i, name in enumerate(self.order)
        }


class JointPlanner(CameraPlanner):
    def __init__(self, arms, trajectory, calibration):
        super().__init__(arms, trajectory, calibration)
        self.solvers = {name: PoseIK(**cfg["ik"]) for name, cfg in arms.items()}

    def plan(self, actions, state, action_fps):
        targets = self.targets(actions, state)
        goals = {name: [] for name in self.order}
        previous = {name: state[name].joints.copy() for name in self.order}
        # Solve both arms for the whole chunk before dispatching any command.
        for t, action in enumerate(actions):
            for arm, name in enumerate(self.order):
                previous[name] = self.solvers[name].solve(
                    targets[name][t], previous[name]
                )
                goals[name].append(np.r_[previous[name], action[8 * arm + 7]])
        cfg = self.trajectory
        velocity = {
            name: np.r_[
                np.broadcast_to(cfg["joint_velocity_rad_s"], state[name].joints.shape),
                cfg["gripper_velocity_s"],
            ]
            for name in self.order
        }
        acceleration = {
            name: np.r_[
                np.broadcast_to(
                    cfg["joint_acceleration_rad_s2"], state[name].joints.shape
                ),
                cfg["gripper_acceleration_s2"],
            ]
            for name in self.order
        }
        previous = {
            name: np.r_[state[name].joints, state[name].opening] for name in self.order
        }
        references = {name: [] for name in self.order}
        for t in range(len(actions)):
            duration = 1 / action_fps
            for name in self.order:
                distance = np.abs(goals[name][t] - previous[name])
                duration = max(
                    duration,
                    np.max(1.875 * distance / velocity[name]),
                    math.sqrt(
                        np.max(10 / math.sqrt(3) * distance / acceleration[name])
                    ),
                )
            ticks = math.ceil(duration * cfg["publish_hz"])
            u = np.arange(1, ticks + 1) / ticks
            blend = 10 * u**3 - 15 * u**4 + 6 * u**5
            for name in self.order:
                goal = goals[name][t]
                references[name].extend(
                    previous[name] + blend[:, None] * (goal - previous[name])
                )
                previous[name] = goal
        return MotionPlan(
            targets,
            {name: np.asarray(v) for name, v in references.items()},
            1 / cfg["publish_hz"],
        )


class CartesianPlanner(CameraPlanner):
    """Send interpolated absolute poses to an external IK controller."""

    def plan(self, actions, state, action_fps):
        from scipy.spatial.transform import Slerp

        targets = self.targets(actions, state)
        ticks = math.ceil(self.trajectory["publish_hz"] / action_fps)
        u = np.arange(1, ticks + 1) / ticks
        references = {}
        for arm, name in enumerate(self.order):
            previous = state[name].base_from_tool
            opening = state[name].opening
            commands = []
            for target, action in zip(targets[name], actions):
                xyz = previous[:3, 3] + u[:, None] * (target[:3, 3] - previous[:3, 3])
                rotations = Rotation.from_matrix(
                    np.stack((previous[:3, :3], target[:3, :3]))
                )
                quat = Slerp([0, 1], rotations)(u).as_quat()
                grip = opening + u * (action[8 * arm + 7] - opening)
                commands.extend(np.column_stack((xyz, quat, grip)))
                previous, opening = target, action[8 * arm + 7]
            references[name] = np.asarray(commands)
        return MotionPlan(targets, references, 1 / self.trajectory["publish_hz"])
