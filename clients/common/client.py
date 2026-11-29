"""Run on the robot computer; model inference stays on the policy server."""

import argparse
from datetime import datetime
from importlib import import_module
import json
from pathlib import Path
import time

import msgpack_numpy as codec
import numpy as np
from PIL import Image
import yaml
from websockets.sync.client import connect

from .motion import ActionSettings, JointPlanner, CartesianPlanner


def build_interface(config, **kwargs):
    module, name = config["class"].rsplit(".", 1)
    return getattr(import_module(module), name)(**config["args"], **kwargs)


class PolicyClient:
    def __init__(self, url, timeout_s):
        self.socket = connect(
            url,
            compression=None,
            max_size=64 * 1024 * 1024,
            ping_interval=None,
            open_timeout=timeout_s,
        )
        self.timeout = timeout_s
        self.metadata = self._receive()
        if self.metadata["action_semantics"] != "adjacent_camera_local_delta":
            raise ValueError("This client expects adjacent camera-local motion")

    def _receive(self):
        response = codec.unpackb(self.socket.recv(timeout=self.timeout), raw=False)
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def infer(self, images, state, prompt, steps):
        self.socket.send(
            codec.packb(
                {
                    "endpoint": "infer",
                    "observation": {
                        "images": images,
                        "state.joints": np.concatenate(
                            [state[name].joints for name in self.metadata["wrists"]]
                        ).astype(np.float32),
                        "state.gripper_w": np.array(
                            [state[name].opening for name in self.metadata["wrists"]],
                            dtype=np.float32,
                        ),
                        "prompt": prompt,
                    },
                    "action_index": 0,
                    "infer_steps": steps,
                    "action_execution_fps": self.metadata["action_execution_fps"],
                }
            )
        )
        response = self._receive()
        return (
            response["actions"][response["action_index"] : response["action_end"]],
            response["action_execution_fps"],
        )

    def close(self):
        self.socket.close()


class RobotClient:
    def __init__(self, policy, robot, cameras, planner, output, action_settings):
        self.policy, self.robot, self.cameras = policy, robot, cameras
        self.planner, self.output = planner, output
        self.action_settings = action_settings

    def run(self, prompt, steps, max_chunks, execute):
        chunk = 0
        while max_chunks == 0 or chunk < max_chunks:
            images, state = self.cameras.read(), self.robot.read()
            raw_actions, fps = self.policy.infer(images, state, prompt, steps)
            actions = self.action_settings.apply(raw_actions, len(self.planner.order))
            # Re-anchor each chunk at measured tool pose after inference.
            plan = self.planner.plan(actions, self.robot.read(), fps)
            folder = self.output / f"request_{chunk:06d}"
            real_dir = folder / "real"
            real_dir.mkdir(parents=True)
            for name, image in images.items():
                Image.fromarray(image).save(real_dir / f"{name}.png")
            record = {
                "raw_actions": raw_actions.tolist(),
                "actions": actions.tolist(),
                "action_fps": float(fps),
                "command_period_s": float(plan.period),
            }
            for name in self.planner.order:
                record[f"{name}_tool_targets"] = plan.tool_targets[name].tolist()
                record[f"{name}_planned_commands"] = plan.references[name].tolist()
            (folder / "actions.json").write_text(json.dumps(record, indent=2) + "\n")
            print(
                f"{folder}: {len(actions)} actions, {plan.steps * plan.period:.2f}s",
                flush=True,
            )
            if execute:
                for index in range(plan.steps):
                    deadline = time.monotonic() + plan.period
                    self.robot.send(
                        {
                            name: values[index]
                            for name, values in plan.references.items()
                        }
                    )
                    time.sleep(max(0, deadline - time.monotonic()))
            chunk += 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument(
        "--infer-steps",
        type=int,
        default=None,
        help="default: server action_exec_steps",
    )
    parser.add_argument(
        "--translation-scale",
        "--scale",
        type=float,
        help="Scale camera-local translation before hand-eye conversion",
    )
    parser.add_argument(
        "--gripper-mode", "--gripper-output-mode", choices=("continuous", "binary")
    )
    parser.add_argument(
        "--gripper-binary-threshold",
        "--gripper-threshold",
        type=float,
        help="Binary mode opens at or above this normalized opening",
    )
    parser.add_argument(
        "--max-chunks", type=int, default=1, help="0: run until interrupted"
    )
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    calibration = json.loads(Path(cfg["calibration_file"]).read_text())
    inference = dict(cfg["inference"])
    for name in inference:
        value = getattr(args, name)
        if value is not None:
            inference[name] = value
    steps = inference.pop("infer_steps")
    action_settings = ActionSettings(**inference)
    output = Path(cfg["output_dir"]) / datetime.now().strftime("episode_%Y%m%d_%H%M%S_%f")
    robot = build_interface(cfg["robot"], execute=args.execute)
    cameras = build_interface(cfg["cameras"])
    planner_class = {"joint": JointPlanner, "cartesian": CartesianPlanner}[
        cfg["control"]
    ]
    planner = planner_class(cfg["arms"], cfg["trajectory"], calibration)
    policy = PolicyClient(**cfg["server"])
    if tuple(cfg["arms"]) != tuple(policy.metadata["wrists"]):
        policy.close()
        raise ValueError("Client arm order must match the server wrist order")
    steps = steps if steps is not None else policy.metadata["action_exec_steps"]
    try:
        robot.connect()
        RobotClient(policy, robot, cameras, planner, output, action_settings).run(
            args.prompt, steps, args.max_chunks, args.execute
        )
    finally:
        if args.execute:
            robot.stop()
        robot.close()
        cameras.close()
        policy.close()


if __name__ == "__main__":
    main()
