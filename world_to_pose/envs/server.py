"""Small WebSocket boundary around the shared policy; no robot-control code."""

import argparse
import logging
from threading import Lock

import msgpack_numpy as codec
import numpy as np
from websockets.sync.server import serve

from ..config import load_config
from ..factory import build_policy
from .embodiments import EMBODIMENTS
from .recording import RunRecorder
from .protocol import WIRE_METADATA, observation_to_sample, format_response

LOG = logging.getLogger(__name__)


class PolicyServer:
    def __init__(self, policy, config, output):
        self.policy = policy
        self.embodiment = EMBODIMENTS[config["embodiment"]]
        wrists = tuple(
            name
            for name in policy.estimator.config["camera_order"]
            if name in {"wrist", "wrist_2"}
        )
        if wrists != self.embodiment.wrists:
            raise ValueError("Estimator wrist order must match the selected embodiment")
        self.recorder = RunRecorder(output)
        self.camera_map = {
            name: config["camera_map"][name] for name in policy.generator.camera_order
        }
        self.metadata = dict(
            WIRE_METADATA,
            embodiment=config["embodiment"],
            action_dim=self.embodiment.action_dim,
            wrists=list(self.embodiment.wrists),
            action_exec_steps=config["action_exec_steps"],
            action_execution_fps=policy.action_fps,
            execution_observation_fps=config["fps"],
        )
        self._inference_lock = Lock()

    def handle(self, socket):
        socket.send(codec.packb(self.metadata))
        chunk_index = 0
        episode = self.recorder.new_episode()
        for message in socket:
            try:
                request = codec.unpackb(message, raw=False)
                endpoint = request["endpoint"]
                if endpoint in {"reset", "cancel_episode"}:
                    chunk_index = 0
                    episode = self.recorder.new_episode()
                    response = {"ok": True}
                elif endpoint == "record_observation":
                    # This release conditions on the current frame only. Execution
                    # observations are acknowledged without invoking either model.
                    response = {
                        "ok": True,
                        "chunk_index": request["chunk_index"],
                        "execution_step_index": request["execution_step_index"],
                    }
                elif endpoint == "infer":
                    fps = request.get(
                        "action_execution_fps", self.metadata["action_execution_fps"]
                    )
                    if not np.isclose(
                        fps, self.metadata["action_execution_fps"], rtol=0, atol=1e-6
                    ):
                        raise ValueError(
                            "Client action_execution_fps differs from the model time grid"
                        )
                    sample = observation_to_sample(
                        request["observation"], self.camera_map, episode_id=episode.root.name
                    )
                    with self._inference_lock:
                        result = self.policy.predict(sample)
                        result.actions = self.embodiment.format_actions(result.actions)
                        episode.save(sample, result)
                    response = format_response(
                        result, self.metadata, request, chunk_index=chunk_index
                    )
                    chunk_index += 1
                else:
                    raise ValueError(f"Unknown endpoint: {endpoint}")
            except Exception as error:
                LOG.exception("Policy request failed")
                response = {"error": str(error)}
            socket.send(codec.packb(response))

    def serve(self, host="127.0.0.1", port=8097):
        with serve(
            self.handle,
            host,
            port,
            compression=None,
            max_size=64 * 1024 * 1024,
            ping_interval=None,
        ) as server:
            LOG.info(
                "%s policy listening on %s:%s", self.metadata["embodiment"], host, port
            )
            server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description="Serve a wrist-camera video policy")
    parser.add_argument("--config", required=True)
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    config = load_config(args.config)
    robot = config["real_robot"]
    address = dict(robot["server"])
    if args.host:
        address["host"] = args.host
    if args.port:
        address["port"] = args.port
    server = PolicyServer(build_policy(config), robot, config["output"])
    server.serve(**address)


if __name__ == "__main__":
    main()
