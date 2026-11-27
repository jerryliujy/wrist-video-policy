"""Build one video generator and pose estimator from the resolved config."""

from .generators import build_generator
from .pose_estimators import build_pose_estimator
from .policy import VideoPosePolicy


def build_policy(config):
    generator = build_generator(config["generator"])
    estimator = build_pose_estimator(config["pose_estimator"])
    return VideoPosePolicy(generator, estimator)
