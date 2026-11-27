"""Read source-native files from one local root or an explicit S3 location."""

import io
from pathlib import Path
from urllib.parse import urlparse

import av
import boto3
import numpy as np
import pyarrow.parquet as pq


class Store:
    def __init__(
        self, root: str, *, endpoint_url: str | None = None, profile: str | None = None
    ):
        self.root = root.rstrip("/") + "/"
        self.endpoint_url = endpoint_url
        self.profile = profile
        self._client = None
        parsed = urlparse(self.root)
        self.bucket = parsed.netloc if parsed.scheme == "s3" else None
        self.prefix = parsed.path.lstrip("/") if self.bucket else None

    def __getstate__(self):
        # Spawn/forkserver workers create their own connection pool. A boto3
        # client populated while indexing in the parent cannot be pickled.
        state = self.__dict__.copy()
        state["_client"] = None
        return state

    def _s3(self):
        if self._client is None:
            session = (
                boto3.Session(profile_name=self.profile)
                if self.profile
                else boto3.Session()
            )
            self._client = session.client("s3", endpoint_url=self.endpoint_url)
        return self._client

    def _key(self, relative: str) -> str:
        return self.prefix + relative

    def read(self, relative: str) -> bytes:
        if self.bucket:
            return (
                self._s3()
                .get_object(Bucket=self.bucket, Key=self._key(relative))["Body"]
                .read()
            )
        return (Path(self.root) / relative).read_bytes()

    def list(self, relative_prefix: str) -> list[str]:
        if self.bucket:
            paginator = self._s3().get_paginator("list_objects_v2")
            result = []
            for page in paginator.paginate(
                Bucket=self.bucket, Prefix=self._key(relative_prefix)
            ):
                result.extend(
                    obj["Key"][len(self.prefix) :] for obj in page.get("Contents", [])
                )
            return result
        return [
            str(path.relative_to(self.root))
            for path in Path(self.root, relative_prefix).rglob("*")
            if path.is_file()
        ]

    def video_url(self, relative: str) -> str:
        if self.bucket:
            return self._s3().generate_presigned_url(
                "get_object",
                Params={"Bucket": self.bucket, "Key": self._key(relative)},
                ExpiresIn=3600,
            )
        return str(Path(self.root) / relative)

    def subdirs(self, relative=""):
        if self.bucket:
            return sorted(
                x["Prefix"][len(self.prefix) :]
                for page in self._s3()
                .get_paginator("list_objects_v2")
                .paginate(Bucket=self.bucket, Prefix=self._key(relative), Delimiter="/")
                for x in page.get("CommonPrefixes", [])
            )
        return sorted(
            str(p.relative_to(self.root)) + "/"
            for p in Path(self.root, relative).iterdir()
            if p.is_dir()
        )

    def exists(self, relative):
        if not self.bucket:
            return Path(self.root, relative).is_file()
        from botocore.exceptions import ClientError

        try:
            self._s3().head_object(Bucket=self.bucket, Key=self._key(relative))
        except ClientError as error:
            if error.response["Error"]["Code"] in {"NoSuchKey", "404", "NotFound"}:
                return False
            raise
        return True


def episode_rows(store, path):
    parquet = pq.ParquetFile(io.BytesIO(store.read(path)))
    columns = [
        name
        for name in parquet.schema_arrow.names
        if name in {"episode_index", "length", "dataset_from_index", "dataset_to_index"}
        or name.startswith(("data/", "videos/"))
    ]
    return parquet.read(columns=columns).to_pylist()


def video_frames(
    url: str, targets: np.ndarray, fps: int
) -> tuple[list[np.ndarray], tuple[int, int]]:
    """Seek once and decode a complete 16-frame window; fail on timestamp drift."""
    tolerance = 0.51 / fps + 0.005
    result = [None] * len(targets)
    with av.open(url, timeout=(15, 45)) as container:
        stream = container.streams.video[0]
        width, height = stream.width, stream.height
        seek_time = max(0.0, float(targets[0]) - 0.5)
        container.seek(
            int(seek_time / float(stream.time_base)), stream=stream, backward=True
        )
        cursor = 0
        for frame in container.decode(stream):
            timestamp = (
                float(frame.pts * stream.time_base)
                if frame.pts is not None
                else float(frame.time)
            )
            if timestamp < targets[0] - tolerance:
                continue
            while cursor < len(targets) and timestamp > targets[cursor] + tolerance:
                cursor += 1
            if cursor >= len(targets):
                break
            if abs(timestamp - targets[cursor]) <= tolerance:
                result[cursor] = frame.to_ndarray(format="rgb24")
                cursor += 1
            if cursor == len(targets):
                break
    if any(frame is None for frame in result):
        raise ValueError(
            f"Video timestamp mismatch: decoded {sum(x is not None for x in result)}/{len(result)} frames"
        )
    return result, (width, height)
