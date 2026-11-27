import io

import numpy as np
import pyarrow.parquet as pq

from ..storage import video_frames


def intern_head(dataset, record, start, stride):
    root, info, ep = record["root"], record["info"], record["episode"]
    # Explicit semantic head keys only; do not guess an arbitrary video as head.
    candidates = ("images.rgb.head", "images.rgb.head_left")
    key = next(
        (
            key
            for key in candidates
            if key in info["features"] and info["features"][key]["dtype"] == "video"
        ),
        None,
    )
    if key is None:
        return None
    path = root + info["data_path"].format(
        chunk_index=ep["data/chunk_index"], file_index=ep["data/file_index"]
    )
    table = dataset.cached(
        ("head_timestamps", path),
        lambda: pq.read_table(
            io.BytesIO(dataset.store.read(path)), columns=["index", "timestamp"]
        ),
    )
    indices = int(ep["dataset_from_index"]) + start + np.arange(dataset.frames) * stride
    rows = table.take(indices - int(table["index"][0].as_py())).to_pylist()
    video = root + info["video_path"].format(
        video_key=key,
        chunk_index=ep[f"videos/{key}/chunk_index"],
        file_index=ep[f"videos/{key}/file_index"],
    )
    times = (
        np.asarray([row["timestamp"] for row in rows])
        + ep[f"videos/{key}/from_timestamp"]
    )
    return video_frames(dataset.store.video_url(video), times, int(info["fps"]))[0]
