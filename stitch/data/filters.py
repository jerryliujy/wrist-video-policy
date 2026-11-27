"""Explicit source exclusions and complete-episode validation holdout."""


def clip_key(source, clip):
    return [
        clip.source,
        source.stores[clip.store_index].root,
        clip.data_path,
        int(clip.episode),
        clip.side,
        clip.video_path,
    ]


class EpisodeHoldout:
    def __init__(self, plan):
        records = [r for rows in plan["sources"].values() for r in rows]
        self.lerobot = {
            tuple(r["identity"][:4]) for r in records if r["kind"] == "mixed"
        }
        self.extended = {
            (r["source"], r["identity"]) for r in records if r["kind"] != "mixed"
        }

    def apply(self, source):
        if hasattr(source, "clips"):
            source.clips = [
                c
                for c in source.clips
                if tuple(clip_key(source, c)[:4]) not in self.lerobot
            ]
        else:
            source.records = [
                r
                for r in source.records
                if (source.name, r["identity"]) not in self.extended
            ]
