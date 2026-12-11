"""Use VERA's video encoder, text conditioning and decoder with the DMD student."""

from vera.video_model.link.wan_pipeline import WanPipeline

from .sampling import sample_future


class DMDPipeline(WanPipeline):
    def _resolve_sampling_path(self, text):
        return self._sample_future, "dmd"

    def _sample_future(self, context_lat, prompt_embeds, clip_embeds=None, image_embeds=None):
        return sample_future(self._model, context_lat, prompt_embeds, clip_embeds)
