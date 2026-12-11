"""Four-step DMD-distilled VERA-DROID video generator."""

from ...vera import VERAAdapter, VERABackend


class VERAStudentBackend(VERABackend):
    @staticmethod
    def pipeline_class():
        from .pipeline import DMDPipeline

        return DMDPipeline


class VERADMDAdapter(VERAAdapter):
    backend_class = VERAStudentBackend
