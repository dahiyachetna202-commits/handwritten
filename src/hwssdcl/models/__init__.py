"""HW-SSDCL model components."""
from .ego_encoder import EgoEncoder
from .gated_attention_mil import GatedAttentionMIL
from .hw_ssdcl import HWSSDCLDetector
from .ppr_propagation import PPRPropagation
from .projection_head import ProjectionHead
from .task_embedding import TaskEmbedding

__all__ = [
    "EgoEncoder", "TaskEmbedding", "PPRPropagation",
    "ProjectionHead", "GatedAttentionMIL", "HWSSDCLDetector",
]
