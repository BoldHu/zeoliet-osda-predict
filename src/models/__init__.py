"""HGE-Former 核心原创架构模块与 7 组对比基线库。"""

from .baselines import (
    ALIGNNBaseline,
    CGCNNBaseline,
    CRYSTAL_BASELINE_REGISTRY,
    DimeNetPPBaseline,
    MatformerBaseline,
    PeriodicGTBaseline,
    SchNetBaseline,
    XGBoostDescBaseline,
    build_crystal_baseline,
    extract_complex_descriptors,
)
from .boltzmann_pool import VALID_POOL_MODES, BoltzmannPool
from .decoupled_attention import DecoupledGraphAttentionLayer, SwiGLUFFN, envelope_segment_softmax
from .guest_readout import InterfacialGuestReadout
from .hge_former import AtomRoleChemEmbedding, HGEFormer
from .physics_basis import PhysicsRadialBasis, polynomial_cutoff_envelope

__all__ = [
    "polynomial_cutoff_envelope",
    "PhysicsRadialBasis",
    "envelope_segment_softmax",
    "SwiGLUFFN",
    "DecoupledGraphAttentionLayer",
    "InterfacialGuestReadout",
    "VALID_POOL_MODES",
    "BoltzmannPool",
    "AtomRoleChemEmbedding",
    "HGEFormer",
    "extract_complex_descriptors",
    "XGBoostDescBaseline",
    "CGCNNBaseline",
    "SchNetBaseline",
    "DimeNetPPBaseline",
    "ALIGNNBaseline",
    "MatformerBaseline",
    "PeriodicGTBaseline",
    "CRYSTAL_BASELINE_REGISTRY",
    "build_crystal_baseline",
]
