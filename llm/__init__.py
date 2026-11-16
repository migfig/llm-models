"""Phase 4 (US4) — modern decoder-only transformer, one file per part."""
from .attention import Attention
from .block import Block
from .model import CAPSTONE, Model, init_weights
from .mlp import MLP
from .norm import RMSNorm
from .rope import RotaryEmbedding
