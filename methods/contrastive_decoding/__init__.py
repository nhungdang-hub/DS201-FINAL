"""Context-aware headline decoding."""

from .cad_decoder import CADAdapter, CADConfig, combine_logits, decode, generate_cad

__all__ = ["CADAdapter", "CADConfig", "combine_logits", "decode", "generate_cad"]
