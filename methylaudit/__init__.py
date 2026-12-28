"""methylaudit: audit candidate profile matches and identity evidence in DNA-methylation data."""

from .core import (
    AuditResult,
    audit,
    best_matches,
    calibrate_threshold,
    concordance_curve,
)
from .report import save

__all__ = [
    "audit",
    "AuditResult",
    "best_matches",
    "concordance_curve",
    "calibrate_threshold",
    "save",
]
__version__ = "0.5.0"
from .graph import GraphResult, build_partitions

__all__ += ["GraphResult", "build_partitions"]

from .groups import assign_folds, check_folds, relationship_groups

__all__ += ["assign_folds", "check_folds", "relationship_groups"]

from .r4 import historical_r4

__all__ += ["historical_r4"]

from .evidence import candidate_pairs, parse_sentrix, shared_barcodes, snp_concordance
from .ranking import rank_evidence

__all__ += [
    "candidate_pairs",
    "parse_sentrix",
    "shared_barcodes",
    "snp_concordance",
    "rank_evidence",
]
