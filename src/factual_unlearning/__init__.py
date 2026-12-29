"""STFU-Bench. Pythia-160M-deduped, fictional proteins, Set 2."""

from .api import archived_methods, evaluate, from_scores, replay
from .assets import verify_assets
from .demo import demo
from .fixed import score_recovery
from .prepare import prepare
from .report import Report, compare

__version__ = "0.2.0rc3"

__all__ = [
    "Report",
    "archived_methods",
    "compare",
    "demo",
    "evaluate",
    "from_scores",
    "prepare",
    "replay",
    "score_recovery",
    "verify_assets",
]
