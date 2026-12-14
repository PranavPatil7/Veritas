"""Guardian of Truth: white-box factual hallucination detection."""

from guardian_of_truth.config import DetectorConfig, load_config
from guardian_of_truth.detector import ContrastiveProbeDetector

__all__ = ["ContrastiveProbeDetector", "DetectorConfig", "load_config"]
__version__ = "1.0.0"
