import math
import os
from dataclasses import dataclass


class ConfigurationError(ValueError):
    """Raised when runtime configuration is invalid."""


def parse_priority_threshold(raw_value: str | None) -> float:
    if raw_value is None or raw_value.strip() == "":
        return 0.70
    try:
        threshold = float(raw_value.strip())
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid PRIORITY_THRESHOLD '{raw_value}': expected a numeric value between 0 and 1."
        ) from exc

    if (
        math.isnan(threshold)
        or math.isinf(threshold)
        or threshold < 0.0
        or threshold > 1.0
    ):
        raise ConfigurationError(
            f"Invalid PRIORITY_THRESHOLD '{raw_value}': value must be within [0.0, 1.0]."
        )
    return threshold


@dataclass(frozen=True)
class Settings:
    model_path: str
    model_version: str
    priority_threshold: float

    @classmethod
    def from_env(cls) -> "Settings":
        model_path = os.getenv("MODEL_PATH", "model/istidrak_logreg_v1.joblib").strip()
        model_version = os.getenv("MODEL_VERSION", "istidrak-logreg-v1").strip()
        threshold = parse_priority_threshold(os.getenv("PRIORITY_THRESHOLD"))
        return cls(
            model_path=model_path,
            model_version=model_version,
            priority_threshold=threshold,
        )
