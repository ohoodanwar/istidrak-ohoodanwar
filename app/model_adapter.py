from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


@dataclass
class ModelAdapter:
    model_path: str
    model_version: str
    model: Any | None = None
    load_error: str | None = None

    def load(self) -> bool:
        path = Path(self.model_path)
        if not path.exists() or not path.is_file():
            self.model = None
            self.load_error = f"Model artifact not found at '{self.model_path}'."
            return False
        try:
            self.model = joblib.load(path)
            self.load_error = None
            return True
        except (OSError, EOFError, ValueError, RuntimeError) as exc:
            self.model = None
            self.load_error = f"Failed to load model from '{self.model_path}': {exc}"
            return False

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def predict_score(
        self,
        delay_hours: float,
        failed_delivery_attempts: int,
        alternative_available: bool,
    ) -> float:
        model = self.model
        if not self.is_ready or model is None:
            raise RuntimeError(self.load_error or "Model is not loaded.")

        features = pd.DataFrame(
            [
                {
                    "delay_hours": float(delay_hours),
                    "failed_delivery_attempts": int(failed_delivery_attempts),
                    "alternative_available": int(bool(alternative_available)),
                }
            ]
        )
        proba = model.predict_proba(features)[0]
        score = float(proba[1])
        return max(0.0, min(1.0, score))
