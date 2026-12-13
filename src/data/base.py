from abc import ABC, abstractmethod
import json
from pathlib import Path


class Adapter(ABC):
    @abstractmethod
    def records(self, profile):
        """Return a list of paired records for locally authorized processing."""


class LicensedExport(Adapter):
    """Only accepts data converted locally with audited VAD and feature conventions."""
    def records(self, profile):
        path = Path("data/private") / self.name / (profile + ".json")
        d = json.loads(path.read_text())
        if not all(d.get(k) for k in ("license_review", "alignment_review", "label_review")):
            raise ValueError("Missing local license, timing or label compatibility review")
        return d["records"]
