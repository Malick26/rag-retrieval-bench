"""Save and load retrieval runs (ranked results + timing) as JSON files in runs/."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

RUNS_DIR = Path("runs")


@dataclass
class Retrieval:
    name: str
    params: dict
    run: dict[str, dict[str, float]]  # {query_id: {doc_id: score}}
    latencies_ms: list[float] = field(default_factory=list)
    index_seconds: float = 0.0

    def latency_summary(self) -> dict[str, float]:
        if not self.latencies_ms:
            return {}
        values = np.array(self.latencies_ms)
        return {
            "p50_ms": round(float(np.percentile(values, 50)), 2),
            "p95_ms": round(float(np.percentile(values, 95)), 2),
        }


def save_run(retrieval: Retrieval, runs_dir: Path = RUNS_DIR) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{retrieval.name}.json"
    path.write_text(json.dumps(asdict(retrieval)), encoding="utf-8")
    return path


def load_run(name: str, runs_dir: Path = RUNS_DIR) -> Retrieval:
    data = json.loads((runs_dir / f"{name}.json").read_text(encoding="utf-8"))
    return Retrieval(**data)
