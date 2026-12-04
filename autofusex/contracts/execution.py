"""Backend execution settings, evaluation policy and lightweight results."""
from dataclasses import dataclass
import re
from pathlib import Path


@dataclass(frozen=True)
class ExecutionConfig:
    backend: str
    device: str
    compile_threads: int = 4
    scheduling: str = "combined"
    static_only: bool = False
    batch_id: str = ""
    save_results: bool = True
    dump: bool = False
    dump_group: str = ""
    result_database: str = ""
    no_upload: bool = False

    def __post_init__(self):
        if type(self.no_upload) is not bool:
            raise ValueError("no_upload must be boolean")
        if not isinstance(self.result_database, str) or len(self.result_database) > 256:
            raise ValueError("result database must be a path of at most 256 characters")
        if self.result_database and not Path(self.result_database).is_absolute():
            raise ValueError("result database must be absolute")
        if self.dump_group and not re.fullmatch(r"[0-9a-f-]{36}-[0-9]{8}-[0-9]{6}", self.dump_group):
            raise ValueError("invalid dump batch directory")
        if type(self.dump) is not bool:
            raise ValueError("dump must be boolean")
        if type(self.save_results) is not bool:
            raise ValueError("save_results must be boolean")
        if self.compile_threads < 1 or self.scheduling not in {"combined", "staged"}:
            raise ValueError("positive compile budget required; split execution is not validated")


@dataclass(frozen=True)
class EvaluationConfig:
    correctness: bool = True
    performance: bool = False
    warmup_steps: int = 3
    measured_steps: int = 10

    def __post_init__(self):
        if self.warmup_steps < 0 or self.measured_steps < 1:
            raise ValueError("invalid measurement budget")


@dataclass(frozen=True)
class ShapeResult:
    backend: str
    shape_index: int
    correctness: str
    performance: str = "not_requested"
    duration_ns: int = None
    error_summary: str = ""

    def __post_init__(self):
        statuses = {"pass", "fail", "error", "unsupported", "not_requested"}
        if self.correctness not in statuses or self.performance not in statuses:
            raise ValueError("invalid result status")
        if self.shape_index < 0 or (self.duration_ns is not None and self.duration_ns < 0):
            raise ValueError("negative metric/index")
        if len(self.error_summary) > 500:
            raise ValueError("long logs do not belong in lightweight results")
