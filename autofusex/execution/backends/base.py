"""Adapter boundary. Only execution-specific operations cross this interface."""
from typing import Protocol


class UnsupportedBackend(RuntimeError):
    pass


class Backend(Protocol):
    name: str

    def check(self, bundle, evaluation): ...
    def prepare(self, bundle): ...
    def inputs(self, bundle, index): ...
    def invoke(self, prepared, inputs): ...
    def synchronize(self): ...
    def compare(self, output, expected): ...

    # Optional split-stage hooks. Backends must explicitly advertise
    # transferable_compilation before the scheduler will use these.
    def export_compiled(self, prepared, directory): ...
    def load_compiled(self, artifact, directory): ...

    # ``artifact`` is backend-owned metadata.  The scheduler must treat it as
    # opaque: AscendC, Triton and TorchAir do not share a file format or a
    # callable loader.
    def compiled_artifact_kind(self) -> str: ...

# Optional, capability-proven hooks (absence means unknown, never zero):
# compile_duration_ns() -> int | None: isolated completed compile work only.
# measure_kernel(prepared, inputs, evaluation) -> int: device profiler mean ns;
# adapter must hold an exclusive device lease and synchronize profiler collection.
# TorchAdapter deliberately implements neither until backend evidence is available.


from dataclasses import dataclass


@dataclass(frozen=True)
class Capabilities:
    independent_compile: bool = False
    transferable_compilation: bool = False
    persistent_runtime: bool = True
    ordered_shapes: bool = True
    host_output_transfer: bool = True
    profiler: bool = False
