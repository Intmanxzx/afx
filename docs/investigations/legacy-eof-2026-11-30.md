# Legacy EOFError: native loop code generation crash

Reproduced on npussh mlir on 2026-11-30 with seed
E0SQR0WLFHGE5JG59LC7MTXPQCM, backend af-legacy, device npu:0.
Existing managed tasks were preserved. NPU admission for both replay runs used
the installation's shared scheduler; the direct run held a verify reservation.

## Case

float32 input [1, 23396, 1], log1p followed by var_mean over dimensions [0, 1],
correction=0, keepdim=False; two float32 outputs [1]. CPU reference succeeded.

## Evidence

1. Installed AFX 0.10.0 staged replay reproduced EOFError in first_call_combined
   after approximately 6.38 seconds of stage dispatch. It returned no shape
   results. Attempt: efb3c2d2-cfcd-4773-a592-70987bed3b76.
2. A direct combined replay with PYTHONFAULTHANDLER=1 exited with returncode -11
   (SIGSEGV), with a Fatal Python error: Segmentation fault report. The current
   thread was executing generated AscGraph code line 215 via
   torch_npu/_inductor/ascendc/codegen/_asc_codegen.py:304.
3. Running the exported asc_graph.py alone under GDB reproduced SIGSEGV:

       #0 af::Expression::operator==(af::Expression const&) const
          libaihac_symbolizer_af.so
       #1 codegen::Loop::GenerateLoop(...)
          libaihac_codegen.so
       #2 codegen::Loop::GenerateBody(...)
       #3 codegen::Loop::GenerateLoop(...)
       ...
       #13 codegen::Codegen::GenerateKernel(...)
       #14 codegen::Codegen::GenerateForInductor(...)
       #15 pyautofuse.so

   Generated line 214 calls fuser.schedule; line 215 calls fuser.codegen.
   GDB stopped in host code generation, without executing an NPU kernel.

This establishes a native crash in the legacy loop code generation path. EOFError
is the supervisor observing the closed worker socket. It does not identify the
invalid Expression or prove the underlying defect is identical to an MLIR error.
Neither NPU execution nor numerical correctness passed for this legacy attempt.

## Environment and artifacts

Libraries loaded from /home/developer/Ascend/cann-9.3.0/lib64 and
/home/developer/Ascend/cann-9.3.0/python/site-packages/autofuse/pyautofuse.so.
Reported versions: torch 2.10.0+cpu, torch_npu 2.10.0.post7.dev20261015,
CANN metadata 9.2.0 (directory name is cann-9.3.0).
pyautofuse SHA256: 3d8e8341e89e3e50bedeb5f17e2e5cb21f9e51c1872803bb35abfa364fa54414.

Remote evidence directory: /home/developer/afx-eof-repro-20261130.
- results.sqlite: staged replay result and timeline.
- probe.py / probe.log: shared reservation and direct process exit code.
- legacy-direct.log: Python crash stack.
- asc_graph.py: standalone reproducer, run with the project environment loaded.
- gdb.log: native backtrace.

Local copies of the crash logs and AscGraph are in
artifacts/investigations/legacy-eof-20261130 (untracked diagnostic artifacts).
