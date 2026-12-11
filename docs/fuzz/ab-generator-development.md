# A/B generator development status

Development branch: codex/nnsmith-parameter-generators (AFX and nnsmith).

## Current local verification (2026-12-05)

Final generator snapshot: AFX f7ea3c2 with nnsmith 74f4b37, PyTorch 2.9.1
on arm64 CPU. A and B each exercised all 975 approved targets. The full
Inductor run used fullgraph with dynamic-output capture off. Eager and
Inductor campaigns use distinct, recorded seeds; compare counts within each
campaign, not individual eager and compiled columns as if inputs matched.

| Per-target run | Passed | Failed | Nonfinite | Unavailable |
| --- | ---: | ---: | ---: | ---: |
| A CPU eager | 960 | 0 | 3 | 12 |
| B CPU eager | 958 | 0 | 5 | 12 |
| A CPU Inductor | 762 | 196 | 5 | 12 |
| B CPU Inductor | 715 | 243 | 5 | 12 |

Of the compiled failures, A had 185 execution and 11 comparison failures;
B had 227 and 16. Seed-only cross-process replay matched for all 1,926
executable eager cases. Untargeted five-node-budget fuzz exercised another
512 seeds: 481 passed, 9 nonfinite, 22 unavailable, zero other failures.
The AFX regression selection passed 2,648 tests. See the local
work/ab-validation/coverage-f7ea3c2/operators.html for per-overload records
and final-audit-f7ea3c2/summary.json under the same validation directory.
This is a completed CPU audit, **not** a backend support claim for 975 ops.
NPU, TorchAir and ASCIR execution were not validated. No data was uploaded.

### Prior observations

At AFX eeeb62b / nnsmith 74f4b37, the canonical seed replay entry point
was exercised locally on PyTorch 2.9.1 arm64 CPU. Catalog 2 contains 975
approved ATen overloads and catalog 1 retains the 368 legacy entries.
Both use operators.json for ATen identity, display_name and category.

| Canonical CPU eager replay | Passed | Nonfinite | Unavailable locally | Other failures |
| --- | ---: | ---: | ---: | ---: |
| A, static | 960 | 3 | 12 | 0 |
| B, two same-graph shape samples | 958 | 5 | 12 | 0 |

One seed per target and mode: dim_min=2, dim_max=8, max_elem_per_tensor=512,
max_nodes=3, dtype_mode=all, value_dist_mode=uniform. This is not a Cartesian
sweep or a claim of backend support. Two fresh interpreters replayed these
same 1,950 seeds in opposite orders with different Python hash seeds. The
1,926 executable cases matched across processes on graph, input, output,
alias and post-call state digests (8 were nonfinite, not passes). The other
24 reported local runtime gaps in both processes. For all 1,926 executable
cases, the actual graph contained the requested overload, with display name
and category matching the catalog. Evidence is in the canonical-eager-eeeb62b
and cross-process-eeeb62b directories under work/ab-validation.

In each mode, 958 of these seeds have an exact OpOverload call in the
materialized FX graph. Five use frontend adapters: the four mutable list
sorts use list.sort (boxed Python lists would lose the update), and
einsum.sublist uses the variadic torch.einsum frontend. In a separate run,
FX and the exact JIT overload agreed on the returned values including the
updated sorted lists, for 12 seeds per target per mode (120 cases). This
distinction matters when assessing coverage after Inductor lowering.

Unavailable is per seed, not necessarily per operator. A follow-up ran
16 alternate single-node seeds per non-passing target/mode with dtype_mode
still set to all. For the two affected _add_relu target/mode combinations,
seven seeds each passed and nine each reported unavailable. All 128 seeds
for the eight originally nonfinite target/mode combinations passed. The
original nonfinite and unavailable observations remain unchanged.

A separate untargeted CPU eager fuzz run (128 seeds per mode, up to five
sampled nodes) yielded A: 119 passed / 9 unavailable; B: 122 passed /
5 nonfinite / 1 unavailable. None failed graph construction or replay.
Only 5 A cases and 13 B cases reused an intermediate as input: these
counts do not imply that all 256 graphs tested producer-consumer fusion.
The local records are under work/ab-validation/fuzz-eeeb62b.

The full A/B tests at 3966ca9 had 2,137 passes. An earlier independent CPU
probe found low-precision fused-SGD momentum outputs inconsistent with the
formula; this suite result does not resolve that backend discrepancy. None
of these eager runs validate Inductor or ASCIR. Nothing was uploaded.

## Contract

- E/F encoding and generation remain frozen. Do not add fields to legacy
  SamplingConfig or change its asdict representation.
- New static/dynamic protocols use A/B respectively. The frozen default profile
  emits A/B followed by 26 uppercase Base36 digits (27 characters total). Any
  non-default profile uses the self-contained A0/B0 extension, with the older
  A-/B- and A1-/B1-
  are compatibility aliases for the earlier spelling of the same protocol;
  they are accepted on input but never emitted for newly created seeds. Both
  spellings identify the same random streams and case IDs. The payload carries
  the protocol version, so a future protocol revision does not need to be
  encoded by changing the A/B prefix.
- All configuration is embedded, including custom distribution parameters.
  No database, profile lookup, configuration hash lookup or saved graph is
  required to decode the seed.
- The payload is bounded to 64 KiB, including explicit full-catalog selections
  and distribution policies. Compact encoding can be finalized before
  public release; this development format is not a released replay contract.
- Per-node/parameter RNG streams use SHA256 rather than Python hash or global
  RNG state. Family rules supply legal domains; policies supply probabilities.
- Generation must use deterministic attempt budgets, not choose a different
  graph on a wall-clock timeout. Timeout may abort a run but not change its graph.

## Implemented foundation

- Isolated v3 package with a self-contained A/B seed codec.
- Uniform, categorical-weighted and boundary-weighted policies.
- Axis, axes, keepdim, positive split-size/step and explicit-domain sampling.
- Lazy real ATen schema reader; unknown semantics require family rules.
- Tests for replay, custom policy identity, independent RNG streams, invalid
  payloads and unchanged E/F identity.

## Historical foundation checklist (not current status)

- Public CLI/ledger/CaseSpec routing for A/B. Legacy Seed intentionally rejects
  A/B until the new generator is executable end to end.
- Family constraints, symbolic solver integration and materializers for the
  approved 975-op catalog; registration is not proof of executable support.
- Typed list/scalar and mutation graph integration with nnsmith stateful code.
- Dynamic shape variants, dtype signature validation and CPU/Inductor tests.
- Full old-case fingerprint regression and device validation.

No production defaults or installed nnsmith dependencies are changed by this
foundation. Do not merge or publish as complete 975-op support.

## Current experimental entry point

Use the feature branch and the matching nnsmith source tree. The stateful
module and composition changes are included in the released 0.1.2.post2 wheel:

    afx fuzz seed --random-seed 7 --targets aten.relu.default
    afx fuzz inspect <A/B-or-extension-seed>
    afx fuzz replay <A/B-or-extension-seed> --compile inductor

Alternatively, in a disposable environment with the runtime dependencies
already installed, build both feature-branch wheels locally. Run the wheels
outside the source checkouts, without PYTHONPATH pointing back to them:

    python -m pip wheel --no-index --no-deps --no-build-isolation -w ./wheels /path/to/afx /path/to/nnsmith
    python -m pip install --no-index --no-deps ./wheels/autofusex-*.whl ./wheels/nnsmith_autofusex-*.whl

Use a fresh wheel directory. The second wheel is the matching
nnsmith-autofusex 0.1.2.post2 fork, the same release pinned by the execution
extra. The local wheel smoke test verified both loaded package paths, both
catalog sizes, and CPU replay of an A and a B seed for aten.add.Tensor; it
did not validate a published package or NPU.

Seed creation accepts --dynamic, --sampling JSON and --distributions JSON.
Replay uses only the supplied seed, imports no upload/client workflow and
reports local CPU results. Existing E/F commands remain unchanged. These are
experimental generation semantics, not a frozen public protocol release.

The foundational status above is historical. Current additions include typed
multi-node composition, empty lists, observer effects, quantization recipes,
CPU RNG isolation, sparse indices, and bounded same-graph dynamic variants.
The standalone local_fuzz module accepts --dynamic and --seed; dynamic runs
reuse one compiled instance across their shape samples.

### Release gates recorded at the foundation stage (historical)

- CaseSpec/ledger/service/UI integration and dependency packaging remain open.
- Most family recipes still cap dimensions for smoke tests and constrain
  dtype/value choices; encoded SamplingConfig fields do not yet all drive
  their advertised sampling semantics. This is a correctness gate, not merely
  a coverage enhancement. Full seed-factor parity must be implemented.
- Dynamic variants currently scale dense input axes together and reject
  unsupported alias/sparse/quantized constraints; general symbolic graph
  construction and operation-specific dynamic constraints remain open.
- einsum.sublist cannot currently be called through the local OpOverload
  Python binding with its variadic arguments; no equivalent-overload substitution
  is counted as testing that exact target.
- CPU kernel absence is not ASCIR validation. Per-op smoke successes do not
  prove full dtype/parameter, cross-process, compiler, or connected-graph coverage.
- Audit tools retain failed seeds. Do not silently filter out failures when
  reporting catalog-wide coverage.

### Shared dimension sampling progress (2026-12-04)

Elementwise, reduction, index, sort, observer, quantized empty allocation and
factory recipes now use the same bounded dimension sampler. Uniform,
truncated half-normal and truncated log-normal dimension distributions are
conditioned on per-tensor element budgets. Arange length uses a rank-one
sample rather than a hidden 1..8 range. Other families still need migration;
this does not close dtype/value/distribution or symbolic-generation gates.

Both local_audit and local_fuzz accept --sampling JSON overrides; the actual
configuration is embedded in every generated seed. Test-sized budgets must be
requested explicitly, not implemented as hidden clamps in family recipes.
The audit exits nonzero for missing families as well as failed execution.

Local evidence is stored under work/ab-validation (not uploaded):
- shared-shape-audit.json: 975 targets, two seeds each; 963 passed, 11 failed,
  one missing family, CPU eager only.
- factory-shape-tests.log: 61 tests passed, including dimension distributions,
  graph RNG isolation and seed reconstruction.
- factory-shape-fuzz.jsonl: 50 variable-shape graphs passed Dynamo eager;
  none connected by output reuse, so this run is not connectivity evidence.

Further sampling migration: normalization, quantization, optimizer and advanced
index recipes now use the shared sampler as well. Tests compare actual primary
input dimensions with the seed-derived sample (rather than assuming every short
random sequence must exceed its minimum). Channel/state dimensions remain tied
to the sampled main tensor. Local norm-quant-shapes.log records 129 passing
checks; norm-shape-audit.json records five seeds for every implemented target:
963 passed, 11 failed, one missing family, unchanged target-level statuses.
Factory connectivity run factory-connected-fuzz.jsonl passed 50 graphs,
including 21 with reused outputs (Dynamo eager, not Inductor/ASCIR proof).

Sparse COO shape sampling now uses the shared sampler. Its nnz policy is encoded
in the seed, supports zero entries, and bounds both logical shape and physical
2-by-nnz index allocation. Integer range domains remain lazy (including trillion-
entry domains in the policy regression). Tests exercise empty and 200-entry COO
with exact reconstruction and eager execution. sparse-sampling.log: 25 passed.
all-ab-after-shape.log: 742 experimental A/B tests passed on CPU. This is not
whole-repository, legacy E/F, NPU, or complete compiler validation. Shared sampler
rank selection additionally accounts for dimension-alignment minima before
choosing a feasible rank, avoiding randomly selecting impossible aligned ranks.

Non-expanding view/reshape/transpose recipes now sample full configured bounds
and feasible ranks. Squeeze no longer forces a singleton input dimension when
excluded by dim_min: a valid no-op squeeze is retained. Expanding view recipes
(repeat, diagonal embedding, unfolding, etc.) still require joint output-budget
constraints before removing their caps. view-shape-tests.log: 751 A/B tests
passed. view-shape-inductor.jsonl: 20 local CPU Inductor graphs passed, ten
with reused inputs, on transpose/permute/reshape/squeeze/relu with fixed size 17.
These are not general dynamic shape, catalog-wide compiler or ASCIR evidence.

Repeat/tile, repeat_interleave, expand variants and unfold variants now use
full configured input dimensions with joint output-element budgets. Repeat
factors use the remaining budget; unfolding derives its minimum legal stride
from window size and maximum window count. Policies for repeat_factor,
expand_factor, window_size and window_step are seed-configurable. Tight-budget
boundary-policy tests exercise the case where inputs consume the entire budget.
expansion-all-tests.log: 765 A/B tests passed. expansion-inductor.jsonl:
20/20 CPU Inductor graphs passed (no connected output reuse in that random run).
Diagonal embedding/flattening and complex-view constraints remain unmigrated.

Diagonal recipes now solve output budgets before allocating: diagflat bounds
prod(input) by sqrt(budget)-abs(offset); diag_embed bounds the batch prefix and
last dimension jointly. Offset candidates are conditioned on feasibility.
Tests include size 17 with exactly 289 output elements and larger random ranges.
diagonal-tests.log: 769 A/B tests passed. Meshgrid, cartesian_prod,
broadcast_tensors and atleast_* now sample full configured ranges as well;
cartesian_prod reserves space for both coordinates. list-view-tests.log:
123 shape tests passed after that additional migration. Complex views remain
subject to separate structural constraints; no complete release claim.

All view-family input shapes now use shared bounded sampling, including the
remaining shape-preserving fallbacks. Complex-to-real reserves twice the input
element count for its output. Real-to-complex requires size 2 to be inside the
seed's input dimension range and samples a prefix with half the element budget;
it fails explicitly rather than overwriting excluded dimensions. This is shape
correctness, not a claim of complete dtype sampling (complex dtype selection
still needs the shared dtype-domain implementation).
complex-view-tests.log: 778 A/B tests passed. all-view-audit.json: five seeds
per implemented target, 963 passed/11 failed/one missing family, identical
per-target statuses to norm-shape-audit.json; no NPU execution.

Concat/stack and split families now use full-range bounded shape sampling.
Concat counts are conditioned on feasible output budgets; block_diag reserves
quadratic list-count expansion, while cat samples each concatenated extent from
the remaining output capacity, retaining unequal lengths. Stack insertion axes
are not used to index pre-insertion input dimensions. Split uses feasible ranks
and range-based chunk domains. structural-all.log: 790 A/B tests passed.
structural-audit.json: 963 targets passed, 11 failed, one missing, five seeds per
implemented target with explicit local size 2..32/budget 32768. Matrix-family
joint dimensions still require migration; these are not release-completion gates.

Structural matrix recipes now use joint_dimensions: shared named axes are
sampled under all input, weight, and output product constraints. Sampling order
is seeded; unassigned axes reserve minima, and integer binary search handles
repeated names without floating-point root errors. This covers mm/bmm/addmm,
linear/bilinear, vector/outer products, prelu and the current einsum recipe.
It removes hidden size-8 caps but does not expand matmul rank semantics or
replace the remaining special-matrix recipes. matrix-joint-tests.log: 807 A/B
tests passed. matrix-joint-inductor.jsonl: 20 CPU Inductor graphs passed,
one with output reuse; not full matrix dtype, dynamic, or NPU proof.

Matmul now has eight seed-selected layout recipes: vector dot, vector-matrix,
matrix-vector, matrix-matrix, matched batches, either side without batch axes,
and two-axis cross-broadcasting. Joint constraints cover all concrete input and
output axes. Layouts requiring explicit singleton axes are only eligible when
dim_min is 1. matmul_layout policies condition on the feasible layout list;
forced categorical tests exercise every layout and exact replay. This is not
arbitrary-rank matmul coverage. matmul-all-tests.log: 815 A/B tests passed.
matmul-layout-inductor.jsonl: 30/30 CPU Inductor graphs passed, one connected.

Special matrix recipes now sample independent shared m/k/n and batch extents
rather than fixing a minimum square and batch=2. joint_dimensions supports
per-symbol alignment with integer-domain binary search. Scaled/grouped recipes
retain conservative 16-aligned matrix axes; ordinary dtype overloads no longer
inherit that unrelated alignment restriction. Alignment relaxation for all
backend-supported layouts is not proven. special-matrix-tests.log: 168 shape
tests passed, including actual scaled/grouped CPU execution and reconstruction.
aligned-all-tests.log: 818 A/B tests passed. aligned-matrix-audit.json: 963 targets
passed, 11 failed and one missing family over five seeds per implemented target.
Ordinary dtype overloads still cannot be executed on this CPU runtime.

Introduced a shared dtype-domain selector with seed-contained dtype policies,
explicit mode intersection and explicit empty-domain errors. Structural concat
and split now sample real, complex, integer and bool inputs in all mode; matrix
recipes sample real/complex domains, with prelu/activation constrained to real.
Integer matrix signatures still need per-overload domain work: this is not full
all-dtype support. Dtype-aware input construction uses randint for integers/bool
and randn for floating/complex; value_dist_mode remains a separate open gate.
dtype-domain-tests.log: 16 tests passed including forced execution/replay of all
12 cat dtypes. dtype-integration.log: 818 pre-existing A/B tests passed.
dtype-audit.json: 963 passed/11 failed/one missing across five per-target seeds.

Ordinary structural matrix domains now include uint8/int8/int16/int32/int64.
Integral inputs select integral alpha/beta, not fractional floating scalars.
Forced dtype tests execute 16 matrix targets across all 11 declared real,
complex and integer dtypes on CPU, plus cat and mode-domain checks:
matrix-all-dtype-tests.log records 192 passed. integer-all-tests.log records
1010 A/B tests passed. integer-matrix-audit.json remains 963 passed/11 failed/
one missing at five seeds each. These do not establish bool matrix semantics,
all parameter combinations, or non-CPU/compiler support for every dtype.

Value-profile implementation now drives structural/matrix and view inputs,
with linear/bilinear weights using explicit weight roles. Profiles are uniform
[3,7), signed log-scale 1e-4..1e4, LLM normal plus outliers (small normal weights),
and recommendation uniform activations/scaled normal weights. Other families
still need migration. view-values-all.log: 1044 tests passed before four extra
profile checks; view-value-profile.log: 42 passed. Dtype support tests use
uniform inputs so overflow stress is not conflated with dtype capability.

local_fuzz now returns nonzero and a separate nonfinite status when input,
eager or compiled output has NaN/Inf, even if replay matches. Replay success is
recorded separately. This does not establish which nonfinite results are valid
operator semantics. wide-values-fuzz.jsonl: fp16 log-scale matrix/view stress,
30 cases: 8 finite passes, 22 nonfinite, zero replay/execution failures, eight
connected. This is intentionally not reported as 30 numerical passes.

Reduction and index recipes now use value_dist_mode for arithmetic tensors;
indices and masks retain bounded structural generators. Embedding weight input
uses the explicit weight role. Direct profile tests reconstruct expected input
values from private seed streams for sum/gather/embedding across all four modes.
One-hot classes are sampled from the output-budget-compatible domain, with the
input shape conditioned on class count; the hidden 2..8 class range is removed.
reduce-index-values.log: 1048 A/B tests passed before the one-hot change.
reduce-index-profile-tests.log: 218 targeted tests passed after that change.

Per-op audit now separates nonfinite cases from passes, recording input/output
finiteness and replay_verified. Sparse finite validation inspects stored values;
float8 validation converts to fp32 because CPU isfinite lacks a float8 kernel.
Validation-tool errors carry finite_validation phase rather than execution.
finite-classified-audit.json: 955 finite-pass targets, eight nonfinite targets,
11 execution failures and one missing family, five seeds per implemented target.
The previous 963 successes meant execution/replay, not universal numeric validity.
Nonfinite targets include scalar log/zeta and wide-value matrix recipes; causes
must be interpreted per operator, not automatically blamed on a compiler.

Factory external inputs and advanced-index data now use the configured value
profile; embedding_bag uses weight-role sampling. Graph rand/randn nodes retain
their native random semantics. Norm forward inputs and explicit backward gradient
inputs also use profiles, while statistical state initialization retains legal
mean/variance values. factory-index-values-all.log: 1064 tests passed before
norm migration; factory-index-profile.log: 70 profile/RNG tests passed. Tests
of dropout replay use the seed execution envelope rather than bare FX calls.
norm-value-tests.log: 174 norm/shape checks passed after norm migration.

Optimizer values now honor profiles: self parameters use weight-role sampling,
grads/momentum use signed data profiles, second moments and Adagrad sums are
nonnegative, and AMSGrad maxima dominate current second moments. Profile tests
verify actual parameter draws and state inequalities across all four modes.
Observer/quantization source floats and sparse COO stored values also now honor
value_dist_mode. Quantization scale/zero-point and index structure remain governed
by semantic parameter domains, not generic data profiles. state-values-all.log:
1084 A/B tests passed; optimizer-profiles.log: 69 value-profile tests passed.

Sort-family arithmetic inputs now use the requested data profile rather than
fixed integers 0..4. A seed-configurable ties generator selects none/pairs/constant,
so duplicate-value coverage is retained explicitly without hiding the data
profile. Tests force every tie mode across all four value profiles and compare
actual generated inputs to expected draws. sort-profile-all.log: 1096 A/B tests
passed. sort-profile-audit.json: 955 finite-pass targets, eight nonfinite,
11 failed, one missing. sort-profile-inductor.jsonl: 30 finite CPU Inductor
passes, two connected, no replay/compile failures in this narrow sort workload.

Elementwise recipes with unrestricted real-valued arithmetic domains now use
the configured input profile, including add/sub/mul, common activations,
comparisons and their foreach forms. Domain-restricted special functions,
probability parameters, masks and integer exponent operands still use explicit
rules and need further profile/constraint integration. Tests verify add/relu/
sigmoid data against expected seed draws. pointwise-profile-all.log: 1108 tests
passed. pointwise-profile-audit.json: 955 finite passes, eight nonfinite targets,
11 failed, one missing. pointwise-llm-inductor.jsonl: 40 finite CPU Inductor
passes on LLM-profile arithmetic/activation graphs, one connected.

View-family dtype selection now honors shared mode intersections: generic
structural views use real/complex/integer/bool domains; view_as_real requires
complex and no longer silently overrides mixed/float-only requests. Complex
component precision is tested for complex64 and complex128. Dtype reinterpretation
still uses the existing equal-width float recipe and needs expanded size/stride
constraints. view-dtype-all.log: 1180 A/B tests passed before three extra complex
mode tests; view-dtype-domain.log: 267 dtype tests passed. view-dtype-audit.json:
955 finite targets, eight nonfinite, 11 failed, one missing, unchanged statuses.

Sort/search/unique dtype domains now distinguish quantile (fp32/fp64), ordered
real/integer/bool operations, searchsorted without bool, isin's currently modeled
fp32/fp64/integer domain, and nonzero's complex support. Forced per-dtype CPU
execution/replay tests cover six representative targets; isin half/bfloat16 and
complex domains remain excluded pending semantic/backend review, not claimed
complete. sort-dtype-all.log: 1233 tests passed. Nonzero/argwhere now reserve
rank times input size for coordinate outputs; coordinate-budget-tests.log:
172 passed after that change. sort-dtype-audit.json: 955 finite targets,
eight nonfinite, 11 failed, one missing at five seeds per implemented target.

Reduction domains now include integer/bool/complex where modeled (sum/prod,
scans and truth reductions), complex mean/variance, and real/integer/bool ordered
reductions. Forced tests cover ten targets and verify integer accumulation
promotion to int64. Other reduction domains remain incomplete. reduce-dtype-tests
records 419 dtype tests passed; reduce-dtype-all.log: 1338 A/B tests passed.
reduce-dtype-audit.json: 952 finite targets, 11 nonfinite, 11 failed, one missing.
The additional nonfinite targets are foreach_norm.Scalar and var_mean default/dim
under expanded low-precision dtype sampling with wide log-scale values. They
remain visible numerical-stress outcomes rather than silently excluding dtypes.

Non-reducing index/movement recipes now sample real/complex/integer/bool data
independently of integral index tensors. Forced tests cover ten targets across
12 dtypes. Embedding index count now samples from an independent budget-bounded
domain; output rows are no longer accidentally tied to a random input axis.
index-dtype-tests.log: 539 dtype tests passed. index-dtype-all.log: 1459 A/B
tests passed. index-dtype-audit.json: 951 finite targets, 12 nonfinite,
11 failed and one missing over five seeds per implemented target.

Index patterns are now seed-policy factors: unique, repeated draws, or constant
indices for gather/read and additive index/scatter reductions. Overwrite writes
retain unique indices. Index count uses the parameter generator. Tests force
all patterns, check bounds and replay, and independently verify constant-index
scatter_add against a summed reference. index-pattern-all.log: 1468 tests passed;
index-pattern-inductor.jsonl: 30 finite CPU Inductor passes, four connected.
This does not establish deterministic floating reduction order on NPU/CUDA.

Multi-axis generators now expose seed-carried axes_sign and axes_order policies
(positive/negative/mixed, sorted/shuffled) in addition to count selection.
Normalized dimensions remain unique. sum_to_size shape construction normalizes
negative axes before applying singleton extents. Tests cover all sign/order
combinations and real reduce/flip execution. axes-pattern-all.log: 1478 tests
passed; axes-pattern-audit.json: 951 finite, 12 nonfinite, 11 failed, one missing.

Dynamic B candidates now include leading-batch and individual-axis scaling,
keep singleton broadcast axes fixed and avoid changing vector weights in those
strategies. Same graph/attributes and deterministic bounded validation remain;
this is still not general symbolic/alias-aware shape solving. Accepted candidate
outputs are checked against element budgets after eager execution (preallocation
proof remains open). dynamic-axis-tests.log: six dynamic/reconstruction tests
passed including LayerNorm with fixed normalized axis/weights and three shapes.
dynamic-norm-inductor.jsonl: 14 finite passes, one numeric mismatch over 15 graphs;
LayerNorm returned statistic [2] differed by 4.3869e-5, beyond default tolerance.
Failure retained, no tolerance relaxation or device-validation claim.

Dynamic candidate validation and local_fuzz eager reference now use a per-node
FX interpreter element-budget guard. This catches oversized intermediates even
when the final reduction is small, including nested container results. It is
postallocation validation, not OOM prevention or a replacement for symbolic
budget constraints. intermediate-budget-tests.log: eight dynamic/budget tests
passed; budget-cli-tests.log: seven passed. intermediate-budget-fuzz.jsonl:
40 finite passes on repeat/sum/relu with per-node validation, local eager only.

FakeTensor preflight now checks inferred intermediate sizes without real tensor
storage allocation. A billion-repeat regression is rejected before execution.
Unsupported fake kernels/data-dependent output extents are reported unavailable,
not safe. Local fuzz records per-sample preflight status; dynamic candidates
require a successful preflight before real execution. This can reject previously
accepted data-dependent dynamic candidates and remains an incomplete path, not
a replacement for dedicated constraints. preflight-cli-tests.log: nine passed;
preflight-dynamic-tests.log: six passed. preflight-fuzz.jsonl: ten finite eager
passes on repeat/sum/relu. Initial recipe construction still executes eagerly
before this graph-level preflight and needs further preallocation protection.

Generation preflight status is now serialized as non-executable node metadata;
nnsmith materialization validates this optional metadata without treating it as
schema arguments. Full A/B regression after metadata integration: 1487 passed
(preflight-metadata-all.log); stateful nnsmith regression: 15 passed.
Registry-based full audit exposed four additional fake-only gaps: foreach
addcdiv/addcmul Tensor scalar storage, tensor_split tensor indices storage, and
slice_inverse fake alias-cache assertion. They now carry explicit unavailable
reasons, with real execution regression (meta-gap-regression.log: 12 passed).
preflight-metadata-audit.json uses TWO seeds per target: 960 finite targets,
three nonfinite, 11 failed, one missing. Counts are not comparable to five-seed
runs as evidence of improved coverage. Per-node metadata occurrences: 1306
checked, 92 unavailable, 534 not_recorded (including scalar/helper nodes).

Local fuzz failures now record generation/reconstruction/materialization,
budget preflight, eager/replay execution, compile execution or comparison phase,
and dynamic sample index. CLI regression: six passed. Replayed the retained
LayerNorm compiler mismatch using only its B seed: dynamic-norm-replay.jsonl
reproduces compiled_comparison failure on sample 0 with the same 4.3869e-5
absolute difference at returned statistic [2]. This establishes local replay,
not an identified compiler bug or a tolerance-policy decision.

### CPU fused SGD reference limitation and exact replay audit

A standalone probe (no AFX/nnsmith imports) is retained locally in
`work/ab-validation/repro_fused_sgd_cpu.py`, with results in the adjacent JSON.
On Torch 2.9.1 arm64 CPU (4 threads), initialized constant parameters=1,
gradients=2 and momentum=3, momentum=.9 produce incorrect returned momentum
for fp16/bf16 at sizes 17,33,700. The independent expected value is 4.7.
The fp32/fp64 probes at sizes 7,17,33,700 matched the reference. This isolates
a low-precision CPU execution problem outside the graph generator; it does
not prove the underlying kernel cause or behavior on NPU. Repeated calls in
this particular standalone probe happened to agree, so replay equality alone
cannot establish mathematical correctness. Earlier generated tests also
observed replay mismatches. Low-precision coverage is retained, with failures
unresolved rather than silently coercing dtype or removing momentum outputs.

Both direct audit and local graph fuzz now require rtol=atol=0 for eager
seed replay; compiled-vs-eager comparison retains its separate tolerance.
A regression injects a 1e-6 replay drift that default assert_close would accept
and checks it is recorded as replay_comparison failure. NaNs remain separately
classified as nonfinite, not successful numerical validation.

### SGD state/parameter sampling

`nesterov` and `is_first_step` now use the seed-encoded categorical parameter
policy rather than fixed False. The family applies dependent-domain rules:
zero momentum removes the buffer list and disables both state-only options;
Nesterov with positive momentum enforces zero dampening. These are explicit
conditional domains, not independent boolean combinations. Nine tests exercise
all first-step/Nesterov/maximize combinations against an independent SGD
formula (fp32 to isolate the known low-precision CPU reference issue), exact
seed reconstruction/replay, and zero-momentum normalization. This changes the
experimental A/B recipe; its semantics are still not release-frozen.

### Low-precision matrix value profiles and whole-graph Meta gaps

Special matrix recipes now use the seed's value_dist_mode rather than a fixed
normal distribution. Eight tests validate scaled/grouped matrix inputs for all
four profiles and exact replay (including explicitly retained NaN overflow).
Value-profile plus budget tests: 114 passed. Whole-graph preflight now shares
the explicit known-Meta-gap table with per-op preflight, returning unavailable
rather than misclassifying grouped-mm's CPU-fp16/Meta mismatch as execution
failure. It is not a safety proof: dynamic generation still requires checked,
and eager intermediate budget checking remains active.

12 three-node log_scale scaled/grouped matrix fuzz cases: 0 finite passes,
12 nonfinite, 0 execution/replay failures, 1 connected graph. The wide-range
profile overflows low precision; these cases are not counted as numeric passes.
Results: work/ab-validation/matrix-profile-fuzz-fixed.jsonl.

### Variadic einsum.sublist modeling

The final missing family now has six seeded layouts: matrix contraction, batched
contraction, outer product, trace, transpose and reduction. Labels are seeded
integers in [0,52); trace uses a typed empty output sublist. nnsmith materializes
real TorchScript aten::einsum.sublist nodes and verifies the resolved schema,
with eager inference executing that exact JIT overload. FX uses the public
torch.einsum variadic sublist frontend because direct Python OpOverload calling
does not support its varargs; Dynamo can decompose this frontend normally.
This distinction is intentional and is not a claim of an undecomposed sublist
node surviving Inductor. Aliases conservatively retain operand storage aliases.

Six layout tests passed exact JIT-vs-FX, seed/JSON reconstruction and fullgraph
Dynamo-eager checks. Twelve CPU Inductor fuzz graphs passed (two connected),
report work/ab-validation/einsum-sublist-fuzz-fixed.jsonl. The registry now has
a family for all 975 targets; this is only modeling registration completeness,
not all-dtype, device, parameter or release validation completeness.

### Complete-family audit refresh and sublist safety

Sublist validation now rejects invalid labels, operand ranks, and duplicate
output labels. Runtime-inferred aliases distinguish views from fresh
contraction outputs instead of conservatively merging every operand storage.
Nine sublist tests passed; twelve B-seed dynamic CPU Inductor graphs passed
with distinct shape variants (zero connected graphs in this small sample).
Report: work/ab-validation/sublist-dynamic-fuzz.jsonl.

Three seeds per target with dim bounds [2,32], budget32768 across all975:
946 finite passes,18 nonfinite,11 failures,0 missing families. Report:
work/ab-validation/sublist-complete-audit.json. This is per-target aggregation
with exact eager replay, not a release-wide or NPU pass. The prior full test
run had1535 passes and2 failures: SGD CPU replay plus scaled-mm NaN comparison.
The latter shape-only regression now compares matching NaNs; audit retains
nonfinite status, so overflow is not relabeled a numerical pass.

### Topology distribution policies and replay CLI consistency

Node count, operator selection and connection decisions now consume seeded
`node_count`, `operator` and `connect` policies. Domains are respectively
1..max_nodes, canonical sorted target selection (catalog order when selecting
all), and [false,true]. Connection still requires compatible value types and
alias topology; true cannot force incompatible values together. The default
connect policy is uniform, replacing unconditional reuse of compatible values.
These experimental A/B semantics are not yet frozen. Tests force four nodes,
one target, and disabled/enabled connections across multiple seeds; invalid
weight-domain lengths fail rather than silently falling back.

The user-facing replay CLI now matches the audit's numeric status distinction:
nonfinite inputs or outputs return status nonfinite with exit1; matching NaNs
prove replay only, not numerical success. Eager replay uses zero tolerance;
compiled comparison retains its separate tolerance. Injected NaN and1e-6
eager drift regressions cover both cases.

### Membership relational inputs

isin no longer necessarily feeds the identical tensor as elements and
test_elements. The seed policy `membership` has canonical candidates
[all,none,mixed,sampled]. Structured patterns use exact 0/1 codes across
dtypes; sampled mode retains the value profile and draws independent test
elements for Tensor_Tensor. Scalar_Tensor's mixed mode means a collection
containing both matching and nonmatching entries, not a partially true scalar
result. assume_unique remains false because these recipes permit duplicates.
Nineteen tests cover all three overloads, inversion, seeded patterns, replay
and independent sampled profiles. Twenty CPU Inductor fuzz graphs passed
(no connected graphs in this focused sample):
work/ab-validation/membership-fuzz.jsonl.

### Searchsorted optional parameters and boundary queries

searchsorted now samples side via search_side=[default,left,right] with a
consistent right flag, sorter=[false,true], and search_queries=[sampled,existing].
The sorter branch preserves unsorted source order and supplies the permutation;
the existing query branch probes equality/tie boundaries. Tensor queries in the
sampled branch use independent value-profile draws. Forty-eight tests compare
Scalar/Tensor results with an independent count-of-less/less-equal oracle for
all side/sorter/index-width/query combinations, plus exact seed replay. Combined
with membership tests:67 passed. The first16 CPU Inductor graphs passed (one
connected); after adding query patterns, results are retained separately in
work/ab-validation/searchsorted-query-fuzz.jsonl.

### Legacy E/F source gate and actual compatibility regression

The first legacy run against the extended nnsmith checkout failed its source
pin: hashing all .py files included the three new opt-in modules. Excluding
exactly stateful.py, stateful_torch.py and einsum_sublist.py yields the original
053edee84dd8d5af1622620335373c6e272f33843c2568527ec21e1f24672794
core hash, without changing any original nnsmith source bytes. The E/F gate now
excludes only those explicit root-relative files; core modifications and unknown
new modules still fail. The original expected hash and solver version remain
unchanged. Two new tests exercise the exclusion boundary and real core hash.

Legacy current-contract, ATen dialect, materialized and short-seed suites:
412 passed, including four pre-existing golden workload fingerprints, E/F seed
roundtrips, persisted graph materialization and dynamic variants. No goldens
were repinned. Evidence: work/ab-validation/legacy-ef-regression-fixed.log.
This validates the tested legacy paths, not yet complete service/UI integration
for A/B nor NPU execution.

### Seed-only A/B case exchange foundation

New v3.case_spec.ABCaseSpec stores only an ABSeed. Its bounded JSON envelope
contains dialect/version/seed, rejects duplicate and unknown fields, and never
accepts executable serialized graphs. Decoding imports neither Torch nor
nnsmith. rebuild regenerates typed state/containers and shapes from the seed.
case_id hashes the canonical envelope and is a seed identity, not runtime
numerical proof. Derived describe() reads display_name/category from the sole
operator metadata source. `afx fuzz case SEED` emits this envelope without
generating or uploading anything. Legacy CaseSpec remains unchanged. This is
the exchange foundation only; service scheduling/UI transport integration is
still outstanding.

### Wider fresh-process replay and observer flags

Fresh-interpreter tests now hash graph structure, concrete input signatures,
raw tensor bytes and outputs across different PYTHONHASHSEED values, after
perturbing global Torch RNG. Beyond add/relu static/dynamic cases, coverage
includes reduction, gather, mutable Tensor-list sort, fused Adam, dropout,
rand, sublist einsum, searchsorted, isin and stateful fake-quant observer.
The initial11 tests passed; the observer extension is tested separately.
Raw-byte hashing uses uint8 views so bfloat16 does not depend on NumPy dtype
support. This is same-runtime CPU replay evidence, not cross-device proof.

observer_on and fake_quant_on are no longer fixed1: both use seeded boolean
policies. Four flag combinations check disabled fake quant returns the input
and disabled observation preserves running min/max. Importantly, enabled fake
quant may still recompute scale/zero_point when observation is disabled; tests
do not incorrectly assert those stay unchanged. Observer/value suites106 pass.

### Independent eager replay even when compiling

CLI compilation no longer replaces the reconstructed eager callable: every
shape sample first checks exact eager reconstruction, then separately compares
compiled output at numerical tolerance. shape_results includes independent
replay_verified and compiled_verified fields. A mocked matching compiler
result cannot conceal1e-6 eager drift (regression covered). CLI10 tests passed.

Latest full A/B suite:1639 passed,1 failed (log_normal fused SGD low-precision
CPU replay), report work/ab-validation/ab-full-latest.log. nnsmith stateful core
and Torch materializer suites:8+7 passed. Known SGD failure remains visible;
no xfail, dtype removal or tolerance relaxation was applied.

### Signed arange steps

arange.start_step's seed policy step_size now has the explicit nonzero domain
[-2,-1,-0.5,0.5,1,2]. End is derived as start+length*step, preserving the sampled
output length and element budget for descending as well as ascending sequences.
Eighteen tests cover every start/step combination against an independent Python
sequence and exact replay; with graph RNG tests23 pass. Eighteen CPU Inductor
fuzz graphs passed (no connected graphs because these are input-free range
factories): work/ab-validation/arange-signed-fuzz.jsonl. This expands the
experimental A/B parameter domain only; E/F generation remains unchanged.

### Typed scalar-list length policies

Scalar-list recipes now use list_length with domain0..5 rather than raw
randint(1,5). A declared scalar element_type is retained even for empty lists,
so JSON/JIT/FX reconstruction does not lose list typing. Thirteen approved
overloads (sum/all/any and mutating sort over scalar lists) were executed at
lengths0,1,5 against Python identities/results:39 tests passed. Seed/parameter
and cross-process suites35 passed. Thirty local eager graph-fuzz cases across
list reduction/sort passed, including4 connected graphs, recorded in
work/ab-validation/scalar-list-fuzz.jsonl. This expands a generator domain;
it is not a claim that arbitrary list lengths or symbolic list sizes are solved.

### Multiple normalized axes

LayerNorm/RMSNorm recipes sample normalized_rank in1..3 rather than always
normalizing the last axis. Saved RMS backward statistics reduce the same axes.
Nine forward/backward tests cover all ranks against explicit formulas (autograd
for the independent LayerNorm backward oracle) plus exact replay.
Dynamic transformation now protects normalization trailing axes and affine
parameter axes using node bindings for graph inputs, not equal dimension
values. A two-axis LayerNorm test executes3 distinct leading-batch shapes.
Combined normalization/graph suites16 passed. The earlier rank-one-only
dynamic regression now explicitly selects normalized_rank1. Full-rank
normalization has no free input axes with fixed normalized_shape and must
still fail when distinct dynamic variants cannot be produced; this is not
silently replaced with rank-one normalization. Intermediate constraint
propagation remains incomplete.

### Batch policy configuration and two-axis dynamic compiler proof

local_audit/local_fuzz now accept --distributions JSON and encode the policies
into every produced seed, allowing targeted parameter campaigns without
external replay configuration. Regressions verify forced node count/no reuse
and empty scalar lists through the actual command entrypoints. CLI/audit
suites15 pass plus the added audit-policy test passes.

Twelve B-seed single-node native_layer_norm cases with normalized_rank forced2,
three dynamic variants, uniform values and CPU Inductor all passed. This
provides compiler evidence for two-axis normalization with variable batch,
not multi-node shape propagation or NPU coverage.
Report: work/ab-validation/norm-two-axis-dynamic.jsonl.

### Dynamic container identity preservation

Dynamic input transformation memoizes list and tuple objects, not only tensors.
Repeated references to the same list stay shared; distinct lists containing
the same tensor remain distinct while that tensor stays shared. Mutation in one
shape sample does not affect another sample or the original seed inputs.
Regression tests exercise both container topologies and execution deepcopy
isolation with an actual mutating list sort. Dynamic/graph/normalization
suites18 passed, plus the added execution-isolation test. This fixes container
identity only; distinct tensor views sharing storage still require general
storage-level dynamic constraints and remain explicitly unsupported.

### Local runtime provenance on audit/fuzz reports

Reports now include loaded Torch/nnsmith/generator paths, Python/platform and
thread count, SHA256 of A/B Python sources, shared sampling/metadata sources,
operator catalog and full nnsmith Python tree. These are local provenance, not
additional generation inputs or cross-runtime equivalence promises. NPU
validation remains explicitly false. Evidence/CLI/audit tests18 passed.

Fresh3-seed audit after recent parameter changes:946 finite target passes,
18 nonfinite,11 failures. Full provenance is in
work/ab-validation/provenance-audit.json, allowing later results to be tied to
the actual loaded sources instead of only the Torch version string.

### Foreach per-element scalar parameters

foreach_length now selects1..4 through a seed policy. ScalarList arguments
and tensor-valued scalar vectors draw each element from its own stable stream
instead of repeating one scalar across the list. Non-foreach operators do not
consume the foreach policy. Six tests (six seeds each) verify lengths1/4,
nonuniform element parameters, independent add/addcmul formulas and exact
replay; together with value-profile tests107 pass. Twelve CPU Inductor fuzz
graphs with four-element lists passed (no inter-node reuse in this sample):
work/ab-validation/foreach-scalar-fuzz.jsonl.

### Duplicate destinations in reduction indexing

index_reduce/scatter_reduce now allow unique/repeated/constant index patterns,
matching additive indexing's existing relational coverage. Ordinary overwrite
scatter/index_copy remain unique-only; no undefined duplicate-write semantics
were introduced. Sixteen tests independently reduce all source entries into
one destination for prod/mean/amax/amin with include_self on/off, check untouched
positions and exact replay. Sixteen CPU Inductor graph cases forcing constant
indices passed (no connections in this sample), report
work/ab-validation/repeated-reduce-fuzz.jsonl. This CPU result does not assert
bitwise stability of parallel floating reductions on other devices.

### Mask density boundary patterns

masked_select/masked_scatter use mask_pattern=[random,all_false,all_true].
An all-false scatter has a zero-length source and select produces empty output;
all-true covers full replacement/selection. Six oracle/replay tests plus dtype
suites565 passed. Twenty eager graph-fuzz cases passed (one connected).
Eight default CPU Inductor fullgraph cases:3 passed,5 failed. The observed
failure is Dynamo rejecting data-dependent masked_select output shape with
capture_dynamic_output_shape_ops disabled. It is retained as compiled_execution
failure, not treated as a generator pass or silently graph-broken. Reports:
work/ab-validation/mask-patterns-fuzz.jsonl and mask-compile-fuzz.jsonl.
A scoped compiler policy for data-dependent outputs remains follow-up work.

### Scoped data-dependent output capture

A/B replay/fuzz offer --capture-dynamic-outputs, recorded separately from the
seed as compiler execution policy. The wrapper patches Dynamo only during
compile creation/invocation and restores configuration even on errors; it
keeps fullgraph=True and has no eager fallback. The option changes tracing,
not generated graph/input randomness. Current local runners are sequential;
Dynamo's configuration is process-global, so this wrapper is not a claim of
thread-isolated concurrent compilation. Production concurrency integration
must use isolated workers or coordinated configuration.

Compiler/CLI tests13 passed. Re-running the identical8 mask seeds with capture
enabled yields8 CPU Inductor passes, versus3 pass/5 unsupported previously.
Both reports are retained; seeds verified identical. New report:
work/ab-validation/mask-compile-capture.jsonl. This resolves that targeted
tracing limitation only, not general dynamic preflight/shape constraint support.

### Full-catalog mixed graph campaigns

120 six-node-budget mixed-target eager cases across the full975 catalog,
uniform values/all dtypes/budget32768:113 finite passes,2 nonfinite,5 generation
failures,10 connected successful graphs. Failures observed were batch-norm
missing Meta/runtime paths and matrix dtype Meta errors.
Thirty four-node-budget full-catalog CPU Inductor cases with dynamic-output
capture:17 passed,13 failed,1 connected successful graph. Failures include
non-Tensor scalar returns, quantized FakeTensor support, data-dependent ops,
nonconstant-key sort, one numerical mismatch and a unique size assertion.
The numerical mismatch (case17) and unique size failure (case26) were reproduced
from their saved complete seeds in a fresh process, without changing tolerance.
Reports: mixed975-120.jsonl, mixed975-compile30.jsonl, mixed975-replay-17.jsonl
and mixed975-replay-26.jsonl under work/ab-validation.
Fuzz reports now retain generated target lists/node counts/reuse counts before
execution, so failed compilation also exposes the graph's operator identities.
These real compiler failures remain open; full-catalog registration is not
full-catalog compiler support.

### Isolated mixed-graph compiler failures

Extracting node0 with the original child seed reproduces both case17 and26
failures as single-op graphs, ruling out inter-node composition as necessary
for these failures. BatchNorm functional input is bf16[20,18,9], eps.001,
momentum.5/trainingTrue; compiled output differs in868/3240 elements with
maximum absolute difference.0234375. No tolerance change applied.
_unique input is uint8[9,13], sortedFalse/return_inverseTrue. An independent
five-value probe returns eager extent5 but FakeTensor extent1 on Torch2.9.1.
_unique now reports budget preflight unavailable rather than checked, both
per-op and whole-graph, because that incorrect Meta result is not a safety
proof. Actual compiler failure remains open. Single-node seeds/parameters
retained in work/ab-validation/mixed-isolated.json and isolation script beside it.

### Optional backward gradient outputs

Normalization backward output_mask entries now sample independently via
gradient_output instead of alwaysTrue. LayerNorm and BatchNorm tests cover
all-disabled/all-enabled/mixed masks, None results, graph reconstruction and
exact eager replay. Independent autograd oracle masks unrequested gradients
rather than comparing them to tensors. Related suites21 passed.
Sixteen CPU Inductor graph cases:9 pass,7 compiled_comparison failures,1
connected successful graph. All7 observed failures are None-vs-Tensor output
structure mismatches; these remain failures, not hidden by dropping outputs.
Report: work/ab-validation/gradient-mask-fuzz.jsonl. RMS backward uses the same
parameter mechanism but still lacks local CPU execution validation.

### Input budget checks precede Meta gaps and execution

Whole-graph preflight now checks all concrete nested inputs before returning
unavailable for known Meta gaps. Budgeted execution checks all inputs before
the first operator executes, rather than waiting until each placeholder node
is visited. This prevents earlier mutation/allocation before a later oversized
input is noticed. Existing node-name diagnostics are retained. Regression
uses a graph with an in-place add before a later oversized placeholder and
verifies the original first input is untouched. Budget/dynamic-container/CLI
suites30 pass. This does not solve preallocation checks inside every recipe
or make unavailable Meta paths a proof of intermediate safety.

### Shared sampler preallocation shape validation

Both shared value-profile and baseline dtype samplers validate concrete shape
dimensions and active generation element budget before allocating random
values. Legitimate calls retain the same RNG draws. Regression replaces Torch
random allocation functions with a failure sentinel and requests10^18 elements:
all four profiles raise budget errors before reaching allocation. Scalar/empty
shapes and nested budget-context restoration are covered. This protects shared
samplers only; direct family-specific Torch allocations still require review.

### Callable replay and existing stage-worker integration

Extracted CLI replay into v3.runner.replay, preserving separate exact eager
reconstruction and compiled comparison. The existing stage worker accepts an
explicit ab_replay job carrying the bounded seed-only ABCaseSpec envelope,
compiler and dynamic-output capture policy. This branch runs before legacy
bundle/backend imports and rejects unexpected fields. It does not save or
upload results. CLI/case suites22 pass; worker/CLI13 pass; worker-specific3
tests pass including two requests over the actual inherited socket to one
subprocess, verifying cold/warm execution and equal results. Campaign
coordinator admission, config/UI integration and durable result adaptation
remain incomplete; runner budget checking still needs unification with fuzz.

Full expanded A/B suite before this refactor:1757 passed,1 failed (known
fused-SGD CPU replay). Catalog registration gates separately confirm975
current targets have a family and legacy368 membership remains distinct.

### Public replay budget checks and runtime provenance

CLI and stage-worker replay now run input checks, Fake preflight, budgeted
reference and reconstructed eager execution, and compiled-result budget
validation. Each shape result records whether preflight was checked or
unavailable; unavailable is not a preallocation safety guarantee. Results
also carry local source/dependency/runtime hashes and npu_validated=false.
The exact replay check is retained independently of compiler tolerances.
CLI mocks now build actual FX allocation graphs rather than plain lambdas.
A public-runner regression requests a billion-fold repeat and verifies Fake
preflight rejects it before any real execution call.

Local runner/CLI/worker/budget suite:36 passed (runner-budget.log).
Full A/B suite:1763 passed,1 failed (ab-full-runner.log,58.38s). The failure
remains low-precision CPU fused-SGD momentum replay under log_normal sampling;
it is neither skipped nor relaxed. Full suite began before the provenance-only
addition; the focused36 tests ran again after that addition. No upload,
push, deployment, NPU execution or claim of full completion.

### Concrete composition legality gate

Multi-node exact-type connections now undergo isolated Fake preflight and
actual budgeted eager execution before acceptance. A candidate that fails
is disconnected only after the same unconnected graph executes successfully;
base recipe/runtime errors still propagate. Rejected bindings and exception
classes are exposed in replay/fuzz results. Concrete output types are checked
against declared IR types to detect data-dependent extent changes. Tests
cover out-of-range gather connections, deterministic rejection/reconstruction,
base error propagation, and nonzero extent drift. Graph tests9 pass; preceding
graph/CLI/worker suite22 pass.

Local all-dtype uniform-value campaign composition-fuzz120.jsonl:
120 cases, up to6 nodes,112 passed,1 nonfinite,7 generation failures,
17 connected passing graphs. This sample has no rejected connection events;
the rejection path is exercised by the explicit gather regression, not claimed
as campaign evidence. This is concrete validation, not a general symbolic
shape/value solver. It currently drops all bindings at the rejected insertion,
not a minimal subset; budget checks cannot preallocate-protect Meta gaps.
Experimental A1/B1 graph outputs can change as these rules are developed;
protocol freezing and complete legacy/new runtime version gates remain open.

### Dynamic shared-storage shrinking

B variants can now shrink distinct same-dtype strided input views sharing one
storage. The transform clones underlying storage once per sample and rebuilds
views with original strides and storage offsets. Tensor/container identity
memoization remains intact. Transposed, offset and overlapping views are
covered, including mutation propagation through execution.run's isolated
copy and seed reconstruction. Shared-storage expansion and mixed-dtype views
still explicitly require additional layout constraints; this is not general
alias-layout solving. Storage allocation is bounded by the seed element
budget, not merely each visible view's numel.

Dynamic-container plus graph suite15 passed after alias/execution checks.
30 B cases with add/relu/transpose/slice, up to4 nodes, dynamic fullgraph
Dynamo eager backend:30 passed,1 connected graph. This campaign validates
existing dynamic generation integration, while distinct storage-view behavior
is proven by the targeted tests, not inferred from campaign counts. Artifacts:
storage-dynamic-fuzz.jsonl and dynamic-storage*.log, local only.

### Existing resource pool admission adapter

Added replay_stage, producing an AB_REPLAY StageTask with explicit CPU/memory/
cache requirements and seed-only job. The adapter performs no upload, persistence
or legacy bundle conversion; its caller owns lifecycle and result storage.
Fixed Pool.submit injecting compile_overlap into strict A/B jobs. Other stage
kinds retain the previous injection behavior. Real subprocess pool tests prove
reservation, socket execution, eager compiler comparison, warm worker reuse,
release and teardown. Admission tests prove one-worker saturation and overbudget
rejection.8 tests pass. On macOS only group_rss observation is mocked because
/proc is absent; these tests do NOT validate Linux RSS enforcement.

Combined scheduling regression:47 passed,13 skipped,2 failed. Both failures
also reproduce with Pool.submit loaded from Git HEAD in memory (no checkout
edits): stale four-element worker-key expectation (actual key includes queue
and debug ownership), and baseline shape_processing metric assertion. Evidence:
ab-pool-regression.log and pool-head-baseline.log. They remain reported, not
silently fixed or attributed to A/B. Campaign orchestration/UI/persistent result
integration remains incomplete despite the now-tested admission adapter.

### Streaming A/B campaign coordinator (not yet fully validated)

Added bounded campaign iterator over the existing Pool: lazy seed admission,
completion-order records retaining submission indices, explicit reservations,
worker error rows, continuation after worker failures, and cancellation/draining
on iterator close. No network calls or automatic persistence. Cleanup attempts
all owned releases even if cancellation reports errors.

Scheduling tests:14 passed,1 failed. Real two-worker campaign executed all4
seed cases successfully and reused both workers, but macOS process-group
termination raises PermissionError during cancellation/close. Reproduced in
ab-campaign.log, ab-campaign-retry.log, ab-campaign-final.log. Process inventory
afterward shows no remaining scheduling.stage_worker processes, but this does
not make teardown verified. No bypass or passing claim. Investigate OS group
termination semantics and race before considering campaign lifecycle complete.

Cleanup follow-up: diagnostic captured EPERM for a disappearing worker group.
A conservative Darwin-only disappearance probe plus bounded observation did
not resolve the real two-worker teardown test (19 pass,1 fail including probe
unit tests). Removed that speculative production helper and its tests rather
than broadening suppression of PermissionError. Existing supervisor cleanup
is restored exactly. The campaign lifecycle failure remains open; diagnostic
log campaign-group-diagnostic.log and failed probe log are retained locally.

### Darwin cleanup race identified and narrowly repaired

Precise process inventory in group-precise.log shows EPERM while the group
contains exiting Python processes, then an unreaped zombie leader. Merely
checking group membership cannot resolve that zombie. On Darwin EPERM only,
_terminate_group now waits/reaps the leader and checks a successful nonempty
ps process-group inventory before accepting disappearance. Remaining group
members, failed inventory, or a still-live leader remain errors. Linux keeps
the original behavior; there is no unconditional PermissionError suppression.

A/B scheduling15 tests pass, including actual two-worker warm reuse and early
iterator close; that campaign test passed again independently. Six focused
cleanup cases cover disappearance, surviving members, inventory failure,
Linux error propagation and live leader timeout. Broader supervisor regression
was launched in campaign-reap-regression.log; final outcome pending at this note.

### Fuzz replay budget parity and wider-regression stall

local_fuzz now validates reconstructed eager intermediates and compiled
outputs against seed budget, matching the public runner. Empty shape sample
sets cannot produce vacuous passed rows. CLI/budget regressions34 pass,
including a deliberately empty-samples generation mock.

The wider supervisor regression stalled after28 dots. The live process was
inspected rather than restarted: macOS sample (supervisor-stall.sample) shows
both threads blocked in SQLite native mutexes (connection close/WAL close and
connection open/findReusableFd), not in A/B worker execution. After capturing
that evidence, PID25352 was explicitly terminated with SIGTERM; its original
exec session returned terminal. No broad supervisor green claim. This is a
separate unresolved host/runtime or legacy concurrency issue, not evidence
that the targeted A/B cleanup tests failed. No stage-worker processes remained
at the preceding process inventory.

### Mutable nested-input storage inference

Isolation inference previously mapped copied Tensor arguments back to original
storage identities only for top-level Tensor arguments. It now recursively
maps lists/tuples/dicts and COO indices/values, preventing copied tensors in
mutable tensor lists from acquiring spurious independent storage aliases.
Real foreach in-place execution validates mutation and preservation of seed
inputs. A synthetic schema returning a mutable tensor list explicitly exposes
the returned-alias bug (ordinary foreach mutation has no return and cannot
alone prove that path). State/optimizer/observer/norm regressions21 passed.
This does not add excluded foreach in-place overloads to the975 catalog; it
hardens the shared inference machinery for accepted mutable-input recipes.

### Local campaign JSONL archive

save_campaign exclusively creates a local JSONL file, flushes/fsyncs each
completion record, validates seed/case identity and unique submission indices,
and writes a summary only after contiguous submissions and stream cleanup.
Existing files are not overwritten. Interrupted or invalid streams retain
prior rows without a completion marker. Worker failure rows count as failures,
not archive failure; complete means the campaign stream ended, not all cases
passed. Pool ownership/closure remains the caller's responsibility.

Archive and scheduling suites24 pass including actual2-worker campaign results
saved with source/runtime evidence and npu_validated=false. Tests cover partial
failure, overwrite refusal, missing/duplicate indices, identity/locality errors
and cleanup failure preventing completion. No server/result-database or UI
integration is implied by this local persistence adapter.

### 2026-12-05 current-source audit refresh

Completed full A/B test suite after campaign/alias/metadata changes:
1804 passed,1 failed in49.85s (ab-full-campaign.log). The remaining failure
is the known low-precision fused-SGD CPU exact-replay problem, not skipped.
Runner now includes case_spec.describe metadata from the canonical catalog;
CLI/worker/scheduling/case integration42 passed (replay-metadata.log).

Fresh975-target audit,3 seeds each,dimensions2..32,32768-element budget:
946 passed,18 nonfinite,11 failed (current975-audit.json). Failures are all
at generation/inference, including Meta errors for addmm.dtype,baddbmm.dtype,
mm.dtype and unavailable dispatch for normalization/dropout/indices_copy.
This does not prove those11 real CPU kernels were exercised, nor NPU support.
The finite-pass counts match the preceding audit; registration is not counted
as execution success.

Audit reports now include actual input dtype/shape/layout/stride/offset and
schema parameter bindings after successful construction, without tensor data.
This makes tested domains inspectable instead of inferring coverage from names.
Signature/classification tests6 pass. A separate current975-signatures audit
was launched after that reporting-only change; results remain local.

### Direct CPU dispatch diagnostic and zeta scalar domain

Local probe_cpu_dispatch.py explicitly bypassed Fake preflight ONLY inside
its diagnostic process, retaining input budget checks and real inference.
All11 prior generation failures reached actual dispatch;10 report absent CPU
implementations and indices_copy reports absent SparseCPU implementation.
Inputs, seeds, errors and runtime hashes are in cpu-dispatch-probe.json. No
production preflight behavior was relaxed. These are attempted unavailable
kernels, not successfully executed operators or proof about NPU support.

The18 nonfinite target rows were inspected separately. special_zeta.self_scalar
used generic scalar candidates including .5 and1, outside the real finite
Hurwitz zeta s>1 domain. Added scalar family-specific domain s={1.5,2,3}, q>0,
retaining configurable policy selection. This corrects a recipe domain error;
it does not globally clamp overflow/nonfinite results or relax comparisons.

### Scalar log base and implicit batch-norm writes

Scalar log integer-base generation now excludes1 using parameter role b,
not a blanket restriction on every integer input. Three approved overloads
(complex_int,int_int,float_int),20 seeds each, execute finite results and
reconstruct exact inputs; scalar-list/zeta/domain suite44 passed.
A fresh975-by3 audit after log/zeta fixes (before stats-write change) yields
948 passed,16 nonfinite,11 unavailable-generation failures (domain-fixed975).

Inspection of batch_norm_update_stats found real running-stat mutation absent
from its ATen schema alias annotations. Added an explicit family effect override
for running_mean/running_var. Inference now uses isolated copies and execution
exposes both updated states, preserving original seed inputs. Direct test
checks actual changed state, unchanged seed storage and repeated exact replay;
mutation/norm suites8 passed. This fixes an actual modeling defect rather than
masking low-precision overflow; broad numeric overflow remains recorded.

### Factory dtype domains use shared generator

Factory rules no longer collapse all/mixed to float32 (except explicit
float16 mode). rand/randn/rand_like sample real+complex; ones/zeros and
conversion/copy sources include integer/bool; arange/randint sample real and
integer domains, intersected with requested dtype mode. Integer arange excludes
fractional steps to avoid truncating .5 to zero. randint now emits the selected
dtype instead of hardcoded int64. Tests execute50 seeds per selected factory,
check observed dtype diversity and exact seeded random replay. This changes
experimental A1/B1 recipes, not frozen legacy E/F. It does not prove all Torch
factory overloads or all dtype/value-distribution combinations are supported.

### Post-factory integration regression

All975-target mixed campaign (150 seeds,max6 nodes,all dtypes,uniform values):
142 passed,1 nonfinite,7 failures,20 connected passing graphs. Failure records
show six existing unavailable CPU/Meta-dispatch cases and one unsatisfiable
alignment under dim2..4 bounds; no fallback resampling. Artifact:
factory-expanded-fuzz.jsonl. Full A/B suite1818 passed,1 failed in56.03s,
remaining failure is low-precision CPU fused-SGD exact replay. All failures
retained in ab-full-factory-expanded.log.

Limited legacy seed/source-pin plus diagnostic trace tests11 passed
(legacy-post-factory.log). The trace fixture explicitly is not a generator
golden, so this narrow run is not represented as full E/F fingerprint proof.
Git diff --check clean. Both repository changes remain local/unpushed.

### Local seed-file batch CLI

afx fuzz batch --seeds <local-file> --output <new-jsonl> now provides
sequential local replay/archive without a custom Python driver. Optional
--compile eager|inductor and --capture-dynamic-outputs use the shared runner.
Each bounded input line is a complete seed; no generated parameter sidecar is
needed. Runtime failures are retained and later seeds continue; malformed seed
input aborts with partial archive and no completion marker. Existing output
files are never overwritten. This is a sequential front door, not a claim of
UI integration or resource-pool timeout enforcement.

Batch/CLI/archive regressions26 pass, including actual3-seed eager compiler
execution, archive identities, overwrite protection, runtime-failure continuation
and bounded seed parsing. Source iterators are closed on cancellation. Local
only; no platform client, upload or deployment introduced.

### Alias topology reconstruction gate

Seed reconstruction now compares address-independent input topology in runner,
fuzz and per-op audit, in addition to exact values. The signature distinguishes
shared tensor objects, distinct storage-sharing views, offset/stride and shared
mutable containers, including sparse component storage. Temporary sparse
accessor wrappers are retained during traversal to prevent Python object-id
reuse from corrupting the signature. Regression deliberately supplies equal
values with different aliases and verifies rejection before execution.

Alias/CLI/worker suites19 pass. CSR topology test uses independently rebuilt
CSR values because this Torch runtime cannot deepcopy CSR; this test is not
proof that general CSR execution isolation is implemented. Existing execution
copy limitation is retained as an explicit remaining issue.

### Sparse execution isolation with component alias preservation

execution.isolated_copy prebuilds COO/CSR/CSC/BSR/BSC tensors from components
copied with one shared deepcopy memo, then copies the complete nested inputs.
This fixes compressed sparse deepcopy absence without independent clones that
would sever external values/indices aliases. Original Tensor identity and
coalescing state are retained. Mutable inference uses the same helper.

Five-layout tests compare address-independent topology, repeated tensor identity,
mutation visibility through external values and exact repeated execution while
seed inputs remain unchanged. Sparse/dynamic-container suites14 pass;
sparse-copy/mutation/random/alias suites16 pass. This extends execution isolation,
not the approved operator catalog, and does not implement dynamic sparse shape
constraints or imply all layouts have backend kernels.

### Exact eager output alias replay

Runner/fuzz/per-op audit compare output topology as well as exact output values.
A regression returns (x,x) in one materialization and (x,clone(x)) in the other:
values match, but replay now rejects the alias difference. Compiler comparison
intentionally remains value-based because lowering may eliminate observable
Python storage details. This gate compares output-to-output aliases, not all
input-to-output relationships across the isolated execution boundary.
Alias/CLI/worker/audit regressions26 passed. A focused60-case view/transpose/
slice/add/relu all-dtype campaign was launched with exact topology checks.

### Input-output alias and post-call state replay

Execution observation runs inside the isolated-input boundary and captures
post-call inputs plus the combined input/output alias signature. Runner and
fuzz compare both across exact eager replay, closing the single-output blind
spot (return x versus clone(x)). Compiled results remain value-compared only.
Regression verifies a single equal-valued detached result is rejected, and
in-place mutation is observable without touching original seed inputs.
Alias/CLI/worker/budget suites44 passed. Per-op audit still compares input
and output topology separately; cross-boundary observation is not yet wired
there. No claim of backend alias equivalence or NPU execution.

### Per-op joint state replay and hidden nonfinite mutation

Per-op audit now observes combined input-output aliases and exact post-call
inputs, matching runner/fuzz. All three paths include mutated inputs in finite
validation, so returning a finite scalar cannot hide mutation to infinity.
A regression fills isolated input with inf and returns1: replay is deterministic
but correctly classified nonfinite, with original input unchanged. Runner rows
now explicitly record state_replay_verified and alias_replay_verified.
Audit/alias/CLI tests25 pass.

975-by3 state-alias audit:946 passed,16 nonfinite,13 failed. Two additional
failed targets versus domain-fixed975 are _add_relu.Scalar and _add_relu.Tensor:
expanded dtype selection exposes CPU Half/BFloat16 unsupported-datatype internal
assertions, not alias mismatches. Seeds/errors retained; dtype domain is not
silently narrowed to make CPU pass. The run began before post-call finite
classification fields were added, so state-alias975 is joint-replay evidence
but not the final audit of those additional reporting/classification changes.

### Quantized parameter policy plumbing

Per-channel axis, zero point and reduce_range now use named reusable policies
(quant_axis,zero_point,reduce_range) instead of direct rng draws. Scalar
zero-point domain remains0..4; this change makes the existing domain configurable,
not a claim of full quantization-domain coverage. Axis remains nonnegative
because these quantized APIs require physical channel axes. Boundary-forcing
policies verify actual q_per_channel_axis/zero_points after execution and seed
reconstruction. Quantized/optimizer serialized regression36 passed.30-case
quantize/dequantize mixed graphs all passed,1 connected graph, with exact
input/output/state replay gates (quantized-policy-fuzz.jsonl). Local CPU only.

### Per-channel variation and fake-quant switch

Per-channel scales and zero-points now use independent named seed streams for
each channel, rather than expanding one shared scalar. Existing scale and
zero_point policies still control every draw, so categorical forcing remains
exact. fake_quant_enabled also uses a seed policy rather than fixed1; disabled
execution is tested as identity with an all-true cache mask. Seven focused
policy tests pass, including multi-channel diversity and exact reconstruction.
Per-channel vectors are generated only for per-channel overloads (avoids unused
per-tensor work). The larger quantized/optimizer regression launched before
that optimization is still running; it is not counted as passed here.

### Seed-cache verification and quantized list lengths

Cached canonical seed encoding and immutable parsed policy tuples avoid repeated
JSON/base64 work per channel without changing stream hashes, draw order or
encoded payload. Tests compare the original encoding/hash/random formulas and
verify deepcopy after cache use. Earlier uncached quantized/optimizer suite37
passed in133.69s; following cached run39 passed in39.70s (different test counts,
not a controlled performance benchmark). Final tuple cache separately has25
seed/parameter tests passed.

Quantized List[Tensor] overloads now use quant_list_length policy over1..4,
with matching scale/zero-point vector lengths for quantize_per_tensor.tensors.
Length1/4 tests exercise all three approved list overloads and exact replay.
No empty-list semantics claimed yet; tensor-list elements still share shapes
and equal initial values through independent storage copies.

### Independent quantized-list elements

Quantized List[Tensor] recipes now sample each element's rank/shape, values,
scale and zero point on independent seed streams, preserving list-length and
parameter-vector correspondence. Dequantize inputs carry per-element quantizers;
quantize_per_tensor.tensors receives independently sampled scale/zero vectors.
Replay and boundary-policy tests14 passed, including independent storage and
observed shape/parameter diversity across seeds. A30-case mixed three-list-op
campaign was run with exact state/alias replay; see quant-list-independent-fuzz.
This does not add empty-list coverage or alter approved operator membership.

### Exact quantizer reconstruction signature

Alias/reconstruction signatures now include qscheme and per-tensor scale/zero
or per-channel axis/scales/zeros. Equal dequantized values no longer conceal
a changed quantizer. Tests explicitly construct equal zero values with distinct
quantizers and confirm rejection by signature while isolated copies match.
Alias/quantized-policy suites22 passed;30 mixed quantized cases were exercised
with combined input-output topology and state checks. This signature describes
quantizer semantics and storage relations, not raw tensor contents.

### Returned Tensor-list container aliases

Structural inference now gives returned lists a container identity in addition
to element storage identities, reusing the original/copied input-list identity
when the returned Python object is the same list. Previously list output
container_alias=None prevented exact-type list-to-list graph composition.
Mutable copy inference tracks original-to-copied list identities too.
Focused foreach recipe composes3 actual operators with2 reused list inputs and
exact replay; list/mutation/quantization suites18 passed. Initial diagnostic
using dequantize on ordinary CPU tensors failed because that overload requires
QuantizedCPU; it was corrected to real foreach abs, not bypassed/mocked kernel.
40-case fixed-dimension foreach campaign uses connect=True policy and real
execution (foreach-list-connected.jsonl), with counts in its adjacent log.

### Real elementwise dtype mode correction

Elementwise real domains now use shared dtype selection: mixed genuinely
samples fp16/fp32, all samples fp16/bf16/fp32/fp64 instead of silently only
fp32/fp64. Integer-only and complex-only handling remains separate and still
needs broader policy review. Three representative real ops execute30 seeds
per mode with exact replay and observed expected type sets. Focused14 pass;
dtype/graph/list connection suites575 pass.

Expanded975 audit3 seeds,dim2..16,budget4096:903 passed,20 nonfinite,52 failed
(elementwise-expanded975.json). Examined all52 failures: the newly exposed
ones are CPU Half/BFloat16 kernel absence for special functions, polar and
glu_jvp, alongside prior CPU/Meta/_add_relu failures. No alias mismatches
appear in this run. These counts are not directly comparable to dim2..32 prior
runs; broader dtype coverage must not be undone solely to obtain greener CPU
counts. NPU/type support remains unverified.

### Integer elementwise dtype domains

Integer-only pointwise rules now select uint8/int8/int16/int32/int64 through
the shared dtype policy and allocate operands in that actual type. Previously
they always emitted int64, including under float-only modes. Incompatible
mixed/fp16/fp32 requests now fail explicitly; all keeps integer operators in
scope. Bitwise-and/gcd/lcm observed all5 types across40 seeds each, forced
categorical type selection is checked, and exact execution replay holds.
Integer/real dtype tests14 passed.40-case mixed integer graph campaign passed,
2 connected graphs. Bool bitwise and broader signed value ranges remain separate
coverage work; this change does not claim those domains were implemented.

### Complex pointwise modes and lazy-view signature bits

imag now intersects requested dtype mode with complex64/complex128; real/conj
also admit real floating types rather than incorrectly requiring complex.
All selections use the shared configurable dtype policy. Seven targeted tests
force each complex type, execute exact replay and verify float-only imag fails
while real/conj accept float32. Signature includes is_conj/is_neg, since lazy
view bits can differ even when values (real-only complex/zero) match.
Combined complex/integer/alias tests24 pass.30-case real/imag/conj all-dtype
campaign was run locally with full state/alias replay (complex-pointwise-fuzz).
No changes to legacy E/F or operator membership.

### Cross-process quantized/sparse replay refresh

Fresh-interpreter digest tests now include quantizer/alias signatures, quantized
integer payload bytes and COO component bytes, and resolve lazy conjugate/
negative views before raw-byte inspection. Added quantize-per-channel,
quantize-list,dequantize-list and sparse indices cases.16 tests passed in37.90s
across different PYTHONHASHSEED values. These prove selected cross-process
reconstruction cases, not all975 targets or cross-Torch-version stability.
Nnsmith stateful/core/composition/materialization suites15 pass.
A full current A/B suite is running in ab-full-domain-state.log; no result
is claimed until the active process completes.

### 2026-12-05: expanded-domain regression classification

Full expanded-domain run: 42 failed / 1834 passed (ab-full-domain-state.log).
Fixed two semantic-domain bugs: internal _conj requires complex storage unlike
public conj; complex/polar cannot consume bfloat16 (no corresponding complex
storage dtype). Half remains allowed, without filtering for local CPU support.
Updated split assertion to distinguish list-container identity from shared
Tensor storage. Added complex _conj and fp32/fp64 constructor replay tests.
Focused regression: 14 passed / 566 deselected. Complete tensor-family plus
complex-pointwise rerun: 545 passed / 38 failed in 18.38s, recorded locally in
work/ab-validation/tensor-domain-refined.log. All remaining 38 failures report
missing CPU Half/BFloat16 kernels, including polar Half. No skip, xfail or
fallback was introduced. Not a full-suite rerun: low-precision fused-SGD CPU
exact replay failure remains unresolved. NPU/ASCIR execution unverified.

### 2026-12-05: ordinary pointwise broadcasting parameter generation

Added seed-encoded broadcast_pattern (same/scalar/suffix/singleton), broadcast_rank
and broadcast_axis policies for explicit ordinary binary broadcastable packets.
Foreach and backward recipes are deliberately not assumed to have these rules.
Tests exercise six operators/four patterns with exact rebuilt graphs, input
values, result shapes and replay. Focused existing+new regression: 47 passed.
Dynamic follow-up exposed structural singleton dimensions incorrectly rejected
when dim_min > 1; fixed the bound check to retain existing singleton axes, without
allowing arbitrary newly-shrunk dimensions below the configured lower bound.
Broadcast/dynamic-container regression including that case: 32 passed.

Actual B-seed five-node fuzz with Dynamo eager (not Inductor/ASCIR): narrow 2..4
campaign yielded 4 passed / 36 failed. Wider 2..32 campaign after singleton fix:
35 passed / 5 failed, 1 connected graph. Failures are explicit generation failures
finding enough valid same-graph variants (bounds and unpropagated suffix-axis
broadcast constraints). Different configurations mean these campaign counts are
NOT a controlled before/after comparison. Both JSONL/log pairs remain under
work/ab-validation/broadcast-dynamic-*. General axis-constraint propagation remains
unfinished; these failures are not classified as unavailable CPU kernels.

### 2026-12-05: graph-derived broadcast equality propagation

Added shape_constraints.py: derives non-singleton right-aligned axis equality
from explicit binary broadcast nodes, including intermediate outputs. Unrelated
equal-sized axes are not unified; unknown operations stop propagation. Dynamic
candidate axis selections close over these equality components, while fixed
normalization axes block the entire connected component. Shared input objects
are handled by transitive closure. Concrete budget/Fake/eager validation remains.
New tests check intermediate propagation, unrelated same-size dimensions and
transitive fixed axes. Focused regression: 43 passed in 2.57s.

Reran the identical 40 B-seeds/configuration from broadcast-dynamic-wide.jsonl;
verified the seed strings match in order. New broadcast-constraints-fuzz.jsonl:
39 passed, 1 failed, 2 connected graphs (previously 35/5/1). One remaining dynamic
generation failure still cannot obtain enough bounded same-graph variants.
This is Dynamo eager CPU evidence, not real Inductor/NPU/ASCIR proof. Equality
propagation is limited to explicit supported binary semantics, not a general
symbolic solver for all 975 overloads. Goal remains incomplete.

### 2026-12-05: bounded neighbouring dynamic candidates

Extended the deterministic candidate schedule with additive shrinking by 1..3
alongside existing multiplicative schedules. This avoids falsely declaring
failure when legal dimensions lie between the original and multiplicative
candidates. Bounds, attempt budget and required distinct sample count remain
unchanged. Regression explicitly uses dimensions 5..7: all three valid extents
are reconstructed exactly without any out-of-bounds candidates being accepted.
Focused constraint/broadcast/container/graph tests: 44 passed, 1.85s.
The same 40 seed strings from broadcast-dynamic-wide.jsonl were verified equal
to the new campaign: broadcast-neighbor-fuzz.jsonl has 40 passed, 0 failed,
2 connected graphs. CPU Dynamo eager only. Full 975 audit and AB regression
launched separately to detect regressions outside this targeted campaign.

Fresh 975 audit (3 seeds, dim2..16, budget4096, default all dtype) completed:
902 passed / 20 nonfinite / 53 failed. Compared with elementwise-expanded975.json,
the only per-op status change is _fused_sgd.tensor_lr passed -> failed, with
post-state exact replay mismatch. This is consistent with the existing CPU
fused-SGD nondeterminism finding, but not waived or counted as passing. Full
artifacts: broadcast-current975.json/.log. Broadcast recipes introduced no other
per-op status changes in this comparison. Full AB pytest still running when
this audit note was written.

### 2026-12-05: activation propagation and real CPU Inductor validation

Full AB regression before unary propagation finished: 1875 passed / 39 failed,
110.86s (ab-full-broadcast.log). Failures remain 38 missing low-precision CPU
kernels plus fused-SGD exact-state replay. No xfail/skip introduced.

Extended graph-derived dimension equality through an explicit set of unary
shape-preserving operations (activation/math/clone/etc.). Equal shape alone is
not taken as proof of axis identity: a square transpose negative test verifies
that unknown/permuting operations do not propagate false equalities. Regression
for constraints/broadcast/dynamic containers/graph generation: 46 passed.

Real CPU Inductor dynamic fuzz: broadcast-inductor12.jsonl/.log, 12 cases, up to
5 nodes, add/mul/div/relu/sigmoid, fp32 uniform values and dim2..16: 12 passed,
0 failed/nonfinite, 0 connected graphs. These results establish local compiled
execution of this sampled scope, NOT connected-graph compiler coverage, general
975-op support or NPU/ASCIR support. Legacy/cross-process regression launched
separately; no uploads or deployment.

The five-node static CPU Inductor campaign completed with 20/20 passed. All 20
cases connected at least one producer to a consumer. See the local artifact
connected-inductor20.jsonl. The separate legacy and cross-process selection
passed 92 tests. The paired nnsmith revision is 0282989. Its stateful core,
composition and Torch materialization selection passed 15 tests.

### 2026-12-05: matrix axis constraints

Added dynamic equality propagation for matrix families including matmul/mm/bmm,
addmm/addbmm/baddbmm, mv/addmv and addr. The rules connect contraction axes,
output M/N axes and compatible batch axes. Tests cover mm and bmm axis relations.
The implementation is conservative and only creates relations when the declared
base shapes and concrete inputs agree.

The full A/B regression after matrix work completed with 1887 passed and 39
failed. The 39 failures consisted of one fused-SGD exact state replay mismatch
and 38 CPU Half/BFloat16 special-kernel failures. Added the missing CPU special
function packet names to the float32/float64 execution domain. A targeted audit
of 39 special cases then passed 35 before this addition, and the four remaining
special overloads passed after it. The broader semantic dtype catalog remains
available through dtype_mode=all.

### 2026-12-05: full regression and executable dtype audit

After the matrix and special-function changes, the complete A/B test selection
passed: **1930 passed**, 5 warnings, 110.07s. This includes the A/B seed prefix
compatibility tests and the dynamic matrix tests.

The current direct 975-op audit with three seeds, dim2..16 and budget4096 under
the default log_scale/all-dtype profile recorded **949 passed, 13 nonfinite and
13 unavailable**. The nonfinite rows are finite-input overflow cases in Half or
related low-precision matrix/foreach/reduction execution under the intentionally
wide log-scale stress profile. The unavailable rows are CPU or SparseCPU dispatch
unavailability already recorded by cpu-dispatch-probe.json, including the
bottom-level batch norm helpers, dtype matrix overloads, indices_copy,
fused RMS norm backward and fused dropout.

A second audit using float32 and uniform values recorded **932 passed and 43
failed**. The 43 rows include integer-only and complex-only dtype domains as
well as the same unavailable CPU dispatch rows. This is a domain diagnostic and
is not interpreted as a float32 capability claim for every ATen overload.


The audit classifier now labels generation-time PyTorch Meta/CPU dispatch gaps
as `unavailable` rather than conflating them with generator failures. It remains
strict: execution/replay errors stay `failed`, nonfinite values stay
`nonfinite`, and every non-passed status keeps its full local traceback.

The latest local-only continuation fuzz artifacts are
`work/ab-validation/continuation-static-inductor20.jsonl` (8 passed, 12
failed), `continuation-static-eager20.jsonl` (11 passed, 9 failed), and
`continuation-dynamic-eager20.jsonl` (5 passed, 15 failed). These are stress
campaign results, not catalog-wide pass claims: the failures include dtype
incompatibility under a forced profile, CPU Inductor compilation gaps, and
dynamic candidates that cannot produce enough distinct legal shapes. No NPU or
ASCIR runtime was available, and no artifact was uploaded.

The local fuzz default was corrected to preserve `dtype_mode=all`; a five-case
eager smoke campaign with explicit small dimensions completed 5/5 passed. The
nnsmith branch stateful core and composition tests completed 8/8, and its Torch
materialization/alias tests completed 7/7 in the AFX Torch runtime.

### B: configuring same-graph shape variation

The seed's distribution map also controls the candidate shapes tested after
building the base graph. These policies are independent of the initial
`dim_dist_mode`. For categorical weights the domains, in order, are:

| Policy | Candidates |
| --- | --- |
| dynamic_axis_strategy | all axes; leading batch axis (rank ≥ 2); axis 0; axis 1; axis 2 |
| dynamic_shrink | expand; shrink |
| dynamic_additive | multiply/divide; add/subtract |
| dynamic_step | 1, 2, 3 (multiplicative factors are respectively 2, 3, 4) |

For example, categorical weights [0,1] for dynamic_additive and [1,0,0]
for dynamic_step request one-element changes. Without explicit policies or a
global default the original bounded candidate schedule is used. These weights
select proposals, not guaranteed output frequencies: broadcast equalities,
fixed axes, shape bounds, and the element budget still apply. If proposals
cannot produce enough distinct legal samples, generation fails explicitly.

For B, when every graph input is scalar (or a list of scalars) and there is a
scalar result, the generator retains that result and connects it to an explicit
additional aten.mul.Scalar node with a dynamic tensor operand. Target selection
and max_nodes count sampled operations, not these deterministic supporting
nodes. This tests a scalar in a dynamic tensor graph; it does not claim that a
scalar has a dynamic tensor shape. A does not add this consumer. Nonfinite
results from composed scalar operations remain nonfinite in the audit.

### Reduction output dtype policies

For sum/prod, cumsum/cumprod, mean/nanmean/nansum and the dtype-taking
softmax overloads, `explicit_dtype` selects between ATen's default promotion
and an explicit dtype argument (categorical order: false, true).
`reduce_dtype` samples that argument: float16/bfloat16/float32/float64 for
floating inputs, complex64/complex128 for complex inputs, or
int32/int64/float32/float64 for integral and bool inputs. These are generator
candidate sets, not backend capability claims. The input dtype policy remains
independent; both choices are reconstructed from the seed.

### Functional fused optimizer state

For fused SGD, Adagrad, Adam and AdamW, `optimizer_amp` chooses between
absent AMP arguments and a pair of float32 scalar tensor inputs. In AMP mode,
`grad_scale` samples 1, 2, 16 or 256, and `found_inf` selects the ordinary
update or overflow skip. For optimizers taking a step list, `optimizer_step`
samples 1, 2, 8 or 64 independently per parameter. These are seed-controlled
input domains; they do not imply that a backend implements every branch.

### Flattened indexing

For take and put, index_count ranges over the flattened input size (within
input shape bounds for B), not an arbitrarily chosen axis. index_sign chooses
positive, negative or mixed representations. Repeated offsets are legal for
reads and accumulating put. Non-accumulating put requires unique normalized
offsets, rechecked on actual values after any graph connection or B shape
change. take_along_dim can choose dim=None via flatten_indices; its offsets
must remain nonnegative, unlike take. With an explicit dim, its usual
axis-aware recipe remains available.

### Explicit split sections

For the five overloads with a literal list of split lengths, split_section_count
selects 1 through min(8, axis extent + 1) output sections. split_cut samples
one boundary per internal cut from 0 through the axis extent. Sorted cuts
produce nonnegative lengths whose sum is the extent; repeated or endpoint
cuts produce empty sections. The first fixed-length split of a B graph keeps
a non-split axis available even if other overloads are eligible. Copy overloads
allocate their parts; ordinary split overloads expose views.

## Managed staged generation: opt-in

- The default remains **000**, which still generates E/F. An administrator
  must explicitly select **001** to generate compact A/B. Resuming an A/B
  campaign reuses its saved protocol and checks the saved profile digest.
- A/B uses the profile catalog and weights and the compact seed's frozen
  sampling defaults. E/F sampling overrides do not apply. Task shape mode
  still chooses A or B. Managed replay uses the existing afx replay command
  for compact A/B and E/F; extended seeds remain local diagnostics.
- Clients must advertise staged A/B capability in addition to seed codec
  support and pass the profile/version checks. The execution extra uses the
  published nnsmith-autofusex 0.1.2.post2 stateful runtime. The original E/F
  wire fingerprint is unchanged: five static and five dynamic E/F cases had
  identical serialized specs and workload IDs under post1 and post2.
- The staged adapter compares nested scalars, dense tensor outputs, post-call
  input state and alias topology. Sparse/quantized artifacts and cross-device
  random or explicit device-placement semantics are not yet supported.

### Pruning smoke test (2026-12-11)

Real af-mlir execution on npussh mlir, npu:1, Torch 2.10.0+cpu and
Torch NPU 2.10.0.post8.dev20261201, one compile thread, fresh per-case cache:
12 seeds per snapshot (entropy 0–11, alternating static and dynamic).
This ran in an isolated scratch directory; no results were uploaded to AFX.

| Profile 001 snapshot | Eligible ATen targets | Reached AF codegen | Passed CPU comparison | No AF coverage | Elapsed |
|---|---:|---:|---:|---:|---:|
| Before pruning | 852 | 4/12 | 1/12 | 3/12 | 27.06 s |
| After pruning | 770 | 7/12 | 4/12 | 2/12 | 51.62 s |

The pruned snapshot reached AF and passed more often, but did not increase AF
candidates per unit time (532 vs. 488 per hour when extrapolated). This is a
smoke test, not a throughput estimate: the groups ran sequentially and are
small. A report-size rejection in the baseline is included in its elapsed
budget and did not count as an AF candidate.
