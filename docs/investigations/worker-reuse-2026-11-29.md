# Worker reuse investigation, 2026-11-29

Read-only observations from the MLIR production client running 0.9.0:

- At 22:01:35 CST, a 509.6-second run reported 205 spawned workers, 464
  reuses, 142 idle-pool evictions, 41 RSS-growth recycles and 14 case errors.
- A rolling sample of 3,000 persisted stages showed median cold/warm
  durations of 2.567/0.014 seconds for comparison, 2.788/0.179 for generation,
  and 3.128/0.152 for CPU reference. Combined NPU stages were 22.897/15.828
  seconds, but different cases make this unsuitable as a causal speedup estimate.
- In a nearby rolling sample, 63 workers crossed the 256 MiB growth guard
  after starting with a record stage. Median baseline RSS was 22 MiB and
  median later RSS was about 1,100 MiB. Torch initialization explains a
  reproducible instance of this transition; this is not evidence that every
  observed growth event was benign.

## First change: initialization-aware RSS baseline

Record-only workers have a lightweight baseline. After the first computation
stage initializes dependencies, establish one fixed execution baseline and
use it for subsequent stages, including records. Do not reset it per graph.
Keep the 256 MiB growth guard, task count, device memory, scratch, failure and
whole-pool memory limits unchanged. Publish profile/baseline in stage facts.

An isolated MLIR experiment used the same small seed and the sequence
record (save disabled), generate, generate. Production tasks were not modified.

| Round | Old total (s) | New total (s) | Old/new spawned | Old/new RSS recycles |
| --- | ---: | ---: | --- | --- |
| 1 | 5.590 | 2.750 | 2 / 1 | 1 / 0 |
| 2 | 5.735 | 3.257 | 2 / 1 | 1 / 0 |

The original worker grew from about 19 MiB to 1,116 MiB on its first generation
and was discarded. With the fix, the next generation reused it and took
0.005–0.105 seconds instead of 2.689–2.749 seconds. These two sequential
microbenchmarks demonstrate the mechanism, not overall throughput improvement.
They are not randomized trials, and the production machine remained active.

## Next measurements

1. Capture per-key eviction reasons and useful worker lifetime, and distinguish
   process startup from imports, compilation and allocator retention.
2. Compare bounded pool policies with matched cases and memory budgets. A
   simplified fixed-time historical trace replay did not favor naive LRU:
   685 spawns versus 649 under insertion-order eviction. It omits feedback,
   recycling and some skipped/auxiliary stages and is not a production benchmark.
3. Analyze NPU process-group RSS separately. Observed combined-stage median
   RSS was about 6.2 GiB; do not simply relax its threshold or enlarge the pool.
4. Measure teardown under the shared pool lock and per-stage /proc scanning.
   Optimize only after attributing their wall-time contribution.
