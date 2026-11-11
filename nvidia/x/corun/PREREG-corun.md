# Preregistration: TestNativeCorun on GB10

Written 2026-11-11 before any run. Tip: c8650e896 with the PartitionSMs
readback not yet committed (corun/green_linux.go).

Asserted: shared foreground, long blocks: attainment < 0.5.

Expected band, partitioned foreground, long blocks: attainment in
[0.80, 1.00]. Reason: the partitioned alone baseline runs on the same green
partition, so the tile takes no foreground SMs. The remaining channel is
DRAM and L2 contention from a register-resident mma tile with a 192-word
pad, which should be small. Below 0.80 means either the partition did not
isolate (needs the SM probe, b13) or the memory contention is larger than
assumed. Either result is reported, not tuned away.

## Amendment 1, before any attainment was observed

Run 1 failed at launch: 512 threads per CTA ran out of resources. The test
now uses 256, as cudalayer's native test does. Run 2 failed with
ErrBudgetSpent at 64 iters: 1.3 µs blocks spend the 1<<20 budget within an
A/B block. The runbook's step 1 sweep on GB10 gave 64→1.305 µs,
256→3.466, 1024→12.216 and 4096→47.068, which is over 20 µs. Short is
1024 iters (about 12 µs) and long is 50x that, 51200 (about 600 µs). The
bands are unchanged.

## Observed before amendment 2 (runs 4 to 6)

- Run 4 hung in the partitioned arm and was killed with SIGQUIT. The fix is
  51ab031d3: restore the caller's context after GreenTile calls.
- Run 5, partitioned, after the fix: attainment 0.980 for short blocks and
  0.966 for long ones, inside the band. Pass 1 of 3.
- Run 6, shared: the first together step of A/B block 0 could not finish
  while the tile was resident. It waited until the tile spent its whole
  budget of 8 CTAs x 1<<20 blocks, and Run failed with ErrBudgetSpent.

## Amendment 2, 2026-11-11, before any run of the reworked code

The shared arm becomes the measured negative control, with
corun.Plan.Patience 3. Each together step gets the deadline Budget (1.06)
x the warmup p99. A step still running at the deadline stops the tile and
counts as a miss, and three misses in a row end the segment. The
mechanism: the decode's persistent grid barrier needs a CTA on every SM,
and the tile holds 8 of them until it yields.

Predicted, and asserted, for shared, both arms: 48 of 48 together steps
late (3 per segment), 16 of 16 segments cut, 0 steps ending with the tile
resident, attainment 0, tail p50 (from the tile leaving to the step's end)
at most the alone p99, and alone p50 under the deadline. The original
assertion, long-arm attainment < 0.5, stays.

Partitioned: the band is unchanged at [0.80, 1.00] for both arms. Two more
passes, runs 7 and 8, are needed to reach 3 of 3 for 51ab031d3.

Changes that could move the partitioned numbers, all predicted to leave
them in the band:

- The tile now compiles as TestNativeBackgroundBlockTime does (NVRTC
  cubin for sm_121, --fmad=false --ftz=false) instead of PTX JIT, so that
  the measured block time is that of the code that runs.
- cudamega.OpenGreenTile refuses a block length without a measured block
  time. 51200 iters was extrapolated (about 600 µs), not measured, so
  before the runs: CUDAMEGA_BG_ITERS=25600, which measures 25600 and
  51200. Predicted from 32768→372.6 µs: 51200 at 580 ± 30 µs, with the
  doubling ratio between 1.9 and 2.1. Only the measured value is
  recorded.

Observed, the first run after amendment 2: 25600 iters 288.354 µs and
51200 iters 581.867 µs per block, a ratio of 2.02. The prediction holds.
