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

## Runs after amendment 2

Run 7 (both foregrounds) and run 8 (partitioned) ran at 915d8cbab, which
was later rebased onto main as a2bb0f762. That is before the SM-probe
commit, b672c1d96.

- Shared, short (1024): 48 of 48 together steps late, 16 segments cut, 0
  ended with the tile resident, attainment 0.000. Tail p50 15.22 ms, p99
  17.77 ms, against an alone p99 of 17.33 ms. Alone p50 12.29 ms, under
  the 16.73 ms deadline. Every assertion holds.
- Shared, long (51200): 48 of 48 late, 16 cut, 0 resident, attainment
  0.000. Tail p50 14.28 ms against an alone p99 of 17.22 ms. Every
  assertion holds.
- Partitioned, run 7: attainment 0.986 for short and 0.986 for long.
  Run 8: 0.976 and 0.974. All four are in the band. With run 5, the
  partitioned arm has passed 3 of 3 since 51ab031d3.
- Not predicted: in every partitioned arm the together p99 is 31 to 43%
  above the alone p99, outside the A/A p99 floor (2 to 6%). Attainment
  stays at 0.97 or above. The tile's interference shows in the tail.

Run 9 is pending, at b672c1d96, the first tip that checks both partitions
with cudagreen's SM probe. It tests b672c1d96 itself, before the
block-time table moved to cudamega. GB10 went unreachable before run 9
got the lock. A short rerun at the tip after the move follows run 9.

## Run 9 and amendment 3, 2026-11-11

Run 9 at b672c1d96 got the lock at 09:04. The SM probe held: the tile
stream ran 192 blocks on 8 of 8 SMs, and the foreground green stream ran
192 blocks on 24 of 24. Both shared arms passed every assertion again:
48 of 48 late, 16 cut, 0 resident, tail p50 14.6 and 14.7 ms against an
alone p99 of 17.4 and 17.5 ms.

The partitioned arm hung. Run returned only at the test's 40-minute
context deadline, and GreenTile.Close then blocked in cuMemFree until the
60-minute test timeout. So the device was stuck, most likely in the
decode megakernel's unbounded grid barrier (mega_grid_sync spins with no
bound). The new step in this run is the SM probe on the foreground's
green stream before the runner is built. Runs 5, 7 and 8 had no probe
and passed.

Hypotheses, preregistered before any rerun:

- H1: the foreground probe causes the hang. Prediction: with
  CORUN_FOREGROUND=partitioned, 4 runs with the probe and 4 without,
  alternating ABAB. At least 3 of 4 probe runs hang and 0 of 4 runs
  without the probe hang.
- H2: the partitioned decode hangs now and then, independent of the
  probe, at about 1 in 4. Prediction: hangs in both arms, with no
  difference.

Each arm now has a 5-minute deadline, and a hang reports how many steps
completed. A hang at 0 completed steps points at the first launch on the
partition; a hang after many steps points at a race. If neither run set
hangs, run 9 stays unexplained and is reported as one hang in 4 partitioned
runs since 51ab031d3.
