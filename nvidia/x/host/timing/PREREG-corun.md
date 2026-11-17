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

## Amendment 4, 2026-11-11: attributing the partitioned p99 tail

Written before any run of the tail arms. In runs 7 and 8, the partitioned
together p99 was 31 to 43% above the alone p99, outside the A/A p99 floor
of 2 to 6%. The p50 did not move, and attainment stayed at 0.97 or above.
TestNativeCorunTail runs the partitioned decode beside six tiles. Each
differs from `compute` (1024 iters, 12.2 µs, the tile of runs 7 and 8) in
one demand:

| arm | tile |
|---|---|
| compute | 1024 iters, no memory traffic beyond a 768-byte pad and three atomics per block |
| long | 51200 iters: 50 times fewer block boundaries |
| sleep | no mma: each block sleeps 12 µs by %globaltimer. It is resident, with no tensor work and no traffic. |
| l2 | 512 iters, plus 16 KiB per CTA per block from a 4 MiB buffer that all CTAs re-read (L2-resident) |
| dram1 | 512 iters, plus 16 KiB per CTA per block streamed from a 1.5 GiB buffer (DRAM) |
| dram4 | as dram1 with 64 KiB per block |

Every arm except the first and last also samples PM counters every 0.5
ms: sm__cycles_elapsed.avg as the clock, lts__t_sector_hit_rate.pct, and
lts__t_sectors_srcunit_tex_lookup_miss.sum. GB10 has no dram__ unit, so L2
misses stand in for DRAM traffic. The first and last arms are compute
without PM sampling, and they bound PM's cost: compute+pm should have an
alone p50 within the A/A p50 floor of the two compute arms.

The measure is excess: the share of together steps over the arm's alone
p99, overall and by step index in the segment. Alone steps give about
0.01 by definition.

Before any of this runs, the variant block times must be measured with
cudamega's TestNativeBackgroundTrafficBlockTime and recorded in
blocktime.go, because OpenGreenTile refuses unmeasured tiles. Each
variant's block time is reported and is not tuned to match compute's.

Mechanisms and predictions:

- M1, DRAM bandwidth contention. Excess grows from dram1 to dram4, and
  the dram4 p50 rises too. compute and sleep, which read nothing, show
  none of it. Refuted for the observed tail if compute's excess matches
  that of runs 7 and 8 (p99 +30% or more).
- M2, L2 eviction. In l2, dram1 and dram4, the L2 hit rate of together
  steps is lower than that of alone steps, and lowest in the slow
  together steps. compute and sleep show no hit-rate change. This tail is
  refuted for compute if its hit rates match.
- M3, scheduling at block boundaries. compute's excess is well above
  long's, since long has 50 times fewer boundaries. Runs 7 and 8 already
  showed equal tails (+31% and +31%, +43% and +38%), so I predict M3 is
  refuted.
- M4, starting the segment (the tile's launch and memset). Together
  excess concentrates at index 0 and 1: at least half the excess steps
  fall there.
- M5, clock or power transients from tensor work. Slow together steps
  show a lower SM clock than normal together steps, and sleep shows no
  more excess than alone.
- M6, residency alone: any kernel resident in the other green context.
  sleep shows the same excess as compute.

My prior, before running: M4 or M5. The tile we ran does almost no
memory traffic, and short and long blocks gave the same tail, which
already argues against M1, M2 and M3 for the tail observed so far. A
result that fits none of M1 to M6 is reported as unexplained, not fitted.

## Result of amendment 3's hang test, 2026-11-11

Eight partitioned runs at 2184306a1 on GB10, probe order 1 0 1 0 0 1 0
1. Runs 2 to 8 also ran under a parent `timeout -s KILL 13m`.

| probe | runs | hung |
|---|---|---|
| on | 1, 3, 6, 8 | 0 of 4 |
| off | 2, 4, 5, 7 | 1 of 4 (run 5) |

H1 is refuted: no probe run hung. The result fits H2, at a lower rate
than predicted: one hang in 8 runs, two in 12 counting run 9 and runs 5,
7 and 8 of amendment 2.

Run 5 hung after 2109 completed steps, in A/A block 5 of the short arm:
"decode step: cudalayer: synchronize: context deadline exceeded". The
per-arm deadline fired, and the test exited with status 3 and released
the lock. An A/A block runs only alone segments, so no tile was running.
The decode megakernel hung by itself on its 24-SM green partition after
many good steps, which points at a race or an intermittent co-residency
failure in its launch or grid barrier, not at interference from the
tile. The seven other runs passed in about 94 s each, with partitioned
attainment 0.986 to 0.993 (short) and 0.986 to 0.989 (long), and A/A
floors of 0 to 0.03.

## Amendment 5, 2026-11-11: PM metrics GB10 can sample

Written before any tail arm has run. The first device check of the PM
collector at 2184306a1 found three problems:
- GB10's PM sampling rejects lts__t_sector_hit_rate.pct and
  lts__t_sectors_srcunit_tex_lookup_miss.sum.
- A decode that empties the buffer mid-run returns stop reason Other.
- A reinitialized counter data image decodes samples with no timestamps.

GB10 PM sampling also has no L2 hit or miss counter. The ones tried were
lts__t_sectors_lookup_{hit,miss}, lts__t_sectors_srcunit_tex_lookup_hit,
lts__t_tag_requests_{hit,miss} and lts__t_sectors_miss; dram__, fbpa__
and the throughput percentages are rejected too.

The arms now sample every 2 ms:
- sm__cycles_elapsed.avg.per_second, the SM clock in Hz. It read 2.417
  GHz on an idle device; the probed clock is 2418 MHz.
- lts__t_sectors.sum, the L2 sectors accessed.
- lts__d_sectors_fill_device.sum, the L2 sectors filled from device
  memory, which stands for L2 misses to DRAM.

M2 is restated with the fill share: the miss share is fills / sectors,
computed per step from the arm's JSON. In l2, dram1 and dram4, it is
higher for together steps than for alone steps, and highest in the slow
together steps. compute and sleep show no change. M2 is refuted for
compute's tail if compute's fill share matches alone. M1 reads fills per
step as DRAM traffic. M5 reads the clock directly.

The l2 tile failed its own control in the block-time sweep: doubling
ReadBytes scaled its block time by only 1.09, below 1.1. The l2 arm can
run, but it cannot test M2 until that control passes.

## Amendment 6, 2026-11-11: the tail run without traffic tiles

Written before any tail arm has run. Only the sleep tile's block time is
committed, so the run is limited to the arms
compute, compute+pm, long+pm, sleep+pm and compute, in that order
(amendment 4's order with l2, dram1 and dram4 removed).

- M1, DRAM bandwidth contention: not run, no traffic tile.
- M2, L2 eviction: not run, no traffic tile.
- M3, M4, M5 and M6 are judged as amendment 4 says. The report covers
  M4, M5 and M6. M3 is read from compute against long only as already
  predicted.

The decode megakernel itself hangs about once in 8 runs (amendment 3's
result). A hung arm is recorded with its arm, block, completed steps
and the kill layer that fired, and it stays in the denominator. A rerun
is a new row. Each arm is stamped with the GPU contention state: who
held or queued on gpu-lock, and which compute processes nvidia-smi
listed during it.

## Result of amendment 6's tail run, 2026-11-11

The run was at 2ef57517a on GB10, from 12:09:01 to 12:12:57, and every
arm completed with no hang. Each arm used the same partitions (decode on
24 of 24 SMs and the tile on 8 of 8, both probed). The contention stamp:
we held gpu-lock throughout. All 46 nvidia-smi samples, taken every 5 s,
list only this corun.test. coop-launch queued on the lock from 12:11:23,
during sleep+pm, and did not run until we released it.

| arm | p99 change (A/A floor) | attainment | together excess | alone excess | at index 0-1 |
|---|---|---|---|---|---|
| compute | +2.58% (7.30%) | 0.990 | 13/800 | 8/800 | 1 |
| compute+pm | +9.17% (6.51%) | 0.989 | 16/800 | 8/800 | 0 |
| long+pm | +18.06% (5.36%) | 0.989 | 16/800 | 8/800 | 0 |
| sleep+pm | +1.56% (4.21%) | 0.995 | 13/800 | 8/800 | 0 |
| compute | +12.56% (7.63%) | 0.988 | 16/800 | 8/800 | 0 |

Together excess is 2.0% or less in every arm, against about 1% alone.
Runs 7 and 8 showed a p99 change of +31% to +43%; this run shows +1.6%
to +18% under the same plan. The tail we set out to attribute is
smaller than the one observed. The comparison has two runs on one side
and one on the other, and it is not explained.

- M3: refuted, as predicted. long's p99 change (+18%) is not below
  compute's.
- M4: refuted. 1 of the 74 together excess steps falls at index 0 or 1
  (prediction: at least half). The rest are spread over indices 2-49.
- M5: refuted. The SM clock of slow together steps is 2.412 GHz, the
  same as normal together steps and alone steps (median of step
  means). Across all 21912 samples of compute+pm it ranges only from
  2.4116 to 2.4129 GHz. Caveat: there is no positive control, so a
  transient shorter than the 2 ms sample would be averaged away.
- M6: not decided. sleep's together excess (13/800) equals compute's
  lowest (13/800); compute's other arms had 16/800. By p99, sleep
  (+1.56%) is within its floor, as is the first compute arm (+2.58%),
  while the second compute arm (+12.56%) is not. With 13 to 16 excess
  steps per arm, these counts cannot separate sleep from compute.
- M1 and M2: not run, no traffic tile.

Instrument checks:
- lts__d_sectors_fill_device.sum reads 0 in every one of the 21912
  samples, while the decode streams 2.47 GB of weights per step from
  DRAM. It does not count GB10's DRAM fills, so it cannot stand for L2
  misses. Amendment 5's restated M2 could not have been tested with it.
- lts__t_sectors.sum passes a magnitude check: 6112 sectors per µs in
  alone steps is 196 GB/s, against 191 GB/s for 2.47 GB in a 12.9 ms
  step. Slow together steps read 4190 sectors per µs (134 GB/s). That
  is about the alone rate times the time ratio, so a slow step moves the
  same bytes more slowly: a stall, not added traffic.

## Hang counts and tail replication, 2026-11-11 afternoon

All runs on GB10, decode on its 24-SM green partition. Every run held
gpu-lock for its whole duration, and its sampler (every 5 s) listed
only its own corun.test among nvidia-smi compute processes.

| set | tip | test | runs | barrier timeouts | hangs (exit 3) | kills |
|---|---|---|---|---|---|---|
| r7 | 816f339a0 | TestNativeDecodeAlone, 4000 steps | 24 | 0 | 0 | 0 |
| r8 | 816f339a0 + c234dabe4 (bounded barrier) | same | 24 | 0 | 0 | 0 |
| r9 | 2ef57517a | TestNativeCorunTail, amendment 6 arms | 1 | 0 | 0 | 0 |
| r10 | 2ef57517a | same | 1 | 0 | 0 | 0 |
| r11 | 816f339a0 + 321c599f1 (bounded barrier) | TestNativeCorun, partitioned, probe on | 46 | 0 | 0 | 0 |

r7 and r8 ran interleaved from 14:17 to 15:07. Alone p50 was 12.7 to
13.2 ms in 45 of 48 runs (16.3 ms at most) and p99 17.6 to 18.5 ms. With
0 hangs in 48 decode-alone runs and 0 in 46 co-run runs, the earlier
rate of one hang in 8 runs is not reproduced. At that rate, 94 runs with
no hang would happen with probability below 1e-5. Whatever hung run 5 of
amendment 3 is no longer present at these tips, or it depended on state
these runs did not reproduce. No run produced a barrier timeout, so the
named-error path is not exercised by these runs. cudalayer's
TestNativeBarrierTimeout and TestLlamaDecodeMegakernelHostEmuAbort
exercise it.

r11's batch script counted a stall whenever "barrier" appeared in a log.
The gpu-lock queue lines of runs 1 and 46 named a peer label
coop-launch-barrier-cost, so the script counted 2 stalls and stopped at
46 runs instead of 48. Both runs passed. Partitioned attainment over the
46 runs was 0.984 to 0.993 for both arms. The SM clock read 2411 MHz in
813 of 829 samples. Each of the other 16 (208 to 2340 MHz) was its
run's first sample, taken before the decode started. Host load1 peaked at 8.45, in
run 31, which passed.

r9 and r10 repeat amendment 6's tail run (p99 change, A/A floor in
parentheses):

| arm | r9 | r10 |
|---|---|---|
| compute | +15.1% (4.4%) | +8.1% (3.9%) |
| compute+pm | +18.5% (7.4%) | +16.3% (5.5%) |
| long+pm | +26.2% (5.5%) | +16.9% (3.0%) |
| sleep+pm | +3.1% (4.1%) | +5.2% (4.4%) |
| compute | +5.9% (5.7%) | +22.3% (5.7%) |

Over the three tail runs (12:09, r9, r10), sleep's p99 change is 1.6%,
3.1% and 5.2%, within or near its floor each time. The six compute
arms range from 2.6% to 22.3%. The SM clock of slow together steps was
2.411 to 2.412 GHz in every PM arm, as in the first tail run, so M5
stays refuted. lts__d_sectors_fill_device.sum read 0 in every arm
again. Slow together steps again read fewer L2 sectors per sample
(3739 to 4422 against 6024 to 6308), a stall rather than added
traffic. M6 leans toward the tile's tensor work, not its residency,
since sleep is resident and stays small, but three runs per arm do not
decide it.

## Where the partitions ran, 2026-11-12

Runs r1 to r11 loaded the system libcuda (580.173.02, driver 13000).
Under it cudagreen.Open with default flags splits GB10's 48 SMs into 4
groups of 8 and leaves 16 SMs out. Group k holds SMs 2k, 2k+1, 2k+8,
2k+9, 2k+16, 2k+17, 2k+24 and 2k+25. TestNativePartitionVerify confirmed
group 3 as SMs 6 7 14 15 22 23 30 31. Decode (24 SMs, groups 0 to 2) and
the tile (group 3) therefore ran in different instruction-cache classes
(class = (smid>>1)&3, 12 SMs each; cudagreen testdata/icache.json), and
SMs 32 to 47 ran nothing. This placement was an accident of the driver,
not a choice: the channel list above omitted the instruction cache.

The decode megakernel (Llama1BDecodeMegakernel, bf16) is 328,960 bytes
of code; its layer body alone is about 204 KB, over the ~128 KB
per-class knee. The compute tile is 2,560 bytes and the sleep (traffic)
tile 8,960 bytes. The tile with more code has the smaller tail, so code
capacity does not explain the compute arms' tail here. Under driver
13050 (the cuda-13.5 compat libcuda) Open hands out contiguous runs of
2-SM groups, which span every class, so these results do not carry over
to that driver without a rerun.
