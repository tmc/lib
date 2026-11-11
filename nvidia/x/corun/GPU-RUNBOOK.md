# GPU runbook: GPU-OS blocks 4 and 5 (work/gpuos-corun)

Host work is done; these steps need a device. Run every command under
gpu-lock (which sets GPU_LOCK_HELD) and let it queue. The preregistration
of step 3 is PREREG-corun.md, next to this file.

Worktree: ~/tmp/lib-wt-llama-megakernel/wt-gpuos-corun (copy or check out
branch work/gpuos-corun on the GPU host). All commands run from `nvidia/`
with `GOWORK=off`.

## 1. Background block time (block 5): the ~20 µs limit

A background block cannot be preempted, so its length is how long a
foreground CTA may wait for the SMs the role holds. The paper's limit
(arXiv 2611.08720) is about 20 µs per block.

    gpu-lock env GOWORK=off CUDAMEGA_NATIVE_TEST=1 \
        go test -count=1 -run TestNativeBackgroundBlockTime -v ./x/cudamega

Per host, sweep the block length and keep the largest Iters whose block is
at most 20 µs:

    for it in 64 256 1024 4096 16384; do
        gpu-lock env GOWORK=off CUDAMEGA_NATIVE_TEST=1 CUDAMEGA_BG_ITERS=$it \
            go test -count=1 -run TestNativeBackgroundBlockTime -v ./x/cudamega
    done

The test runs one 128-thread CTA per SM, takes the per-block time from
budgets 512 minus 256 (launch cost cancels), median of 5, using
cuda.EventTimer (device time, not wall clock).

Pass: the logged `N iters T per block` with T <= 20 µs, and the control
passes (doubling Iters scales the block time by 1.5 to 2.5; outside that
range the mma.sync was compiled away or something else dominates the
block). Fail: T > 20 µs at the chosen Iters, or the control fails. Record
every measured point, Iters and 2x Iters, per host (GB10 sm_121, L4 sm_89,
and any H100/B200 runs) in the blockTimes table of x/cudamega/blocktime.go,
keyed by cudamega.BackgroundKernelDigest, target and SM count.
cudamega.OpenGreenTile refuses a block length that is not in the table,
and TestBackgroundBlockTimesMeasured fails on the host when the tile's
source changes and no row matches the new digest. A block time is never
extrapolated: to run a block length, measure it (CUDAMEGA_BG_ITERS=n/2
measures n too).

GB10 sm_121, 48 SMs, 2026-11-11: 64 1.305 µs, 128 2.015,
256 3.466, 512 6.398, 1024 12.216, 2048 23.837, 4096 47.068, 8192 93.59,
16384 186.612, 32768 372.619; and 25600 288.354, 51200 581.867. The
largest at most 20 µs is 1024.

## 2. Background role inside the partitioned program (block 5)

    gpu-lock env GOWORK=off CUDAMEGA_NATIVE_TEST=1 \
        go test -count=1 -run 'TestPartitionNativeBackground|TestPartitionNativeLaunch$' -v ./x/cudamega

Pass: both pass; TestPartitionNativeBackground logs `background ran N
blocks` with 0 < N < 1<<20 (the role ran, then yielded when the last
foreground CTA left, short of its budget), and the foreground matches the
CPU reference. TestPartitionNativeLaunch (no background) must still pass,
since the kernel source changed. Fail: an abort code, a timeout (the yield
was never raised or never read), N = 0 or N = 1<<20.

N = 0 is possible in principle if the background CTA is scheduled only
after every foreground CTA has left; if it happens, rerun once and report
both runs.

## 3. Co-run on a device: shared vs partitioned foreground

Run after step 1, with the Iters it chose for this host:

    gpu-lock env GOWORK=off CORUN_NATIVE=1 CORUN_BG_ITERS=<from step 1> \
        go test -count=1 -timeout 60m -run TestNativeCorun -v ./x/corun

CORUN_FOREGROUND=shared or =partitioned runs one foreground arm;
the default runs both.

Setup: a cudagreen plan of two partitions, decode (1 - f of the SMs) and
maintenance (f = CORUN_BG_FRACTION_PCT, default 17%), granule permitting.
The test logs the SM counts and how many SMs the plan left unassigned
(on GB10 the driver makes only 4 groups of 8 unless coscheduling is
ignored, so expect 32 of 48 SMs planned). The tile, cudamega's background
tile (one 128-thread CTA per SM), runs in the maintenance partition. The
foreground is a Llama 3.2 1B decode step (cudalayer benchmark weights,
always at position 64), in one of two ways:

| arm | foreground runs on | grid |
|---|---|---|
| shared | the primary context, every SM, the tile's included | all SMs |
| partitioned | a stream in the decode green context (cudalayer.WithDecodeStream) | the decode partition's SMs |

Each arm runs corun.Run (Steps 50, Warmup 10, Blocks 8) twice: blocks of
CORUN_BG_ITERS and blocks of CORUN_BG_LONG_ITERS (default 50x). Both must
have a measured block time (step 1); the default long arm, 51200, is
measured by CUDAMEGA_BG_ITERS=25600.

The shared arm is the measured negative control. The decode megakernel's
persistent grid barrier needs a CTA on every SM, and the tile holds its
partition's SMs until it yields, so no shared step can finish beside it
(runs 5 and 6: the first together step waited out the tile's whole
budget and Run failed with ErrBudgetSpent). It runs with
corun.Plan.Patience 3: each together step gets the deadline Budget x the
warmup p99; a step still running at the deadline stops the tile and
counts as a miss whatever its time, and three misses in a row end the
segment. The report's deadline line gives the late steps, the segments
cut, and the steps that ended with the tile resident; the tail line
gives the time from the tile leaving to each late step's end.

Pass:
- every arm runs; the log has each GPUReport (p50, p99, attainment,
  worth, each with its A/A value and floor);
- shared, both arms (asserted): every together step late, every segment
  cut, 0 steps ended with the tile resident, attainment 0; the tail p50
  at most the alone p99 (steps are normal once the tile leaves); the
  alone p50 under the deadline;
- partitioned, long blocks: logged, not asserted. If the partition holds,
  the tile cannot make the step wait for its SMs, so attainment should
  stay near the short arm's; what is left is memory and L2 interference.
  A collapse here means the partition did not hold (see below) or the
  interference is the cost.

Record per host and arm: SM counts, alone p50/p99, attainment, p50 and
p99 change and worth, each with its A/A floor. Compare the partitioned
arm's alone p50 with the shared arm's: the partitioned foreground has
fewer SMs, and that cost belongs in the comparison.

Fail: an error from Run (ErrBudgetSpent: a segment outlasted 1<<20
blocks, raise the budget; cudamega.ErrUnmeasured: run step 1 for that block
length), a background abort, a decode error (a partitioned grid that
cannot be resident would hit the megakernel's bounded grid barrier), or
any shared assertion.

Hangs: run 9's partitioned arm never finished a step, and the test then
blocked in cuMemFree inside GreenTile.Close until the 60-minute test
timeout. Each arm now has its own deadline, CORUN_ARM_TIMEOUT_MIN
(default 5). When it expires the test logs the steps it completed and
exits with status 3 without closing anything, since Close can block on a
context that will not drain. That deadline runs inside the process it
guards, so on a device also wrap the binary in a parent kill that does
not depend on the driver:

    gpu-lock timeout -s KILL 13m ./corun.test -test.run TestNativeCorun ...

13 minutes is two arms of 5 minutes, plus setup, plus a minute. Use
`timeout -s KILL 65m` for TestNativeCorunTail. Exit status 3 means an
arm hung; 137 means the parent killed it. Either way, record the step
count and the CORUN_PROBE_FOREGROUND setting (0 skips the foreground
stream's SM probe).

Caveats:
- Both partitions are checked from the device with cudagreen's SM probe,
  once per open, before any step: cudamega.OpenGreenTile runs
  Partitions.Verify on the tile's stream, and the test probes the
  foreground's green stream. The log has a `device: ... stream ran the SM
  probe's N blocks on K SMs` line for each. A probe run on the stream does
  not show where a later launch runs, but the tile and decode launches go
  to the same streams in the same way the probe did.
- Steps and windows are timed with the host clock (the runner returns
  once its token is on the host), so each step includes its launch and
  copy-back; the A/A floor shows that noise. The runner's copies are
  synchronous on the legacy stream; the green streams are non-blocking,
  so they do not wait on them.

## 4. Attributing the partitioned p99 tail

The preregistration is amendment 4 of PREREG-corun.md. First, measure
the variant tiles' block times, since OpenGreenTile refuses unmeasured
ones. Each run logs a `row:` line to add to x/cudamega/blocktime.go:

    for v in "sleep 0 0 0 12000" "l2 512 4194304 16384 0" \
             "dram 512 1610612736 16384 0" "dram 512 1610612736 65536 0"; do
        set -- $v
        gpu-lock env GOWORK=off CUDAMEGA_NATIVE_TEST=1 CUDAMEGA_BG_TRAFFIC=$1 \
            CUDAMEGA_BG_ITERS=$2 CUDAMEGA_BG_FOOTPRINT=$3 CUDAMEGA_BG_READ_BYTES=$4 \
            CUDAMEGA_BG_SLEEP_NS=$5 \
            go test -count=1 -run TestNativeBackgroundTrafficBlockTime -v ./x/cudamega
    done

Then, with the rows committed:

    mkdir -p <out>
    gpu-lock env GOWORK=off CORUN_NATIVE=1 CORUN_TAIL_OUT=<out> \
        go test -count=1 -timeout 60m -run TestNativeCorunTail -v ./x/corun

The default arms are compute, compute+pm, long+pm, sleep+pm, l2+pm,
dram1+pm, dram4+pm and compute (CORUN_TAIL_ARMS). Each arm logs its
report, the tile's bandwidth, excess by step index, and per-step PM
metric medians for alone steps, together steps at most the alone p99,
and together steps over it. <out> gets one JSON file per arm. The run
takes about 8 minutes. PM samples come every CORUN_TAIL_PM_US
microseconds (default 2000), into an image that holds
CORUN_TAIL_PM_ARM_S seconds (default 180) of samples. The collector does
not reuse a full image (GB10 loses the timestamps), so an arm that runs
longer fails with ErrImageFull. If a PM metric is unavailable on the device,
NewCollector fails at the first +pm arm; set CORUN_TAIL_PM_METRICS to the
ones that work and say so in the report (amendment 5 lists what GB10
accepts).

## Already done on the host

- cudahostemu: TestBackgroundRoleHostEmu (budget, yield before launch,
  abort before launch, yield raised by the last of two foreground CTAs).
- nvcc 13.5.37 in colima, image
  nvidia/cuda:13.5.0-devel-ubuntu24.04@sha256:d3fa71793540a2b76ab227ee00016e754da2758b7a51b49bc8a72543af5a8bc2:
  the partitioned kernel with a background role and the work-steal helpers
  compile for sm_89, sm_90a, sm_100a and sm_121a, with HMMA in the SASS.
  Script and log: ~/tmp/lib-wt-llama-megakernel/20261111-gpuos-bg/nvcc.sh,
  nvcc.log.
