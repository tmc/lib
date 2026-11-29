# Device graph launch on GB10

This compares device-side graph launch against a host graph launch and
against the megakernel's queue handoff. The measurement is
TestDeviceGraphLaunchGB10 in devicelaunch_native_test.go. It was run on
2026-11-28 on dgx: GB10 (sm_121), driver 580.173.02 (CUDA 13.0),
NVRTC 13.0, nvJitLink 13.4, and /usr/local/cuda/lib64/libcudadevrt.a
(CUDA 13.4). Each of the 3 processes was run under gpu-lock. The logs
are devicelaunch-gb10-run{1,2,3}.log, beside this file.

## Timer contract

- Every number is a %globaltimer delta, in ns, between stamps taken by
  thread 0 of the kernels involved. This is the same clock across SMs
  and across kernels. Host wall clock and event spans appear only in
  the host arm.
- On GB10, %globaltimer steps in 32 ns units. The smallest step in
  65536 back-to-back reads was 32 ns, in all 3 processes. Differences
  under about 64 ns are below resolution.
- "call" runs from the launching thread's stamp before cudaGraphLaunch
  (or the <<<>>> launch) to its stamp after the call returns.
- "call_to_child" runs from the stamp before the call to the child's
  first stamp.
- A tail-launched child starts only after its parent exits, so
  "exit_to_child" (from the parent's last stamp to the child's first
  stamp) is the clean tail latency. "call_to_child" for a tail launch
  also includes the rest of the parent's run.
- queue "publish_to_start" runs from the producer CTA's stamp just
  before it publishes to the worker CTA's stamp after its __syncthreads.

## Arms

The child is always one CTA of 32 threads (dl_child). Thread 0 stamps
its arrival and increments an arrival counter.

| arm | what |
|---|---|
| host | the device-launch child graph, launched from the host 1000 times back to back |
| ff-latency | fire-and-forget device launch, serialized: the parent waits for each child before the next launch; 32 launches of 32 distinct instances |
| ff-relaunch | ff-latency, but always the same instance, retried on failure |
| ff-batch | 64 unserialized fire-and-forget launches of 64 distinct instances |
| tail-latency | one tail launch per parent |
| tail-batch | 64 tail launches of 64 distinct instances from one parent |
| tail-chain | a graph whose kernel tail-launches its own graph (%current_graph_exec) until 1000 have run, a device-driven phase loop |
| cdp-latency, cdp-batch | the same patterns with a classic <<<1,32,0,cudaStreamFireAndForget>>> launch (-rdc, cudadevrt) |
| queue-spin | the smallest faithful equivalent of the schedule_worker handoff (cudasrc/schedule_worker.cu), not that kernel itself: __threadfence and atomicAdd to publish, then thread 0 spins on ld.acquire.gpu, claims with atomicAdd on a queue head, and the CTA meets at __syncthreads; 2 co-resident CTAs of 128 threads |
| queue-ready | the same handoff through mega.ReadyHeader's ready::signal and ready::wait, the real header; wait backs off with __nanosleep up to 1024 ns |

The parent graphs are host-launched graphs of one dl_launcher kernel.
Child graphs are instantiated with graph.InstantiateOptions{DeviceLaunch:
true} and uploaded with cuGraphUpload before use.

## Results

Each arm ran twice per process, in forward-then-reverse (ABBA) order,
which makes 6 passes over 3 processes. "pass medians" is the range of
the 6 per-pass medians, and p10 and p90 are the extremes over the
passes. All values are ns.

| arm | metric | samples | median of pass medians | pass medians | min p10 | max p90 |
|---|---|---:|---:|---:|---:|---:|
| queue-spin | publish_to_start | 18000 | 736 | 736-736 | 608 | 864 |
| queue-ready | publish_to_start | 18000 | 992 | 992-992 | 992 | 992 |
| ff-latency | call_to_child | 3840 | 2016 | 2016-2048 | 1984 | 3392 |
| ff-latency | call | 3840 | 1568 | 1568-1600 | 1536 | 2432 |
| ff-batch | span_per_launch | 60 | 1692 | 1664-1700 | 1663 | 2552 |
| ff-batch | child_gap | 3780 | 1696 | 1664-1696 | 1632 | 2464 |
| ff-batch | call | 3840 | 1568 | 1536-1568 | 1536 | 2336 |
| ff-relaunch | call_to_child | 3840 | 3200 | 3200-3232 | 3168 | 3232 |
| ff-relaunch | failed_attempts | 3840 | 2 | 2-2 | 2 | 2 |
| tail-latency | exit_to_child | 600 | 2240 | 2208-2592 | 2208 | 2656 |
| tail-latency | call_to_child | 600 | 3360 | 3328-4384 | 3296 | 5024 |
| tail-latency | call | 600 | 1056 | 1024-1664 | 1024 | 2304 |
| tail-batch | child_gap | 3780 | 2400 | 2400-2432 | 2368 | 3808 |
| tail-batch | exit_to_first_child | 60 | 2240 | 2240-2624 | 2208 | 4032 |
| tail-batch | span_per_launch | 60 | 3420 | 3398-3447 | 3395 | 5248 |
| tail-batch | call | 3840 | 896 | 864-896 | 832 | 1408 |
| tail-chain | child_gap | 17982 | 3264 | 3200-3296 | 3200 | 3328 |
| cdp-latency | call_to_child | 3840 | 4672 | 4608-4704 | 4512 | 5312 |
| cdp-latency | call | 3840 | 4896 | 4800-4928 | 4672 | 5504 |
| cdp-batch | child_gap | 3780 | 4960 | 4928-5088 | 4832 | 5984 |
| cdp-batch | span_per_launch | 60 | 5142 | 5103-5442 | 4853 | 5474 |
| host | child_gap | 29970 | 6144 | 6144-6144 | 6080 | 6208 |
| host | wall_per_launch | 30 | 6502 | 6148-6876 | 6148 | 8011 |
| host | event_span_per_launch | 30 | 6493 | 6144-6823 | 6143 | 7991 |

Notes on reading the table:

- queue-ready sits at 992 ns, with p10 equal to p90, because
  ready::wait sleeps in doubling steps of 64 to 1024 ns. The number
  measures that backoff, not the handoff underneath it. queue-spin
  measures the handoff.
- Relaunching the instance whose child has just arrived fails twice
  (device error 1, invalid value), then succeeds. This happened in
  every one of the 3840 launches. The likely cause, not verified, is that
  the child has stamped but not yet retired, and a device graph cannot
  be launched while it is still running. Distinct instances avoid this, and ff-relaunch shows what it
  costs: 3200 ns against 2016 ns.
- CDP's call takes longer than its call_to_child: the child starts
  before the <<<>>> launch returns. The CDP launch costs 4.7-5.1 µs, so
  the earlier unverified "a few µs per child launch" holds on GB10.
- The host arm is bound by host submission: the child is trivial, and
  child_gap equals wall_per_launch. It gives the host-launch rate, not
  a latency. Host-to-device latency was not measured, because the host
  clock and %globaltimer are not one clock.

## Controls

- Positive, in every process: one fire-and-forget launch of the child
  graph ran and stamped after the launch (for example stamp
  319267388223744 >= launch 319267388217664 in run 1). Every arm also
  checks every launch: arrival count equal to the launches made, every
  slot stamped no earlier than the first launch, and every device return
  code 0 (dlCheckRecord, dlCheckCalls). The queue arms check that task i
  claimed slot i and started after it was published.
- Negative, in every process: a device launch of a graph instantiated
  without DeviceLaunch returned device error 1, and 0 children ran. Both
  checks rejected it, so they can tell a launch that did not run from
  one that did.
- Unit tests that the checks fail on bad input run on any host:
  TestDLCheckRecordRejects, TestDLCheckCallsRejects and
  TestDLNullDriftRejects.
- Null arm: each arm against itself, forward pass against reverse pass,
  with a band of 25% of the mean. The band is uncalibrated: it was
  chosen before any run. Runs 1 and 2 had 0 drifts. Run 3 drifted on 2
  metrics, both tail-latency: call 1024 against 1664 (48%), and
  call_to_child 3328 against 4384 (27%). That arm's exit_to_child,
  2240 against 2592, stayed inside the band. Run 3 queued behind
  another holder and started 12 minutes after run 2. The cause of the
  drift was not investigated. Read the tail-latency call numbers with
  that spread; the recommendation below does not rest on them.

## What did not run

- Only GB10 was measured, not L4 or H100/B200, and only a trivial child
  (1 CTA, 32 threads). Graphs with several nodes, larger child grids,
  and children that use their SMs were not measured.
- The real schedule_worker was not driven. queue-spin is an equivalent
  written for this test, and only the 2-CTA handoff was measured, not a
  handoff under load with many CTAs.
- The per-execution caps on fire-and-forget and pending tail launches
  were not probed. N stayed at 64 or below per parent, and none of
  those launches failed.
- run0.log, a smoke run of the same code before the 3 measured
  processes, is excluded from the table. An earlier smoke run, which
  launched one instance 32 times without retries, failed at launch 1
  with device error 1. That failure is what led to the ff-relaunch arm.
- The binary that ran was built before a comment-only edit to
  devicelaunch_native_test.go.
- On darwin, `go test -count=1 ./x/cuda/graph` ran 164 tests: 164
  passed, 0 failed, 41 skipped, TestDeviceGraphLaunchGB10 among them.
  The package needs a go.work (GOWORK=off is unsupported until the
  sibling v0.1.0 tags ship).
- The raw per-launch samples are in 3 TSVs of 1.5 MB each, kept off the
  repo in ~/tmp/lib/20261128-dglaunch/ on the Mac.

## Recommendation

This is pending a rerun by another agent (lane rule C), since it
includes a negative verdict.

- Inside a running persistent kernel, use queue claims. A resident CTA
  picks up published work in about 0.74 µs spinning, or 1.0 µs with
  ready.cuh's backoff. A device graph launch takes 2.0 µs to the child's
  first instruction (fire-and-forget) or 2.2 µs after the parent exits
  (tail). Classic CDP takes 4.7 µs. Device launch never beats a claim
  by a CTA that is already resident. It also needs one instance per
  in-flight launch: relaunching a graph whose child has not yet retired
  fails.
- Device graph launch beats going back to the host. The host submits
  this graph at 6.1 µs per launch. A device-driven phase loop
  (tail-chain) runs at 3.3 µs per phase, and fire-and-forget launches
  issue at 1.7 µs apiece. So device launch fits coarse phase changes the
  persistent kernel cannot express by itself: switching to a different
  kernel, grid shape or graph on a decision made on the device (for
  example prefill to decode, or an early exit), at a few per step rather
  than one per task. Prefer tail launch when the next phase must see all
  of the current one's writes. Prefer fire-and-forget, with a pool of
  instances, when the phases can overlap.
- Do not use classic CDP for this. It costs about 2.3x a device graph
  launch, and its launch call blocks the launching thread for about
  4.9 µs.
