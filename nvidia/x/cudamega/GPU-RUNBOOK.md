# GPU runbook: seeded Gumbel-max sampling

TestGumbelHeaderCompiles and TestGumbelDeviceDistributionCUDA need a
device and NVRTC, so the host suite skips them. Run them on GB10 (sm_121)
and L4 (sm_89) under the host's gpu-lock. A SKIP is a failure here: it
means no device was used.

Build the test binary on the Mac, from nvidia/:

    GOWORK=off GOOS=linux GOARCH=arm64 go test -c -o cudamega.arm64.test ./x/cudamega   # GB10
    GOWORK=off GOOS=linux GOARCH=amd64 go test -c -o cudamega.amd64.test ./x/cudamega   # L4

-c only compiles. Without it, a linux go test runs on the GPU host
through the exec wrapper, outside gpu-lock.

Copy the binary to the host and run it there:

    gpu-lock -- ./cudamega.$ARCH.test -test.count=1 -test.v \
        -test.run 'TestGumbelHeaderCompiles|TestGumbelDeviceDistributionCUDA' 2>&1 | tee gumbel-$(hostname).log

GB10 is `ssh gpu-host` (gpu-lock at ~/ml-explore/bin/gpu-lock; keep 60 GiB of
disk free). L4 is the VM lib-nccl-2xl4-20261106 (`gcloud compute ssh
lib-nccl-2xl4-20261106 --zone us-west1-a`; gpu-lock on PATH).

Pass:
- both tests `--- PASS`;
- four `total variation:` lines: `positions` and `requests` with verdict
  `pass`, the two `control:` lines with verdict `fail`;
- no line `draws differ from the host reference`. Lines `at a near tie`
  are allowed, since the device's logf may be an ulp from the host's;
  report their counts and the score and logit gaps they print.

Fail: any SKIP, any `--- FAIL`, a control with verdict `pass` or
`below-floor`, or a mismatch that is not a near tie.

The megakernel's own stage 9 runs only under cudahostemu
(TestLlamaDecodeHostEmuSampling); this package has no device launcher for
it yet. The device run covers GumbelHeader, which stage 9 includes.
