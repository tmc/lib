//go:build linux && !tpu

package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"runtime"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvml"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

func init() { measureBatchArgmaxReceiptCUDA = buildBatchArgmaxCUDAReceipt }

func buildBatchArgmaxCUDAReceipt(ctx context.Context, o batchArgmaxReceiptOptions) (_ *receipt.Receipt, trials batchArgmaxReceiptTrials, retErr error) {
	lease, err := lock.Ensure(ctx, lock.WithLabel("llama-infer-batch-argmax-receipt"))
	if err != nil {
		return nil, trials, err
	}
	defer func() { retErr = errors.Join(retErr, lease.Close()) }()
	confirm := func() error { return nil }
	if !lock.Disabled(os.Getenv) {
		if fn, lerr := batchArgmaxCampaignLease(lock.ObserveInheritedJob); lerr == nil {
			confirm = fn
		}
	}
	checkLease := func() error {
		if err := ctx.Err(); err != nil {
			return err
		}
		return confirm()
	}
	visible := os.Getenv("CUDA_VISIBLE_DEVICES")
	if !batchArgmaxGPUUUID.MatchString(visible) || visible == formatBatchArgmaxGPUUUID([16]byte{}) {
		return nil, trials, errors.New("BatchArgmax kernel receipt requires one visible physical CUDA UUID")
	}
	if os.Getenv("CUDAPROF_COMPLETION_MARKER") != "" || os.Getenv("CUDAPROF_SESSION") != "" {
		return nil, trials, errors.New("BatchArgmax receipt timing requires an unprofiled process")
	}

	paths := [2]string{o.base, o.candidate}
	pins := strings.Split(o.pins, ",")
	launch := batchArgmaxLaunchContract()
	var images [2][]byte
	var facts [2]*kernelcheck.StaticResult
	for i, path := range paths {
		images[i], err = readBatchArgmaxCampaignImage(path, o.pins, "")
		if err != nil {
			return nil, trials, err
		}
		if receipt.DigestBytes(images[i]) != "sha256:"+pins[i] {
			return nil, trials, errors.New("BatchArgmax receipt CUBIN does not match its audited arm")
		}
		facts[i], err = kernelcheck.CheckStatic(images[i], "", argmaxEntry, launch)
		if err != nil {
			return nil, trials, fmt.Errorf("check BatchArgmax arm %d static contract: %w", i, err)
		}
		f := facts[i].Facts
		if facts[i].Target == "" || !f.EncodingsVerified || !f.ContractComplete || !f.LaunchOK ||
			(f.SASSParity != "equal" && f.SASSParity != kernelcheck.NoSASSReference) {
			return nil, trials, fmt.Errorf("BatchArgmax arm %d failed static contract: %v", i, facts[i].Diagnostics)
		}
	}
	if facts[0].Target != facts[1].Target {
		return nil, trials, errors.New("BatchArgmax receipt CUBIN targets differ")
	}
	toolHash, err := batchArgmaxExecutableDigest()
	if err != nil {
		return nil, trials, err
	}
	if err := checkLease(); err != nil {
		return nil, trials, err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	count, err := cuda.DeviceCount()
	if err != nil {
		return nil, trials, err
	}
	if count != 1 {
		return nil, trials, errors.New("BatchArgmax receipt requires exactly one CUDA device")
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		return nil, trials, err
	}
	closed := false
	defer func() {
		if !closed && !errors.Is(retErr, errBatchArgmaxReceiptOwnersRetained) {
			retErr = errors.Join(retErr, dev.Close())
		}
	}()
	uuid, err := dev.Raw().Uuid()
	if err != nil {
		return nil, trials, err
	}
	if formatBatchArgmaxGPUUUID(uuid.Bytes) != visible {
		return nil, trials, errors.New("BatchArgmax receipt observed a different physical GPU")
	}
	device, err := dev.Name()
	if err != nil {
		return nil, trials, err
	}
	driverVersion, err := driver.DriverGetVersion()
	if err != nil {
		return nil, trials, err
	}
	if err := nvml.Init(); err != nil {
		return nil, trials, err
	}
	driverDisplay, err := nvml.SystemGetDriverVersion()
	if err := errors.Join(err, nvml.Shutdown()); err != nil {
		return nil, trials, err
	}
	trials = batchArgmaxReceiptTrials{
		Schema: "llama-batch-argmax-receipt-trials/v1", Device: visible,
		Baseline: "sha256:" + pins[0], Candidate: "sha256:" + pins[1],
		Expected: batchArgmaxCampaignExpected(o.vocab),
	}
	var timing *receipt.Timing
	err = dev.WithContext(func() error {
		var err error
		timing, err = runBatchArgmaxPairsCUDA(ctx, dev, o, images, &trials, checkLease)
		return err
	})
	if err != nil {
		return nil, trials, err
	}
	if err := dev.Close(); err != nil {
		return nil, trials, err
	}
	closed = true
	if err := checkLease(); err != nil {
		return nil, trials, err
	}

	c := &receipt.Correctness{
		Workload: "batch_argmax_width_one_f32", Reference: "first_maximum_including_ties",
		Input:     receipt.InputSpec{Generator: "batch_argmax_unique_and_tied_logits_v1", N: int64(o.vocab), DType: "f32"},
		Tolerance: receipt.Tolerance{Mode: receipt.ToleranceBitExact}, Verdict: receipt.Pass,
	}
	for i, want := range trials.Expected {
		if trials.Tokens[0][i] != want || trials.Tokens[1][i] != want {
			c.Mismatches++
		}
	}
	if c.Mismatches != 0 {
		c.Verdict = receipt.Fail
	}
	check := func(name, digest string, verdict receipt.Verdict) receipt.Check {
		return receipt.Check{Name: name, DefinitionDigest: digest, Tool: "llama-infer", ToolSHA256: "sha256:" + toolHash, Verdict: verdict}
	}
	r := &receipt.Receipt{
		Format: receipt.FormatVersion, CreatedAt: time.Now().UTC().Format(time.RFC3339Nano),
		Verdict: receipt.Fail, Scope: receipt.ScopeIsolatedKernel, Correctness: c,
		Baseline:  receipt.KernelArtifact{SHA256: trials.Baseline, SourceHint: receipt.SanitizeSourceHint(o.base), Kernel: argmaxEntry, Launch: launch},
		Candidate: receipt.KernelArtifact{SHA256: trials.Candidate, SourceHint: receipt.SanitizeSourceHint(o.candidate), Kernel: argmaxEntry, Launch: launch},
		Checks: []receipt.Check{check(receipt.CheckStaticContract, receipt.StaticContractGateDigest(), receipt.Pass),
			check(receipt.CheckDeviceParity, receipt.DeviceParityGateDigest(*c), c.Verdict)},
		Extensions: receipt.Extensions{NVIDIA: &receipt.NVIDIAExtension{
			SMTarget: facts[0].Target, CUDADriverVersion: fmt.Sprintf("%d.%d", driverVersion/1000, (driverVersion%1000)/10), Baseline: facts[0].Facts, Candidate: facts[1].Facts,
		}},
	}
	if timing != nil {
		timing.DeviceName, timing.DriverVersion = device, driverDisplay
		r.Timing, r.Verdict = timing, timing.Verdict
		r.Checks = append(r.Checks, check(receipt.CheckPairedTiming, receipt.PairedTimingGateDigest(*timing), timing.Verdict))
	}
	return r, trials, nil
}

func runBatchArgmaxPairsCUDA(ctx context.Context, dev *cuda.Device, o batchArgmaxReceiptOptions, images [2][]byte, trials *batchArgmaxReceiptTrials, checkLease func() error) (_ *receipt.Timing, retErr error) {
	var owners batchArgmaxReceiptOwners
	defer func() { retErr = errors.Join(retErr, owners.close()) }()
	var fns [2]driver.Function
	for i, image := range images {
		module, err := driver.ModuleLoadData(image)
		if module != 0 {
			owners.release = append(owners.release, module.Close)
		}
		if err != nil {
			return nil, err
		}
		fns[i], err = module.Function(argmaxEntry)
		if err != nil {
			return nil, err
		}
	}
	input, err := cuda.Alloc[float32](dev, o.vocab)
	if input.Ptr() != 0 {
		owners.release = append(owners.release, input.Close)
	}
	if err != nil {
		return nil, err
	}
	result, err := cuda.Alloc[int32](dev, 1)
	if result.Ptr() != 0 {
		owners.release = append(owners.release, result.Close)
	}
	if err != nil {
		return nil, err
	}
	stream, err := dev.NewStream()
	if stream != nil {
		owners.streamClose = stream.Close
	}
	if err != nil {
		return nil, err
	}
	start, err := dev.NewEvent()
	if start != nil {
		owners.release = append(owners.release, start.Close)
	}
	if err != nil {
		return nil, err
	}
	end, err := dev.NewEvent()
	if end != nil {
		owners.release = append(owners.release, end.Close)
	}
	if err != nil {
		return nil, err
	}
	logits := make([]float32, o.vocab)
	fixture := 0
	prepare := func(test int) error {
		if err := checkLease(); err != nil {
			return err
		}
		fixture = test
		batchArgmaxCampaignLogits(logits, test)
		return input.CopyFromHost(logits)
	}
	grid, block := batchArgmaxLaunchContract().Grid.Dims, batchArgmaxLaunchContract().Block
	run := func(arm int, timed bool) (int32, time.Duration, error) {
		if err := result.CopyFromHost([]int32{-1}); err != nil {
			return 0, 0, err
		}
		if timed {
			if err := start.Record(stream); err != nil {
				return 0, 0, err
			}
		}
		if err := cuda.RawKernel(fns[arm]).Grid(grid[0], grid[1], grid[2]).
			Block(block[0], block[1], block[2]).On(stream).Launch(input, result, int32(o.vocab), int32(1)); err != nil {
			return 0, 0, err
		}
		if timed {
			if err := end.Record(stream); err != nil {
				return 0, 0, err
			}
		}
		if err := stream.Synchronize(ctx); err != nil {
			return 0, 0, err
		}
		var d time.Duration
		if timed {
			var err error
			d, err = end.ElapsedSince(start)
			if err != nil {
				return 0, 0, err
			}
		}
		var token [1]int32
		err := result.CopyToHost(token[:])
		return token[0], d, err
	}

	parityPass := true
	for i, want := range trials.Expected {
		if err := prepare(i); err != nil {
			return nil, err
		}
		for arm := range fns {
			got, _, err := run(arm, false)
			if err != nil {
				return nil, err
			}
			trials.Tokens[arm][i] = got
			parityPass = parityPass && got == want
		}
	}
	if !parityPass {
		return nil, nil
	}
	for i := range o.warmup {
		if err := prepare(i % 2); err != nil {
			return nil, err
		}
		for arm := range fns {
			got, _, err := run(arm, false)
			if err != nil {
				return nil, err
			}
			if got != trials.Expected[fixture] {
				return nil, errors.New("BatchArgmax warmup token differs from the fixture oracle")
			}
		}
	}
	// The enclosing WithContext owns the current CUDA context. Clear
	// persisting lines and disable the set-aside before each timed arm.
	reset := func() error {
		if err := driver.CtxResetPersistingL2Cache(); err != nil {
			return err
		}
		limit, err := driver.CtxGetLimit(driver.LimitPersistingL2CacheSize)
		if err != nil || limit == 0 {
			return err
		}
		return driver.CtxSetLimit(driver.LimitPersistingL2CacheSize, 0)
	}
	pairs, timing, err := measureBatchArgmaxPairs(o, prepare, reset, func(arm int) (int32, time.Duration, error) {
		return run(arm, true)
	})
	trials.Rounds = pairs
	return timing, err
}
