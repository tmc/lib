//go:build linux

package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"

	isaptx "github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func findNvdisasm() string {
	candidates := []string{
		"/usr/local/cuda-13.0/bin/nvdisasm",
		"/usr/local/cuda-13/bin/nvdisasm",
		"/usr/local/cuda/bin/nvdisasm",
		"nvdisasm",
	}
	for _, p := range candidates {
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return "nvdisasm"
}

func isArithmeticOpcode(op string) bool {
	lower := strings.ToLower(op)
	for _, prefix := range []string{
		"add", "sub", "mul", "fma", "mad", "dp4a", "shfl", "rsqrt", "div", "cvt", "ld", "st", "idp",
	} {
		if strings.HasPrefix(lower, prefix) {
			return true
		}
	}
	return false
}

// maxPCsPerBuffer bounds the records one Read returns. It is a ceiling on the
// budget's own arithmetic, not a substitute for it.
const maxPCsPerBuffer = 2048

func pcSamplingBudget(reasons int, period uint32) (cuptix.PCSamplingConfig, error) {
	if reasons < 1 {
		return cuptix.PCSamplingConfig{}, errors.New("pc sampling: empty stall reason inventory")
	}
	if period < 5 || period > 31 {
		return cuptix.PCSamplingConfig{}, fmt.Errorf("pc sampling: period exponent %d outside 5 through 31", period)
	}
	const (
		outputBytes = 2 << 20
		nameBytes   = 256
		maxNames    = 65536
	)
	stride := uint64(64) + uint64(reasons)*8
	capacity := (outputBytes/2 - 80) / stride
	// The budget above already bounds capacity so two output buffers fit in
	// MaxOutputBytes, and MaxNames is sized well past the 2*PCsPerBuffer that
	// Start requires, so the old flat cap of 512 was not derived from either.
	// Records per Read is what the drain trades against Read calls, and the
	// drain is the part of the observer effect this code controls.
	if capacity > maxPCsPerBuffer {
		capacity = maxPCsPerBuffer
	}
	if capacity < 1 {
		return cuptix.PCSamplingConfig{}, fmt.Errorf("pc sampling: %d reasons exceed the output budget", reasons)
	}
	return cuptix.PCSamplingConfig{
		Period:            period,
		WorkerSleepMS:     10,
		MaxReasons:        reasons,
		ScratchBytes:      8 << 20,
		HardwareBytes:     8 << 20,
		MaxNativeBytes:    32 << 20,
		PCsPerBuffer:      int(capacity),
		MaxOutputBytes:    outputBytes,
		MaxReads:          1 << 12,
		MaxNames:          maxNames,
		MaxNameBytes:      nameBytes,
		MaxTotalNameBytes: maxNames * nameBytes,
	}, nil
}

func queryStallReasons(cuCtx driver.Context) (inv cuptix.ReasonInventory, err error) {
	disable, err := cuptix.Enable(cuCtx)
	if err != nil {
		return cuptix.ReasonInventory{}, err
	}
	defer func() { err = errors.Join(err, disable()) }()
	return cuptix.StallReasons(cuCtx, 1<<10)
}

// pcDecodeExecutionPath identifies the route of a warmed scalar decode.
func pcDecodeExecutionPath(r *cudaRuntime) (string, error) {
	if r.phaseMark != nil {
		return "", errors.New("PC sampling: decode phase markers change dispatch")
	}
	for i, g := range r.graphs {
		wantQKV := !r.disableGraphs
		wantFFN := wantQKV && i >= 3
		if (g.qkv != nil) != wantQKV || (g.ffn != nil) != wantFFN {
			return "", fmt.Errorf("PC sampling: unexpected warmed graph state at layer %d", i)
		}
	}
	if r.disableGraphs {
		return "scalar-direct", nil
	}
	return "scalar-graph-replay", nil
}

func TestPCDecodeExecutionPath(t *testing.T) {
	r := &cudaRuntime{cudaFoundation: new(cudaFoundation), disableGraphs: true}
	if got, err := pcDecodeExecutionPath(r); err != nil || got != "scalar-direct" {
		t.Fatalf("direct route = %q, %v", got, err)
	}
	r.disableGraphs = false
	if _, err := pcDecodeExecutionPath(r); err == nil {
		t.Fatal("unwarmed graph route accepted")
	}
	for i := range r.graphs {
		r.graphs[i].qkv = new(graph.Exec)
		if i >= 3 {
			r.graphs[i].ffn = new(graph.Exec)
		}
	}
	if got, err := pcDecodeExecutionPath(r); err != nil || got != "scalar-graph-replay" {
		t.Fatalf("graph route = %q, %v", got, err)
	}
	r.phaseMark = func(string, int, int) error { return nil }
	if _, err := pcDecodeExecutionPath(r); err == nil {
		t.Fatal("phase-marked route accepted")
	}
}

func TestCUDAPCProfile(t *testing.T) {
	gate := os.Getenv("DS4_CUDA_PC_PROFILE_GATE")
	if gate == "" {
		t.Skip("DS4_CUDA_PC_PROFILE_GATE is not set")
	}
	if gate != "1" || os.Getenv("GPU_LOCK_HELD") == "" {
		t.Fatal("DS4_CUDA_PC_PROFILE_GATE=1 and a GPU lock are required")
	}
	phase := os.Getenv("DS4_CUDA_PC_PROFILE_PHASE")
	if phase == "" {
		phase = "decode"
	}
	if phase != "decode" && phase != "prefill" {
		t.Fatalf("unknown PC profile phase %q", phase)
	}
	var tokens []int
	if phase == "prefill" {
		path := os.Getenv("DS4_CUDA_PREFILL_TOKENS")
		if path == "" {
			t.Fatal("DS4_CUDA_PREFILL_TOKENS is required for prefill")
		}
		input, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		tokens, err = parsePrefillTokens(input)
		if err != nil {
			t.Fatal(err)
		}
		if len(tokens) != 2048 {
			t.Fatalf("prefill input has %d tokens, want 2048", len(tokens))
		}
	}
	modelPath := os.Getenv("DS4_MODEL")
	if modelPath == "" {
		modelPath = defaultCUDAModelPath()
	}
	if _, err := os.Stat(modelPath); err != nil {
		t.Fatalf("model not accessible: %v", err)
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Skipf("cuda device 0 not available: %v", err)
	}
	defer dev.Close()

	devName, err := dev.Name()
	if err != nil {
		t.Fatal(err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("device: %s (sm_%d%d)", devName, major, minor)

	// Retain primary context for CUPTI PC sampling
	cuCtx, err := dev.PrimaryContext()
	if err != nil {
		t.Skipf("retain primary context: %v", err)
	}
	defer cuCtx.Close()

	// Check CUPTI stall reasons
	inv, err := queryStallReasons(cuCtx.Raw())
	if err != nil {
		t.Skipf("query stall reasons: %v", err)
	}
	t.Logf("CUPTI stall reason inventory: %d reasons", len(inv.Reasons))

	// Start PC sampling before the runtime loads and JIT-compiles anything.
	// CUPTI attributes samples to a module only when it can see that module
	// load; a module compiled before this call has its kernels counted in
	// NonUsrKernelsTotalSamples instead, with no PC records delivered. An
	// earlier ordering started sampling after the warmup and attributed 364
	// of 478168 samples.
	period := uint32(16) // 2^16 = 65,536 cycles for decode
	if phase == "prefill" {
		// 2^18 cycles. The rate itself is very nearly free: across 20, 18, 16 and
		// 14 -- a 64-fold range -- the prefill's wall clock moved 0.7%, from
		// 15.66s to 15.76s. What sampling costs is attaching it, and that is
		// fixed: the same 2048 tokens take 3.7s with no sampler and 15.5s with
		// one, at any rate.
		//
		// What bounds the rate is the drain, and the drain's cost per sample is a
		// function of how much RESOLVES. A PC that resolves adds a frame per tier
		// -- PTX, each inlined frame, the CUDA source line -- on top of the SASS
		// leaf every sample gets either way. Measured by the library's own
		// benchmark on distinct offsets, that is 1012 ns and 25 allocs resolved
		// against 555 ns and 12 unresolved: about 1.8x, not the unbounded gap a
		// reading of the code suggests. The ceiling is still a property of the
		// attribution, and it still moves when the attribution does.
		//
		// It moved here. Measured against a capture that named one source file
		// and dropped the SASS for every kernel that file did not define, almost
		// nothing resolved, and 16 was clean at 27.4M samples. Against the real
		// fourteen-file unit, which decodes 100 kernels and resolves, 16 refuses
		// at Close with "final sampling output has loss or remaining PCs". The
		// earlier number was the drain timed while it was idling.
		//
		// 18 is not the answer either, and one passing run said it was. It lost a
		// single sample out of 6,850,883 on a later run -- final diagnostics clean,
		// collected dropped=1 -- and Close refuses any loss, correctly. Over six
		// runs at 18 it refused once. 20 has not lost a sample in any run: 1.7M
		// samples over 344,397 PCs.
		//
		// So depth and coverage trade against each other, and the trade is not
		// closed by narrowing the capture to one kernel: that buys back at most
		// the 1.8x above, where 16 to 20 is sixteen times the sample count. If
		// 4.9 samples per PC is not enough to put a stall reason on a source
		// line, the depth has to come from somewhere other than resolution
		// coverage.
		period = 20
	}
	// The period is the exponent of the cycle count between samples, so a
	// smaller number samples harder. What the default costs is not obvious from
	// the sample total: the ranking of kernels is settled long before the
	// per-PC depth that a stall reason on a source line needs. Sweeping this
	// against dropped, HardwareBufferFull and the workload duration is how the
	// usable ceiling gets measured rather than assumed.
	if v := os.Getenv("DS4_CUDA_PC_PROFILE_PERIOD"); v != "" {
		n, err := strconv.ParseUint(v, 10, 32)
		if err != nil {
			t.Fatalf("DS4_CUDA_PC_PROFILE_PERIOD %q: %v", v, err)
		}
		period = uint32(n)
	}
	config, err := pcSamplingBudget(len(inv.Reasons), period)
	if err != nil {
		t.Fatalf("pc sampling budget: %v", err)
	}
	if phase == "prefill" {
		config.MaxReads = 1 << 17
	}
	for _, reason := range inv.Reasons {
		config.ReasonIDs = append(config.ReasonIDs, reason.Index)
	}
	session, err := cuptix.StartPCSampling(cuCtx.Raw(), config)
	if err != nil {
		t.Fatalf("start pc sampling: %v", err)
	}

	// Instantiate runtime
	t.Logf("loading DS4 model from %s...", modelPath)
	contextSize := 1024
	if phase == "prefill" {
		contextSize = 4096
	}
	r, err := newCUDARuntime(modelPath, contextSize)
	if err != nil {
		t.Fatalf("newCUDARuntime: %v", err)
	}
	defer r.Close()

	// Warmup 1 step to trigger JIT compilation of ds4_math.cu
	t.Log("warming up 1 step to compile kernels...")
	if err := r.Eval(100, 0); err != nil {
		t.Fatalf("warmup step: %v", err)
	}
	if err := r.Reset(); err != nil {
		t.Fatalf("reset: %v", err)
	}
	if phase == "prefill" {
		// Compile the batch path while sampling is active, then discard its samples.
		if err := r.EvalBatch(tokens[:2], 0); err != nil {
			t.Fatalf("prefill warmup: %v", err)
		}
		if err := r.Reset(); err != nil {
			t.Fatalf("reset after prefill warmup: %v", err)
		}
	}

	compiled := r.MathCompiled()
	if compiled == nil {
		t.Fatal("mathCompiled is nil after warmup")
	}
	cubin := compiled.CUBIN()
	ptx := compiled.PTX()
	if len(cubin) == 0 || ptx == "" {
		t.Fatalf("compiled module missing cubin (%d bytes) or ptx (%d bytes)", len(cubin), len(ptx))
	}
	t.Logf("compiled ds4_math: cubin %d bytes, ptx %d bytes", len(cubin), len(ptx))

	// Disassemble CUBIN using nvdisasm
	nvdisasmPath := findNvdisasm()
	t.Logf("disassembling CUBIN using %s...", nvdisasmPath)
	d := sass.Disassembler{Path: nvdisasmPath, TempDir: t.TempDir()}
	disCtx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	assembly, err := d.Disassemble(disCtx, cubin, sass.Options{PrintCode: true, InlineLines: true, PTXLines: true})
	if err != nil {
		t.Fatalf("nvdisasm failed: %v", err)
	}
	t.Logf("disassembled SASS: %d bytes", len(assembly.Stdout))

	// ds4_math is ONE NVRTC compilation of thirteen .cu files included as
	// headers by a fourteenth that holds nothing but the #include lines, so its
	// PTX and SASS name all fourteen. A capture that named one of them had to
	// claim a translation unit that does not exist, and LoadCode rejected the
	// pair, correctly. cudacapture.CodeFiles.Sources represents the real unit:
	// every file present, attribution joined on base name because the paths the
	// compiler recorded are build-host paths.
	//
	// This replaces a workaround that rewrote the SASS paths to their base names
	// and dropped the sections for kernels the one named file did not define.
	// That filter made the capture loadable by making it partial, and it
	// resolved zero PCs.
	capFiles := map[string][]byte{
		"ds4_math.ptx":   []byte(ptx),
		"ds4_math.cubin": cubin,
		"ds4_math.sass":  assembly.Stdout,
		"ds4_math.cu":    []byte(cudaMathCompilationSource()),
	}
	sources := make([]string, 0, len(cudaMathFiles)+1)
	sources = append(sources, "ds4_math.cu")
	for _, name := range cudaMathFiles {
		text, err := cudaSourceFS.ReadFile(name)
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		capFiles[name] = text
		sources = append(sources, name)
	}

	cap := &cudaprof.Capture{
		Files: capFiles,
		Code: cudaprof.CodeFiles{
			Source:  "ds4_math.cu",
			Sources: sources,
			PTX:     "ds4_math.ptx",
			CUBIN:   "ds4_math.cubin",
			SASS:    "ds4_math.sass",
		},
	}

	code, err := cudaprof.LoadCode(cap)
	if err != nil {
		t.Fatalf("load code: %v", err)
	}
	t.Logf("loaded code: %d kernels decoded", len(code.Kernels))

	// Kernels this capture has source for. cuBLAS, cublasLt and CUTLASS
	// kernels run in the same context and are sampled, but they are not in
	// ds4_math.cubin and can never resolve to its PTX. Counting them in the
	// resolution denominator measures module coverage, not attribution.
	ownKernels := make(map[string]bool, len(code.Kernels))
	for _, k := range code.Kernels {
		if k != nil {
			ownKernels[k.Name] = true
		}
	}

	virtual, err := isaptx.ParseString(ptx)
	if err != nil {
		t.Fatalf("parse virtual ptx: %v", err)
	}

	for _, k := range code.Kernels {
		if k == nil {
			continue
		}
		pk := virtual.Kernel(k.Name)
		if pk != nil && len(pk.Instructions) > 0 {
			k.PTXLine = pk.Instructions[0].Line
			for _, inst := range pk.Instructions {
				if isArithmeticOpcode(inst.Opcode) {
					k.PTXLine = inst.Line
					break
				}
			}
		}
	}

	// Create pprof session
	var profBuf bytes.Buffer
	prof := cudaprof.NewSession(&profBuf)
	prof.SetMappingFile("ds4_math.cubin", fmt.Sprintf("%x", sha256.Sum256(cubin)))

	// Every stall type ProfileBridge can emit has to be declared here:
	// SetSampleTypes selects what gets written, so an undeclared type is
	// dropped silently rather than reported, and the acceptance identity
	// below would then fail for a bookkeeping reason instead of a real one.
	stallTypes := []string{
		"stall_scoreboard", "stall_wait", "stall_math", "stall_mem",
		"stall_branch", "stall_fetch", "stall_drain", "stall_dispatch",
		"stall_not_selected",
	}
	// The bridge fills PCSamples, which cudaprof writes as "pc_samples";
	// "samples" is the launch-count metric it never sets. Declaring only
	// "samples" projects the entire PC sample payload out of the profile.
	sampleTypes := append([]string{"pc_samples", "inst_executed"}, stallTypes...)
	sampleTypes = append(sampleTypes, "gpu_time")
	if err := prof.SetSampleTypes(sampleTypes...); err != nil {
		t.Fatalf("set sample types: %v", err)
	}
	if err := prof.SetDefaultSampleType("pc_samples"); err != nil {
		t.Fatalf("set default sample type: %v", err)
	}
	prof.SetPeriod("gpu_time", "nanoseconds", 1)

	ptxBase := uint64(0x200000)
	prof.AddMapping("ds4_math.ptx", "", ptxBase, ptxBase+uint64(len(ptx)))

	prof.AddComment("model: DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8")
	prof.AddComment("device: " + devName)
	prof.AddComment("measurement: hardware PC sampling")
	prof.AddComment("attribution: hardware PC samples attributed to SASS, PTX and source")

	resolver := cuptix.NewCaptureResolverFromCubin(code, cubin)
	bridge := &cuptix.ProfileBridge{
		Session:   prof,
		Inventory: inv,
		Resolver:  resolver,
	}

	var totalSamples, droppedSamples, nonUserSamples uint64
	reasonTotals := make(map[string]uint64)
	ownReasonTotals := make(map[string]uint64)
	var hardwareBufferFull bool
	crcsSeen := make(map[uint64]int)
	var ownPCs, foreignPCs int
	var foreignSamples uint64
	var pcsResolvedToPTX, totalPCs int

	kernelCounts := make(map[string]int)
	kernelSampleCounts := make(map[string]uint64)

	drainBatch := func(b cuptix.Batch) {
		if b.HardwareBufferFull != 0 {
			hardwareBufferFull = true
		}
		droppedSamples += b.DroppedSamples
		nonUserSamples += b.NonUserSamples
		if !b.Valid {
			return
		}
		totalSamples += b.TotalSamples
		for _, pc := range b.PCs {
			kernelCounts[pc.Name]++
			if pc.Name == "" {
				continue
			}
			own := ownKernels[pc.Name]
			for _, r := range pc.Reasons {
				name := inv.Lookup(r.Index)
				reasonTotals[name] += uint64(r.Samples)
				// The same count, restricted to kernels this capture compiled.
				// Every reason percentage taken over reasonTotals alone is a
				// property of the CUDA context, which also runs cuBLAS,
				// cublasLt and CUTLASS -- not a property of ds4's kernels.
				if own {
					ownReasonTotals[name] += uint64(r.Samples)
				}
				// A _not_issued companion counts a subset of the cycles its
				// base reason already counted; summing both is what made an
				// earlier capture's stall total run 1.88x the collected
				// sample count.
				if !strings.HasSuffix(strings.ToLower(name), "_not_issued") {
					kernelSampleCounts[pc.Name] += uint64(r.Samples)
				}
			}
			totalPCs++
			crcsSeen[pc.CRC]++
			if !own {
				foreignPCs++
				foreignSamples += kernelPCSamples(inv, pc)
				continue
			}
			ownPCs++
			loc := resolver.ResolvePC(cuptix.ModuleID{CRC: pc.CRC}, pc.Name, pc.Offset)
			if loc.PTXLine > 0 {
				pcsResolvedToPTX++
			}
		}
		if err := bridge.RecordBatch(context.Background(), b); err != nil {
			// Discarding this error leaves every counter below looking
			// healthy over an empty profile.
			t.Errorf("record batch: %v", err)
		}
	}

	// Sampling has been running since before the model load, so everything
	// collected up to here belongs to load, JIT and warmup. Discard it: the
	// profile below is the selected phase, and these batches would otherwise be
	// recorded into it by the first inter-step drain.
	preDecodeBatches, preDecodeSamples := 0, uint64(0)
	for {
		b, readErr := session.Read()
		if readErr != nil || !b.Valid {
			break
		}
		preDecodeBatches++
		preDecodeSamples += b.TotalSamples
		if b.RemainingPCs == 0 {
			break
		}
	}
	t.Logf("discarded %d pre-%s batches (%d samples: load, JIT, warmup)",
		preDecodeBatches, phase, preDecodeSamples)

	var executionPath string
	warmGraphs := r.graphs
	if phase == "decode" {
		executionPath, err = pcDecodeExecutionPath(r)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("decode execution path: %s", executionPath)
		prof.AddComment("decode execution path: " + executionPath)
	}

	const numTokens = 4
	t.Logf("running %s under hardware PC sampling (period exponent %d)...", phase, period)
	var stopDrain chan struct{}
	var drainResult chan error
	if phase == "prefill" {
		// A full prefill outlives the native sampling buffers. Drain while
		// EvalBatch runs; Read does not synchronize the device.
		stopDrain = make(chan struct{})
		drainResult = make(chan error, 1)
		go func() {
			ticker := time.NewTicker(20 * time.Millisecond)
			defer ticker.Stop()
			for {
				select {
				case <-stopDrain:
					drainResult <- nil
					return
				case <-ticker.C:
					for {
						b, err := session.Read()
						if err != nil {
							drainResult <- err
							return
						}
						if !b.Valid {
							break
						}
						drainBatch(b)
						if b.RemainingPCs == 0 {
							break
						}
					}
				}
			}
		}()
	}
	workloadStart := time.Now()

	if phase == "prefill" {
		if err := r.EvalBatch(tokens, 0); err != nil {
			t.Fatalf("prefill: %v", err)
		}
	} else {
		for step := 0; step < numTokens; step++ {
			tok := 1000 + step*17
			if err := r.Eval(tok, step); err != nil {
				t.Fatalf("eval step %d: %v", step, err)
			}
			// Drain any ready batches between steps
			for {
				b, readErr := session.Read()
				if readErr != nil || !b.Valid {
					break
				}
				drainBatch(b)
				if b.RemainingPCs == 0 {
					break
				}
			}
		}
	}
	if err := r.device.WithContext(func() error { return driver.CtxSynchronize() }); err != nil {
		t.Fatalf("synchronize: %v", err)
	}
	if stopDrain != nil {
		close(stopDrain)
		if err := <-drainResult; err != nil {
			t.Fatalf("drain prefill samples: %v", err)
		}
	}
	workloadDur := time.Since(workloadStart)
	if phase == "decode" {
		got, err := pcDecodeExecutionPath(r)
		if err != nil || got != executionPath || r.graphs != warmGraphs {
			t.Fatalf("decode execution path changed: before %s, after %s (%v)", executionPath, got, err)
		}
	}
	t.Logf("%s completed in %v", phase, workloadDur)

	// Stop sampling and drain
	if err := session.Stop(); err != nil {
		t.Fatalf("stop pc sampling: %v", err)
	}

	for {
		batch, readErr := session.Read()
		drainBatch(batch)
		if readErr != nil {
			t.Fatalf("read batch: %v", readErr)
		}
		if batch.RemainingPCs == 0 {
			break
		}
	}
	if err := session.Close(); err != nil {
		if final, ok := session.Final(); ok {
			t.Logf("final sampling diagnostics: dropped=%d remaining=%d hardware_full=%d", final.DroppedSamples, final.RemainingPCs, final.HardwareBufferFull)
		}
		t.Logf("collected sampling diagnostics: dropped=%d hardware_full=%v", droppedSamples, hardwareBufferFull)
		t.Fatalf("close session: %v", err)
	}
	if final, ok := session.Final(); ok {
		drainBatch(final)
	}

	resolution := float64(0)
	if ownPCs > 0 {
		resolution = float64(pcsResolvedToPTX) / float64(ownPCs)
	}

	t.Logf("PC sampling results:")
	t.Logf("  total samples:    %d", totalSamples)
	t.Logf("  unique PCs:       %d", totalPCs)
	t.Logf("  ds4_math PCs:     %d", ownPCs)
	t.Logf("  resolved to PTX:  %d of %d (%.1f%%)", pcsResolvedToPTX, ownPCs, 100.0*resolution)
	t.Logf("  resolver CUBINCRC: %#x (0 disables the module guard)", resolver.CUBINCRC)
	for crc, n := range crcsSeen {
		t.Logf("  module CRC %#x: %d PCs", crc, n)
	}
	t.Logf("  foreign PCs:      %d (%d samples; cuBLAS/cublasLt/CUTLASS, no PTX here)", foreignPCs, foreignSamples)
	t.Logf("  dropped samples:  %d", droppedSamples)
	t.Logf("  hw buffer full:   %v", hardwareBufferFull)
	t.Logf("  non-user samples: %d", nonUserSamples)
	for k, count := range kernelCounts {
		t.Logf("  kernel %q: %d PCs, %d samples", k, count, kernelSampleCounts[k])
	}

	prof.SetTimespan(workloadStart, workloadDur)
	if err := prof.Close(); err != nil {
		t.Fatalf("close profiler session: %v", err)
	}

	parsedProf, err := profile.ParseData(profBuf.Bytes())
	if err != nil {
		t.Fatalf("parse generated profile: %v", err)
	}
	cap.Profile = parsedProf

	// Acceptance identity. Every base (non-companion) PC sample must land in
	// exactly one bucket: a stall type the bridge models, inst_executed (the
	// scheduler selected the warp), or the unmapped tally under its own name.
	// If the three do not sum to the "samples" total, a reason is being
	// dropped, double counted, or classified twice -- and no instruction-level
	// claim from this capture is safe until that is explained.
	var baseReasonSum uint64
	for name, n := range reasonTotals {
		if !strings.HasSuffix(strings.ToLower(name), "_not_issued") {
			baseReasonSum += n
		}
	}
	// The native reason ledger, by CUPTI's own names. The modelled stall
	// types are unions -- stall_scoreboard covers both short_scoreboard and
	// long_scoreboard, and only the long one is the memory-dependency term --
	// so a claim about what the workload waits on cannot be read off the
	// sample types alone. Emit the ledger or it exists only in this function.
	reasonNames := make([]string, 0, len(reasonTotals))
	for name := range reasonTotals {
		reasonNames = append(reasonNames, name)
	}
	sort.Slice(reasonNames, func(i, j int) bool {
		return reasonTotals[reasonNames[i]] > reasonTotals[reasonNames[j]]
	})
	// Two populations, printed side by side, because a percentage is only
	// meaningful with its subject named. "all" is every sampled kernel in the
	// CUDA context, cuBLAS and cublasLt and CUTLASS included; "ds4" is only the
	// kernels compiled from ds4_math.cu. A reason share quoted off the first
	// column describes the context this process happened to run, not ds4.
	var allBase, ownBase uint64
	for _, name := range reasonNames {
		if strings.HasSuffix(strings.ToLower(name), "_not_issued") {
			continue
		}
		allBase += reasonTotals[name]
		ownBase += ownReasonTotals[name]
	}
	pct := func(v, total uint64) float64 {
		if total == 0 {
			return 0
		}
		return 100.0 * float64(v) / float64(total)
	}
	t.Logf("native reason ledger (%d reasons); base-reason totals: all %d, ds4 %d",
		len(reasonNames), allBase, ownBase)
	t.Logf("  %-48s %12s %7s %12s %7s", "reason", "all", "%", "ds4", "%")
	for _, name := range reasonNames {
		a, o := reasonTotals[name], ownReasonTotals[name]
		if strings.HasSuffix(strings.ToLower(name), "_not_issued") {
			// Companions are excluded from both denominators above, so
			// printing a share for them would divide by the wrong total.
			t.Logf("  %-48s %12d %7s %12d %7s", name, a, "-", o, "-")
			continue
		}
		t.Logf("  %-48s %12d %6.2f%% %12d %6.2f%%", name, a, pct(a, allBase), o, pct(o, ownBase))
	}
	if allBase != ownBase {
		t.Logf("  the two columns differ by %d base samples (%.2f%% of all): every "+
			"reason share quoted without a column named is ambiguous by that much",
			allBase-ownBase, pct(allBase-ownBase, allBase))
	}

	// CUPTI counts non-user kernel samples in TotalSamples but never delivers
	// them as PC records, so they are the third term here, not a discrepancy.
	if baseReasonSum+nonUserSamples != totalSamples {
		t.Errorf("base reasons %d + non-user %d = %d != CUPTI total_samples %d (delta %d)",
			baseReasonSum, nonUserSamples, baseReasonSum+nonUserSamples, totalSamples,
			int64(baseReasonSum+nonUserSamples)-int64(totalSamples))
	}
	userFraction := float64(0)
	if totalSamples > 0 {
		userFraction = float64(baseReasonSum) / float64(totalSamples)
	}
	// Reported, not gated: there is no established floor for how much of a ds4
	// decode should land in NVRTC-compiled user kernels. A PTX resolution rate
	// is a percentage of the PCs that arrived, and says nothing about this.
	t.Logf("user-kernel samples: %d of %d (%.3f%%); non-user %d",
		baseReasonSum, totalSamples, 100*userFraction, nonUserSamples)

	byType := make(map[string]int64, len(parsedProf.SampleType))
	for i, st := range parsedProf.SampleType {
		for _, smp := range parsedProf.Sample {
			byType[st.Type] += smp.Value[i]
		}
	}
	var stallSum int64
	for _, name := range stallTypes {
		stallSum += byType[name]
	}
	var unmappedBase, unmappedCompanion int64
	for name, n := range bridge.UnmappedStalls {
		if strings.HasSuffix(strings.ToLower(name), "_not_issued") {
			unmappedCompanion += n
			continue
		}
		unmappedBase += n
	}
	accepted := stallSum + byType["inst_executed"] + unmappedBase

	t.Logf("acceptance identity (%s arm):", phase)
	for _, name := range stallTypes {
		t.Logf("  %-22s %d", name, byType[name])
	}
	t.Logf("  %-22s %d", "inst_executed", byType["inst_executed"])
	t.Logf("  %-22s %d", "unmapped (base)", unmappedBase)
	for name, n := range bridge.UnmappedStalls {
		t.Logf("      %q: %d", name, n)
	}
	t.Logf("  %-22s %d", "= accepted", accepted)
	t.Logf("  %-22s %d", "pc_samples (profile)", byType["pc_samples"])
	t.Logf("  %-22s %d (excluded: subset of the base reasons)", "companions", unmappedCompanion)
	if accepted != byType["pc_samples"] {
		t.Errorf("acceptance identity failed: stalls+inst_executed+unmapped = %d, samples = %d (delta %d)",
			accepted, byType["pc_samples"], accepted-byType["pc_samples"])
	}

	profileTokens := numTokens
	if phase == "prefill" {
		profileTokens = len(tokens)
	}
	meta := map[string]any{
		"phase":                          phase,
		"created":                        time.Now().UTC().Format(time.RFC3339),
		"device":                         devName,
		"architecture":                   fmt.Sprintf("sm_%d%d", major, minor),
		"tokens":                         profileTokens,
		"duration_ms":                    workloadDur.Milliseconds(),
		"total_samples":                  totalSamples,
		"unique_pcs":                     totalPCs,
		"pcs_resolved":                   pcsResolvedToPTX,
		"resolution_percent":             100.0 * resolution,
		"dropped_samples":                droppedSamples,
		"acceptance_accepted":            accepted,
		"acceptance_samples":             byType["pc_samples"],
		"acceptance_stalls":              stallSum,
		"acceptance_inst_executed":       byType["inst_executed"],
		"acceptance_unmapped_base":       unmappedBase,
		"acceptance_companions_excluded": unmappedCompanion,
		"base_reason_sum":                baseReasonSum,
		"reason_samples":                 reasonTotals,
		"ds4_reason_samples":             ownReasonTotals,
	}
	if phase == "decode" {
		meta["execution_path"] = executionPath
	}
	metaBytes, _ := json.MarshalIndent(meta, "", "  ")
	cap.Metadata = metaBytes

	// Write to destination
	outFile := os.Getenv("DS4_CUDA_PC_PROFILE_OUTPUT")
	var fOut *os.File
	if outFile != "" {
		fOut, err = os.OpenFile(outFile, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0666)
	} else {
		outDir := filepath.Join(os.Getenv("HOME"), "tmp")
		_ = os.MkdirAll(outDir, 0755)
		outFile = filepath.Join(outDir, "ds4-"+phase+"-pcsampled.pprof")
		fOut, err = os.Create(outFile)
	}
	if err != nil {
		t.Fatalf("create %s: %v", outFile, err)
	}
	if err := cudaprof.Write(fOut, cap); err != nil {
		fOut.Close()
		t.Fatalf("write capture: %v", err)
	}
	if err := fOut.Close(); err != nil {
		t.Fatalf("close output: %v", err)
	}

	t.Logf("successfully wrote PC-attributed profile to %s (%d bytes)", outFile, len(profBuf.Bytes()))

	if totalSamples == 0 {
		t.Fatal("expected >0 PC samples")
	}
	if resolution < 0.95 {
		t.Errorf("PTX resolution %.1f%% of %d ds4_math PCs below 95%% threshold", 100.0*resolution, ownPCs)
	}
}

// kernelPCSamples reports the base-reason sample total for one PC. The
// _not_issued companions count a subset of the cycles their base reason
// already counted, so including them would double the total.
func kernelPCSamples(inv cuptix.ReasonInventory, pc cuptix.PC) uint64 {
	var n uint64
	for _, r := range pc.Reasons {
		if !strings.HasSuffix(strings.ToLower(inv.Lookup(r.Index)), "_not_issued") {
			n += uint64(r.Samples)
		}
	}
	return n
}
