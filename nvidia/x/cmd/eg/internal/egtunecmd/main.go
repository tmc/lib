// Egtune plans and evaluates cross-layer persistent megakernels across shape
// buckets (-buckets 1,2,4,8) using [model.RunAutonomousFlightPipeline],
// optional real ptxas -v schedule refinement when nvcc is available, and
// [autotune.VerifiedPGOCache] lookup.
//
// Because egtune does not compile and measure kernels on a GPU, uncached runs
// are dry runs: no winner is promoted and no synthetic cubin is persisted.
//
// Usage:
//
//	egtune [-arch sm_XXa] [-device "NVIDIA H200"] [-sms N] [-buckets 1,2,4,8] [-cross-layer] [-ptxas-loop] [-pgo-cache-dir dir] [-subprocess] [-json]
package egtunecmd

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
	model "github.com/tmc/lib/nvidia/x/ir/plan"
	autotune "github.com/tmc/lib/nvidia/x/ir/rank"
	qualify "github.com/tmc/lib/nvidia/x/ir/rank"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

const dryRunMessage = "dry run: no cubin compiled or measured on GPU; no winner promoted"

var elfMagic = []byte("\x7fELF")

func Run(args []string) int {
	return run(args, os.Stdout, os.Stderr)
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("egtune", flag.ContinueOnError)
	fs.SetOutput(stderr)

	arch := fs.String("arch", "", "target GPU architecture (e.g. sm_90a, sm_100a, sm_121a; empty probes attached GPU or derives from -device)")
	device := fs.String("device", "", "target GPU product name, as nvidia-smi reports it (empty probes attached GPU)")
	sms := fs.Int("sms", 0, "streaming multiprocessor count; 0 means -device's")
	driverVer := fs.String("driver", "580.173.02", "CUDA driver version for PGO cache key")
	cudaVer := fs.String("cuda", "13.4", "CUDA toolkit version for PGO cache key")
	bucketsStr := fs.String("buckets", "1,2,4,8", "comma-separated M shape buckets")
	hidden := fs.Int("hidden", 256, "transformer hidden dimension")
	inter := fs.Int("inter", 512, "MLP intermediate dimension")
	heads := fs.Int("heads", 4, "number of attention query heads")
	kvHeads := fs.Int("kv-heads", 2, "number of key/value heads")
	beam := fs.Int("beam", 4, "structural e-graph beam width")
	crossLayer := fs.Bool("cross-layer", true, "fuse post-attention and next-layer QKV into persistent megakernel")
	ptxasLoop := fs.Bool("ptxas-loop", true, "enable closed-loop ptxas -v schedule refinement")
	pgoCacheDir := fs.String("pgo-cache-dir", "", "directory for VerifiedPGOCache persistence")
	workerSpec := fs.String("worker-spec", "", "internal flag: execute a single TuneJobSpec JSON payload and print TuneJobResult JSON")
	subprocess := fs.Bool("subprocess", false, "spawn isolated child worker process per bucket")
	jsonOut := fs.Bool("json", false, "print JSON array of TuneJobResult")

	fs.Usage = func() {
		fmt.Fprintf(stderr, "usage: egtune [-arch sm_XXa] [-device \"NVIDIA H200\"] [-sms N] [-buckets 1,2,4,8] [-cross-layer] [-ptxas-loop] [-pgo-cache-dir dir] [-subprocess] [-json]\n")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() > 0 {
		fs.Usage()
		return 2
	}

	ctx := context.Background()

	// Internal isolated worker mode (-worker-spec <json>).
	if rawSpec := strings.TrimSpace(*workerSpec); rawSpec != "" {
		var spec autotune.TuneJobSpec
		if err := json.Unmarshal([]byte(rawSpec), &spec); err != nil {
			fmt.Fprintf(stderr, "egtune: invalid -worker-spec JSON: %v\n", err)
			return 2
		}
		res, err := executeTuneJob(ctx, spec)
		if err != nil {
			fmt.Fprintf(stderr, "egtune: worker failed: %v\n", err)
			return 1
		}
		enc, err := json.Marshal(res)
		if err != nil {
			fmt.Fprintf(stderr, "egtune: marshal worker result: %v\n", err)
			return 1
		}
		_, _ = fmt.Fprintln(stdout, string(enc))
		return 0
	}

	buckets, err := parseBuckets(*bucketsStr)
	if err != nil {
		fmt.Fprintf(stderr, "egtune: %v\n", err)
		return 2
	}
	if *beam <= 0 {
		fmt.Fprintf(stderr, "egtune: invalid -beam %d (must be > 0)\n", *beam)
		return 2
	}
	if *hidden <= 0 || *inter <= 0 || *heads <= 0 || *kvHeads <= 0 || *sms < 0 {
		fmt.Fprintf(stderr, "egtune: invalid non-positive model/device dimension\n")
		return 2
	}

	targetArch := strings.TrimSpace(*arch)
	targetDevice := strings.TrimSpace(*device)
	if targetArch == "" && targetDevice != "" {
		if prof, err := devicetable.LookupProfile(targetDevice); err == nil && prof.Target != "" {
			targetArch = prof.Target
		} else if prof, err := devicetable.LookupDeviceName(targetDevice); err == nil && prof.Target != "" {
			targetArch = prof.Target
		}
	}
	if targetArch == "" || targetDevice == "" {
		if dev, err := cuda.NewDevice(0); err == nil {
			caps, cErr := dev.Caps()
			_ = dev.Close()
			if cErr == nil {
				if targetArch == "" {
					targetArch = caps.SM.ArchAccelerated().Target()
				}
				if targetDevice == "" {
					targetDevice = caps.Name
				}
			}
		}
	}
	if targetArch == "" {
		fmt.Fprintf(stderr, "egtune: -arch is required when no CUDA GPU is attached\n")
		return 2
	}
	if targetDevice == "" {
		targetDevice = targetArch
	}

	baseSpec := autotune.TuneJobSpec{
		Arch:          targetArch,
		Device:        targetDevice,
		DeviceSMs:     *sms,
		DriverVersion: strings.TrimSpace(*driverVer),
		CUDAVersion:   strings.TrimSpace(*cudaVer),
		BucketM:       buckets[0],
		HiddenSize:    *hidden,
		InterSize:     *inter,
		Heads:         *heads,
		KVHeads:       *kvHeads,
		BeamWidth:     *beam,
		CrossLayer:    *crossLayer,
		PTXASLoop:     *ptxasLoop,
		CacheDir:      strings.TrimSpace(*pgoCacheDir),
	}
	if err := baseSpec.Validate(); err != nil {
		fmt.Fprintf(stderr, "egtune: %v\n", err)
		return 2
	}

	runner := &autotune.SubprocessTuneRunner{
		EpochDaemon: autotune.NewEpochDaemon(nil),
		WorkerFunc:  executeTuneJob,
	}
	if *subprocess {
		cmd, env, err := resolveSubprocessCommand()
		if err != nil {
			fmt.Fprintf(stderr, "egtune: resolve executable: %v\n", err)
			return 1
		}
		runner.Command = cmd
		runner.Env = env
	}

	results, err := runner.RunBuckets(ctx, baseSpec, buckets)
	if err != nil {
		fmt.Fprintf(stderr, "egtune: %v\n", err)
		return 1
	}

	if *jsonOut {
		enc, err := json.MarshalIndent(results, "", "  ")
		if err != nil {
			fmt.Fprintf(stderr, "egtune: marshal results: %v\n", err)
			return 1
		}
		_, _ = stdout.Write(append(enc, '\n'))
		return 0
	}

	for _, r := range results {
		status := "retained_baseline"
		switch {
		case r.CacheHit:
			status = "cache_hit"
		case r.DryRun:
			status = "dry_run"
		case r.Promoted:
			status = "promoted"
		}
		fmt.Fprintf(stdout, "bucket M=%d status=%s schedule=%s kernel=%s ptxas_iters=%d regs=%d spills=%d holdout_ratio=%.4f p=%.4g cache_stored=%v duration_ms=%.2f\n",
			r.Spec.BucketM,
			status,
			r.WinningSchedule,
			r.KernelName,
			r.PTXASIterations,
			r.RegistersPerTh,
			r.TotalSpillBytes,
			r.Proof.HoldoutRatio,
			r.Proof.OneSidedPValue,
			r.CacheStored,
			r.DurationMs,
		)
		if r.DryRun && r.DryRunReason != "" {
			fmt.Fprintf(stdout, "  %s\n", r.DryRunReason)
		}
	}
	return 0
}

func resolveSubprocessCommand() (cmd []string, env []string, err error) {
	exe, err := os.Executable()
	if err != nil {
		return nil, nil, err
	}
	if strings.HasSuffix(exe, ".test") || flag.Lookup("test.v") != nil {
		return []string{exe, "-test.run=^TestEGTuneSubprocessHelper$"}, []string{"GO_WANT_EGTUNE_HELPER_PROCESS=1"}, nil
	}
	return []string{exe, "tune"}, nil, nil
}

func executeTuneJob(ctx context.Context, spec autotune.TuneJobSpec) (autotune.TuneJobResult, error) {
	t0 := time.Now()
	if err := spec.Validate(); err != nil {
		return autotune.TuneJobResult{}, err
	}
	norm := spec.Norm()
	cacheKey := norm.PGOCacheKey()

	var pgoCache *autotune.VerifiedPGOCache
	if norm.CacheDir != "" {
		pgoCache = autotune.NewVerifiedPGOCache(norm.CacheDir)
	}

	g, root, postPlan, nextAttnInPlan, err := buildBucketCrossLayerPlans(norm)
	if err != nil {
		return autotune.TuneJobResult{}, err
	}

	kernelName := fmt.Sprintf("egtune_m%d_kernel", norm.BucketM)
	if norm.CrossLayer {
		kernelName = fmt.Sprintf("egtune_cross_m%d_mega", norm.BucketM)
	}

	glue := cudalower.CrossLayerGlue{
		Name:               kernelName,
		LayerLPrefix:       "l0_",
		LayerNextPrefix:    "l1_",
		BridgeInput:        "xn",
		RetainBridgeOutput: true,
	}

	var ptxasCompiler qualify.PTXASCompiler
	if norm.PTXASLoop {
		ptxasCompiler = selectPTXASCompiler()
	}

	cfg := model.AutonomousPipelineConfig{
		Cache:         pgoCache,
		CacheKey:      cacheKey,
		Device:        norm.Device,
		Arch:          norm.Arch,
		DeviceSMs:     norm.DeviceSMs,
		BeamWidth:     norm.BeamWidth,
		PTXASCompiler: ptxasCompiler,
		PTXASGate: qualify.StaticGate{
			NoSpills:     true,
			MaxRegisters: qualify.HopperMaxRegistersPerTh,
			MinCTAsPerSM: 1,
		},
		MaxPTXASIters: 4,
		KernelName:    kernelName,
	}

	var req model.AutonomousEvalRequest
	if norm.CrossLayer {
		req.CrossLayerPost = postPlan
		req.CrossLayerNextAttnIn = nextAttnInPlan
		req.CrossLayerGlue = glue
	}
	req.KernelName = kernelName
	req.ActiveBatch = norm.BucketM

	pipeRes, err := model.RunAutonomousFlightPipeline(ctx, g, root, fmt.Sprintf("layer_m%d", norm.BucketM), cudalower.BF16, cfg, req)
	if err != nil {
		return autotune.TuneJobResult{}, err
	}

	res := autotune.TuneJobResult{
		Spec:       norm,
		CacheKey:   cacheKey,
		KernelName: pipeRes.KernelName,
		DurationMs: float64(time.Since(t0).Nanoseconds()) / 1e6,
	}

	if pipeRes.CacheHit && pipeRes.CachedProof != nil && bytes.HasPrefix(pipeRes.CachedCubin, elfMagic) {
		res.CacheHit = true
		res.Promoted = true
		res.WinningSchedule = pipeRes.CachedProof.CandidateName
		res.Proof = *pipeRes.CachedProof
		return res, nil
	}

	for _, ref := range pipeRes.PTXASRefinements {
		if len(ref.Iterations) > res.PTXASIterations {
			res.PTXASIterations = len(ref.Iterations)
		}
		if len(ref.Iterations) > 0 {
			last := ref.Iterations[len(ref.Iterations)-1]
			res.TotalSpillBytes += last.TotalSpillBytes
			for _, obs := range last.Observations {
				if obs.Registers > res.RegistersPerTh {
					res.RegistersPerTh = obs.Registers
				}
			}
		}
	}

	// Host-side planning does not compile an ELF cubin or measure on a GPU;
	// report an explicit dry run with no promoted winner and no cached cubin.
	res.DryRun = true
	res.DryRunReason = dryRunMessage
	res.Promoted = false
	res.CacheStored = false

	return res, nil
}

func buildBucketCrossLayerPlans(spec autotune.TuneJobSpec) (*egraph.EGraph, egraph.Id, *cudalower.Plan, *cudalower.Plan, error) {
	m := spec.BucketM
	H := spec.HiddenSize
	inter := spec.InterSize
	headDim := H / spec.Heads
	if headDim <= 0 {
		headDim = 64
	}
	qDim := spec.Heads * headDim
	kvDim := spec.KVHeads * headDim
	const eps = 1e-5

	target := spec.Arch
	umma, err := cudalower.UMMATarget(target)
	if err != nil {
		return nil, 0, nil, nil, err
	}
	if umma {
		// Use sm_90a for megakernel lowering when target is tcgen05 so
		// cross-layer persistent megakernels lower cleanly across all M buckets.
		target = "sm_90a"
	}

	b := cudalower.NewBuilder()
	attn := b.Input("attn", cudalower.BF16, m, qDim)
	x := b.Input("x", cudalower.F32, m, H)
	wO := b.Input("w_o", cudalower.BF16, H, qDim)
	hid := b.Map(cudalower.MustLambda("(add $0 $1)"), b.MatMul(attn, wO), x)
	ffnNorm := b.Cast(cudalower.BF16, b.RMSNorm(hid, b.Input("ffn_norm", cudalower.F32, H), H, eps))
	act := b.SwiGLU(b.MatMul(ffnNorm, b.Input("w_gu", cudalower.BF16, 2*inter, H)))
	down := b.Map(cudalower.MustLambda("(add $0 $1)"), b.MatMul(act, b.Input("w_down", cudalower.BF16, H, inter)), hid)
	root := b.Cast(cudalower.BF16, b.RMSNorm(down, b.Input("next_norm", cudalower.F32, H), H, eps))

	exprPost, err := cudalower.Optimize(b.G.Clone(), root)
	if err != nil {
		return nil, 0, nil, nil, fmt.Errorf("optimize post segment (M=%d): %w", m, err)
	}
	postPlan, err := cudalower.CompileFor(exprPost, fmt.Sprintf("l0_post_m%d", m), cudalower.BF16, target)
	if err != nil {
		return nil, 0, nil, nil, fmt.Errorf("compile post segment (M=%d): %w", m, err)
	}

	bNext := cudalower.NewBuilder()
	xnNext := bNext.Input("xn", cudalower.BF16, m, H)
	wQKV := bNext.Input("w_qkv", cudalower.BF16, qDim+2*kvDim, H)
	bQKV := bNext.Input("b_qkv", cudalower.F32, qDim+2*kvDim)
	qkv := bNext.Map(cudalower.MustLambda("(add $0 $1)"), bNext.MatMul(xnNext, wQKV), bQKV)
	exprNext, err := cudalower.Optimize(bNext.G, qkv)
	if err != nil {
		return nil, 0, nil, nil, fmt.Errorf("optimize nextAttnIn segment (M=%d): %w", m, err)
	}
	nextAttnInPlan, err := cudalower.CompileFor(exprNext, fmt.Sprintf("l1_attn_in_m%d", m), cudalower.F32, target)
	if err != nil {
		return nil, 0, nil, nil, fmt.Errorf("compile nextAttnIn segment (M=%d): %w", m, err)
	}
	for _, p := range []*cudalower.Plan{postPlan, nextAttnInPlan} {
		if err := p.UseSMs(spec.DeviceSMs); err != nil {
			return nil, 0, nil, nil, err
		}
	}

	return b.G, root, postPlan, nextAttnInPlan, nil
}

func selectPTXASCompiler() qualify.PTXASCompiler {
	if os.Getenv("EGTUNE_FORCE_STATIC_PTXAS") == "1" {
		return nil
	}
	nvccPath, err := exec.LookPath("nvcc")
	if err != nil || nvccPath == "" {
		return nil
	}
	return qualify.NVCCPTXASCompiler{
		NVCC:       nvccPath,
		ExtraFlags: []string{"-std=c++17", "-O3", "-lineinfo"},
	}
}

func parseBuckets(spec string) ([]int, error) {
	parts := strings.Split(spec, ",")
	var buckets []int
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		v, err := strconv.Atoi(p)
		if err != nil || v <= 0 {
			return nil, fmt.Errorf("invalid M bucket %q", p)
		}
		buckets = append(buckets, v)
	}
	if len(buckets) == 0 {
		return nil, fmt.Errorf("no M buckets specified")
	}
	return buckets, nil
}
