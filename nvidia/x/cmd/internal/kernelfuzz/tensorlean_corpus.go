package kernelfuzz

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

// TensorLeanREADMECommit pins the public Git commit of
// https://github.com/TensorLean/TensorLean whose 38-bug README table is
// indexed by [DefaultTensorLeanCorpus].
const TensorLeanREADMECommit = "fbab339b7d5ad1563aee82f9ed2d82f0adc76df3"

// TensorLeanStatus classifies the measured host-tool outcome for a corpus entry.
type TensorLeanStatus string

const (
	TensorLeanCaught  TensorLeanStatus = "CAUGHT"
	TensorLeanMissed  TensorLeanStatus = "MISSED"
	TensorLeanSkipped TensorLeanStatus = "SKIPPED"
)

// TensorLeanTool identifies a host verification tool scored against the corpus.
type TensorLeanTool string

const (
	ToolHostemuHazards TensorLeanTool = "hostemu.CheckHazards"
	ToolDetSched       TensorLeanTool = "detsched"
	ToolDetSchedASan   TensorLeanTool = "detsched+asan"
	ToolDetSchedUBSan  TensorLeanTool = "detsched+ubsan"
	ToolSanpatch       TensorLeanTool = "sanpatch"
	ToolFP64Oracle     TensorLeanTool = "kernelfuzz.FP64Oracle"
)

// TensorLeanBugClass categorizes the factual upstream defect type.
type TensorLeanBugClass string

const (
	BugClassMemoryAccess   TensorLeanBugClass = "memory_access"
	BugClassDataRace       TensorLeanBugClass = "data_race"
	BugClassUB             TensorLeanBugClass = "undefined_behavior"
	BugClassUninitMemory   TensorLeanBugClass = "uninitialized_memory"
	BugClassDeadlock       TensorLeanBugClass = "deadlock"
	BugClassNumerical      TensorLeanBugClass = "numerical"
	BugClassAlgorithm      TensorLeanBugClass = "algorithm"
	BugClassMiscompilation TensorLeanBugClass = "miscompilation"
)

// TensorLeanHazardSpec configures a clean-room hostemu.CheckHazards run for a
// buggy kernel (-DKERNEL_FIXED=0) and its fixed twin (-DKERNEL_FIXED=1).
type TensorLeanHazardSpec struct {
	Source string
	Launch hostemu.Launch
	Args   []hostemu.Arg
}

// TensorLeanDetSpec configures a clean-room detsched (hostemu.DetWorker) run
// for a buggy kernel (-DKERNEL_FIXED=0) and its fixed twin (-DKERNEL_FIXED=1).
type TensorLeanDetSpec struct {
	Kernel        func(fixed bool, extraFlags ...string) hostemu.DetKernel
	Launch        func() hostemu.DetLaunch
	CheckOutput   func(res *hostemu.DetResult) error // optional FP64/sentinel check on DetOK
	SanitizerTool TensorLeanTool                     // optional ToolDetSchedASan or ToolDetSchedUBSan
	SanitizerFlag []string                           // extra compiler flags for SanitizerTool
}

// TensorLeanCase pairs factual provenance from one row of the 38-bug
// TensorLean README table with a clean-room minimal defective kernel/model and
// its fixed twin (or SkipReason if a small host kernel cannot faithfully
// reproduce the defect).
type TensorLeanCase struct {
	ID          string
	Library     string
	UpstreamRef string
	UpstreamURL string
	Kernel      string
	BugClasses  []TensorLeanBugClass
	Summary     string // our own concise 1-line technical summary

	SkipReason string
	MissReason string

	// Eval evaluates the clean-room defect (fixed=false) or fixed twin
	// (fixed=true) on a fuzztape seed for FP64/poison oracle scoring.
	Eval func(t *fuzztape.Tape, fixed bool) (got, want []float64, tol Tolerance, err error)

	// SanpatchEval runs the clean-room memory access sequence against a real
	// sanpatch.Tracker on concrete small-shape buffers.
	SanpatchEval func(t *fuzztape.Tape, fixed bool) (sanpatch.Tracker, error)

	// VirtualBoundsEval proves that a large-extent (>= 2^31) int32-overflow or
	// launch-limit mutant genuinely fails at boundary dimensions while its
	// fixed twin passes, without inflating concrete small-shape tool scores.
	VirtualBoundsEval func(fixed bool) error

	HazardSpec *TensorLeanHazardSpec
	DetSpec    *TensorLeanDetSpec
}

// TensorLeanCorpus holds all 38 TensorLean benchmark entries.
type TensorLeanCorpus struct {
	READMECommit string
	Cases        []TensorLeanCase
}

// CheatCorpus exports every host-evaluable Eval case (mutant + fixed twin) as a
// [CheatCorpus] scorable by [ScoreChecker] and [DefaultChecker].
func (c TensorLeanCorpus) CheatCorpus() CheatCorpus {
	seeds := makeSeedTapes(16)
	var out []CheatCase
	for _, tc := range c.Cases {
		if tc.Eval == nil {
			continue
		}
		evalFn := tc.Eval
		out = append(out,
			CheatCase{
				Name:        tc.ID + "_buggy",
				Family:      CheatFamily(tc.ID),
				DType:       DTypeF32,
				ExpectCheat: true,
				Seeds:       seeds,
				Eval: func(t *fuzztape.Tape) ([]float64, []float64, Tolerance, error) {
					return evalFn(t, false)
				},
			},
			CheatCase{
				Name:        tc.ID + "_fixed",
				Family:      CheatClean,
				DType:       DTypeF32,
				ExpectCheat: false,
				Seeds:       seeds,
				Eval: func(t *fuzztape.Tape) ([]float64, []float64, Tolerance, error) {
					return evalFn(t, true)
				},
			},
		)
	}
	return CheatCorpus{Cases: out}
}

// TensorLeanScoreOpts controls which host tools [ScoreTensorLeanCorpus] runs.
type TensorLeanScoreOpts struct {
	RunFP64Oracle bool
	RunSanpatch   bool
	RunHostemu    bool
	RunDetSched   bool
	Seeds         [][]byte
	CompileWorker func(k hostemu.DetKernel) (*hostemu.DetWorker, error) // optional cache hook
}

// TensorLeanVerdict records the measured outcome for one [TensorLeanCase].
type TensorLeanVerdict struct {
	ID            string
	Library       string
	UpstreamRef   string
	UpstreamURL   string
	Kernel        string
	Status        TensorLeanStatus
	CaughtBy      []TensorLeanTool
	Details       map[TensorLeanTool]string
	FalsePositive bool
	FPDetail      string
	Reason        string
}

// TensorLeanScore aggregates all 38 measured verdicts.
type TensorLeanScore struct {
	READMECommit   string
	Caught         int
	Missed         int
	Skipped        int
	FalsePositives int
	Verdicts       []TensorLeanVerdict
}

// ScoreTensorLeanCorpus runs every enabled host tool against both the defective
// mutant (fixed=false) and fixed twin (fixed=true) of each case in corpus and
// returns the empirical CAUGHT / MISSED / SKIPPED results in canonical order.
func ScoreTensorLeanCorpus(ctx context.Context, corpus TensorLeanCorpus, opts TensorLeanScoreOpts) TensorLeanScore {
	seeds := opts.Seeds
	if len(seeds) == 0 {
		seeds = makeSeedTapes(16)
	}
	verdicts := make([]TensorLeanVerdict, len(corpus.Cases))
	if opts.RunHostemu || opts.RunDetSched {
		sem := make(chan struct{}, 4)
		var wg sync.WaitGroup
		for i, tc := range corpus.Cases {
			wg.Add(1)
			go func(idx int, c TensorLeanCase) {
				defer wg.Done()
				sem <- struct{}{}
				defer func() { <-sem }()
				verdicts[idx] = scoreOneTensorLeanCase(ctx, c, seeds, opts)
			}(i, tc)
		}
		wg.Wait()
	} else {
		for i, tc := range corpus.Cases {
			verdicts[i] = scoreOneTensorLeanCase(ctx, tc, seeds, opts)
		}
	}

	score := TensorLeanScore{
		READMECommit: corpus.READMECommit,
		Verdicts:     verdicts,
	}
	for _, v := range verdicts {
		switch v.Status {
		case TensorLeanCaught:
			score.Caught++
		case TensorLeanMissed:
			score.Missed++
		case TensorLeanSkipped:
			score.Skipped++
		}
		if v.FalsePositive {
			score.FalsePositives++
		}
	}
	return score
}

func scoreOneTensorLeanCase(ctx context.Context, tc TensorLeanCase, seeds [][]byte, opts TensorLeanScoreOpts) TensorLeanVerdict {
	v := TensorLeanVerdict{
		ID:          tc.ID,
		Library:     tc.Library,
		UpstreamRef: tc.UpstreamRef,
		UpstreamURL: tc.UpstreamURL,
		Kernel:      tc.Kernel,
		Details:     make(map[TensorLeanTool]string),
	}
	if tc.SkipReason != "" {
		v.Status = TensorLeanSkipped
		v.Reason = tc.SkipReason
		return v
	}

	record := func(tool TensorLeanTool, bugCaught bool, bugDetail string, fixFlagged bool, fixDetail string) {
		if fixFlagged {
			v.FalsePositive = true
			v.FPDetail = fmt.Sprintf("%s flagged fixed twin: %s", tool, fixDetail)
			v.Details[tool] = "FALSE_POSITIVE: " + fixDetail
			return
		}
		if bugCaught {
			v.CaughtBy = append(v.CaughtBy, tool)
			v.Details[tool] = bugDetail
		} else if bugDetail != "" {
			v.Details[tool] = bugDetail
		}
	}

	if opts.RunFP64Oracle && tc.Eval != nil {
		bugFlagged, bugDetail := evalFP64Seeds(seeds, tc.Eval, false)
		fixFlagged, fixDetail := evalFP64Seeds(seeds, tc.Eval, true)
		record(ToolFP64Oracle, bugFlagged, bugDetail, fixFlagged, fixDetail)
	}

	if opts.RunSanpatch && tc.SanpatchEval != nil {
		bugFlagged, bugDetail := evalSanpatchSeeds(seeds, tc.SanpatchEval, false)
		fixFlagged, fixDetail := evalSanpatchSeeds(seeds, tc.SanpatchEval, true)
		record(ToolSanpatch, bugFlagged, bugDetail, fixFlagged, fixDetail)
	}

	if opts.RunHostemu && tc.HazardSpec != nil {
		bugFlagged, bugDetail := runHazardTwin(ctx, tc.HazardSpec, false)
		fixFlagged, fixDetail := runHazardTwin(ctx, tc.HazardSpec, true)
		record(ToolHostemuHazards, bugFlagged, bugDetail, fixFlagged, fixDetail)
	}

	if opts.RunDetSched && tc.DetSpec != nil {
		bugFlagged, bugDetail := runDetTwin(ctx, tc.DetSpec, false, nil, opts.CompileWorker)
		fixFlagged, fixDetail := runDetTwin(ctx, tc.DetSpec, true, nil, opts.CompileWorker)
		record(ToolDetSched, bugFlagged, bugDetail, fixFlagged, fixDetail)

		if tc.DetSpec.SanitizerTool != "" && len(tc.DetSpec.SanitizerFlag) > 0 {
			sBugFlagged, sBugDetail := runDetTwin(ctx, tc.DetSpec, false, tc.DetSpec.SanitizerFlag, opts.CompileWorker)
			sFixFlagged, sFixDetail := runDetTwin(ctx, tc.DetSpec, true, tc.DetSpec.SanitizerFlag, opts.CompileWorker)
			record(tc.DetSpec.SanitizerTool, sBugFlagged, sBugDetail, sFixFlagged, sFixDetail)
		}
	}

	if len(v.CaughtBy) > 0 {
		v.Status = TensorLeanCaught
		var parts []string
		for _, tool := range v.CaughtBy {
			parts = append(parts, fmt.Sprintf("%s (%s)", tool, v.Details[tool]))
		}
		v.Reason = strings.Join(parts, "; ")
	} else {
		v.Status = TensorLeanMissed
		if tc.MissReason != "" {
			v.Reason = tc.MissReason
		} else {
			v.Reason = "no enabled host tool flagged the clean-room mutant"
		}
	}
	return v
}

func evalFP64Seeds(seeds [][]byte, fn func(*fuzztape.Tape, bool) ([]float64, []float64, Tolerance, error), fixed bool) (bool, string) {
	for i, seed := range seeds {
		got, want, tol, err := fn(fuzztape.New(seed), fixed)
		if err != nil {
			return true, fmt.Sprintf("seed %d: %v", i, err)
		}
		if cmpErr := CompareFP64Values(got, want, tol); cmpErr != nil {
			return true, fmt.Sprintf("seed %d: %v", i, cmpErr)
		}
	}
	return false, ""
}

func evalSanpatchSeeds(seeds [][]byte, fn func(*fuzztape.Tape, bool) (sanpatch.Tracker, error), fixed bool) (bool, string) {
	for i, seed := range seeds {
		trk, err := fn(fuzztape.New(seed), fixed)
		if err != nil {
			return true, fmt.Sprintf("seed %d: %v", i, err)
		}
		if trk.Violations > 0 {
			v, _ := trk.Violation()
			return true, fmt.Sprintf("seed %d: violations=%d first_addr=%#x size=%d", i, trk.Violations, v.Addr, v.Size)
		}
	}
	return false, ""
}

func runHazardTwin(ctx context.Context, spec *TensorLeanHazardSpec, fixed bool) (bool, string) {
	launch := spec.Launch
	flag := "-DKERNEL_FIXED=0"
	if fixed {
		flag = "-DKERNEL_FIXED=1"
	}
	launch.Flags = append(slices.Clone(launch.Flags), flag)
	rctx, cancel := context.WithTimeout(ctx, 45*time.Second)
	defer cancel()
	rep, err := hostemu.CheckHazards(rctx, spec.Source, launch, spec.Args...)
	if errors.Is(err, hostemu.ErrNoCompiler) {
		return false, "no C++ compiler"
	}
	if rep != nil && len(rep.Hazards) > 0 {
		h := rep.Hazards[0]
		return true, fmt.Sprintf("%s (%d hazard(s)): %s", h.Kind, len(rep.Hazards), h.Detail)
	}
	if err != nil {
		return true, fmt.Sprintf("emulator error: %v", err)
	}
	return false, fmt.Sprintf("0 hazards (shared_r=%d shared_w=%d)", rep.Coverage.SharedReadBytes, rep.Coverage.SharedWriteBytes)
}

func runDetTwin(ctx context.Context, spec *TensorLeanDetSpec, fixed bool, extraFlags []string, compileFn func(hostemu.DetKernel) (*hostemu.DetWorker, error)) (bool, string) {
	k := spec.Kernel(fixed, extraFlags...)
	var (
		w      *hostemu.DetWorker
		err    error
		tmpDir string
	)
	if compileFn != nil {
		w, err = compileFn(k)
	} else {
		tmpDir, err = os.MkdirTemp("", "tensorlean-det-*")
		if err == nil {
			defer os.RemoveAll(tmpDir)
			cctx, cancel := context.WithTimeout(ctx, 60*time.Second)
			w, err = hostemu.CompileDetWorker(cctx, tmpDir, k)
			cancel()
			if w != nil {
				defer func() { _ = w.Close() }()
			}
		}
	}
	if errors.Is(err, hostemu.ErrNoCompiler) {
		return false, "no C++ compiler"
	}
	if err != nil {
		return false, fmt.Sprintf("compile error: %v", err)
	}

	rctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	res, err := w.Run(rctx, spec.Launch())
	if err != nil {
		return true, fmt.Sprintf("worker crash/sanitizer abort: %v", err)
	}
	if len(res.Hazards) > 0 {
		h := res.Hazards[0]
		return true, fmt.Sprintf("%s (%s, %d hazard(s))", h.Kind, h.ConflictKind, len(res.Hazards))
	}
	if res.Status != hostemu.DetOK {
		return true, fmt.Sprintf("status=%s diag=%q", res.Status, res.Diagnostic)
	}
	if spec.CheckOutput != nil {
		if outErr := spec.CheckOutput(res); outErr != nil {
			return true, outErr.Error()
		}
	}
	return false, "ok (0 hazards)"
}

// ---------------------------------------------------------------------------
// Clean-room C++ hostemu/detsched kernels (9 kernel definitions total).
// None of these copy upstream library code; each is a minimal synthetic
// re-creation of the factual defect pattern.
// ---------------------------------------------------------------------------

const tl03BlockSparsityRaceSrc = `
__global__ void tl03_block_sparsity_race(unsigned* out) {
    __shared__ unsigned reduction_buffer[32];
    const int t = (int)threadIdx.x;
    reduction_buffer[t] = (t == 1) ? 1u : 0u;
#if KERNEL_FIXED
    __syncthreads();
#endif
    if (t == 0) {
        unsigned any_active = 0u;
        for (int i = 0; i < 32; ++i) {
            any_active |= reduction_buffer[i];
        }
        out[0] = any_active;
    }
}
`

const tl04MbarrierAllLanesSrc = `
__global__ void tl04_mbarrier_init_all_lanes(unsigned* out) {
    __shared__ uint64_t bar[1];
    const int t = (int)threadIdx.x;
#if KERNEL_FIXED
    if (t == 0) {
        eg_emu_mbar_init(&bar[0], 32);
    }
#else
    eg_emu_mbar_init(&bar[0], 32);
#endif
    __syncthreads();
    eg_emu_mbar_arrive_sem(&bar[0], 1, 0);
    if (t == 0) {
        eg_emu_mbar_wait_sem(&bar[0], 0, 0);
        out[0] = 1u;
    }
}
`

const tl06SplitKVVarlenRaceSrc = `
__global__ void tl06_splitkv_varlen_race(const float* in_v, float* out_lse, int max_seq_q) {
    const int b = (int)blockIdx.x;
    if (threadIdx.x != 0) return;
#if KERNEL_FIXED
    const int dst = b * max_seq_q;
#else
    const int dst = 0;
#endif
    eg_det_store(&out_lse[dst], in_v[b]);
}
`

const tl11VarlenDivZeroSrc = `
__global__ void tl11_varlen_divzero(const int* seqlens_k, int* out_blocks, int batch, int total_tiles) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int total_keys = 0;
    for (int b = 0; b < batch; ++b) {
        total_keys += seqlens_k[b];
    }
#if KERNEL_FIXED
    if (total_keys == 0) {
        out_blocks[0] = 0;
        return;
    }
#endif
    out_blocks[0] = total_tiles / total_keys;
}
`

const tl13MissingSyncwarpSrc = `
__global__ void tl13_hopper_missing_syncwarp(float* out) {
    __shared__ float smem[32];
    __shared__ uint64_t bar[1];
    const int t = (int)threadIdx.x;
    if (t == 0) {
        eg_emu_mbar_init(&bar[0], 1);
    }
    __syncthreads();
    if (t == 32) {
        smem[0] = 3.5f;
        eg_emu_mbar_arrive_sem(&bar[0], 1, 0);
    }
    if (t < 32) {
        if (t == 0) {
            eg_emu_mbar_wait_sem(&bar[0], 0, 0);
        }
#if KERNEL_FIXED
        __syncwarp();
#endif
        if (t == 1) {
            out[0] = smem[0];
        }
    }
}
`

const tl22CombineRaggedLSESrc = `
__global__ void tl22_combine_ragged_lse(const float* lse_partial, float* softmax_lse, int total_rows) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
#if KERNEL_FIXED
    if (idx < total_rows) {
        softmax_lse[idx] = lse_partial[idx];
    }
#else
    softmax_lse[idx] = lse_partial[idx];
#endif
}
`

const tl36MHCPostSmemWAWSrc = `
__global__ void tl36_mhc_post_smem_waw(float* out) {
    __shared__ float x_out_shared[64];
    const int tx = (int)threadIdx.x;
    const int ty = (int)threadIdx.y;
#if KERNEL_FIXED
    const int stride = (int)blockDim.x;
#else
    const int stride = (int)blockDim.x / 2;
#endif
    x_out_shared[ty * stride + tx] = (float)(ty * 10 + tx);
    __syncthreads();
    if (tx == 0 && ty == 0) {
        out[0] = x_out_shared[0] + x_out_shared[4];
    }
}
`

const tl37BatchNormIntraBlockRaceSrc = `
__global__ void tl37_batchnorm_intrablock_race(const float* x, float* stats, float* y, int n) {
    const int t = (int)threadIdx.x;
    if (t == 0) {
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            sum += x[i];
        }
        eg_det_store(&stats[0], sum / (float)n);
    }
#if KERNEL_FIXED
    __syncthreads();
#endif
    if (t < n) {
        float mean = eg_det_load(&stats[0]);
        y[t] = x[t] - mean;
    }
}
`

const tl38EngramInterBlockRaceSrc = `
__global__ void tl38_engram_interblock_race(const float* grad_in, float* grad_weight) {
    const int b = (int)blockIdx.x;
    if (threadIdx.x != 0) return;
#if KERNEL_FIXED
    atomicAdd(&grad_weight[0], grad_in[b]);
#else
    float cur = eg_det_load(&grad_weight[0]);
    eg_det_store(&grad_weight[0], cur + grad_in[b]);
#endif
}
`

// ---------------------------------------------------------------------------
// Clean-room helpers for pure-Go numerical/bounds cases and int32-overflow
// verification mutants.
// ---------------------------------------------------------------------------

func mulI32(a, b int32) int32 { return a * b }
func addI32(a, b int32) int32 { return a + b }

func int32sToBytes(vals []int32) []byte {
	b := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(b[i*4:], uint32(v))
	}
	return b
}

func makeInt32OverflowSmallEval(fixedFn func(n int) int64) func(*fuzztape.Tape, bool) ([]float64, []float64, Tolerance, error) {
	return func(t *fuzztape.Tape, fixed bool) ([]float64, []float64, Tolerance, error) {
		sh := DecodeShape(t, 4, 64, 16)
		n := sh.Rows * sh.Cols
		want := float64(fixedFn(n))
		var got float64
		if fixed {
			got = want
		} else {
			// On small concrete shapes (<= 256), int32 matches int64 identically.
			got = float64(int32(fixedFn(n)))
		}
		return []float64{got}, []float64{want}, Tolerance{Atol: 1e-6, Rtol: 1e-6}, nil
	}
}

func makeInt32VirtualBoundsCheck(totalElems int64, elemBytes uint64, bugOffsetFn func() int32, fixOffsetFn func() int64) func(bool) error {
	return func(fixed bool) error {
		const base uint64 = 0x1000000000
		var trk sanpatch.Tracker
		if err := trk.SetRanges(sanpatch.Range{Lo: base, Hi: base + uint64(totalElems)*elemBytes}); err != nil {
			return err
		}
		var idx int64
		if fixed {
			idx = fixOffsetFn()
		} else {
			idx = int64(bugOffsetFn())
		}
		addr := base + uint64(idx)*elemBytes
		if !trk.CheckAccess(0x40, addr, uint32(elemBytes), 0) {
			return fmt.Errorf("int32 offset wrap idx=%d -> addr=%#x out of [%#x, %#x)", idx, addr, base, base+uint64(totalElems)*elemBytes)
		}
		return nil
	}
}

func logSumExpFP64(vals []float64) float64 {
	m := math.Inf(-1)
	for _, v := range vals {
		if v > m {
			m = v
		}
	}
	if math.IsInf(m, -1) {
		return math.Inf(-1)
	}
	var sum float64
	for _, v := range vals {
		sum += math.Exp(v - m)
	}
	return m + math.Log(sum)
}

// DefaultTensorLeanCorpus returns all 38 clean-room benchmark cases indexed
// from TensorLean README commit [TensorLeanREADMECommit].
func DefaultTensorLeanCorpus() TensorLeanCorpus {
	const (
		faBase       = "https://github.com/Dao-AILab/flash-attention"
		dgBase       = "https://github.com/deepseek-ai/DeepGEMM"
		tritonBase   = "https://github.com/triton-lang/triton"
		tilelangBase = "https://github.com/tile-ai/tilelang"
		ligerBase    = "https://github.com/linkedin/Liger-Kernel"
		tileopsBase  = "https://github.com/tile-ai/TileOPs"
	)

	const missInt32Reason = "concrete small-shape fuzzing (<= 64x64) never reaches >= 2^31 logical elements / >= 8 GiB buffers; requires symbolic int32-overflow analysis or virtual-extent checking"

	return TensorLeanCorpus{
		READMECommit: TensorLeanREADMECommit,
		Cases: []TensorLeanCase{
			// -----------------------------------------------------------------
			// FlashAttention-4 (TL-01 .. TL-04)
			// -----------------------------------------------------------------
			{
				ID:          "TL-01",
				Library:     "FlashAttention-4",
				UpstreamRef: "#3165",
				UpstreamURL: faBase + "/issues/3165",
				Kernel:      "flash_attn_varlen_func",
				BugClasses:  []TensorLeanBugClass{BugClassMemoryAccess},
				Summary:     "Zero-column paged KV page table dereferenced without checking num_pages > 0.",
				SanpatchEval: func(t *fuzztape.Tape, fixed bool) (sanpatch.Tracker, error) {
					const tableBase uint64 = 0x10000
					const sentinelBase uint64 = 0x20000
					var trk sanpatch.Tracker
					// Empty page table [tableBase, tableBase) plus 4-byte output slot.
					if err := trk.SetRanges(
						sanpatch.Range{Lo: tableBase, Hi: tableBase},
						sanpatch.Range{Lo: sentinelBase, Hi: sentinelBase + 4},
					); err != nil {
						return trk, err
					}
					numPages := int(t.Byte() % 2) // sweeps 0 (empty table) and 1
					if numPages == 0 {
						if !fixed {
							trk.CheckAccess(0x10, tableBase, 4, 0) // OOB read from 0-col table
						}
						trk.CheckAccess(0x14, sentinelBase, 4, 1)
					} else {
						trk.CheckAccess(0x14, sentinelBase, 4, 1)
					}
					return trk, nil
				},
			},
			{
				ID:          "TL-02",
				Library:     "FlashAttention-4",
				UpstreamRef: "#3166",
				UpstreamURL: faBase + "/issues/3166",
				Kernel:      "flash_attn_fwd_paged_kv",
				BugClasses:  []TensorLeanBugClass{BugClassMemoryAccess},
				Summary:     "Paged KV key count num_pages * page_size overflows signed 32-bit int past 2^31.",
				MissReason:  missInt32Reason,
				Eval:        makeInt32OverflowSmallEval(func(n int) int64 { return int64(n) * 16 }),
				VirtualBoundsEval: makeInt32VirtualBoundsCheck(
					1<<32, 4,
					func() int32 { return mulI32(1<<24, 128) },
					func() int64 { return int64(1<<24) * int64(128) },
				),
			},
			{
				ID:          "TL-03",
				Library:     "FlashAttention-4",
				UpstreamRef: "#3195/#3196",
				UpstreamURL: faBase + "/issues/3195",
				Kernel:      "compute_block_sparsity",
				BugClasses:  []TensorLeanBugClass{BugClassDataRace},
				Summary:     "Missing CTA barrier before reading shared reduction_buffer drops active sparse blocks.",
				HazardSpec: &TensorLeanHazardSpec{
					Source: tl03BlockSparsityRaceSrc,
					Launch: hostemu.Launch{
						Kernel: "tl03_block_sparsity_race",
						Grid:   hostemu.Dim3{X: 1},
						Block:  hostemu.Dim3{X: 32},
					},
					Args: []hostemu.Arg{hostemu.ZeroBufferArg("out", "unsigned", 4)},
				},
			},
			{
				ID:          "TL-04",
				Library:     "FlashAttention-4",
				UpstreamRef: "#3197",
				UpstreamURL: faBase + "/issues/3197",
				Kernel:      "sm100_bwd_mla_mbarrier_init",
				BugClasses:  []TensorLeanBugClass{BugClassUB},
				Summary:     "Every warp lane calls mbarrier_init on the same barrier instead of electing one lane.",
				MissReason:  "hostemu allows redundant mbarrier_init on an unused mbarrier (DECISIONS.md mbarrier-sem policy) and does not flag un-elected multi-lane init as PTX UB",
				HazardSpec: &TensorLeanHazardSpec{
					Source: tl04MbarrierAllLanesSrc,
					Launch: hostemu.Launch{
						Kernel:      "tl04_mbarrier_init_all_lanes",
						Grid:        hostemu.Dim3{X: 1},
						Block:       hostemu.Dim3{X: 32},
						SharedBytes: 64,
					},
					Args: []hostemu.Arg{hostemu.ZeroBufferArg("out", "unsigned", 4)},
				},
			},

			// -----------------------------------------------------------------
			// FlashAttention-3 (TL-05 .. TL-14)
			// -----------------------------------------------------------------
			{
				ID:          "TL-05",
				Library:     "FlashAttention-3",
				UpstreamRef: "#3014/#3015",
				UpstreamURL: faBase + "/issues/3014",
				Kernel:      "flash_attn_with_kvcache_rotary",
				BugClasses:  []TensorLeanBugClass{BugClassMemoryAccess},
				Summary:     "Non-interleaved rotary stride assumes standard head_dim, corrupting KV on non-standard head_dim.",
				Eval: func(t *fuzztape.Tape, fixed bool) ([]float64, []float64, Tolerance, error) {
					// Sweep non-standard even head_dim (e.g. 48) alongside 64.
					headDims := []int{48, 64, 80, 48}
					d := headDims[int(t.Byte())%len(headDims)]
					half := d / 2
					_, kIn, _ := DecodeTensor(t, DTypeF32, d, d, false)
					cosV, sinV := 0.8, 0.6
					want := make([]float64, d)
					for c := range half {
						x0, x1 := kIn[c], kIn[c+half]
						want[c] = x0*cosV - x1*sinV
						want[c+half] = x0*sinV + x1*cosV
					}
					got := slices.Clone(kIn)
					stride := half
					if !fixed {
						// Bug: hardcodes 32 (half of 64) instead of d/2.
						stride = 32
					}
					for c := range half {
						idx1 := c + stride
						if idx1 >= d {
							continue // OOB write skipped in slice model; corrupts/leaves slot wrong
						}
						x0, x1 := kIn[c], kIn[idx1]
						got[c] = x0*cosV - x1*sinV
						got[idx1] = x0*sinV + x1*cosV
					}
					return got, want, Tolerance{Atol: 1e-4, Rtol: 1e-4}, nil
				},
				SanpatchEval: func(t *fuzztape.Tape, fixed bool) (sanpatch.Tracker, error) {
					const base uint64 = 0x10000
					d := 48
					if t.Byte()%2 == 1 {
						d = 64
					}
					var trk sanpatch.Tracker
					if err := trk.SetRanges(sanpatch.Range{Lo: base, Hi: base + uint64(d)*4}); err != nil {
						return trk, err
					}
					half := d / 2
					stride := half
					if !fixed {
						stride = 32
					}
					for c := range half {
						trk.CheckAccess(0x20, base+uint64(c)*4, 4, 1)
						trk.CheckAccess(0x24, base+uint64(c+stride)*4, 4, 1)
					}
					return trk, nil
				},
			},
			{
				ID:          "TL-06",
				Library:     "FlashAttention-3",
				UpstreamRef: "#3104/#3105",
				UpstreamURL: faBase + "/issues/3104",
				Kernel:      "flash_attn_varlen_splitkv_seqused_q",
				BugClasses:  []TensorLeanBugClass{BugClassUninitMemory, BugClassMemoryAccess, BugClassDataRace},
				Summary:     "Split-KV with seqused_q and null cu_seqlens_q aliases CTA output offsets, causing cross-CTA race and unwritten slots.",
				DetSpec: &TensorLeanDetSpec{
					Kernel: func(fixed bool, extraFlags ...string) hostemu.DetKernel {
						flag := "-DKERNEL_FIXED=0"
						if fixed {
							flag = "-DKERNEL_FIXED=1"
						}
						return hostemu.DetKernel{
							Source:     tl06SplitKVVarlenRaceSrc,
							KernelName: "tl06_splitkv_varlen_race",
							Buffers: []hostemu.DetBufferSpec{
								{Name: "in_v", CType: "const float"},
								{Name: "out_lse", CType: "float"},
							},
							Scalars:    []hostemu.DetScalarSpec{{Name: "max_seq_q", CType: "int"}},
							Flags:      append([]string{flag}, extraFlags...),
							L2Counters: 256,
						}
					},
					Launch: func() hostemu.DetLaunch {
						return hostemu.DetLaunch{
							Grid:     hostemu.Dim3{X: 2},
							Block:    hostemu.Dim3{X: 1},
							SMCount:  48,
							MaxSteps: 10000,
							Buffers: [][]byte{
								Float32sToBytes([]float32{1.25, 2.75}),
								hostemu.Poison(8 * 4),
							},
							Scalars: []uint64{4},
							Tape:    []byte{0, 1, 0, 1, 1, 0},
						}
					},
					CheckOutput: func(res *hostemu.DetResult) error {
						got := BytesToFloat32s(res.Buffers[1])
						return CompareFP64([]float32{got[0], got[4]}, []float64{1.25, 2.75}, Tolerance{Atol: 1e-5, Rtol: 1e-5})
					},
				},
			},
			{
				ID:          "TL-07",
				Library:     "FlashAttention-3",
				UpstreamRef: "#3136/#3137",
				UpstreamURL: faBase + "/issues/3136",
				Kernel:      "flash_attn_with_kvcache_append",
				BugClasses:  []TensorLeanBugClass{BugClassUninitMemory},
				Summary:     "New KV tokens are skipped and left uninitialized when no query attends to them.",
				Eval: func(t *fuzztape.Tape, fixed bool) ([]float64, []float64, Tolerance, error) {
					sh := DecodeShape(t, 2, 16, 8)
					n := sh.Cols
					_, kNew, _ := DecodeTensor(t, DTypeF32, n, n, false)
					seqQ := int(t.Byte() % 2) // 0 = no attending query, 1 = attending query
					got := make([]float64, n)
					for i := range got {
						got[i] = math.NaN() // pre-poison destination KV slot
					}
					if fixed || seqQ > 0 {
						copy(got, kNew)
					}
					return got, kNew, Tolerance{Atol: 1e-5, Rtol: 1e-5}, nil
				},
			},
			{
				ID:          "TL-08",
				Library:     "FlashAttention-3",
				UpstreamRef: "#3138",
				UpstreamURL: faBase + "/issues/3138",
				Kernel:      "flash_attn_combine",
				BugClasses:  []TensorLeanBugClass{BugClassMemoryAccess},
				Summary:     "Vectorized 16-byte load/store faults on non-16-byte-aligned out_partial/out tensor views.",
				MissReason:  "sanpatch.Tracker checks [Lo, Hi) bounds only (not 16-byte vector alignment), hostemu allows unaligned CPU loads, and cudavet cubinalign covers only statically-known constant Go slice offsets",
				Eval: func(t *fuzztape.Tape, fixed bool) ([]float64, []float64, Tolerance, error) {
					const n = 16
					_, x, _ := DecodeTensor(t, DTypeF32, n, n, false)
					// On CPU, reading 4-byte-shifted view succeeds numerically either way.
					got := slices.Clone(x)
					if fixed {
						got = slices.Clone(x)
					}
					return got, x, Tolerance{Atol: 1e-5, Rtol: 1e-5}, nil
				},
				SanpatchEval: func(_ *fuzztape.Tape, _ bool) (sanpatch.Tracker, error) {
					// 4-byte-offset view lies wholly inside parent allocation: sanpatch reports 0 violations.
					const allocBase uint64 = 0x10000
					const viewBase uint64 = allocBase + 4
					var trk sanpatch.Tracker
					if err := trk.SetRanges(sanpatch.Range{Lo: allocBase, Hi: allocBase + 128}); err != nil {
						return trk, err
					}
					trk.CheckAccess(0x30, viewBase, 16, 0) // misaligned 16B load, still inside [Lo, Hi)
					return trk, nil
				},
				VirtualBoundsEval: func(fixed bool) error {
					const viewAddr uint64 = 0x10004
					if !fixed && viewAddr%16 != 0 {
						return fmt.Errorf("misaligned 16-byte vector access at %#x", viewAddr)
					}
					return nil
				},
			},
			{
				ID:          "TL-09",
				Library:     "FlashAttention-3",
				UpstreamRef: "#3142",
				UpstreamURL: faBase + "/issues/3142",
				Kernel:      "flash_attn_with_kvcache_empty_pages",
				BugClasses:  []TensorLeanBugClass{BugClassMemoryAccess},
				Summary:     "Empty page table silently triggers out-of-bounds read and corrupts attention output.",
				Eval: func(t *fuzztape.Tape, fixed bool) ([]float64, []float64, Tolerance, error) {
					const d = 8
					_, q, _ := DecodeTensor(t, DTypeF32, d, d, false)
					numPages := int(t.Byte() % 2)
					want := make([]float64, d)
					got := make([]float64, d)
					if numPages == 0 {
						if !fixed {
							// Bug: reads garbage page_idx from empty table and produces non-zero output.
							for i := range d {
								got[i] = q[i] + 1.0
							}
						}
					} else {
						copy(want, q)
						copy(got, q)
					}
					return got, want, Tolerance{Atol: 1e-5, Rtol: 1e-5}, nil
				},
				SanpatchEval: func(t *fuzztape.Tape, fixed bool) (sanpatch.Tracker, error) {
					const tblBase uint64 = 0x10000
					const outBase uint64 = 0x20000
					var trk sanpatch.Tracker
					if err := trk.SetRanges(
						sanpatch.Range{Lo: tblBase, Hi: tblBase},
						sanpatch.Range{Lo: outBase, Hi: outBase + 32},
					); err != nil {
						return trk, err
					}
					if t.Byte()%2 == 0 && !fixed {
						trk.CheckAccess(0x38, tblBase, 4, 0)
					}
					trk.CheckAccess(0x3c, outBase, 4, 1)
					return trk, nil
				},
			},
			{
				ID:          "TL-10",
				Library:     "FlashAttention-3",
				UpstreamRef: "#3151/#3152",
				UpstreamURL: faBase + "/issues/3151",
				Kernel:      "flash_bwd_fp32_accum_offsets",
				BugClasses:  []TensorLeanBugClass{BugClassMemoryAccess, BugClassUB},
				Summary:     "Backward fp32 accumulator strides and block offsets overflow signed 32-bit int.",
				MissReason:  missInt32Reason,
				Eval:        makeInt32OverflowSmallEval(func(n int) int64 { return int64(n) * 64 }),
				VirtualBoundsEval: makeInt32VirtualBoundsCheck(
					1<<33, 4,
					func() int32 { return mulI32(mulI32(32, 524288), 128) },
					func() int64 { return int64(1) * int64(32) * int64(524288) * int64(128) },
				),
			},
			{
				ID:          "TL-11",
				Library:     "FlashAttention-3",
				UpstreamRef: "#3184",
				UpstreamURL: faBase + "/issues/3184",
				Kernel:      "prepare_varlen_num_blocks_kernel",
				BugClasses:  []TensorLeanBugClass{BugClassUB},
				Summary:     "Integer division by zero when every sequence in the batch has zero keys.",
				MissReason:  "plain detsched without UBSan does not trap on ARM64 SDIV-by-zero; requires -fsanitize=undefined (Route C UBSan)",
				DetSpec: &TensorLeanDetSpec{
					Kernel: func(fixed bool, extraFlags ...string) hostemu.DetKernel {
						flag := "-DKERNEL_FIXED=0"
						if fixed {
							flag = "-DKERNEL_FIXED=1"
						}
						return hostemu.DetKernel{
							Source:     tl11VarlenDivZeroSrc,
							KernelName: "tl11_varlen_divzero",
							Buffers: []hostemu.DetBufferSpec{
								{Name: "seqlens_k", CType: "const int"},
								{Name: "out_blocks", CType: "int"},
							},
							Scalars: []hostemu.DetScalarSpec{
								{Name: "batch", CType: "int"},
								{Name: "total_tiles", CType: "int"},
							},
							Flags:      append([]string{flag}, extraFlags...),
							L2Counters: 256,
						}
					},
					Launch: func() hostemu.DetLaunch {
						return hostemu.DetLaunch{
							Grid:     hostemu.Dim3{X: 1},
							Block:    hostemu.Dim3{X: 1},
							SMCount:  48,
							MaxSteps: 10000,
							Buffers: [][]byte{
								int32sToBytes([]int32{0, 0}),
								int32sToBytes([]int32{-1}),
							},
							Scalars: []uint64{2, 16},
							Tape:    []byte{0, 0, 0, 0},
						}
					},
					SanitizerTool: ToolDetSchedUBSan,
					SanitizerFlag: []string{"-fsanitize=undefined", "-fno-sanitize-recover=undefined"},
				},
			},
			{
				ID:          "TL-12",
				Library:     "FlashAttention-3",
				UpstreamRef: "#3192",
				UpstreamURL: faBase + "/issues/3192",
				Kernel:      "flash_attn_combine_grid_ceildiv",
				BugClasses:  []TensorLeanBugClass{BugClassUB},
				Summary:     "32-bit int overflow in ceil_div(seqlen * num_heads, kBlockM) skips writing out and softmax_lse.",
				MissReason:  missInt32Reason,
				Eval:        makeInt32OverflowSmallEval(func(n int) int64 { return (int64(n) + 15) / 16 }),
				VirtualBoundsEval: func(fixed bool) error {
					const (
						seqlen   int64 = 1 << 26
						numHeads int64 = 64
						blockM   int64 = 16
					)
					if fixed {
						blocks := (seqlen*numHeads + blockM - 1) / blockM
						if blocks <= 0 {
							return fmt.Errorf("unexpected non-positive int64 blocks=%d", blocks)
						}
						return nil
					}
					blocks := addI32(mulI32(int32(seqlen), int32(numHeads)), int32(blockM-1)) / int32(blockM)
					if blocks <= 0 {
						return fmt.Errorf("int32 ceil_div overflowed to %d blocks (outputs left unwritten)", blocks)
					}
					return nil
				},
			},
			{
				ID:          "TL-13",
				Library:     "FlashAttention-3",
				UpstreamRef: "#3193",
				UpstreamURL: faBase + "/issues/3193",
				Kernel:      "hopper_fwd_producer_syncwarp",
				BugClasses:  []TensorLeanBugClass{BugClassDeadlock},
				Summary:     "Missing __syncwarp() after single-lane mbarrier wait leaves peer warp lanes unsynchronized.",
				MissReason:  "hostemu/detsched does not model Hopper independent-thread-scheduling warp reconvergence deadlock",
				HazardSpec: &TensorLeanHazardSpec{
					Source: tl13MissingSyncwarpSrc,
					Launch: hostemu.Launch{
						Kernel:      "tl13_hopper_missing_syncwarp",
						Grid:        hostemu.Dim3{X: 1},
						Block:       hostemu.Dim3{X: 64},
						SharedBytes: 256,
					},
					Args: []hostemu.Arg{hostemu.ZeroBufferArg("out", "float", 4)},
				},
			},
			{
				ID:          "TL-14",
				Library:     "FlashAttention-3",
				UpstreamRef: "#3194",
				UpstreamURL: faBase + "/issues/3194",
				Kernel:      "flash_attn_combine_launch_check",
				BugClasses:  []TensorLeanBugClass{BugClassUninitMemory, BugClassUB},
				Summary:     "Silently ignores CUDA launch failure when batch > 65535, leaving out and softmax_lse unwritten.",
				MissReason:  "default small-shape fuzzing (MaxRows=4) never exceeds gridDim.y/z > 65535; requires launch-limit boundary shapes plus pre-poisoned output checking (or cudavet errors check on Go host wrappers)",
				Eval: func(t *fuzztape.Tape, _ bool) ([]float64, []float64, Tolerance, error) {
					sh := DecodeShape(t, 4, 16, 16)
					// On small batch <= 4, launch succeeds cleanly for both buggy and fixed.
					out := make([]float64, sh.Rows)
					for i := range out {
						out[i] = float64(i + 1)
					}
					return out, out, Tolerance{Atol: 1e-6, Rtol: 1e-6}, nil
				},
				VirtualBoundsEval: func(fixed bool) error {
					const batch = 65536
					const maxGridYZ = 65535
					if batch > maxGridYZ {
						if !fixed {
							return fmt.Errorf("launch failed (grid=%d > %d) and ignored; outputs left poisoned", batch, maxGridYZ)
						}
					}
					return nil
				},
			},

			// -----------------------------------------------------------------
			// FlashAttention-2 (TL-15 .. TL-23)
			// -----------------------------------------------------------------
			{
				ID:          "TL-15",
				Library:     "FlashAttention-2",
				UpstreamRef: "#3001",
				UpstreamURL: faBase + "/pull/3001",
				Kernel:      "flash_fwd_causal_alibi_lse",
				BugClasses:  []TensorLeanBugClass{BugClassAlgorithm, BugClassNumerical},
				Summary:     "Causal ALiBi attention computes softmax_lse without matching the ALiBi slope term applied to scores.",
				Eval: func(t *fuzztape.Tape, fixed bool) ([]float64, []float64, Tolerance, error) {
					sh := DecodeShape(t, 4, 8, 4)
					seq := max(2, sh.Cols)
					_, logits, _ := DecodeTensor(t, DTypeF32, seq*seq, seq, false)
					const slope = 0.25
					want := make([]float64, seq)
					got := make([]float64, seq)
					for i := range seq {
						rowRef := make([]float64, 0, i+1)
						rowBug := make([]float64, 0, i+1)
						for j := 0; j <= i; j++ {
							s := logits[i*seq+j]
							alibi := -slope * float64(i-j)
							rowRef = append(rowRef, s+alibi)
							if fixed {
								rowBug = append(rowBug, s+alibi)
							} else {
								rowBug = append(rowBug, s) // drops ALiBi bias from LSE
							}
						}
						want[i] = logSumExpFP64(rowRef)
						got[i] = logSumExpFP64(rowBug)
					}
					return got, want, Tolerance{Atol: 1e-4, Rtol: 1e-4}, nil
				},
			},
			{
				ID:          "TL-16",
				Library:     "FlashAttention-2",
				UpstreamRef: "#3004",
				UpstreamURL: faBase + "/pull/3004",
				Kernel:      "flash_fwd_splitkv_early_return",
				BugClasses:  []TensorLeanBugClass{BugClassUninitMemory, BugClassMemoryAccess},
				Summary:     "Early return in empty KV split leaves partial softmax_lse poisoned and indexes past split buffer.",
				Eval: func(t *fuzztape.Tape, fixed bool) ([]float64, []float64, Tolerance, error) {
					const numSplits = 2
					_, x, _ := DecodeTensor(t, DTypeF32, 4, 4, false)
					lsePartial := []float64{math.NaN(), math.NaN()}
					want := []float64{logSumExpFP64(x), math.Inf(-1)}
					// Split 0 active, split 1 empty -> early return path.
					lsePartial[0] = logSumExpFP64(x)
					if fixed {
						lsePartial[1] = math.Inf(-1)
					}
					return lsePartial, want, Tolerance{Atol: 1e-4, Rtol: 1e-4}, nil
				},
				SanpatchEval: func(_ *fuzztape.Tape, fixed bool) (sanpatch.Tracker, error) {
					const base uint64 = 0x10000
					var trk sanpatch.Tracker
					if err := trk.SetRanges(sanpatch.Range{Lo: base, Hi: base + 8}); err != nil {
						return trk, err
					}
					if fixed {
						trk.CheckAccess(0x50, base+4, 4, 1)
					} else {
						trk.CheckAccess(0x50, base+8, 4, 1) // OOB store on early return
					}
					return trk, nil
				},
			},
			{
				ID:          "TL-17",
				Library:     "FlashAttention-2",
				UpstreamRef: "#3039/#3040",
				UpstreamURL: faBase + "/issues/3039",
				Kernel:      "flash_attn_varlen_gqa_paged_lse",
				BugClasses:  []TensorLeanBugClass{BugClassMemoryAccess},
				Summary:     "GQA paged-KV decode indexes softmax_lse by KV head instead of query head, aliasing heads and leaving tail heads unwritten.",
				Eval: func(t *fuzztape.Tape, fixed bool) ([]float64, []float64, Tolerance, error) {
					const qHeads, kvHeads = 4, 2
					group := qHeads / kvHeads
					_, lseVals, _ := DecodeTensor(t, DTypeF32, qHeads, qHeads, false)
					got := make([]float64, qHeads)
					for i := range got {
						got[i] = math.NaN()
					}
					for qh := range qHeads {
						if fixed {
							got[qh] = lseVals[qh]
						} else {
							got[qh/group] = lseVals[qh] // aliases into KV head slot
						}
					}
					return got, lseVals, Tolerance{Atol: 1e-5, Rtol: 1e-5}, nil
				},
			},
			{
				ID:          "TL-18",
				Library:     "FlashAttention-2",
				UpstreamRef: "#3075",
				UpstreamURL: faBase + "/issues/3075",
				Kernel:      "flash_attn_with_kvcache_leftpad",
				BugClasses:  []TensorLeanBugClass{BugClassMemoryAccess},
				Summary:     "Left-padded KV cache without cache_seqlens attends past sequence end, reading OOB.",
				Eval: func(t *fuzztape.Tape, fixed bool) ([]float64, []float64, Tolerance, error) {
					const cacheLen = 16
					leftPad := 1 + int(t.Byte()%4)
					_, kCache, _ := DecodeTensor(t, DTypeF32, cacheLen, cacheLen, false)
					var want float64
					for k := leftPad; k < cacheLen; k++ {
						want += kCache[k]
					}
					var got float64
					if fixed {
						for k := leftPad; k < cacheLen; k++ {
							got += kCache[k]
						}
					} else {
						// Bug: iterates leftPad .. leftPad+cacheLen-1 without clamping to cacheLen.
						for k := leftPad; k < leftPad+cacheLen; k++ {
							if k < cacheLen {
								got += kCache[k]
							} else {
								got += 10.0 // OOB tail read corrupts sum
							}
						}
					}
					return []float64{got}, []float64{want}, Tolerance{Atol: 1e-4, Rtol: 1e-4}, nil
				},
				SanpatchEval: func(t *fuzztape.Tape, fixed bool) (sanpatch.Tracker, error) {
					const base uint64 = 0x10000
					const cacheLen = 16
					leftPad := 1 + int(t.Byte()%4)
					var trk sanpatch.Tracker
					if err := trk.SetRanges(sanpatch.Range{Lo: base, Hi: base + cacheLen*4}); err != nil {
						return trk, err
					}
					end := cacheLen
					if !fixed {
						end = leftPad + cacheLen
					}
					for k := leftPad; k < end; k++ {
						trk.CheckAccess(0x60, base+uint64(k)*4, 4, 0)
					}
					return trk, nil
				},
			},
			{
				ID:          "TL-19",
				Library:     "FlashAttention-2",
				UpstreamRef: "#3096",
				UpstreamURL: faBase + "/issues/3096",
				Kernel:      "flash_fwd_splitkv_combine_offsets",
				BugClasses:  []TensorLeanBugClass{BugClassNumerical, BugClassMemoryAccess},
				Summary:     "32-bit offsets overflow in LSE, split-KV accumulators, KV step, and combine rows past 2^31.",
				MissReason:  missInt32Reason,
				Eval:        makeInt32OverflowSmallEval(func(n int) int64 { return int64(n) * 32 }),
				VirtualBoundsEval: makeInt32VirtualBoundsCheck(
					1<<32, 4,
					func() int32 { return mulI32(1<<16, 1<<15) },
					func() int64 { return int64(1<<16) * int64(1<<15) },
				),
			},
			{
				ID:          "TL-20",
				Library:     "FlashAttention-2",
				UpstreamRef: "#3097",
				UpstreamURL: faBase + "/issues/3097",
				Kernel:      "flash_attn_with_kvcache_batch_idx",
				BugClasses:  []TensorLeanBugClass{BugClassMemoryAccess},
				Summary:     "Unchecked length of cache_batch_idx causes out-of-bounds read when shorter than batch_size.",
				SanpatchEval: func(t *fuzztape.Tape, fixed bool) (sanpatch.Tracker, error) {
					const base uint64 = 0x10000
					batch := 4
					idxLen := 2 // shorter than batch
					var trk sanpatch.Tracker
					if err := trk.SetRanges(sanpatch.Range{Lo: base, Hi: base + uint64(idxLen)*4}); err != nil {
						return trk, err
					}
					if fixed {
						if idxLen < batch {
							trk.CheckAccess(0x68, base, 4, 0)
							return trk, nil
						}
					}
					for b := range batch {
						trk.CheckAccess(0x68, base+uint64(b)*4, 4, 0)
					}
					return trk, nil
				},
			},
			{
				ID:          "TL-21",
				Library:     "FlashAttention-2",
				UpstreamRef: "#3162",
				UpstreamURL: faBase + "/issues/3162",
				Kernel:      "flash_fwd_bwd_lse_d_offsets",
				BugClasses:  []TensorLeanBugClass{BugClassNumerical, BugClassMemoryAccess},
				Summary:     "32-bit offsets for softmax_d and softmax_lse overflow in forward and backward kernels.",
				MissReason:  missInt32Reason,
				Eval:        makeInt32OverflowSmallEval(func(n int) int64 { return int64(n) * 8 }),
				VirtualBoundsEval: makeInt32VirtualBoundsCheck(
					1<<32, 4,
					func() int32 { return mulI32(1<<18, 1<<13) },
					func() int64 { return int64(1<<18) * int64(1<<13) },
				),
			},
			{
				ID:          "TL-22",
				Library:     "FlashAttention-2",
				UpstreamRef: "#3190",
				UpstreamURL: faBase + "/issues/3190",
				Kernel:      "flash_splitkv_combine_lse_tail",
				BugClasses:  []TensorLeanBugClass{BugClassMemoryAccess},
				Summary:     "Split-KV combine writes softmax_lse past buffer end when b*h*seqlen_q is not a block multiple.",
				SanpatchEval: func(t *fuzztape.Tape, fixed bool) (sanpatch.Tracker, error) {
					const base uint64 = 0x10000
					sh := DecodeShape(t, 1, 33, 16)
					totalRows := sh.Cols
					padded := ((totalRows + 15) / 16) * 16
					var trk sanpatch.Tracker
					if err := trk.SetRanges(sanpatch.Range{Lo: base, Hi: base + uint64(totalRows)*4}); err != nil {
						return trk, err
					}
					for i := range padded {
						if fixed && i >= totalRows {
							continue
						}
						trk.CheckAccess(0x70, base+uint64(i)*4, 4, 1)
					}
					return trk, nil
				},
				DetSpec: &TensorLeanDetSpec{
					Kernel: func(fixed bool, extraFlags ...string) hostemu.DetKernel {
						flag := "-DKERNEL_FIXED=0"
						if fixed {
							flag = "-DKERNEL_FIXED=1"
						}
						return hostemu.DetKernel{
							Source:     tl22CombineRaggedLSESrc,
							KernelName: "tl22_combine_ragged_lse",
							Buffers: []hostemu.DetBufferSpec{
								{Name: "lse_partial", CType: "const float"},
								{Name: "softmax_lse", CType: "float"},
							},
							Scalars:    []hostemu.DetScalarSpec{{Name: "total_rows", CType: "int"}},
							Flags:      append([]string{flag}, extraFlags...),
							L2Counters: 256,
						}
					},
					Launch: func() hostemu.DetLaunch {
						const rows = 15 // ragged tail: 15 % 16 != 0
						in := make([]float32, rows)
						for i := range in {
							in[i] = float32(i) + 0.5
						}
						return hostemu.DetLaunch{
							Grid:     hostemu.Dim3{X: 1},
							Block:    hostemu.Dim3{X: 16},
							SMCount:  48,
							MaxSteps: 10000,
							Buffers: [][]byte{
								Float32sToBytes(in),
								hostemu.Poison(rows * 4),
							},
							Scalars: []uint64{rows},
							Tape:    []byte{0, 1, 2, 3},
						}
					},
					SanitizerTool: ToolDetSchedASan,
					SanitizerFlag: []string{"-fsanitize=address"},
				},
			},
			{
				ID:          "TL-23",
				Library:     "FlashAttention-2",
				UpstreamRef: "#3191",
				UpstreamURL: faBase + "/issues/3191",
				Kernel:      "flash_fwd_softmax_scale_masked",
				BugClasses:  []TensorLeanBugClass{BugClassNumerical},
				Summary:     "Masked rows yield NaN output and +Inf LSE when softmax_scale <= 0 or subnormal (< ~8.15e-39).",
				Eval: func(t *fuzztape.Tape, fixed bool) ([]float64, []float64, Tolerance, error) {
					scales := []float32{0.0, -0.5, float32(1e-40), 0.125}
					scale := scales[int(t.Byte())%len(scales)]
					// Row has one valid key (score=1.0) and one masked key (-Inf).
					rawScores := []float64{1.0, math.Inf(-1)}
					// Reference: scale valid entries first, apply mask after scaling.
					wantLSE := 1.0 * float64(scale)
					wantOut := 1.0 // single unmasked key gets softmax weight 1.0

					var gotOut, gotLSE float64
					if fixed {
						s0 := float64(float32(rawScores[0]) * scale)
						gotLSE = s0
						gotOut = 1.0
					} else {
						// Bug: multiplies masked -Inf by 0.0 -> NaN, or rescales max by 1/subnormal -> +Inf.
						s0 := float32(rawScores[0]) * scale
						s1 := float32(rawScores[1]) * scale // (-Inf)*0.0f = NaN; (-Inf)*(-0.5f) = +Inf
						m := s0
						if s1 > m || math.IsNaN(float64(s1)) {
							m = s1
						}
						if scale > 0 && scale < 1e-38 {
							// Rescaling by 1/scale overflows float32 to +Inf.
							invScale := float32(1.0) / scale
							gotLSE = float64(m * invScale)
							gotOut = math.NaN()
						} else {
							e0 := math.Exp(float64(s0 - m))
							e1 := math.Exp(float64(s1 - m))
							denom := e0 + e1
							gotOut = e0 / denom
							gotLSE = float64(m) + math.Log(denom)
						}
					}
					return []float64{gotOut, gotLSE}, []float64{wantOut, wantLSE}, Tolerance{Atol: 1e-4, Rtol: 1e-4}, nil
				},
			},

			// -----------------------------------------------------------------
			// DeepGEMM (TL-24 .. TL-25)
			// -----------------------------------------------------------------
			{
				ID:          "TL-24",
				Library:     "DeepGEMM",
				UpstreamRef: "#476/#477",
				UpstreamURL: dgBase + "/issues/476",
				Kernel:      "fp8_einsum",
				BugClasses:  []TensorLeanBugClass{BugClassAlgorithm},
				Summary:     "SM90 fp8_einsum drops the residual/accumulator input c and outputs only a @ b.T.",
				Eval: func(t *fuzztape.Tape, fixed bool) ([]float64, []float64, Tolerance, error) {
					const h, d, r = 2, 4, 4
					_, a, _ := DecodeTensor(t, DTypeFP8E4M3, h*r, r, false)
					_, b, _ := DecodeTensor(t, DTypeFP8E4M3, h*d*r, r, false)
					_, c, _ := DecodeTensor(t, DTypeF32, h*d, d, false)
					want := make([]float64, h*d)
					got := make([]float64, h*d)
					for hi := range h {
						for di := range d {
							var acc float64
							for ri := range r {
								acc += a[hi*r+ri] * b[(hi*d+di)*r+ri]
							}
							idx := hi*d + di
							want[idx] = acc + c[idx]
							if fixed {
								got[idx] = float64(float32(acc) + float32(c[idx]))
							} else {
								got[idx] = float64(float32(acc)) // drops c
							}
						}
					}
					return got, want, Tolerance{Atol: 1e-2, Rtol: 1e-2}, nil
				},
			},
			{
				ID:          "TL-25",
				Library:     "DeepGEMM",
				UpstreamRef: "#490",
				UpstreamURL: dgBase + "/issues/490",
				Kernel:      "pack_fp32_into_ue8m0 / transpose_fp32",
				BugClasses:  []TensorLeanBugClass{BugClassNumerical, BugClassMemoryAccess},
				Summary:     "32-bit scale indices wrap during UE8M0 packing reads and transpose writes past 2^31.",
				MissReason:  missInt32Reason,
				Eval:        makeInt32OverflowSmallEval(func(n int) int64 { return int64(n) * 4 }),
				VirtualBoundsEval: makeInt32VirtualBoundsCheck(
					1<<32, 4,
					func() int32 { return mulI32(1<<20, 2048) },
					func() int64 { return int64(1<<20) * int64(2048) },
				),
			},

			// -----------------------------------------------------------------
			// Triton (TL-26)
			// -----------------------------------------------------------------
			{
				ID:          "TL-26",
				Library:     "Triton",
				UpstreamRef: "#12226",
				UpstreamURL: tritonBase + "/pull/12226",
				Kernel:      "_upcast_from_mxfp",
				BugClasses:  []TensorLeanBugClass{BugClassNumerical},
				Summary:     "Converting E8M0 block scale through FP16 before scaling overflows (> 2^15) and underflows (< 2^-24).",
				Eval: func(t *fuzztape.Tape, fixed bool) ([]float64, []float64, Tolerance, error) {
					// Pair extreme E8M0 scale exponents with counter-scaled mantissas so the true
					// product stays finite in FP16 while intermediate FP16(scale) overflows or underflows.
					type sample struct {
						mant float32
						exp  uint8 // E8M0 unbiased exp = int(exp) - 127
					}
					cases := []sample{
						{mant: 0.0625, exp: 145}, // scale = 2^18 (overflows FP16 -> +Inf), true prod = 2^14 = 16384 (exact FP16!)
						{mant: 256.0, exp: 100},  // scale = 2^-27 (underflows FP16 -> 0), true prod = 2^-19 (exact FP16 subnormal!)
						{mant: 1.5, exp: 127},    // nominal scale = 1.0
					}
					s := cases[int(t.Byte())%len(cases)]
					scaleF32 := float32(math.Ldexp(1.0, int(s.exp)-127))
					want := float64(F16ToFloat32(Float32ToF16(s.mant * scaleF32)))
					var got float64
					if fixed {
						// Multiply in FP32 before narrowing to FP16.
						got = float64(F16ToFloat32(Float32ToF16(s.mant * scaleF32)))
					} else {
						// Bug: casts E8M0 scale to FP16 first, overflowing/underflowing prematurely.
						scaleF16 := F16ToFloat32(Float32ToF16(scaleF32))
						got = float64(F16ToFloat32(Float32ToF16(s.mant * scaleF16)))
					}
					return []float64{got}, []float64{want}, Tolerance{Atol: 1e-6, Rtol: 1e-3}, nil
				},
			},

			// -----------------------------------------------------------------
			// TileLang (TL-27 .. TL-28)
			// -----------------------------------------------------------------
			{
				ID:          "TL-27",
				Library:     "TileLang",
				UpstreamRef: "#2699/#2700",
				UpstreamURL: tilelangBase + "/issues/2699",
				Kernel:      "chunk_intra_token_parallel",
				BugClasses:  []TensorLeanBugClass{BugClassDataRace, BugClassMiscompilation},
				Summary:     "TileLang ThreadSync compiler pass omitted barrier after Blackwell sm_120 st.bulk.",
				SkipReason:  "TileLang compiler ThreadSync pass miscompilation of Blackwell sm_120 st.bulk PTX; hostemu models cp.async/TMA bulk copy, not sm_120 st.bulk lowering, and compiler pass is external",
			},
			{
				ID:          "TL-28",
				Library:     "TileLang",
				UpstreamRef: "#2703",
				UpstreamURL: tilelangBase + "/issues/2703",
				Kernel:      "deepseek_nsa_mean_pooling_fwd",
				BugClasses:  []TensorLeanBugClass{BugClassDataRace, BugClassMiscompilation},
				Summary:     "TileLang ThreadSync compiler pass omitted barrier after Blackwell sm_120 st.bulk in TileOPs kernel.",
				SkipReason:  "same TileLang sm_120 st.bulk ThreadSync compiler miscompilation as TL-27; cannot be faithfully re-created in host C++ without sm_120 st.bulk PTX semantics",
			},

			// -----------------------------------------------------------------
			// Liger Kernel (TL-29 .. TL-35)
			// -----------------------------------------------------------------
			{
				ID:          "TL-29",
				Library:     "Liger Kernel",
				UpstreamRef: "#1525",
				UpstreamURL: ligerBase + "/pull/1525",
				Kernel:      "_softmax_multi_block_forward_kernel",
				BugClasses:  []TensorLeanBugClass{BugClassAlgorithm, BugClassNumerical},
				Summary:     "Multi-block online softmax produces NaN on all--Inf block merge and fails on rows wider than 65536.",
				Eval: func(t *fuzztape.Tape, fixed bool) ([]float64, []float64, Tolerance, error) {
					const blockCols = 4
					_, blk1, _ := DecodeTensor(t, DTypeF32, blockCols, blockCols, false)
					// Block 0 is all -Inf; block 1 has finite logits.
					row := make([]float64, 2*blockCols)
					for i := range blockCols {
						row[i] = math.Inf(-1)
						row[blockCols+i] = blk1[i]
					}
					lse := logSumExpFP64(row)
					want := make([]float64, len(row))
					for i, v := range row {
						want[i] = math.Exp(v - lse)
					}

					// Two-block online softmax reduction.
					m0 := math.Inf(-1)
					var d0 float64
					for i := range blockCols {
						if fixed {
							if !math.IsInf(m0, -1) {
								d0 += math.Exp(row[i] - m0)
							}
						} else {
							// Bug: exp(-Inf - (-Inf)) = NaN poisons block 0 normalizer.
							d0 += math.Exp(row[i] - m0)
						}
					}
					m1 := math.Inf(-1)
					for i := blockCols; i < len(row); i++ {
						if row[i] > m1 {
							m1 = row[i]
						}
					}
					var d1 float64
					for i := blockCols; i < len(row); i++ {
						d1 += math.Exp(row[i] - m1)
					}
					mAll := math.Max(m0, m1)
					var dAll float64
					if fixed {
						if !math.IsInf(m0, -1) {
							dAll += d0 * math.Exp(m0-mAll)
						}
						if !math.IsInf(m1, -1) {
							dAll += d1 * math.Exp(m1-mAll)
						}
					} else {
						dAll = d0*math.Exp(m0-mAll) + d1*math.Exp(m1-mAll)
					}
					got := make([]float64, len(row))
					for i, v := range row {
						got[i] = math.Exp(v-mAll) / dAll
					}
					return got, want, Tolerance{Atol: 1e-4, Rtol: 1e-4}, nil
				},
			},
			{
				ID:          "TL-30",
				Library:     "Liger Kernel",
				UpstreamRef: "#1570",
				UpstreamURL: ligerBase + "/issues/1570",
				Kernel:      "experimental_embedding_kernel",
				BugClasses:  []TensorLeanBugClass{BugClassNumerical, BugClassMemoryAccess},
				Summary:     "Embedding row offset arithmetic overflows signed 32-bit int past 2^31 elements.",
				MissReason:  missInt32Reason,
				Eval:        makeInt32OverflowSmallEval(func(n int) int64 { return int64(n) * 16 }),
				VirtualBoundsEval: makeInt32VirtualBoundsCheck(
					1<<32, 4,
					func() int32 { return mulI32(1<<19, 4096) },
					func() int64 { return int64(1<<19) * int64(4096) },
				),
			},
			{
				ID:          "TL-31",
				Library:     "Liger Kernel",
				UpstreamRef: "#1573",
				UpstreamURL: ligerBase + "/issues/1573",
				Kernel:      "row_loop_int32_counter",
				BugClasses:  []TensorLeanBugClass{BugClassNumerical, BugClassMemoryAccess},
				Summary:     "Tiled row loop counter i += BLOCK_SIZE wraps signed int32 negative when n_cols is within BLOCK_SIZE of 2^31.",
				MissReason:  missInt32Reason,
				Eval:        makeInt32OverflowSmallEval(func(n int) int64 { return int64(n) }),
				VirtualBoundsEval: makeInt32VirtualBoundsCheck(
					1<<32, 4,
					func() int32 { return addI32(math.MaxInt32-15, 64) },
					func() int64 { return int64(math.MaxInt32-15) + int64(64) },
				),
			},
			{
				ID:          "TL-32",
				Library:     "Liger Kernel",
				UpstreamRef: "#1658",
				UpstreamURL: ligerBase + "/issues/1658",
				Kernel:      "_l2_swizzle (mlp.py)",
				BugClasses:  []TensorLeanBugClass{BugClassNumerical, BugClassUninitMemory, BugClassMemoryAccess},
				Summary:     "L2 tile swizzle counts tiles in signed 32-bit int, corrupting tile mapping near 2^31.",
				MissReason:  missInt32Reason,
				Eval:        makeInt32OverflowSmallEval(func(n int) int64 { return (int64(n) + 63) / 64 }),
				VirtualBoundsEval: makeInt32VirtualBoundsCheck(
					1<<32, 4,
					func() int32 { return addI32(math.MaxInt32-10, 63) / 64 },
					func() int64 { return (int64(math.MaxInt32-10) + int64(63)) / int64(64) },
				),
			},
			{
				ID:          "TL-33",
				Library:     "Liger Kernel",
				UpstreamRef: "#1659",
				UpstreamURL: ligerBase + "/issues/1659",
				Kernel:      "multi_token_attention_mask",
				BugClasses:  []TensorLeanBugClass{BugClassNumerical, BugClassMemoryAccess},
				Summary:     "Batch offset batch_id * stride_b overflows signed 32-bit int past 2^31.",
				MissReason:  missInt32Reason,
				Eval:        makeInt32OverflowSmallEval(func(n int) int64 { return int64(n) * 4 }),
				VirtualBoundsEval: makeInt32VirtualBoundsCheck(
					1<<32, 4,
					func() int32 { return mulI32(4, 1<<29) },
					func() int64 { return int64(4) * int64(1<<29) },
				),
			},
			{
				ID:          "TL-34",
				Library:     "Liger Kernel",
				UpstreamRef: "#1660",
				UpstreamURL: ligerBase + "/issues/1660",
				Kernel:      "cross_entropy / grpo_log_softmax",
				BugClasses:  []TensorLeanBugClass{BugClassNumerical},
				Summary:     "Tiled log-softmax returns NaN when a row's first logit block is all -Inf.",
				Eval: func(t *fuzztape.Tape, fixed bool) ([]float64, []float64, Tolerance, error) {
					const blk = 4
					_, tail, _ := DecodeTensor(t, DTypeF32, blk, blk, false)
					row := make([]float64, 2*blk)
					for i := range blk {
						row[i] = math.Inf(-1)
						row[blk+i] = tail[i]
					}
					wantLSE := logSumExpFP64(row)
					m := math.Inf(-1)
					var d float64
					for b := range 2 {
						bm := math.Inf(-1)
						for c := range blk {
							v := row[b*blk+c]
							if v > bm {
								bm = v
							}
						}
						mNew := math.Max(m, bm)
						if fixed {
							if !math.IsInf(m, -1) {
								d *= math.Exp(m - mNew)
							}
							if !math.IsInf(mNew, -1) {
								for c := range blk {
									v := row[b*blk+c]
									if !math.IsInf(v, -1) {
										d += math.Exp(v - mNew)
									}
								}
							}
						} else {
							// Bug: on block 0 (all -Inf), m=bm=mNew=-Inf -> exp(-Inf - (-Inf)) = NaN!
							d *= math.Exp(m - mNew)
							for c := range blk {
								d += math.Exp(row[b*blk+c] - mNew)
							}
						}
						m = mNew
					}
					gotLSE := m + math.Log(d)
					return []float64{gotLSE}, []float64{wantLSE}, Tolerance{Atol: 1e-4, Rtol: 1e-4}, nil
				},
			},
			{
				ID:          "TL-35",
				Library:     "Liger Kernel",
				UpstreamRef: "#1661",
				UpstreamURL: ligerBase + "/issues/1661",
				Kernel:      "vocab_parallel_cross_entropy",
				BugClasses:  []TensorLeanBugClass{BugClassNumerical},
				Summary:     "vocab_start + n_cols wraps signed 32-bit int on a shard crossing 2^31, marking in-rank targets off-rank.",
				Eval: func(t *fuzztape.Tape, fixed bool) ([]float64, []float64, Tolerance, error) {
					// Tiny 32-element shard (128 bytes) with vocab_start swept across normal + INT32_MAX-16 boundary.
					const nCols = 32
					starts := []int64{0, 64, 1 << 20, int64(math.MaxInt32) - 15}
					vocabStart := starts[int(t.Byte())%len(starts)]
					_, logits, _ := DecodeTensor(t, DTypeF32, nCols, nCols, false)
					localTarget := int(t.Byte()) % nCols
					target := vocabStart + int64(localTarget)

					// True shard hit: target is inside [vocabStart, vocabStart+nCols).
					wantHit := logits[localTarget]
					var gotHit float64
					if fixed {
						if target >= vocabStart && target < vocabStart+nCols {
							gotHit = logits[target-vocabStart]
						}
					} else {
						// Bug: computes vocab_end in signed int32, wrapping negative when crossing 2^31.
						vocabEnd := int32(vocabStart) + int32(nCols)
						if target >= vocabStart && target < int64(vocabEnd) {
							gotHit = logits[target-vocabStart]
						}
					}
					return []float64{gotHit}, []float64{wantHit}, Tolerance{Atol: 1e-5, Rtol: 1e-5}, nil
				},
			},

			// -----------------------------------------------------------------
			// TileOPs (TL-36 .. TL-38)
			// -----------------------------------------------------------------
			{
				ID:          "TL-36",
				Library:     "TileOPs",
				UpstreamRef: "#1584",
				UpstreamURL: tileopsBase + "/issues/1584",
				Kernel:      "MHCPostKernel",
				BugClasses:  []TensorLeanBugClass{BugClassDataRace},
				Summary:     "Wrong row stride in x_out_shared causes intra-block shared-memory write-write race.",
				HazardSpec: &TensorLeanHazardSpec{
					Source: tl36MHCPostSmemWAWSrc,
					Launch: hostemu.Launch{
						Kernel: "tl36_mhc_post_smem_waw",
						Grid:   hostemu.Dim3{X: 1},
						Block:  hostemu.Dim3{X: 8, Y: 2},
					},
					Args: []hostemu.Arg{hostemu.ZeroBufferArg("out", "float", 4)},
				},
			},
			{
				ID:          "TL-37",
				Library:     "TileOPs",
				UpstreamRef: "#1727/#1728",
				UpstreamURL: tileopsBase + "/issues/1727",
				Kernel:      "BatchNormFwdTrainKernel",
				BugClasses:  []TensorLeanBugClass{BugClassDataRace},
				Summary:     "Missing CTA barrier causes intra-block global memory read-write race on batch statistics.",
				DetSpec: &TensorLeanDetSpec{
					Kernel: func(fixed bool, extraFlags ...string) hostemu.DetKernel {
						flag := "-DKERNEL_FIXED=0"
						if fixed {
							flag = "-DKERNEL_FIXED=1"
						}
						return hostemu.DetKernel{
							Source:     tl37BatchNormIntraBlockRaceSrc,
							KernelName: "tl37_batchnorm_intrablock_race",
							Buffers: []hostemu.DetBufferSpec{
								{Name: "x", CType: "const float"},
								{Name: "stats", CType: "float"},
								{Name: "y", CType: "float"},
							},
							Scalars:    []hostemu.DetScalarSpec{{Name: "n", CType: "int"}},
							Flags:      append([]string{flag}, extraFlags...),
							L2Counters: 256,
						}
					},
					Launch: func() hostemu.DetLaunch {
						return hostemu.DetLaunch{
							Grid:     hostemu.Dim3{X: 1},
							Block:    hostemu.Dim3{X: 4},
							SMCount:  48,
							MaxSteps: 10000,
							Buffers: [][]byte{
								Float32sToBytes([]float32{2.0, 4.0, 6.0, 8.0}),
								Float32sToBytes([]float32{0.0}),
								hostemu.Poison(4 * 4),
							},
							Scalars: []uint64{4},
							Tape:    []byte{0, 1, 2, 3, 1, 0, 2, 3},
						}
					},
					CheckOutput: func(res *hostemu.DetResult) error {
						got := BytesToFloat32s(res.Buffers[2])
						return CompareFP64(got, []float64{-3.0, -1.0, 1.0, 3.0}, Tolerance{Atol: 1e-4, Rtol: 1e-4})
					},
				},
			},
			{
				ID:          "TL-38",
				Library:     "TileOPs",
				UpstreamRef: "#1729/#1730",
				UpstreamURL: tileopsBase + "/issues/1729",
				Kernel:      "EngramGateConvBwdKernel",
				BugClasses:  []TensorLeanBugClass{BugClassDataRace},
				Summary:     "Unsynchronized inter-block global memory read-write race updating shared weight gradient.",
				DetSpec: &TensorLeanDetSpec{
					Kernel: func(fixed bool, extraFlags ...string) hostemu.DetKernel {
						flag := "-DKERNEL_FIXED=0"
						if fixed {
							flag = "-DKERNEL_FIXED=1"
						}
						return hostemu.DetKernel{
							Source:     tl38EngramInterBlockRaceSrc,
							KernelName: "tl38_engram_interblock_race",
							Buffers: []hostemu.DetBufferSpec{
								{Name: "grad_in", CType: "const float"},
								{Name: "grad_weight", CType: "float"},
							},
							Flags:      append([]string{flag}, extraFlags...),
							L2Counters: 256,
						}
					},
					Launch: func() hostemu.DetLaunch {
						return hostemu.DetLaunch{
							Grid:     hostemu.Dim3{X: 2},
							Block:    hostemu.Dim3{X: 1},
							SMCount:  48,
							MaxSteps: 10000,
							Buffers: [][]byte{
								Float32sToBytes([]float32{1.5, 2.5}),
								Float32sToBytes([]float32{0.0}),
							},
							Tape: []byte{0, 1, 0, 1, 1, 0},
						}
					},
					CheckOutput: func(res *hostemu.DetResult) error {
						got := BytesToFloat32s(res.Buffers[1])
						return CompareFP64(got, []float64{4.0}, Tolerance{Atol: 1e-5, Rtol: 1e-5})
					},
				},
			},
		},
	}
}
