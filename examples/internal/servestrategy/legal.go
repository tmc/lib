package servestrategy

import (
	"fmt"
	"strings"
	"unsafe"

	"github.com/tmc/lib/examples/internal/memplan"
	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
	cudasample "github.com/tmc/lib/nvidia/x/nn/sample"
)

// A Reason names why a strategy is illegal.
type Reason string

// The reasons. The server refuses the first group at startup; the
// citations are the refusal sites at private/main 5537c25c8c. The second
// group the server does not refuse but this package does, each for the
// stated cause.
const (
	// ReasonSettings: servesettings.Snapshot.Validate refuses the
	// settings (knob ranges, burst_prefill_tokens covering prefill_rows,
	// green_decode_sms with prefix_cache, tensor_parallel or fp8 weights).
	ReasonSettings Reason = "settings"
	// ReasonGenericPrefix: -precision f32 or f16 serves on the generic
	// backend, which refuses serve.prefix_cache
	// (examples/llama-infer/serving_backend.go:35-36).
	ReasonGenericPrefix Reason = "generic-backend-prefix-cache"
	// ReasonBF16PagedPrefix: the bfloat16 backend refuses
	// LLAMA_INFER_PAGED_PREFIX=1 (serving_backend_linux.go:302-303).
	ReasonBF16PagedPrefix Reason = "bf16-paged-prefix"
	// ReasonPagedPrefixKV: the paged prefix cache needs the paged KV
	// engine (serving_backend_linux.go:320-321).
	ReasonPagedPrefixKV Reason = "paged-prefix-needs-paged-kv"
	// ReasonGenericTP: tensor parallelism needs bfloat16 serving
	// weights (serving_backend_linux.go:315-316).
	ReasonGenericTP Reason = "generic-backend-tensor-parallel"
	// ReasonPD: serve.pd_roles refusals (serve_pd.go:88-93): with
	// tensor_parallel 2, with fp8 serving weights, or with a paged or
	// fp8 KV cache.
	ReasonPD Reason = "pd-roles-settings"
	// ReasonPDGPUs: serve.pd_roles needs two visible devices
	// (serve_pd_cuda.go:40-41).
	ReasonPDGPUs Reason = "pd-roles-needs-two-gpus"
	// ReasonMemory: the memory plan (examples/internal/memplan) does
	// not fit the device's capacity.
	ReasonMemory Reason = "memory-plan-overflow"

	// ReasonGenericGreen: the green split is asked for but no kernel
	// the strategy calls runs on a green context (Kernels): the generic
	// backend never opens one (openServeGreen is called only from the
	// bfloat16 backend, serve_backend_cuda.go:86) and
	// checkGenericServing does not refuse serve.green_decode_sms, so
	// the split would be silently ignored.
	ReasonGenericGreen Reason = "generic-backend-green-ignored"

	// ReasonBatchInvariant: the strategy asks for batch-invariant
	// execution and a kernel it calls is not batch-invariant (Kernels).
	// No llama-infer kernel is, so this refuses every such strategy
	// until one lands.
	ReasonBatchInvariant Reason = "batch-invariant-kernels-missing"
	// ReasonFP8KV: the fp8 KV cache is uncalibrated: TestFP8KVEngineTracksDense
	// fails on GB10 at main (7.3%/10.2% logit drift, DECISIONS 2026-11-19).
	ReasonFP8KV Reason = "fp8-kv-uncalibrated"
	// ReasonPPFlag: pipeline stages have no serving flag; servePPStep
	// runs only in tests.
	ReasonPPFlag Reason = "pp-no-serving-flag"
	// ReasonPPPrefix: a stage of a split model skips the block prefix
	// cache (serve_cuda.go, serve_pp_cuda.go), so PP with
	// serve.prefix_cache would serve without the cache asked for.
	ReasonPPPrefix Reason = "pp-block-prefix-cache"
	// ReasonWavePP: WavePP's static escrow and lease conditions
	// (examples/internal/wavepp on work/wavepp, not on main): two or
	// more stages, the paged prefix cache, 16-token blocks, leases within
	// the slots, and a wave's suffix headroom within 2*P*M.
	ReasonWavePP Reason = "wavepp-escrow"
	// ReasonWavePPGPU: WavePP runs on the host coordinator only; its
	// GPU path is Phase B.
	ReasonWavePPGPU Reason = "wavepp-not-executable"
	// ReasonTP: tensor-parallel cost terms are owed (pdsim.ErrOwed,
	// pdsim/tp.go) and tensor_parallel 2 needs two GPUs: TP>1 is
	// unverified.
	ReasonTP Reason = "tp-unverified"
	// ReasonGPUs: the strategy needs more GPUs than the hardware has.
	ReasonGPUs Reason = "too-few-gpus"
)

// A Violation is one reason a strategy is illegal.
type Violation struct {
	Reason Reason
	Detail string
}

func (v Violation) String() string { return string(v.Reason) + ": " + v.Detail }

// Hardware is the device a strategy runs on and the model it serves.
type Hardware struct {
	Name string
	GPUs int
	// DeviceBytes is the memory a serving start may plan into, and
	// DeviceSource where the number comes from.
	DeviceBytes  uint64
	DeviceSource string
	Model        memplan.Model
	// Strict refuses strategies that cannot run on this hardware now
	// (PP without a flag, WavePP's GPU path, TP>1). Without it they are
	// legal and priced [unverified].
	Strict bool
}

// GB10 returns one NVIDIA GB10 serving Llama-3.2-1B. Its capacity is
// the GB10's 128 GB of unified memory, which the host shares: the free
// memory at a serving start is not recorded here, so DeviceSource says
// so. The model shape is memplan's Llama-3.2-1B (memplan/llama_test.go).
func GB10() Hardware {
	return Hardware{
		Name: "NVIDIA GB10 (sm_121)", GPUs: 1,
		DeviceBytes: 128e9, DeviceSource: "[model] GB10 128 GB unified memory, shared with the host; free memory at start not measured",
		Model:  memplan.Model{Hidden: 2048, Intermediate: 8192, Layers: 16, Heads: 32, KVHeads: 8, HeadDim: 64, Vocab: 128256, TiedEmbeddings: true},
		Strict: true,
	}
}

// Check returns every reason s is illegal on hw, or nil.
func Check(s Strategy, hw Hardware) []Violation {
	return check(checks, s, hw)
}

// A rule of legality: the violation s breaks, or "" if none.
type legality struct {
	reason Reason
	check  func(s Strategy, hw Hardware) string
}

func check(rules []legality, s Strategy, hw Hardware) []Violation {
	var v []Violation
	for _, r := range rules {
		if d := r.check(s, hw); d != "" {
			v = append(v, Violation{r.reason, d})
		}
	}
	return v
}

// checks are the legality rules, one per reason. The generic backend is
// the one -precision f32 or f16 selects; -precision fp8 loads fp8
// weights into the bfloat16 serving backend (engine_other.go:664-710).
var checks = []legality{
	{ReasonSettings, func(s Strategy, _ Hardware) string {
		if _, err := s.Snapshot(); err != nil {
			return err.Error()
		}
		return ""
	}},
	{ReasonGenericPrefix, func(s Strategy, _ Hardware) string {
		if Kernels(s).Engine != ServeStep && s.Prefix == "block" {
			return "serve.prefix_cache requires bfloat16 serving weights, not " + s.Precision
		}
		return ""
	}},
	{ReasonBF16PagedPrefix, func(s Strategy, _ Hardware) string {
		if Kernels(s).Engine == ServeStep && s.Prefix == "paged" {
			return "LLAMA_INFER_PAGED_PREFIX=1 is unsupported with bfloat16 weights"
		}
		return ""
	}},
	{ReasonPagedPrefixKV, func(s Strategy, _ Hardware) string {
		if Kernels(s).Engine != ServeStep && s.Prefix == "paged" && s.KV != "paged" {
			return "LLAMA_INFER_PAGED_PREFIX=1 needs an engine compiled with LLAMA_INFER_PAGED_KV=1"
		}
		return ""
	}},
	{ReasonGenericTP, func(s Strategy, _ Hardware) string {
		if Kernels(s).Engine != ServeStep && s.TensorParallel > 1 {
			return fmt.Sprintf("serve.tensor_parallel=%d requires bfloat16 serving weights", s.TensorParallel)
		}
		return ""
	}},
	{ReasonPD, func(s Strategy, _ Hardware) string {
		switch {
		case s.PDRoles == "off":
		case s.TensorParallel > 1:
			return "serve.pd_roles: tensor_parallel=2 already uses both GPUs"
		case s.WeightDType != "bf16":
			return "serve.pd_roles: replicating the model to GPU 1 requires bfloat16 weights"
		case s.KV != "dense":
			return "serve.pd_roles: the KV hand-off supports only the dense bfloat16 cache"
		}
		return ""
	}},
	{ReasonPDGPUs, func(s Strategy, hw Hardware) string {
		if s.PDRoles != "off" && hw.GPUs < 2 {
			return fmt.Sprintf("serve.pd_roles: %d CUDA device visible, need 2", hw.GPUs)
		}
		return ""
	}},
	{ReasonGenericGreen, func(s Strategy, _ Hardware) string {
		p := Kernels(s)
		if s.GreenDecodeSMs != "" && !strings.HasPrefix(p.Kernel("decode", "context").Impl, "green") {
			return fmt.Sprintf("serve.green_decode_sms=%s: no kernel runs on a green context (%s)", s.GreenDecodeSMs, p)
		}
		return ""
	}},
	{ReasonBatchInvariant, func(s Strategy, _ Hardware) string {
		if !s.BatchInvariant {
			return ""
		}
		if v := Kernels(s).variant(); len(v) > 0 {
			return "batch-invariant execution, but these kernels are not: " + strings.Join(v, " ")
		}
		return ""
	}},
	{ReasonFP8KV, func(s Strategy, _ Hardware) string {
		if s.KV == "fp8" {
			return "TestFP8KVEngineTracksDense fails on GB10 (uncalibrated scale)"
		}
		return ""
	}},
	{ReasonPPFlag, func(s Strategy, hw Hardware) string {
		if s.Stages > 1 && hw.Strict {
			return fmt.Sprintf("%d stages: servePPStep has no serving flag", s.Stages)
		}
		return ""
	}},
	{ReasonPPPrefix, func(s Strategy, _ Hardware) string {
		if s.Stages > 1 && s.Prefix == "block" {
			return fmt.Sprintf("%d stages with serve.prefix_cache: partial stages skip the block prefix cache", s.Stages)
		}
		return ""
	}},
	{ReasonWavePP, func(s Strategy, _ Hardware) string {
		if s.Waves > 0 {
			return strings.Join(wavePPViolations(s), "; ")
		}
		return ""
	}},
	{ReasonWavePPGPU, func(s Strategy, hw Hardware) string {
		if s.Waves > 0 && hw.Strict {
			return "WavePP has no GPU path yet (Phase B)"
		}
		return ""
	}},
	{ReasonTP, func(s Strategy, hw Hardware) string {
		if s.TensorParallel > 1 && hw.Strict {
			return fmt.Sprintf("tensor_parallel=%d: TP cost terms owed (pdsim.ErrOwed), unmeasured", s.TensorParallel)
		}
		return ""
	}},
	{ReasonGPUs, func(s Strategy, hw Hardware) string {
		if s.TensorParallel > hw.GPUs {
			return fmt.Sprintf("tensor_parallel=%d on %d GPU", s.TensorParallel, hw.GPUs)
		}
		return ""
	}},
	{ReasonMemory, func(s Strategy, hw Hardware) string {
		if Kernels(s).Engine != ServeStep {
			return "" // memplan models the bfloat16 backend only
		}
		if err := checkMemory(s, hw); err != nil {
			return err.Error()
		}
		return ""
	}},
}

// wavePPViolations returns WavePP's static conditions s breaks. The
// conditions are restated from the WavePP plan (DST plan §4.4.2,
// wt-wavepp examples/internal/wavepp/{wavepp,escrow}.go), which is not
// on main and so cannot be imported.
func wavePPViolations(s Strategy) []string {
	var v []string
	if s.Stages < 2 {
		v = append(v, fmt.Sprintf("%d stages: WavePP needs at least 2", s.Stages))
	}
	if s.Prefix != "paged" {
		v = append(v, "WavePP needs the paged radix prefix cache, not "+s.Prefix)
	}
	if s.Microbatches < 1 {
		v = append(v, fmt.Sprintf("%d microbatches", s.Microbatches))
	}
	// Leases are per microbatch; at most one lease per slot.
	if s.Microbatches > s.Slots {
		v = append(v, fmt.Sprintf("%d concurrent leases exceed %d slots", s.Microbatches, s.Slots))
	}
	return v
}

// The serving step's sizing constants at private/main 5537c25c8c,
// mirrored from package main for the memory plan. TestSourceTies checks
// each against its source line.
const (
	serveOutputRows       = 2 * 64   // serve_loop.go serveOutputRows = 2 * serveDecodeRows
	serveSplitBlocks      = 512      // serve_cuda.go serveSplitBlocks
	ioOut                 = 6        // serve_cuda.go ioOut, the seventh io array offset
	serveWorkspaceBytes   = 32 << 20 // serve_cuda.go serveWorkspaceBytes
	servePrefixPoolBlocks = 256      // serve_prefix_cache.go servePrefixPoolBlocks
	prefixBlockTokens     = cudakv.DefaultPrefixBlockSize
)

// checkMemory plans s's serving start with memplan.Llama, as
// serveMemoryPlan in examples/llama-infer/serve_memplan.go does for the
// bfloat16 backend (the only one memplan models), and checks it against
// hw's capacity. Graph and library bytes are zero, as they are in
// serve_memplan.go until measured, and paged KV sequences are left at
// zero.
func checkMemory(s Strategy, hw Hardware) error {
	p, err := memoryPlan(s, hw)
	if err != nil {
		return err
	}
	return p.Check()
}

// memoryPlan returns the memory plan checkMemory checks.
func memoryPlan(s Strategy, hw Hardware) (*memplan.Plan, error) {
	fp8Serve := s.Precision == "fp8"
	ms := memplan.Settings{
		Weights:            memplan.BF16,
		QuantizeFP8:        s.WeightDType == "fp8" && !fp8Serve,
		EngineKV:           memplan.DenseKV,
		TensorParallel:     max(1, s.TensorParallel),
		Slots:              s.Slots,
		MaxSeqLen:          s.MaxSeqLen,
		Rows:               s.MaxAllocRows,
		OutputRows:         serveOutputRows,
		SplitBlocks:        serveSplitBlocks,
		IOArrays:           ioOut,
		WorkspaceBytes:     serveWorkspaceBytes,
		SampleRowBytes:     int(unsafe.Sizeof(cudasample.SampleRowParams{})),
		SampleScratchWords: cudasample.SampleScratchWords,
		PrefixPoolBlocks:   servePrefixPoolBlocks,
		PrefixBlockTokens:  prefixBlockTokens,
		GraphSource:        memplan.Derived,
		LibrarySource:      memplan.Derived,
	}
	if fp8Serve {
		ms.Weights = memplan.FP8
	}
	switch s.KV {
	case "paged":
		ms.EngineKV = memplan.PagedKV
	case "fp8":
		ms.EngineKV = memplan.FP8KV
	}
	cs, err := memplan.Llama(hw.Model, ms)
	if err != nil {
		return nil, err
	}
	return memplan.New(memplan.Device{Name: hw.Name, TotalBytes: hw.DeviceBytes,
		Context: memplan.Component{Name: "context", Source: memplan.Measured, Note: "excluded: " + hw.DeviceSource}}, cs...), nil
}

// Reasons returns the distinct reasons in v.
func Reasons(v []Violation) []Reason {
	var r []Reason
	seen := map[Reason]bool{}
	for _, x := range v {
		if !seen[x.Reason] {
			seen[x.Reason] = true
			r = append(r, x.Reason)
		}
	}
	return r
}

func violationsString(v []Violation) string {
	s := make([]string, len(v))
	for i, x := range v {
		s[i] = x.String()
	}
	return strings.Join(s, "; ")
}
