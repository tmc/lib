//go:build !tpu

package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	obs_cudaprof "github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/diag"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

type serveKernelResource struct {
	resource   sass.KernelResource
	maxThreads int
}

// inspectKernelResources runs once after binding the loaded module. Function
// attributes describe the actual compiled kernels, including IKET overhead.
func (s *serveStep) inspectKernelResources() error {
	major, minor, err := s.dev.ComputeCapability()
	if err != nil {
		return fmt.Errorf("serve resource device: %w", err)
	}
	name, err := s.dev.Name()
	if err != nil {
		return fmt.Errorf("serve resource device: %w", err)
	}
	s.rooflineCeiling, s.rooflineUnavailable = servingCeiling(name, major, minor)
	s.kernelResources = map[string]serveKernelResource{}
	for _, name := range []string{"ServeEmbed", "ServeRMSNorm", "ServeRMSNormFP8", "ServeRoPEStore", "ServeAttention4", "ServeAttention8", "ServeAttentionCombine", "ServePrefillAttention", "ServePrefillAttention128", "ServeSwiGLU", "ServeSwiGLUFP8", "ServeArgmax", "ServeQuantRowsBF16ToFP8", "ServeScaleLogitsFP8"} {
		k, err := s.mod.Function(name)
		if err != nil {
			return fmt.Errorf("serve resource %s: %w", name, err)
		}
		regs, err := k.Attribute(driver.FuncAttributeNumRegs)
		if err != nil {
			return fmt.Errorf("serve registers %s: %w", name, err)
		}
		shared, err := k.Attribute(driver.FuncAttributeSharedSizeBytes)
		if err != nil {
			return fmt.Errorf("serve shared memory %s: %w", name, err)
		}
		threads, err := k.Attribute(driver.FuncAttributeMaxThreadsPerBlock)
		if err != nil {
			return fmt.Errorf("serve max threads %s: %w", name, err)
		}
		s.kernelResources[name] = serveKernelResource{resource: sass.KernelResource{Name: name, Registers: regs, StaticSharedMem: shared}, maxThreads: threads}
	}
	return nil
}

// servingCeiling returns the roofline ceiling of the device NVML calls
// name, of compute capability major.minor: its own entry if cudaroofline
// has one, and otherwise its architecture's. When cudaroofline has neither
// it returns nil and why.
func servingCeiling(name string, major, minor int) (*obs_cudaprof.RooflineCeiling, string) {
	arch := fmt.Sprintf("sm_%d%d", major, minor)
	c, err := diag.LookupDeviceCeiling(name, diag.DeviceResident)
	if err == nil && devicetable.Normalize(c.Architecture) != arch {
		return nil, fmt.Sprintf("%s ceiling is %s, but the device reports %s", c.Device, c.Architecture, arch)
	}
	if err != nil {
		if c, err = diag.LookupCeiling(arch, diag.DeviceResident); err != nil {
			return nil, err.Error()
		}
	}
	return &obs_cudaprof.RooflineCeiling{Architecture: arch, Residency: string(c.Residency), PeakMemoryGBps: c.PeakMemoryGBps, PeakTFLOPS: c.PeakTFLOPS, MemoryProvenance: string(c.MemoryProvenance), ComputeProvenance: string(c.ComputeProvenance)}, ""
}

func (s *serveStep) recordRooflineError(err error) {
	atomic.AddUint64(&s.rooflineErrors, 1)
	log.Printf("serve roofline enrichment: %v", err)
}

func (s *serveStep) enrichServingSpansBestEffort(spans []obs_cudaprof.Span, sh serveShape) {
	if err := s.enrichServingSpans(spans, sh); err != nil {
		s.recordRooflineError(err)
	}
	count := atomic.LoadUint64(&s.rooflineErrors)
	if count > 0 {
		for i := range spans {
			if spans[i].Attrs["span_kind"] == obs_cudaprof.SpanKindStep {
				spans[i].Attrs["roofline.enrichment_errors"] = count
			}
		}
	}
}

func (s *serveStep) enrichServingSpans(spans []obs_cudaprof.Span, sh serveShape) error {
	if s.rooflineCeiling == nil {
		// No ceiling for this device: say so on each kernel span rather
		// than leaving the absence of roofline attributes unexplained.
		if s.rooflineUnavailable != "" {
			for i := range spans {
				if spans[i].Attrs["span_kind"] == obs_cudaprof.SpanKindKernel {
					spans[i].Attrs["roofline.memory_ceiling_provenance"] = "unknown"
					spans[i].Attrs["roofline.compute_ceiling_provenance"] = "unknown"
				}
			}
		}
		return nil
	}
	cfg := s.cfg
	shape := obs_cudaprof.ServeShape{Rows: uint64(sh.rows), Hidden: uint64(cfg.HiddenSize), QueryDim: uint64(cfg.NumAttentionHeads * cfg.HeadDim()), KVDim: uint64(cfg.NumKeyValueHeads * cfg.HeadDim()), Intermediate: uint64(cfg.IntermediateSize), Vocab: uint64(cfg.VocabSize), Splits: uint64(s.attentionSplits(sh.rows)), SequenceTokens: sh.sequenceTokens}
	for i := range spans {
		sp := &spans[i]
		if sp.Attrs["span_kind"] != obs_cudaprof.SpanKindKernel {
			continue
		}
		name, _ := sp.Attrs["kernel.name"].(string)
		launch := shape
		if op, _ := sp.Attrs["kernel.op"].(string); op == "final_norm" || op == "argmax" || op == "scale_logits_fp8" || op == "lm_head_gemm" {
			launch.Rows = uint64(sh.outputs)
		}
		if name == "ServeAttention4" || name == "ServeAttention8" || name == "ServeAttentionCombine" {
			launch.Rows = uint64(sh.singles)
		}
		cost, ok := obs_cudaprof.ServeKernelCost(name, launch)
		if !ok {
			// cuBLASLt publishes its own analytically derived work. Its internal
			// compiled resources are not exposed by the custom module.
			f, fok := sp.Attrs["gemm.flops"].(int64)
			b, bok := sp.Attrs["gemm.bytes"].(int64)
			if !fok || !bok || b <= 0 {
				continue
			}
			cost = obs_cudaprof.KernelCost{Bytes: uint64(b), FLOPs: uint64(f)}
		}
		if r, ok := s.kernelResources[name]; ok {
			x, _ := sp.Attrs["block_dim_x"].(int)
			y, _ := sp.Attrs["block_dim_y"].(int)
			z, _ := sp.Attrs["block_dim_z"].(int)
			threads := x * y * z
			if threads > 0 && threads <= r.maxThreads {
				cost.Resource = &r.resource
				cost.ThreadsPerBlock = threads
			}
		}
		if cost.Bytes == 0 || sp.End <= sp.Start {
			continue
		}
		if err := obs_cudaprof.EnrichKernelSpan(sp, cost, *s.rooflineCeiling); err != nil {
			return err
		}
		if sp.Attrs["kernel.category"] == "cublaslt_gemm" {
			// The scalar ceiling does not describe Tensor Core GEMMs.
			delete(sp.Attrs, "roofline.compute_utilization_pct")
			sp.Attrs["roofline.bound"] = "unclassified"
			sp.Attrs["roofline.compute_utilization_available"] = false
		}
	}
	return obs_cudaprof.RollupKernelBytes(spans, s.rooflineCeiling.PeakMemoryGBps)
}

// Coarse in-kernel event IDs (1..10) and fine intra-kernel sub-stage IDs (11..27)
// matching SERVE_IKET_* in serve.cu.
const (
	serveIKETEmbedLookup       uint16 = 1
	serveIKETRMSNorm           uint16 = 2
	serveIKETRoPEKVStore       uint16 = 3
	serveIKETDecodeAttention   uint16 = 4
	serveIKETPrefillAttention  uint16 = 5
	serveIKETSwiGLU            uint16 = 6
	serveIKETArgmaxReduce      uint16 = 7
	serveIKETDecodeAttnCombine uint16 = 8
	serveIKETQuantBF16ToFP8    uint16 = 9
	serveIKETScaleLogitsFP8    uint16 = 10

	serveIKETRMSNormLoadSumSq         uint16 = 11
	serveIKETRMSNormBlockReduce       uint16 = 12
	serveIKETRMSNormScalePackStore    uint16 = 13
	serveIKETRoPEQKRotateStore        uint16 = 14
	serveIKETRoPEVCacheStore          uint16 = 15
	serveIKETDecodeAttnQSetup         uint16 = 16
	serveIKETDecodeAttnKVLoopSoftmax  uint16 = 17
	serveIKETDecodeAttnMergeWrite     uint16 = 18
	serveIKETPrefillAttnQFragSetup    uint16 = 19
	serveIKETPrefillAttnKVCPAsyncMMA  uint16 = 20
	serveIKETPrefillAttnEpilogueStore uint16 = 21
	serveIKETQuantFP8AmaxReduce       uint16 = 22
	serveIKETQuantFP8PackStore        uint16 = 23
	serveIKETSwiGLUSiLUCompute        uint16 = 24
	serveIKETSwiGLUPackStore          uint16 = 25
	serveIKETArgmaxVocabScan          uint16 = 26
	serveIKETArgmaxWarpBlockReduce    uint16 = 27
)

func serveIKETStageNames() map[uint16]string {
	return map[uint16]string{
		serveIKETEmbedLookup:              "embed_lookup",
		serveIKETRMSNorm:                  "rmsnorm",
		serveIKETRoPEKVStore:              "rope_kv_store",
		serveIKETDecodeAttention:          "decode_attention",
		serveIKETPrefillAttention:         "prefill_attention",
		serveIKETSwiGLU:                   "swiglu",
		serveIKETArgmaxReduce:             "argmax_reduce",
		serveIKETDecodeAttnCombine:        "decode_attn_combine",
		serveIKETQuantBF16ToFP8:           "quant_bf16_to_fp8",
		serveIKETScaleLogitsFP8:           "scale_logits_fp8",
		serveIKETRMSNormLoadSumSq:         "rmsnorm.load_sum_sq",
		serveIKETRMSNormBlockReduce:       "rmsnorm.block_reduce",
		serveIKETRMSNormScalePackStore:    "rmsnorm.scale_pack_store",
		serveIKETRoPEQKRotateStore:        "rope.qk_rotate_store",
		serveIKETRoPEVCacheStore:          "rope.v_cache_store",
		serveIKETDecodeAttnQSetup:         "decode_attn.q_setup",
		serveIKETDecodeAttnKVLoopSoftmax:  "decode_attn.kv_loop_softmax",
		serveIKETDecodeAttnMergeWrite:     "decode_attn.merge_write",
		serveIKETPrefillAttnQFragSetup:    "prefill_attn.q_frag_setup",
		serveIKETPrefillAttnKVCPAsyncMMA:  "prefill_attn.kv_cp_async_mma",
		serveIKETPrefillAttnEpilogueStore: "prefill_attn.epilogue_store",
		serveIKETQuantFP8AmaxReduce:       "quant_fp8.amax_reduce",
		serveIKETQuantFP8PackStore:        "quant_fp8.pack_store",
		serveIKETSwiGLUSiLUCompute:        "swiglu.silu_compute",
		serveIKETSwiGLUPackStore:          "swiglu.pack_store",
		serveIKETArgmaxVocabScan:          "argmax.vocab_scan",
		serveIKETArgmaxWarpBlockReduce:    "argmax.warp_block_reduce",
	}
}

func isServeCoarseStageName(name string) bool {
	switch name {
	case "embed_lookup",
		"rmsnorm",
		"rope_kv_store",
		"decode_attention",
		"prefill_attention",
		"swiglu",
		"argmax_reduce",
		"decode_attn_combine",
		"quant_bf16_to_fp8",
		"scale_logits_fp8":
		return true
	default:
		return false
	}
}

func serveSwiGLUFP8Threads(inter int) uint32 {
	if inter > 16*512 {
		return 1024
	}
	return 512
}

func (s *serveStep) tracingSettings() servesettings.Tracing {
	if s != nil && s.runtimeSnapshot != nil {
		t, err := effectiveServeTracingSettings(s.runtimeSnapshot)
		if err == nil {
			return t
		}
	}
	return defaultServeSettingsSnapshot().Tracing
}

func defaultServeIKETConfig() iket.Config {
	cfg, _ := serveIKETConfig(defaultServeSettingsSnapshot())
	return cfg
}

func serveIKETConfig(snapshot *servesettings.Snapshot) (iket.Config, error) {
	t, err := effectiveServeTracingSettings(snapshot)
	if err != nil {
		return iket.Config{}, err
	}
	maxEvents := 512
	var flags uint32
	if t.IKETSubStages || t.IKETOTLPOut != "" || t.IKETPerfettoOut != "" {
		maxEvents = 2048
	}
	if t.IKETSubStages {
		flags |= iket.FlagSubStages
	}
	return iket.Config{Grid: [3]int{4, 2, 1}, Block: [3]int{1024, 1, 1}, MaxEventsPerWarp: maxEvents, Flags: flags}, nil
}

func defaultServeIKETDeepConfig() iket.Config {
	return iket.Config{
		Grid:             [3]int{4, 2, 1},
		Block:            [3]int{1024, 1, 1},
		MaxEventsPerWarp: 2048,
		Flags:            iket.FlagSubStages,
	}
}

func compileServeKernels(dev *cuda.Device, disableIKET bool, noSub ...bool) (*nvrtc.CompiledModule, error) {
	if serveSourceErr != nil {
		return nil, serveSourceErr
	}
	src, err := serveFaultSource(serveCompileSource())
	if err != nil {
		return nil, err
	}
	return nvrtc.Compile(src, serveKernelOptions(nvrtc.WithDeviceArch(dev), disableIKET, noSub...)...)
}

// serveKernelOptions returns the NVRTC options for serve.cu, with arch
// selecting the target. The precompiled images in serve_aot.go and
// serve_iket_aot.go must use the same defines.
func serveKernelOptions(arch nvrtc.Option, disableIKET bool, noSub ...bool) []nvrtc.Option {
	opts := []nvrtc.Option{
		nvrtc.WithName(serveSourceName),
		arch,
	}
	if disableIKET {
		opts = append(opts, nvrtc.WithDefines("CUDAPROFILE_DISABLE=1"))
	} else {
		opts = append(opts, nvrtc.WithDefines("LLAMA_SERVE_IKET=1"))
	}
	if !disableIKET && len(noSub) > 0 && noSub[0] {
		opts = append(opts, nvrtc.WithDefines("SERVE_IKET_NO_SUBSTAGES=1"))
	}
	return opts
}

const serveGEMMTimestampCUDA = `
extern "C" __global__ void ServeGEMMTimestampTick(unsigned long long* out, int slot, int counter_slot) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        out[slot] = t;
        if (slot == 0 && counter_slot >= 0 && t != 0) {
            atomicAdd(&out[counter_slot], 1ULL);
        }
    }
}
`

type serveIKET struct {
	probes                         *serveProbeOps
	selectionSet, selected, parked bool
	earlyRate                      int
	sampleIndex, stepsSeen         uint64
	mod                            *cuda.Module
	cfg                            iket.Config
	subStages                      bool
	gemmTimestamps                 bool
	ringSize                       int
	ringHead                       int
	ringCount                      int
	lastSlot                       int
	devBuf                         cuda.Slice[byte]
	devRing                        []cuda.Slice[byte]
	hostInit                       []byte
	hostDrain                      []byte
	hostRing                       [][]byte
	liveConsumers                  []*iket.LiveConsumer
	gemmTSMod                      *cuda.Module
	gemmTSKernel                   *cuda.Kernel
	devGEMMTicks                   cuda.Slice[uint64]
	hostGEMMTicksInit              []uint64
	hostGEMMTicksDrain             []uint64
	lastGEMMTicks                  [][2]uint64
	graphLaunchesSeen              uint64
	graphLaunchesTimed             uint64
	gemmNodesSeen                  uint64
	gemmNodesTimed                 uint64
	pendingLaunchSeen              bool
	pendingGEMMsSeen               uint64
	otlpOut                        string
	perfettoOut                    string
	perfettoSpans                  []obs_cudaprof.Span
	traceID                        string
	sessionSpanID                  string
	sessionEmitted                 bool
	stepSeq                        int
	cal                            *iket.ClockCalibration
	tsBracket                      *serveTimestampBracket
	lastGraphHit                   bool
	hasLastGraph                   bool

	// clocks holds the session's calibrations, starting with cal, and
	// says when the next is due. recal counts the recalibrations after
	// the first and the host time they took.
	clocks *iket.ClockSession
	recal  serveRecalStats
}

const serveTimestampHelperCUDA = `
extern "C" __global__ void ServeTimestampStamp(unsigned long long* out, int slot) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        out[slot] = t;
    }
}

extern "C" __global__ void ServeTimestampSampleTicks(unsigned long long* out, int count) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        for (int i = 0; i < count; i++) {
            unsigned long long c0 = clock64();
            unsigned long long wait = (unsigned long long)((i & 7) * 8);
            while (clock64() - c0 < wait) {
            }
            unsigned long long t;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
            out[i] = t;
        }
    }
}
`

const serveTickSampleCount = 512

type serveTimestampBracket struct {
	mod         *cuda.Module
	kernel      *cuda.Kernel
	ticksKernel *cuda.Kernel
	devBuf      cuda.Slice[uint64]
	host        []uint64
}

func newServeTimestampBracket(dev *cuda.Device, arena *cuda.Arena) (*serveTimestampBracket, error) {
	compiled, err := nvrtc.Compile(
		serveTimestampHelperCUDA,
		nvrtc.WithName("serve_ts_stamp.cu"),
		nvrtc.WithDeviceArch(dev),
	)
	if err != nil {
		return nil, err
	}
	mod, err := loadCUDAProgram(dev, compiled)
	if err != nil {
		return nil, err
	}
	fn, err := mod.Function("ServeTimestampStamp")
	if err != nil {
		mod.Close()
		return nil, err
	}
	ticksFn, err := mod.Function("ServeTimestampSampleTicks")
	if err != nil {
		mod.Close()
		return nil, err
	}
	devBuf := cuda.AllocIn[uint64](arena, "serve-ts-stamp", serveTickSampleCount)
	if err := arena.Err(); err != nil {
		mod.Close()
		return nil, err
	}
	return &serveTimestampBracket{
		mod:         mod,
		kernel:      fn,
		ticksKernel: ticksFn,
		devBuf:      devBuf,
		host:        make([]uint64, serveTickSampleCount),
	}, nil
}

// copyHead copies the first len(dst) elements of src to dst. Copying a
// whole cudamem.Slice into a shorter dst is an error, so reading the two
// stamps of the serveTickSampleCount-long bracket buffer needs the slice.
func copyHead[S interface {
	Slice(low, high int) S
	CopyToHost([]uint64) error
}](src S, dst []uint64) error {
	return src.Slice(0, len(dst)).CopyToHost(dst)
}

func (b *serveTimestampBracket) close() error {
	if b == nil || b.mod == nil {
		return nil
	}
	err := b.mod.Close()
	b.mod = nil
	return err
}

func (b *serveTimestampBracket) stamp(stream *cuda.Stream, slot int32) error {
	return cuda.OwnedKernel(b.kernel).On(stream).Grid(1, 1, 1).Block(1, 1, 1).Launch(b.devBuf, slot)
}

func (b *serveTimestampBracket) measureTimerTickNs(stream *cuda.Stream) (uint64, error) {
	if err := cuda.OwnedKernel(b.ticksKernel).On(stream).Grid(1, 1, 1).Block(32, 1, 1).Launch(b.devBuf, int32(serveTickSampleCount)); err != nil {
		return 0, err
	}
	if err := stream.Synchronize(context.Background()); err != nil {
		return 0, err
	}
	if err := b.devBuf.CopyToHost(b.host); err != nil {
		return 0, err
	}
	tick := iket.ResolveTickQuantumFromTimestamps(b.host)
	if tick == 0 {
		tick = iket.DefaultGlobalTimerToleranceNs
	}
	return tick, nil
}

func (b *serveTimestampBracket) readSpan(dev *cuda.Device) (startTick, endTick uint64, err error) {
	err = dev.WithContext(func() error {
		return copyHead(b.devBuf, b.host[:2])
	})
	if err != nil {
		return 0, 0, err
	}
	return b.host[0], b.host[1], nil
}

// calibrateDeviceGlobaltimer measures the host CLOCK_MONOTONIC to device %globaltimer
// clock calibration across 32 minimum-round-trip bracketed samples.
func calibrateDeviceGlobaltimer(dev *cuda.Device, stream *cuda.Stream, ts *serveTimestampBracket) (*iket.ClockCalibration, error) {
	return calibrateDeviceGlobaltimerSamples(dev, stream, ts, 32)
}

// serveRecalStats counts a session's recalibrations after the first.
type serveRecalStats struct {
	count, failed int
	total, max    time.Duration
}

// newServeClockSession returns a session holding cal, or nil when there is
// no measured calibration to start from.
func newServeClockSession(cal *iket.ClockCalibration) *iket.ClockSession {
	if cal == nil {
		return nil
	}
	cs := iket.NewClockSession(iket.CalibrationConfig{})
	if err := cs.Add(*cal); err != nil {
		return nil
	}
	return cs
}

// stepCalibration returns the calibration for a step ending at host time
// hostEndNs. When a recalibration is due it takes one first, on stream,
// which the step has already synchronized. A failed recalibration keeps the
// existing anchors; their bound keeps growing.
func (ik *serveIKET) stepCalibration(dev *cuda.Device, stream *cuda.Stream, hostEndNs uint64) *iket.ClockCalibration {
	if ik.clocks == nil || hostEndNs == 0 {
		return ik.cal
	}
	if ik.tsBracket != nil && ik.clocks.Due(hostEndNs) {
		t0 := time.Now()
		c, err := calibrateDeviceGlobaltimer(dev, stream, ik.tsBracket)
		if err == nil {
			err = ik.clocks.Add(*c)
		}
		d := time.Since(t0)
		if err != nil {
			ik.recal.failed++
		} else {
			ik.recal.count++
			ik.recal.total += d
			ik.recal.max = max(ik.recal.max, d)
		}
	}
	cal, ok := ik.clocks.At(hostEndNs)
	if !ok {
		return ik.cal
	}
	return &cal
}

func calibrateDeviceGlobaltimerSamples(dev *cuda.Device, stream *cuda.Stream, ts *serveTimestampBracket, samples int) (*iket.ClockCalibration, error) {
	if dev == nil || stream == nil || ts == nil {
		return nil, errors.New("serve clock calibration: nil device, stream, or timestamp bracket")
	}
	if samples <= 0 {
		samples = 32
	}
	var cal iket.ClockCalibration
	err := dev.WithContext(func() error {
		// Measure per-device %globaltimer tick resolution (32 ns on GB10, 1024 ns on L4).
		tickNs, err := ts.measureTimerTickNs(stream)
		if err != nil {
			return err
		}
		// Warm up once so the first sample does not include module/launch setup.
		if err := ts.stamp(stream, 0); err != nil {
			return err
		}
		if err := stream.Synchronize(context.Background()); err != nil {
			return err
		}
		cal, err = iket.MeasureClockCalibration(iket.CalibrationConfig{
			Samples:     samples,
			TimerTickNs: tickNs,
		}, func() (iket.ClockSample, error) {
			h0, err := iket.MonotonicNanos()
			if err != nil {
				return iket.ClockSample{}, err
			}
			// CLOCK_MONOTONIC_RAW, nested inside the monotonic bracket,
			// is optional: without it the bound budgets for slew.
			r0, _ := iket.MonotonicRawNanos()
			if err := ts.stamp(stream, 0); err != nil {
				return iket.ClockSample{}, err
			}
			if err := stream.Synchronize(context.Background()); err != nil {
				return iket.ClockSample{}, err
			}
			r1, _ := iket.MonotonicRawNanos()
			h1, err := iket.MonotonicNanos()
			if err != nil {
				return iket.ClockSample{}, err
			}
			if err := copyHead(ts.devBuf, ts.host[:2]); err != nil {
				return iket.ClockSample{}, err
			}
			if r0 == 0 || r1 == 0 {
				r0, r1 = 0, 0
			}
			return iket.ClockSample{
				HostBeforeNs:   h0,
				DeviceTick:     ts.host[0],
				HostAfterNs:    h1,
				HostRawStartNs: r0,
				HostRawEndNs:   r1,
			}, nil
		})
		return err
	})
	if err != nil {
		return nil, err
	}
	return &cal, nil
}

// ServeIKETGraphAttributionCoverage reports kernel-level timing coverage across
// CUDA graph launches for a serveStep.
type ServeIKETGraphAttributionCoverage struct {
	Enabled            bool    `json:"enabled"`
	GraphLaunchesSeen  uint64  `json:"graph_launches_seen"`
	GraphLaunchesTimed uint64  `json:"graph_launches_timed"`
	GEMMNodesSeen      uint64  `json:"gemm_nodes_seen"`
	GEMMNodesTimed     uint64  `json:"gemm_nodes_timed"`
	LaunchCoverage     float64 `json:"launch_coverage"`
	GEMMNodeCoverage   float64 `json:"gemm_node_coverage"`
	TimingSource       string  `json:"timing_source"`
	Completeness       string  `json:"completeness"`
}

func (ik *serveIKET) gemmTimestampsEnabled() bool {
	return ik != nil && ik.gemmTimestamps && ik.gemmTSKernel != nil && ik.devGEMMTicks.Len() > 0
}

func (ik *serveIKET) stampGEMMTick(stream *cuda.Stream, slot int32) error {
	if !ik.gemmTimestampsEnabled() {
		return nil
	}
	counterSlot := int32(ik.devGEMMTicks.Len() - 1)
	if int(slot) < 0 || slot >= counterSlot {
		return fmt.Errorf("serve iket gemm tick slot %d out of range [0,%d)", slot, counterSlot)
	}
	return cuda.OwnedKernel(ik.gemmTSKernel).On(stream).Grid(1, 1, 1).Block(1, 1, 1).Launch(ik.devGEMMTicks, slot, counterSlot)
}

func (ik *serveIKET) noteGraphLaunch(sh serveShape, numLayers int) {
	if ik == nil {
		return
	}
	ik.graphLaunchesSeen++
	gemms := uint64(4 * numLayers)
	if sh.outputs > 0 {
		gemms++
	}
	ik.gemmNodesSeen += gemms
	ik.pendingLaunchSeen = true
	ik.pendingGEMMsSeen = gemms
}

func (s *serveStep) resetCapturedGraphs() {
	if s == nil {
		return
	}
	for sh, e := range s.graphs {
		if e != nil {
			_ = e.Close()
		}
		delete(s.graphs, sh)
	}
}

func (s *serveStep) setIKETGEMMTimestamps(enabled bool) {
	if s == nil || s.iket == nil {
		return
	}
	if s.iket.gemmTimestamps == enabled {
		return
	}
	s.iket.gemmTimestamps = enabled
	s.resetCapturedGraphs()
}

func setServeIKETProfGlobal(mod *cuda.Module, prof driver.DevicePtr) error {
	addr := uint64(prof)
	return mod.WithGlobal("serve_iket_prof", func(d driver.DevicePtr, n uint) error {
		if n != 8 {
			return fmt.Errorf("serve_iket_prof is %d bytes, want 8", n)
		}
		return d.CopyFromHostPtr(unsafe.Pointer(&addr), n)
	})
}

func defaultServeIKETRingSize() int {
	return defaultServeSettingsSnapshot().Compiler.IKETRingSlots
}

func (s *serveStep) iketRingSize() int {
	if s != nil && s.runtimeSnapshot != nil {
		return s.runtimeSnapshot.Compiler.IKETRingSlots
	}
	return defaultServeIKETRingSize()
}

func (s *serveStep) enableIKET(cfg iket.Config) error {
	t, err := effectiveServeTracingSettings(s.runtimeSnapshot)
	if err != nil {
		return err
	}
	return s.enableIKETRing(cfg, t.IKETSubStages && !s.iketNoSubStages, s.iketRingSize())
}

func (s *serveStep) enableIKETSubStages(cfg iket.Config) error {
	return s.enableIKETRing(cfg, true, s.iketRingSize())
}

func (s *serveStep) enableIKETWithOptions(cfg iket.Config, subStages bool) error {
	return s.enableIKETRing(cfg, subStages, s.iketRingSize())
}

// validateTracingSettings checks preparation requirements before graph warming.
func (s *serveStep) validateTracingSettings(next *servesettings.Snapshot) error {
	if next == nil {
		return errors.New("trace settings snapshot is nil")
	}
	if err := validateFlightTracingUpdate(s.runtimeSnapshot, next, s.reqTrace != nil && s.reqTrace.flight != nil); err != nil {
		return err
	}
	t, err := effectiveServeTracingSettings(next)
	if err != nil {
		return err
	}
	if s.iketNoSubStages && serveIKETCompileSubStages(next) {
		return errors.New("trace settings require substages compiled at startup")
	}
	defaults := defaultServeSettingsSnapshot().Tracing
	if s.reqTrace == nil && (t.RequestsEnabled != defaults.RequestsEnabled || t.RequestsToken != defaults.RequestsToken || t.RequestsDir != defaults.RequestsDir || t.RequestsMaxConcurrent != defaults.RequestsMaxConcurrent || t.RequestsMaxStepsPerSec != defaults.RequestsMaxStepsPerSec) {
		return errors.New("trace.requests_enabled and request tracing defaults require the request tracing backend")
	}
	if s.iket == nil {
		if t.IKETEnabled || t.IKETOTLPOut != "" || t.IKETPerfettoOut != "" {
			return errors.New("trace.iket_enabled requires instrumentation enabled at startup")
		}
		return nil
	}
	if t.IKETSubStages {
		minEvents := 2048
		if s.cfg.NumHiddenLayers > 20 {
			minEvents = 4096
		}
		if s.iket.cfg.MaxEventsPerWarp < minEvents {
			return errors.New("trace.iket_substages requires substage capacity enabled at startup")
		}
	}
	if t.IKETEnabled && t.IKETGEMMTimestamps && (s.iket.gemmTSKernel == nil || s.iket.devGEMMTicks.Len() == 0) {
		return errors.New("trace.iket_gemm_timestamps requires timestamp resources enabled at startup")
	}
	return nil
}

// applyTracingSettings stages host metadata without destroying captured graphs.
// The caller holds the step boundary and restores prev with this method if graph
// warming fails. No device allocation occurs here.
func (s *serveStep) applyTracingSettings(next *servesettings.Snapshot) error {
	if err := s.validateTracingSettings(next); err != nil {
		return err
	}
	if s.iket == nil {
		return nil
	}
	t, err := effectiveServeTracingSettings(next)
	if err != nil {
		return err
	}
	cfg := s.iket.cfg
	cfg.Flags &^= iket.FlagSubStages
	if t.IKETSubStages {
		cfg.Flags |= iket.FlagSubStages
	}
	raw, err := iket.NewBuffer(cfg)
	if err != nil {
		return fmt.Errorf("prepare trace.iket_substages: %w", err)
	}
	if len(raw) != len(s.iket.hostInit) {
		return errors.New("trace settings change buffer capacity")
	}
	if s.mod != nil {
		var prof driver.DevicePtr
		if t.IKETEnabled {
			prof = s.iket.devBuf.Ptr()
		}
		if err := setServeIKETProfGlobal(s.mod, prof); err != nil {
			return fmt.Errorf("prepare trace.iket_enabled: %w", err)
		}
	}
	s.iket.cfg = cfg
	s.iket.hostInit = raw
	s.iket.subStages = t.IKETSubStages
	s.iket.gemmTimestamps = t.IKETEnabled && t.IKETGEMMTimestamps
	s.iket.otlpOut, s.iket.perfettoOut = t.IKETOTLPOut, t.IKETPerfettoOut
	return nil
}

func (s *serveStep) enableIKETRing(cfg iket.Config, subStages bool, ringSize int) error {
	if s == nil || s.mod == nil || s.arena == nil {
		return errors.New("serve step: uninitialized step")
	}
	if ringSize <= 0 {
		ringSize = 1
	}
	if cfg.Grid == ([3]int{}) {
		cfg.Grid = [3]int{4, 2, 1}
	}
	if cfg.Block == ([3]int{}) {
		cfg.Block = [3]int{1024, 1, 1}
	}
	if cfg.MaxEventsPerWarp <= 0 {
		cfg.MaxEventsPerWarp = 512
	}
	if subStages && cfg.MaxEventsPerWarp < 2048 {
		cfg.MaxEventsPerWarp = 2048
	}
	if subStages && s.cfg.NumHiddenLayers > 20 && cfg.MaxEventsPerWarp < 4096 {
		cfg.MaxEventsPerWarp = 4096
	}
	if subStages {
		cfg.Flags |= iket.FlagSubStages
	}
	if ringSize > 1 {
		cfg.Flags |= iket.FlagRingWrap
	}
	raw, err := iket.NewBuffer(cfg)
	if err != nil {
		return fmt.Errorf("serve iket buffer: %w", err)
	}
	hostInit := make([]byte, len(raw))
	copy(hostInit, raw)

	devRing := make([]cuda.Slice[byte], ringSize)
	hostRing := make([][]byte, ringSize)
	liveConsumers := make([]*iket.LiveConsumer, ringSize)
	info := iket.LaunchInfo{
		KernelName: "llama_serve_step",
		Grid:       cfg.Grid,
		Block:      cfg.Block,
		Names:      serveIKETStageNames(),
	}
	for i := range ringSize {
		bufName := "serve-iket-buffer"
		if ringSize > 1 {
			bufName = fmt.Sprintf("serve-iket-buffer-%d", i)
		}
		devRing[i] = cuda.AllocIn[byte](s.arena, bufName, len(raw))
		if err := s.arena.Err(); err != nil {
			return fmt.Errorf("serve iket device alloc[%d]: %w", i, err)
		}
		if err := devRing[i].CopyFromHost(hostInit); err != nil {
			return fmt.Errorf("serve iket device init[%d]: %w", i, err)
		}
		hostRing[i] = make([]byte, len(raw))
		lc, err := iket.NewLiveConsumer(cfg, info)
		if err != nil {
			return fmt.Errorf("serve iket live consumer[%d]: %w", i, err)
		}
		liveConsumers[i] = lc
	}
	if err := setServeIKETProfGlobal(s.mod, devRing[0].Ptr()); err != nil {
		return fmt.Errorf("serve iket set global: %w", err)
	}

	gemmTimestamps := s.tracingSettings().IKETGEMMTimestamps
	maxGEMMs := max(4*len(s.layers)+1, 64)
	var (
		gemmTSMod          *cuda.Module
		gemmTSKernel       *cuda.Kernel
		devGEMMTicks       cuda.Slice[uint64]
		hostGEMMTicksInit  []uint64
		hostGEMMTicksDrain []uint64
	)
	if s.dev != nil {
		compiled, err := nvrtc.Compile(
			serveGEMMTimestampCUDA,
			nvrtc.WithName("serve_gemm_ts_tick.cu"),
			nvrtc.WithDeviceArch(s.dev),
		)
		if err != nil {
			return fmt.Errorf("serve iket compile gemm timestamp kernel: %w", err)
		}
		gemmTSMod, err = loadCUDAProgram(s.dev, compiled)
		if err != nil {
			return fmt.Errorf("serve iket load gemm timestamp kernel: %w", err)
		}
		gemmTSKernel, err = gemmTSMod.Function("ServeGEMMTimestampTick")
		if err != nil {
			_ = gemmTSMod.Close()
			return fmt.Errorf("serve iket bind gemm timestamp kernel: %w", err)
		}
		devGEMMTicks = cuda.AllocIn[uint64](s.arena, "serve-iket-gemm-ticks", 2*maxGEMMs+1)
		if err := s.arena.Err(); err != nil {
			_ = gemmTSMod.Close()
			return fmt.Errorf("serve iket gemm ticks alloc: %w", err)
		}
		hostGEMMTicksInit = make([]uint64, 2*maxGEMMs)
		hostGEMMTicksDrain = make([]uint64, 2*maxGEMMs+1)
		if err := devGEMMTicks.CopyFromHost(hostGEMMTicksDrain); err != nil {
			_ = gemmTSMod.Close()
			return fmt.Errorf("serve iket gemm ticks init: %w", err)
		}
	}

	if s.iket != nil {
		_ = s.iket.close()
	}
	nowNano := time.Now().UnixNano()
	traceID := deriveServeHexID(fmt.Sprintf("llama-infer-trace:%d:%d", os.Getpid(), nowNano), 16)
	sessionID := deriveServeHexID(fmt.Sprintf("llama-infer-session:%s", traceID), 8)
	var tsBracket *serveTimestampBracket
	var cal *iket.ClockCalibration
	if s.dev != nil && s.stream != nil {
		if b, bErr := newServeTimestampBracket(s.dev, s.arena); bErr == nil {
			tsBracket = b
			if c, cErr := calibrateDeviceGlobaltimer(s.dev, s.stream, tsBracket); cErr == nil {
				cal = c
			}
		}
	}
	s.iket = &serveIKET{
		mod:                s.mod,
		cfg:                cfg,
		subStages:          subStages,
		gemmTimestamps:     gemmTimestamps,
		ringSize:           ringSize,
		devBuf:             devRing[0],
		devRing:            devRing,
		hostInit:           hostInit,
		hostDrain:          hostRing[0],
		hostRing:           hostRing,
		liveConsumers:      liveConsumers,
		gemmTSMod:          gemmTSMod,
		gemmTSKernel:       gemmTSKernel,
		devGEMMTicks:       devGEMMTicks,
		hostGEMMTicksInit:  hostGEMMTicksInit,
		hostGEMMTicksDrain: hostGEMMTicksDrain,
		otlpOut:            s.tracingSettings().IKETOTLPOut,
		perfettoOut:        s.tracingSettings().IKETPerfettoOut,
		traceID:            traceID,
		sessionSpanID:      sessionID,
		cal:                cal,
		tsBracket:          tsBracket,
		clocks:             newServeClockSession(cal),
	}
	s.resetCapturedGraphs()
	return nil
}

func (ik *serveIKET) close() error {
	if ik == nil {
		return nil
	}
	var err error
	if ik.gemmTSMod != nil {
		err = errors.Join(err, ik.gemmTSMod.Close())
		ik.gemmTSMod = nil
		ik.gemmTSKernel = nil
	}
	if ik.tsBracket != nil {
		err = errors.Join(err, ik.tsBracket.close())
		ik.tsBracket = nil
	}
	return err
}

func (s *serveStep) disableIKET() error {
	if s == nil || s.mod == nil {
		return nil
	}
	var closeErr error
	if s.iket != nil {
		closeErr = s.iket.close()
	}
	s.iket = nil
	s.resetCapturedGraphs()
	return errors.Join(closeErr, setServeIKETProfGlobal(s.mod, 0))
}

func (ik *serveIKET) resetAsync(stream *cuda.Stream) error {
	if ik == nil {
		return nil
	}
	slot := 0
	if ik.ringSize > 1 {
		slot = ik.ringHead % ik.ringSize
		ik.ringHead = (slot + 1) % ik.ringSize
	}
	ik.lastSlot = slot
	ik.ringCount++
	ik.devBuf = ik.devRing[slot]
	ik.hostDrain = ik.hostRing[slot]
	if err := ik.devBuf.CopyFromHostAsync(ik.hostInit, stream); err != nil {
		return err
	}
	if ik.devGEMMTicks.Len() > 1 && len(ik.hostGEMMTicksInit) == ik.devGEMMTicks.Len()-1 {
		if err := ik.devGEMMTicks.Slice(0, len(ik.hostGEMMTicksInit)).CopyFromHostAsync(ik.hostGEMMTicksInit, stream); err != nil {
			return err
		}
	}
	if (ik.ringSize > 1 || ik.parked) && ik.mod != nil {
		ik.parked = false
		return setServeIKETProfGlobal(ik.mod, ik.devBuf.Ptr())
	}
	return nil
}

func (s *serveStep) drainIKETRaw(dst []byte) ([]byte, error) {
	if s == nil || s.iket == nil {
		return nil, errors.New("serve step: iket is not enabled")
	}
	slot := s.iket.lastSlot
	if slot < 0 || slot >= len(s.iket.devRing) {
		return nil, fmt.Errorf("serve iket: slot %d out of range [0, %d)", slot, len(s.iket.devRing))
	}
	devBuf := s.iket.devRing[slot]
	n := len(s.iket.hostRing[slot])
	if len(dst) < n {
		dst = make([]byte, n)
	} else {
		dst = dst[:n]
	}
	err := s.dev.WithContext(func() error {
		return devBuf.CopyToHost(dst)
	})
	if err != nil {
		return nil, fmt.Errorf("serve iket copy to host: %w", err)
	}
	return dst, nil
}

func (s *serveStep) decodeIKETRaw(raw []byte, kernelName string) (*iket.Trace, error) {
	if s == nil || s.iket == nil {
		return nil, errors.New("serve step: iket is not enabled")
	}
	name := kernelName
	if name == "" {
		name = "llama_serve_step"
	}
	tr, err := iket.Decode(raw, iket.LaunchInfo{
		KernelName: name,
		Grid:       s.iket.cfg.Grid,
		Block:      s.iket.cfg.Block,
		Names:      serveIKETStageNames(),
	})
	if err != nil {
		return nil, fmt.Errorf("serve iket decode: %w", err)
	}
	tr.ResolveTimerResolutionNs()
	return tr, nil
}

func (s *serveStep) drainIKET(kernelName string) (*iket.Trace, error) {
	if s == nil || s.iket == nil {
		return nil, errors.New("serve step: iket is not enabled")
	}
	slot := s.iket.lastSlot
	return s.drainIKETSlot(slot, kernelName)
}

func (s *serveStep) drainIKETSlot(slot int, kernelName string) (*iket.Trace, error) {
	if s == nil || s.iket == nil {
		return nil, errors.New("serve step: iket is not enabled")
	}
	if slot < 0 || slot >= len(s.iket.devRing) {
		return nil, fmt.Errorf("serve iket: slot %d out of range [0, %d)", slot, len(s.iket.devRing))
	}
	devBuf := s.iket.devRing[slot]
	hostDrain := s.iket.hostRing[slot]
	err := s.dev.WithContext(func() error {
		if err := devBuf.CopyToHost(hostDrain); err != nil {
			return err
		}
		if s.iket.devGEMMTicks.Len() > 0 && len(s.iket.hostGEMMTicksDrain) == s.iket.devGEMMTicks.Len() {
			if err := s.iket.devGEMMTicks.CopyToHost(s.iket.hostGEMMTicksDrain); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("serve iket copy to host: %w", err)
	}
	s.iket.hostDrain = hostDrain
	name := kernelName
	if name == "" {
		name = "llama_serve_step"
	}
	tr, err := iket.Decode(hostDrain, iket.LaunchInfo{
		KernelName: name,
		Grid:       s.iket.cfg.Grid,
		Block:      s.iket.cfg.Block,
		Names:      serveIKETStageNames(),
	})
	if err != nil {
		return nil, fmt.Errorf("serve iket decode: %w", err)
	}
	tr.ResolveTimerResolutionNs()
	pairs := len(s.iket.hostGEMMTicksInit) / 2
	s.iket.lastGEMMTicks = make([][2]uint64, pairs)
	var timedGEMMs uint64
	for i := 0; i < pairs; i++ {
		t0 := s.iket.hostGEMMTicksDrain[2*i]
		t1 := s.iket.hostGEMMTicksDrain[2*i+1]
		s.iket.lastGEMMTicks[i] = [2]uint64{t0, t1}
		if t0 > 0 && t1 >= t0 {
			timedGEMMs++
		}
	}
	var devLaunchesTimed uint64
	if len(s.iket.hostGEMMTicksDrain) > 2*pairs {
		devLaunchesTimed = s.iket.hostGEMMTicksDrain[2*pairs]
	}
	if s.iket.pendingLaunchSeen {
		hasCustomRanges := false
		for _, l := range tr.Launches {
			if len(l.Ranges) > 0 {
				hasCustomRanges = true
				break
			}
		}
		if hasCustomRanges && timedGEMMs > 0 {
			if devLaunchesTimed > 0 {
				s.iket.graphLaunchesTimed = min(devLaunchesTimed, s.iket.graphLaunchesSeen)
			} else {
				s.iket.graphLaunchesTimed++
			}
			if s.iket.pendingGEMMsSeen > 0 && timedGEMMs >= s.iket.pendingGEMMsSeen && s.iket.graphLaunchesTimed == s.iket.graphLaunchesSeen {
				s.iket.gemmNodesTimed = s.iket.gemmNodesSeen
			} else {
				s.iket.gemmNodesTimed += min(timedGEMMs, s.iket.pendingGEMMsSeen)
			}
		} else if hasCustomRanges && !s.iket.gemmTimestampsEnabled() {
			s.iket.graphLaunchesTimed++
		}
		s.iket.pendingLaunchSeen = false
		s.iket.pendingGEMMsSeen = 0
	}
	return tr, nil
}

func (s *serveStep) drainIKETRing(kernelName string) ([]*iket.Trace, error) {
	if s == nil || s.iket == nil {
		return nil, errors.New("serve step: iket is not enabled")
	}
	n := min(s.iket.ringCount, s.iket.ringSize)
	if n == 0 {
		n = 1
	}
	startSlot := 0
	if s.iket.ringCount > s.iket.ringSize && s.iket.ringSize > 1 {
		startSlot = s.iket.ringHead % s.iket.ringSize
	}
	traces := make([]*iket.Trace, 0, n)
	for i := range n {
		slot := (startSlot + i) % max(s.iket.ringSize, 1)
		tr, err := s.drainIKETSlot(slot, kernelName)
		if err != nil {
			return nil, err
		}
		traces = append(traces, tr)
	}
	return traces, nil
}

func (s *serveStep) pollIKETSlot(slot int) ([]iket.Range, []iket.Marker, []iket.WarpLifetime, error) {
	if s == nil || s.iket == nil {
		return nil, nil, nil, errors.New("serve step: iket is not enabled")
	}
	if slot < 0 || slot >= len(s.iket.devRing) {
		return nil, nil, nil, fmt.Errorf("serve iket: slot %d out of range [0, %d)", slot, len(s.iket.devRing))
	}
	devBuf := s.iket.devRing[slot]
	hostDrain := s.iket.hostRing[slot]
	if err := s.dev.WithContext(func() error {
		return devBuf.CopyToHost(hostDrain)
	}); err != nil {
		return nil, nil, nil, fmt.Errorf("serve iket copy to host: %w", err)
	}
	return s.iket.liveConsumers[slot].Poll(hostDrain)
}

// serveIKETEdges are the intra-CTA producer-consumer handoffs between serving
// kernel stages. Stage spans of a kernel without these stages get no links.
var serveIKETEdges = []obs_cudaprof.IKETEdge{
	{FromStage: "rmsnorm.load_sum_sq", ToStage: "rmsnorm.block_reduce", Scope: "block"},
	{FromStage: "rmsnorm.block_reduce", ToStage: "rmsnorm.scale_pack_store", Scope: "block"},
	{FromStage: "quant_fp8.amax_reduce", ToStage: "quant_fp8.pack_store", Scope: "block"},
	{FromStage: "argmax.vocab_scan", ToStage: "argmax.warp_block_reduce", Scope: "block"},
}

func serveIKETToOTLP(
	traceID string,
	parentKernelSpanID string,
	tr *iket.Trace,
	cal *iket.ClockCalibration,
	opts *iket.OTLPOptions,
) ([]iket.OTLPSpan, []iket.OTLPStageSummary, error) {
	return iket.TraceToOTLPSpans(traceID, parentKernelSpanID, tr, cal, opts)
}

// ServeStepOTLPOptions configures the 6-level hierarchical OTel trace emission
// for a serveStep execution.
type ServeStepOTLPOptions struct {
	requestSnapshot         *servesettings.Snapshot
	requestOwned            bool
	TraceID                 string
	SessionSpanID           string
	EmitSessionSpan         bool
	SessionKind             string
	SessionSteps            string
	SessionIsRequestLatency bool
	StepIndex               int
	Phase                   string
	BatchRows               int
	GraphReplay             bool
	LaunchMode              string
	GridID                  int64
	GPUName                 string
	GPUArch                 string
	DriverVersion           string
	PeakDRAMGBps            float64
	HostName                string
	Calibration             *iket.ClockCalibration
	TraceOpts               *IKETTraceOptions
	PerfettoTracePath       string
	TotalWarpsTraced        int
	GEMMTicks               [][2]uint64
	GraphLaunchesSeen       uint64
	GraphLaunchesTimed      uint64
	WaveID                  uint64
	WaveRequestIDs          []string
	StepExternalID          uint64
	HostStartNs             uint64
	HostLaunchEndNs         uint64
	HostEndNs               uint64
	HostEnd                 iket.HostInstant
	StepSummary             *obs_cudaprof.StepSummary
	// StepAttrs are added to the step span's attributes.
	StepAttrs map[string]any
}

type serveExpectedOp struct {
	layerSection     string
	layerType        string
	layerIndex       int
	subsys           string // "embedding", "attn", "mlp", "lm_head"
	isGEMM           bool
	spanName         string
	kernelName       string
	opName           string
	coarseStage      string
	groupIdx         int
	grid             [3]int
	block            [3]int
	gemmM            int
	gemmN            int
	gemmK            int
	ranges           []iket.Range
	minStartTick     uint64
	maxEndTick       uint64
	gemmTimingSource string
}

func (s *serveStep) expectedStepOps(sh serveShape) []*serveExpectedOp {
	m, mo, ms := sh.rows, sh.outputs, sh.singles
	cfg := &s.cfg
	h, inter, hd := cfg.HiddenSize, cfg.IntermediateSize, cfg.HeadDim()
	qH, kvH := cfg.NumAttentionHeads, cfg.NumKeyValueHeads
	qDim := qH * hd
	kvDim := kvH * hd
	qkvDim := qDim + 2*kvDim
	normThreads := h / 8
	splits := s.attentionSplits(m)
	vocab := cfg.VocabSize

	rmsnormKernel := "ServeRMSNorm"
	if s.fp8 {
		rmsnormKernel = "ServeRMSNormFP8"
	}
	attnKernel := "ServeAttention8"
	if qH/kvH <= 4 {
		attnKernel = "ServeAttention4"
	}
	swigluKernel := "ServeSwiGLU"
	swigluGrid := [3]int{(inter/4 + 255) / 256, m, 1}
	swigluBlock := [3]int{256, 1, 1}
	if s.fp8 {
		swigluKernel = "ServeSwiGLUFP8"
		swigluGrid = [3]int{m, 1, 1}
		swigluBlock = [3]int{int(serveSwiGLUFP8Threads(inter)), 1, 1}
	}

	var ops []*serveExpectedOp
	groupIdx := 0

	addCustom := func(section, ltype string, lidx int, subsys, kName, opName, stage string, grid, block [3]int) {
		ops = append(ops, &serveExpectedOp{
			layerSection: section,
			layerType:    ltype,
			layerIndex:   lidx,
			subsys:       subsys,
			isGEMM:       false,
			spanName:     "cuda.kernel." + kName,
			kernelName:   kName,
			opName:       opName,
			coarseStage:  stage,
			groupIdx:     groupIdx,
			grid:         grid,
			block:        block,
		})
	}
	addGEMM := func(section, ltype string, lidx int, subsys, opName string, gm, gn, gk int) {
		groupIdx++
		ops = append(ops, &serveExpectedOp{
			layerSection: section,
			layerType:    ltype,
			layerIndex:   lidx,
			subsys:       subsys,
			isGEMM:       true,
			spanName:     "cuda.kernel.cublaslt." + opName,
			kernelName:   "cublaslt." + opName,
			opName:       opName,
			groupIdx:     groupIdx,
			gemmM:        gm,
			gemmN:        gn,
			gemmK:        gk,
		})
	}

	addCustom("llama_infer.embedding", "embedding", -1, "embedding", "ServeEmbed", "embed", "embed_lookup", [3]int{m, 1, 1}, [3]int{256, 1, 1})

	numLayers := len(s.layers)
	if numLayers == 0 {
		numLayers = cfg.NumHiddenLayers
	}
	for i := range numLayers {
		sec := fmt.Sprintf("llama_infer.layer.%02d", i)
		addCustom(sec, "transformer_layer", i, "attn", rmsnormKernel, "input_norm", "rmsnorm", [3]int{m, 1, 1}, [3]int{normThreads, 1, 1})
		addGEMM(sec, "transformer_layer", i, "attn", "qkv_gemm", m, qkvDim, h)
		addCustom(sec, "transformer_layer", i, "attn", "ServeRoPEStore", "rope_kv_store", "rope_kv_store", [3]int{m, 1, 1}, [3]int{256, 1, 1})
		if ms > 0 {
			addCustom(sec, "transformer_layer", i, "attn", attnKernel, "decode_attention", "decode_attention", [3]int{kvH, ms, splits}, [3]int{serveAttentionThreads, 1, 1})
		}
		if ms > 0 && splits > 1 {
			addCustom(sec, "transformer_layer", i, "attn", "ServeAttentionCombine", "decode_attn_combine", "decode_attn_combine", [3]int{kvH, ms, 1}, [3]int{256, 1, 1})
		}
		if sh.tiles {
			addCustom(sec, "transformer_layer", i, "attn", s.prefillKernel, "prefill_attention", "prefill_attention", [3]int{kvH, m / 2, 1}, [3]int{128, 1, 1})
		}
		if s.fp8 {
			addCustom(sec, "transformer_layer", i, "attn", "ServeQuantRowsBF16ToFP8", "attn_quant_fp8", "quant_bf16_to_fp8", [3]int{m, 1, 1}, [3]int{256, 1, 1})
		}
		addGEMM(sec, "transformer_layer", i, "attn", "o_gemm", m, h, qDim)
		addCustom(sec, "transformer_layer", i, "mlp", rmsnormKernel, "post_attention_norm", "rmsnorm", [3]int{m, 1, 1}, [3]int{normThreads, 1, 1})
		addGEMM(sec, "transformer_layer", i, "mlp", "gate_up_gemm", m, 2*inter, h)
		addCustom(sec, "transformer_layer", i, "mlp", swigluKernel, "swiglu", "swiglu", swigluGrid, swigluBlock)
		addGEMM(sec, "transformer_layer", i, "mlp", "down_gemm", m, h, inter)
	}

	if mo > 0 {
		lmIdx := numLayers
		sec := "llama_infer.lm_head"
		addCustom(sec, "lm_head", lmIdx, "lm_head", rmsnormKernel, "final_norm", "rmsnorm", [3]int{mo, 1, 1}, [3]int{normThreads, 1, 1})
		addGEMM(sec, "lm_head", lmIdx, "lm_head", "lm_head_gemm", mo, vocab, h)
		if s.fp8 && s.scaleLogits {
			addCustom(sec, "lm_head", lmIdx, "lm_head", "ServeScaleLogitsFP8", "scale_logits_fp8", "scale_logits_fp8", [3]int{(vocab/4 + 255) / 256, mo, 1}, [3]int{256, 1, 1})
		}
		addCustom(sec, "lm_head", lmIdx, "lm_head", "ServeArgmax", "argmax", "argmax_reduce", [3]int{mo, 1, 1}, [3]int{1024, 1, 1})
	}
	return ops
}

func rangeGridID(r iket.Range) int64 {
	if r.PayloadType == iket.PayloadI64 && !r.PayloadVal.IsZero() {
		if gid, err := strconv.ParseInt(string(r.PayloadVal), 10, 64); err == nil && gid != 0 {
			return gid
		}
	}
	return 0
}

func segmentTraceIntoExpectedOps(tr *iket.Trace, ops []*serveExpectedOp) error {
	return segmentTraceIntoExpectedOpsWithGEMMTicks(tr, ops, nil)
}

func segmentTraceIntoExpectedOpsWithGEMMTicks(tr *iket.Trace, ops []*serveExpectedOp, gemmTicks [][2]uint64) error {
	if tr == nil || (len(tr.Launches) == 0 && len(tr.GraphLaunches) == 0) {
		return errors.New("serve iket: empty trace")
	}
	var allRanges []iket.Range
	for _, l := range tr.Launches {
		allRanges = append(allRanges, l.Ranges...)
	}
	for _, gls := range tr.GraphLaunches {
		for _, l := range gls {
			allRanges = append(allRanges, l.Ranges...)
		}
	}
	if len(allRanges) == 0 {
		return errors.New("serve iket: trace has no ranges")
	}

	var customOps []*serveExpectedOp
	for _, op := range ops {
		if !op.isGEMM {
			customOps = append(customOps, op)
		}
	}
	if len(customOps) == 0 {
		return errors.New("serve iket: no expected custom ops")
	}

	type indexedRange struct {
		r         iket.Range
		stageName string
		gridID    int64
	}
	var coarseRanges []indexedRange
	var subRanges []indexedRange
	for _, r := range allRanges {
		if r.EndTs < r.StartTs {
			return fmt.Errorf("%w: start=%d end=%d", obs_cudaprof.ErrInvertedStageSpan, r.StartTs, r.EndTs)
		}
		name := ""
		if r.RangeNameIdx >= 0 && r.RangeNameIdx < len(tr.StringTable) {
			name = tr.StringTable[r.RangeNameIdx]
		}
		ir := indexedRange{r: r, stageName: name, gridID: rangeGridID(r)}
		if isServeCoarseStageName(name) || !strings.Contains(name, ".") {
			coarseRanges = append(coarseRanges, ir)
		} else {
			subRanges = append(subRanges, ir)
		}
	}

	sort.Slice(coarseRanges, func(i, j int) bool {
		if coarseRanges[i].r.StartTs != coarseRanges[j].r.StartTs {
			return coarseRanges[i].r.StartTs < coarseRanges[j].r.StartTs
		}
		return coarseRanges[i].r.EndTs < coarseRanges[j].r.EndTs
	})

	type coarseAssignment struct {
		r     iket.Range
		opIdx int
	}
	byWarpCoarse := make(map[int][]coarseAssignment)
	opByGridID := make(map[int64]int)

	recordCoarseRange := func(matched int, cr indexedRange) {
		cop := customOps[matched]
		cop.ranges = append(cop.ranges, cr.r)
		if cop.minStartTick == 0 || cr.r.StartTs < cop.minStartTick {
			cop.minStartTick = cr.r.StartTs
		}
		if cr.r.EndTs > cop.maxEndTick {
			cop.maxEndTick = cr.r.EndTs
		}
		for _, locIdx := range cr.r.WarpLocIdxs {
			byWarpCoarse[locIdx] = append(byWarpCoarse[locIdx], coarseAssignment{
				r:     cr.r,
				opIdx: matched,
			})
		}
	}

	// Group coarse ranges that carry a hardware %gridid by (gridID, stageName)
	// so all warps/CTAs of the same kernel launch stay bundled together even when
	// tail CTAs start after a subsequent launch begins.
	type launchKey struct {
		gridID    int64
		stageName string
	}
	type launchBundle struct {
		key        launchKey
		minStartTs uint64
		ranges     []indexedRange
	}
	bundleByKey := make(map[launchKey]*launchBundle)
	var bundles []*launchBundle
	var unbundled []indexedRange

	for _, cr := range coarseRanges {
		if cr.gridID != 0 {
			lk := launchKey{gridID: cr.gridID, stageName: cr.stageName}
			b, ok := bundleByKey[lk]
			if !ok {
				b = &launchBundle{key: lk, minStartTs: cr.r.StartTs}
				bundleByKey[lk] = b
				bundles = append(bundles, b)
			} else if cr.r.StartTs < b.minStartTs {
				b.minStartTs = cr.r.StartTs
			}
			b.ranges = append(b.ranges, cr)
		} else {
			unbundled = append(unbundled, cr)
		}
	}

	if len(bundles) > 0 {
		sort.Slice(bundles, func(i, j int) bool {
			if bundles[i].minStartTs != bundles[j].minStartTs {
				return bundles[i].minStartTs < bundles[j].minStartTs
			}
			return bundles[i].key.gridID < bundles[j].key.gridID
		})
		usedOp := make([]bool, len(customOps))
		curOp := 0
		for _, b := range bundles {
			matched := -1
			curGroup := customOps[curOp].groupIdx
			for k := range customOps {
				if !usedOp[k] && customOps[k].groupIdx == curGroup && customOps[k].coarseStage == b.key.stageName {
					matched = k
					break
				}
			}
			if matched < 0 {
				for k := curOp; k < len(customOps); k++ {
					if !usedOp[k] && customOps[k].coarseStage == b.key.stageName {
						matched = k
						break
					}
				}
			}
			if matched < 0 {
				for k := range customOps {
					if customOps[k].coarseStage == b.key.stageName {
						matched = k
						break
					}
				}
			}
			if matched < 0 {
				matched = curOp
			}
			usedOp[matched] = true
			if matched > curOp {
				curOp = matched
			}
			opByGridID[b.key.gridID] = matched
			for _, cr := range b.ranges {
				recordCoarseRange(matched, cr)
			}
		}
	}

	curOp := 0
	for _, cr := range unbundled {
		matched := -1
		curGroup := customOps[curOp].groupIdx
		// First check within the current inter-GEMM group (where stage names are unique).
		for k := range customOps {
			if customOps[k].groupIdx == curGroup && customOps[k].coarseStage == cr.stageName {
				matched = k
				break
			}
		}
		// Otherwise advance into the next inter-GEMM group with a matching stage name.
		if matched < 0 {
			for k := curOp + 1; k < len(customOps); k++ {
				if customOps[k].coarseStage == cr.stageName {
					matched = k
					break
				}
			}
		}
		if matched < 0 {
			matched = curOp
		}
		if matched > curOp {
			curOp = matched
		}
		recordCoarseRange(matched, cr)
	}

	// Assign each fine sub-stage range to the custom kernel op of its launch %gridid or enclosing coarse range on the same warp.
	for _, sr := range subRanges {
		assigned := -1
		if sr.gridID != 0 {
			if opIdx, ok := opByGridID[sr.gridID]; ok {
				assigned = opIdx
			}
		}
		if assigned < 0 && len(sr.r.WarpLocIdxs) > 0 {
			locIdx := sr.r.WarpLocIdxs[0]
			var bestSpan uint64 = math.MaxUint64
			for _, cand := range byWarpCoarse[locIdx] {
				if cand.r.StartTs <= sr.r.StartTs && sr.r.EndTs <= cand.r.EndTs {
					span := cand.r.EndTs - cand.r.StartTs
					if span <= bestSpan {
						bestSpan = span
						assigned = cand.opIdx
					}
				}
			}
		}
		if assigned < 0 {
			for k, cop := range customOps {
				if cop.minStartTick <= sr.r.StartTs && sr.r.EndTs <= cop.maxEndTick {
					assigned = k
					break
				}
			}
		}
		if assigned >= 0 {
			customOps[assigned].ranges = append(customOps[assigned].ranges, sr.r)
		}
	}

	// Attribute every cuBLASLt GEMM op using direct 1-thread %globaltimer graph
	// timestamp nodes when available, falling back to adjacent custom-kernel bracketing.
	gemmOrd := 0
	for i, op := range ops {
		if !op.isGEMM {
			continue
		}
		idx := gemmOrd
		gemmOrd++
		if idx < len(gemmTicks) {
			t0, t1 := gemmTicks[idx][0], gemmTicks[idx][1]
			if t0 > 0 || t1 > 0 {
				if t0 == 0 || t1 == 0 || t1 < t0 {
					return fmt.Errorf("%w: gemm %d (%s) start=%d end=%d", obs_cudaprof.ErrInvertedStageSpan, idx, op.opName, t0, t1)
				}
				op.minStartTick = t0
				op.maxEndTick = max(t1, t0+1)
				op.gemmTimingSource = "globaltimer_node"
				continue
			}
		}
		var prevEnd, nextStart uint64
		for p := i - 1; p >= 0; p-- {
			if !ops[p].isGEMM && ops[p].maxEndTick > 0 {
				prevEnd = ops[p].maxEndTick
				break
			}
		}
		for n := i + 1; n < len(ops); n++ {
			if !ops[n].isGEMM && ops[n].minStartTick > 0 {
				nextStart = ops[n].minStartTick
				break
			}
		}
		if prevEnd > 0 && nextStart == 0 {
			nextStart = prevEnd + 1000
		}
		if nextStart > 0 && prevEnd == 0 {
			if nextStart > 1000 {
				prevEnd = nextStart - 1000
			} else {
				prevEnd = nextStart
			}
		}
		if nextStart < prevEnd {
			nextStart = prevEnd + 1
		}
		op.minStartTick = prevEnd
		op.maxEndTick = max(nextStart, prevEnd+1)
		op.gemmTimingSource = "custom_kernel_bracket"
	}
	return nil
}

func (s *serveStep) iketGraphAttributionCoverage(expected []*serveExpectedOp, opts *ServeStepOTLPOptions) ServeIKETGraphAttributionCoverage {
	enabled := s != nil && s.iket != nil
	if !enabled && (opts == nil || (len(opts.GEMMTicks) == 0 && opts.GraphLaunchesSeen == 0 && opts.GraphLaunchesTimed == 0)) {
		return ServeIKETGraphAttributionCoverage{
			Enabled:            false,
			GraphLaunchesSeen:  0,
			GraphLaunchesTimed: 0,
			GEMMNodesSeen:      0,
			GEMMNodesTimed:     0,
			LaunchCoverage:     0,
			GEMMNodeCoverage:   0,
			TimingSource:       "none",
			Completeness:       "off",
		}
	}

	var (
		launchesSeen  uint64
		launchesTimed uint64
		gemmSeen      uint64
		gemmTimed     uint64
		bracketedGEMM uint64
	)
	if s != nil && s.iket != nil {
		launchesSeen = s.iket.graphLaunchesSeen
		launchesTimed = s.iket.graphLaunchesTimed
		gemmSeen = s.iket.gemmNodesSeen
		gemmTimed = s.iket.gemmNodesTimed
	}
	if opts != nil {
		if opts.GraphLaunchesSeen > 0 {
			launchesSeen = opts.GraphLaunchesSeen
		}
		if opts.GraphLaunchesTimed > 0 {
			launchesTimed = opts.GraphLaunchesTimed
		}
	}

	var expectedGEMMSeen, expectedGEMMTimed uint64
	for _, op := range expected {
		if !op.isGEMM {
			continue
		}
		expectedGEMMSeen++
		switch op.gemmTimingSource {
		case "globaltimer_node":
			expectedGEMMTimed++
		case "custom_kernel_bracket":
			bracketedGEMM++
		}
	}
	if expectedGEMMSeen > 0 {
		if (opts != nil && len(opts.GEMMTicks) > 0) || gemmSeen == 0 || (gemmTimed == 0 && expectedGEMMTimed > 0) {
			gemmSeen = expectedGEMMSeen
			gemmTimed = expectedGEMMTimed
		}
		if launchesSeen == 0 && (expectedGEMMTimed > 0 || bracketedGEMM > 0) {
			launchesSeen = 1
			if expectedGEMMTimed > 0 {
				launchesTimed = 1
			}
		}
	}
	if launchesTimed > launchesSeen {
		launchesSeen = launchesTimed
	}
	if gemmTimed > gemmSeen {
		gemmSeen = gemmTimed
	}

	var launchCov, gemmCov float64
	if launchesSeen > 0 {
		launchCov = float64(launchesTimed) / float64(launchesSeen)
	}
	if gemmSeen > 0 {
		gemmCov = float64(gemmTimed) / float64(gemmSeen)
	}

	timingSource := "none"
	if gemmTimed > 0 && bracketedGEMM > 0 {
		timingSource = "mixed"
	} else if gemmTimed > 0 {
		timingSource = "globaltimer_node"
	} else if bracketedGEMM > 0 {
		timingSource = "custom_kernel_bracket"
	}

	completeness := "unrecorded"
	if launchesSeen > 0 && launchesTimed == launchesSeen && gemmSeen > 0 && gemmTimed == gemmSeen {
		completeness = "complete"
	} else if launchesTimed > 0 || gemmTimed > 0 || bracketedGEMM > 0 {
		completeness = "partial"
	}

	return ServeIKETGraphAttributionCoverage{
		Enabled:            true,
		GraphLaunchesSeen:  launchesSeen,
		GraphLaunchesTimed: launchesTimed,
		GEMMNodesSeen:      gemmSeen,
		GEMMNodesTimed:     gemmTimed,
		LaunchCoverage:     launchCov,
		GEMMNodeCoverage:   gemmCov,
		TimingSource:       timingSource,
		Completeness:       completeness,
	}
}

func traceTickBounds(tr *iket.Trace) (minTick, maxTick uint64) {
	if tr == nil {
		return 0, 0
	}
	visit := func(l iket.Launch) {
		for _, r := range l.Ranges {
			if minTick == 0 || r.StartTs < minTick {
				minTick = r.StartTs
			}
			if r.EndTs > maxTick {
				maxTick = r.EndTs
			}
		}
	}
	for _, l := range tr.Launches {
		visit(l)
	}
	for _, gls := range tr.GraphLaunches {
		for _, l := range gls {
			visit(l)
		}
	}
	return minTick, maxTick
}

func traceGridID(tr *iket.Trace) int64 {
	if tr == nil {
		return 0
	}
	for _, l := range tr.Launches {
		if l.GridID != 0 {
			return int64(l.GridID)
		}
	}
	for _, gls := range tr.GraphLaunches {
		for _, l := range gls {
			if l.GridID != 0 {
				return int64(l.GridID)
			}
		}
	}
	return 0
}

func defaultStepCalibration(tr *iket.Trace) *iket.ClockCalibration {
	minTick, maxTick := traceTickBounds(tr)
	nowNs, err := iket.MonotonicNanos()
	if err != nil || nowNs == 0 {
		nowNs = uint64(time.Now().UnixNano())
	}
	spanTicks := maxTick - minTick
	hostBase := nowNs
	if nowNs > spanTicks {
		hostBase = nowNs - spanTicks
	}
	return &iket.ClockCalibration{
		HostBaseNs:    hostBase,
		DeviceBaseNs:  minTick,
		OffsetNs:      int64(hostBase) - int64(minTick),
		UncertaintyNs: 1,
		Scale:         1.0,
		TimerTickNs:   1,
	}
}

func (s *serveStep) precisionString() string {
	if s != nil && s.fp8 {
		return "fp8"
	}
	return "bf16"
}

func (s *serveStep) modelParamsAndWeightBytes() (paramsB float64, weightBytes int64) {
	if s == nil {
		return 0, 0
	}
	cfg := &s.cfg
	h := int64(cfg.HiddenSize)
	inter := int64(cfg.IntermediateSize)
	hd := int64(cfg.HeadDim())
	qDim := int64(cfg.NumAttentionHeads) * hd
	kvDim := int64(cfg.NumKeyValueHeads) * hd
	qkvDim := qDim + 2*kvDim
	vocab := int64(cfg.VocabSize)
	layers := int64(cfg.NumHiddenLayers)

	embedElems := vocab * h
	layerProjElems := qkvDim*h + h*qDim + 2*inter*h + h*inter
	layerNormElems := 2 * h
	finalNormElems := h
	headElems := int64(0)
	if !cfg.TieWordEmbeddings {
		headElems = vocab * h
	}
	totalParams := embedElems + layers*(layerProjElems+layerNormElems) + finalNormElems + headElems
	paramsB = math.Round((float64(totalParams)/1e9)*100) / 100

	projElemBytes := int64(2)
	if s.fp8 {
		projElemBytes = 1
	}
	weightBytes = (layers*layerNormElems+finalNormElems)*2 + (layers*layerProjElems+vocab*h)*projElemBytes
	return paramsB, weightBytes
}

func (s *serveStep) detectGPUInfo(opts *ServeStepOTLPOptions) (gpuName, gpuArch, driverVer string, peakDRAMGBps float64) {
	gpuName = "NVIDIA L4"
	gpuArch = "sm_89"
	if s != nil && s.dev != nil {
		if name, err := s.dev.Name(); err == nil && name != "" {
			gpuName = name
		}
		if maj, min, err := s.dev.ComputeCapability(); err == nil && maj > 0 {
			gpuArch = fmt.Sprintf("sm_%d%d", maj, min)
		}
	}
	if opts != nil {
		if opts.GPUName != "" {
			gpuName = opts.GPUName
		}
		if opts.GPUArch != "" {
			gpuArch = opts.GPUArch
		}
		if opts.DriverVersion != "" {
			driverVer = opts.DriverVersion
		}
	}
	peakDRAMGBps = 300.0
	if p, err := devicetable.LookupDeviceName(gpuName); err == nil && p.MemoryGBps.Known() && p.MemoryGBps.Value > 0 {
		peakDRAMGBps = float64(p.MemoryGBps.Value)
	} else if p, err := devicetable.LookupProfile(gpuArch); err == nil && p.MemoryGBps.Known() && p.MemoryGBps.Value > 0 {
		peakDRAMGBps = float64(p.MemoryGBps.Value)
	}
	if opts != nil && opts.PeakDRAMGBps > 0 {
		peakDRAMGBps = opts.PeakDRAMGBps
	}
	return gpuName, gpuArch, driverVer, peakDRAMGBps
}

func (s *serveStep) buildSessionSpan(traceID, sessionSpanID string, startNs, endNs uint64, opts *ServeStepOTLPOptions) obs_cudaprof.Span {
	if endNs <= startNs {
		endNs = startNs + 1
	}
	host := ""
	if opts != nil && opts.HostName != "" {
		host = opts.HostName
	} else {
		host, _ = os.Hostname()
	}
	gpuName, gpuArch, driverVer, peakDRAMGBps := s.detectGPUInfo(opts)
	var cal *iket.ClockCalibration
	if opts != nil {
		cal = opts.Calibration
	}
	if cal == nil && s != nil && s.iket != nil {
		cal = s.iket.cal
	}
	paramsB, weightBytes := s.modelParamsAndWeightBytes()
	family := "llama3"
	if s.cfg.VocabSize == 32000 {
		family = "llama2"
	}
	sessionKind := "iket_capture"
	sessionSteps := "prefill(P=32)+decode(M=1)"
	sessionIsReqLatency := false
	traceOpts := DefaultIKETTraceOptions()
	if opts != nil {
		if opts.SessionKind != "" {
			sessionKind = opts.SessionKind
		}
		if opts.SessionSteps != "" {
			sessionSteps = opts.SessionSteps
		}
		sessionIsReqLatency = opts.SessionIsRequestLatency
		if opts.TraceOpts != nil {
			traceOpts = *opts.TraceOpts
		}
	}
	cov := s.iketGraphAttributionCoverage(nil, opts)
	attrs := map[string]any{
		"span_kind":                           obs_cudaprof.SpanKindCapture,
		"cuda.hierarchy_level":                "session",
		"engine":                              "llama-infer",
		"engine.path":                         "handwritten",
		"precision":                           s.precisionString(),
		"session.kind":                        sessionKind,
		"session.steps":                       sessionSteps,
		"session.is_request_latency":          sessionIsReqLatency,
		"model.family":                        family,
		"model.layers":                        s.cfg.NumHiddenLayers,
		"model.hidden_size":                   s.cfg.HiddenSize,
		"model.intermediate_size":             s.cfg.IntermediateSize,
		"model.num_attention_heads":           s.cfg.NumAttentionHeads,
		"model.num_kv_heads":                  s.cfg.NumKeyValueHeads,
		"model.head_dim":                      s.cfg.HeadDim(),
		"model.vocab_size":                    s.cfg.VocabSize,
		"model.max_seq_len":                   s.cfg.MaxSeqLen,
		"llama.model.params_b":                paramsB,
		"llama.model.weight_bytes":            weightBytes,
		"gpu.name":                            gpuName,
		"gpu.arch":                            gpuArch,
		"gpu.peak_dram_gbps":                  peakDRAMGBps,
		"host.name":                           host,
		"iket.trace_level":                    traceOpts.Level,
		"iket.sub_stages_enabled":             (s.iket != nil && s.iket.subStages) && traceOpts.SubStages,
		"iket.all_warps_enabled":              traceOpts.EmitsAllWarps(),
		"iket.max_spans_limit":                traceOpts.MaxSpans,
		"iket.max_events_per_warp":            0,
		"iket.graph_launches_seen":            int64(cov.GraphLaunchesSeen),
		"iket.graph_launches_timed":           int64(cov.GraphLaunchesTimed),
		"iket.gemm_nodes_seen":                int64(cov.GEMMNodesSeen),
		"iket.gemm_nodes_timed":               int64(cov.GEMMNodesTimed),
		"iket.graph_launch_coverage":          cov.LaunchCoverage,
		"iket.gemm_node_coverage":             cov.GEMMNodeCoverage,
		"iket.gemm_timing_source":             cov.TimingSource,
		"iket.graph_attribution_completeness": cov.Completeness,
	}
	if traceOpts.SourceHeader != "" {
		attrs["iket.source_header"] = traceOpts.SourceHeader
	}
	if traceOpts.HasLayerFilter {
		attrs["iket.layer_filter"] = fmt.Sprintf("%d-%d", traceOpts.LayerStart, traceOpts.LayerEnd)
	}
	if opts != nil {
		if opts.PerfettoTracePath != "" {
			attrs["iket.perfetto_trace"] = opts.PerfettoTracePath
		}
		if opts.TotalWarpsTraced > 0 {
			attrs["iket.total_warps_traced"] = opts.TotalWarpsTraced
		}
	}
	if s.iket != nil {
		attrs["iket.max_events_per_warp"] = s.iket.cfg.MaxEventsPerWarp
	}
	if driverVer != "" {
		attrs["gpu.driver_version"] = driverVer
	}
	if cal != nil {
		cal.ApplyToSessionAttrs(attrs)
	}

	if s.telemetry != nil {
		for k, v := range s.telemetry.sessionAttrs() {
			attrs[k] = v
		}
	}
	if tracing, err := serveTracingFromSettings(s.runtimeSnapshot); err == nil {
		attrs["trace.mode"] = tracing.Mode.String()
		attrs["trace.sample"] = tracing.Sample.String()
	}
	attrs["iket.sub_stages_compiled"] = !s.iketNoSubStages
	attrs["trace.level"] = traceOpts.Level
	return obs_cudaprof.Span{
		TraceID:  traceID,
		SpanID:   sessionSpanID,
		ParentID: "",
		Name:     "llama_infer.session",
		Start:    startNs,
		End:      endNs,
		Attrs:    attrs,
	}
}

// canonicalIKETStageCategory maps fine intra-kernel sub-stages onto canonical
// roofline stage families so kernel spans expose uniform iket.<stage>.{p50,p99,max}_ns
// attributes alongside exact sub-stage keys.
func canonicalIKETStageCategory(stageName string) string {
	switch stageName {
	case "rmsnorm.load_sum_sq", "decode_attn.q_setup", "prefill_attn.q_frag_setup", "argmax.vocab_scan", "embed_lookup":
		return "load_gather"
	case "rope.qk_rotate_store", "decode_attn.kv_loop_softmax", "prefill_attn.kv_cp_async_mma", "swiglu.silu_compute", "scale_logits_fp8":
		return "compute"
	case "rmsnorm.scale_pack_store", "rope.v_cache_store", "decode_attn.merge_write", "prefill_attn.epilogue_store", "quant_fp8.pack_store", "swiglu.pack_store":
		return "writeback"
	case "rmsnorm.block_reduce", "quant_fp8.amax_reduce", "argmax.warp_block_reduce", "decode_attn_combine":
		return "reduce_sync"
	default:
		return ""
	}
}

// filterKernelWarpSpans annotates warp (depth 0) and sub_stage (depth >= 1)
// spans with cuda.hierarchy_level, tags the slowest coarse warp and its
// sub-stages with iket.exemplar="slowest_warp", and filters the emitted spans
// according to traceOpts.
func filterKernelWarpSpans(
	iketSpans []obs_cudaprof.Span,
	op *serveExpectedOp,
	tr *iket.Trace,
	layerIndex int,
	traceOpts IKETTraceOptions,
) (emitted []obs_cudaprof.Span, totalWarps int, emittedWarps int) {
	if len(iketSpans) == 0 {
		return nil, 0, 0
	}

	slowestIdx := -1
	var slowestDur uint64
	for i := range iketSpans {
		depth, _ := iketSpans[i].Attrs["iket_depth"].(int)
		if depth == 0 {
			iketSpans[i].Attrs["cuda.hierarchy_level"] = "warp"
			totalWarps++
			dur := iketSpans[i].End - iketSpans[i].Start
			if slowestIdx < 0 || dur > slowestDur || (dur == slowestDur && iketSpans[i].Start < iketSpans[slowestIdx].Start) {
				slowestIdx = i
				slowestDur = dur
			}
		} else {
			iketSpans[i].Attrs["cuda.hierarchy_level"] = "sub_stage"
		}
	}
	if totalWarps == 0 {
		seenLoc := make(map[[3]int]bool)
		for i := range iketSpans {
			sm, _ := iketSpans[i].Attrs["sm_id"].(int)
			blk, _ := iketSpans[i].Attrs["block_id"].(int)
			wp, _ := iketSpans[i].Attrs["warp_id"].(int)
			seenLoc[[3]int{sm, blk, wp}] = true
		}
		totalWarps = len(seenLoc)
	}

	var slowestSpanID string
	if slowestIdx >= 0 {
		slowestSpanID = iketSpans[slowestIdx].SpanID
		iketSpans[slowestIdx].Attrs["iket.exemplar"] = "slowest_warp"
		for i := range iketSpans {
			if iketSpans[i].ParentID == slowestSpanID {
				iketSpans[i].Attrs["iket.exemplar"] = "slowest_warp"
			}
		}
	}

	if traceOpts.Payloads && op != nil && tr != nil {
		for _, r := range op.ranges {
			pType, pVal := r.EffectivePayload()
			if pType == iket.PayloadNone || pVal.IsZero() {
				continue
			}
			if r.RangeNameIdx < 0 || r.RangeNameIdx >= len(tr.StringTable) {
				continue
			}
			rName := tr.StringTable[r.RangeNameIdx]
			for i := range iketSpans {
				stTick, _ := iketSpans[i].Attrs["start_tick"].(int64)
				enTick, _ := iketSpans[i].Attrs["end_tick"].(int64)
				if iketSpans[i].Name == rName && uint64(stTick) == r.StartTs && uint64(enTick) == r.EndTs {
					iketSpans[i].Attrs["iket.payload_type"] = int(pType)
					iketSpans[i].Attrs["iket.payload_val"] = string(pVal)
				}
			}
		}
	}

	if !traceOpts.EmitsWarps() || !traceOpts.MatchesLayer(layerIndex) {
		return nil, totalWarps, 0
	}

	if traceOpts.EmitsAllWarps() {
		out := make([]obs_cudaprof.Span, 0, len(iketSpans))
		for i := range iketSpans {
			depth, _ := iketSpans[i].Attrs["iket_depth"].(int)
			if depth > 0 && !traceOpts.SubStages {
				continue
			}
			out = append(out, iketSpans[i])
		}
		return out, totalWarps, totalWarps
	}

	// Default exemplar mode: emit at most 1 slowest warp (and its sub-stages when enabled).
	if slowestIdx < 0 {
		return nil, totalWarps, 0
	}
	out := make([]obs_cudaprof.Span, 0, 4)
	out = append(out, iketSpans[slowestIdx])
	if traceOpts.SubStages {
		for i := range iketSpans {
			if iketSpans[i].ParentID == slowestSpanID {
				out = append(out, iketSpans[i])
			}
		}
	}
	return out, totalWarps, 1
}

// mergeIKETTraces combines one or more per-step *iket.Trace objects into a
// single multi-launch *iket.Trace suitable for [iket.Trace.WritePerfetto],
// returning the merged trace and the total count of coarse warp ranges across
// all launches.
func mergeIKETTraces(traces ...*iket.Trace) (*iket.Trace, int) {
	merged := &iket.Trace{
		Meta:          &iket.Meta{Version: 1},
		StringTable:   []string{},
		LocationTable: []iket.Location{},
		Launches:      []iket.Launch{},
	}
	strMap := make(map[string]int)
	internStr := func(s string) int {
		if idx, ok := strMap[s]; ok {
			return idx
		}
		idx := len(merged.StringTable)
		merged.StringTable = append(merged.StringTable, s)
		strMap[s] = idx
		return idx
	}
	locMap := make(map[iket.Location]int)
	internLoc := func(loc iket.Location) int {
		key := iket.Location{
			SMID:   loc.SMID,
			TPCID:  loc.TPCID,
			GPCID:  loc.GPCID,
			CTAID:  loc.CTAID,
			WarpID: loc.WarpID,
		}
		if idx, ok := locMap[key]; ok {
			return idx
		}
		key.BlockX = key.CTAID[0]
		idx := len(merged.LocationTable)
		merged.LocationTable = append(merged.LocationTable, key)
		locMap[key] = idx
		return idx
	}

	totalCoarseWarps := 0
	for _, tr := range traces {
		if tr == nil {
			continue
		}
		for _, l := range tr.Launches {
			nl := iket.Launch{
				ContextID:     l.ContextID,
				GridID:        len(merged.Launches),
				KernelName:    l.KernelName,
				GridDimX:      max(l.GridDimX, 1),
				GridDimY:      max(l.GridDimY, 1),
				GridDimZ:      max(l.GridDimZ, 1),
				BlockDimX:     max(l.BlockDimX, 1),
				BlockDimY:     max(l.BlockDimY, 1),
				BlockDimZ:     max(l.BlockDimZ, 1),
				Ranges:        make([]iket.Range, 0, len(l.Ranges)),
				Markers:       make([]iket.Marker, 0, len(l.Markers)),
				WarpLifetimes: make([]iket.WarpLifetime, 0, len(l.WarpLifetimes)),
			}
			for rIdx, r := range l.Ranges {
				if r.RangeNameIdx < 0 || r.RangeNameIdx >= len(tr.StringTable) {
					continue
				}
				rName := tr.StringTable[r.RangeNameIdx]
				if !strings.Contains(rName, ".") {
					totalCoarseWarps++
				}
				newNameIdx := internStr(rName)
				newLocs := make([]int, 0, len(r.WarpLocIdxs))
				for _, li := range r.WarpLocIdxs {
					if li >= 0 && li < len(tr.LocationTable) {
						newLocs = append(newLocs, internLoc(tr.LocationTable[li]))
					}
				}
				if len(newLocs) == 0 && r.LocIdx >= 0 && r.LocIdx < len(tr.LocationTable) {
					newLocs = append(newLocs, internLoc(tr.LocationTable[r.LocIdx]))
				}
				if len(newLocs) == 0 {
					continue
				}
				ies := r.InternalEvents
				if ies == nil {
					ies = []iket.InternalEvent{}
				}
				nl.Ranges = append(nl.Ranges, iket.Range{
					RangeID:        rIdx,
					RangeNameIdx:   newNameIdx,
					RangeColor:     r.RangeColor,
					RangeScope:     r.RangeScope,
					RangeType:      r.RangeType,
					StartTs:        r.StartTs,
					EndTs:          r.EndTs,
					InternalEvents: ies,
					WarpLocIdxs:    newLocs,
					PayloadType:    r.PayloadType,
					PayloadVal:     r.PayloadVal,
					LocIdx:         newLocs[0],
				})
			}
			for _, m := range l.Markers {
				if m.MarkerNameIdx < 0 || m.MarkerNameIdx >= len(tr.StringTable) || m.LocIdx < 0 || m.LocIdx >= len(tr.LocationTable) {
					continue
				}
				nl.Markers = append(nl.Markers, iket.Marker{
					MarkerNameIdx: internStr(tr.StringTable[m.MarkerNameIdx]),
					Timestamp:     m.Timestamp,
					Color:         m.Color,
					LocIdx:        internLoc(tr.LocationTable[m.LocIdx]),
					PayloadType:   m.PayloadType,
					PayloadVal:    m.PayloadVal,
				})
			}
			for _, wl := range l.WarpLifetimes {
				if wl.LocIdx < 0 || wl.LocIdx >= len(tr.LocationTable) {
					continue
				}
				nl.WarpLifetimes = append(nl.WarpLifetimes, iket.WarpLifetime{
					StartTs: wl.StartTs,
					EndTs:   wl.EndTs,
					LocIdx:  internLoc(tr.LocationTable[wl.LocIdx]),
				})
			}
			merged.Launches = append(merged.Launches, nl)
		}
	}
	return merged, totalCoarseWarps
}

// writeSessionPerfettoTrace writes the full per-warp IKET trace across traces
// as a Perfetto .pftrace file at path.
func writeSessionPerfettoTrace(path string, traces ...*iket.Trace) (totalWarpsTraced int, pfBytes int, err error) {
	merged, totalWarps := mergeIKETTraces(traces...)
	f, err := os.Create(path)
	if err != nil {
		return 0, 0, err
	}
	defer f.Close()
	if err := merged.WritePerfetto(f); err != nil {
		return 0, 0, err
	}
	st, err := f.Stat()
	if err != nil {
		return totalWarps, 0, err
	}
	return totalWarps, int(st.Size()), nil
}

// countSpansByHierarchy returns span counts grouped by cuda.hierarchy_level
// ("session", "step", "host", "layer", "kernel", "warp", "sub_stage") and by
// span_kind.
func countSpansByHierarchy(spans []obs_cudaprof.Span) (byHierarchy map[string]int, byKind map[string]int) {
	byHierarchy = make(map[string]int)
	byKind = make(map[string]int)
	for i := range spans {
		sp := &spans[i]
		kind, _ := sp.Attrs["span_kind"].(string)
		if kind != "" {
			byKind[kind]++
		}
		hl, _ := sp.Attrs["cuda.hierarchy_level"].(string)
		if hl == "" {
			switch kind {
			case obs_cudaprof.SpanKindCapture:
				hl = "session"
			case obs_cudaprof.SpanKindPrefill, obs_cudaprof.SpanKindStep:
				hl = "step"
			case "host":
				hl = "host"
			case obs_cudaprof.SpanKindLayer:
				hl = "layer"
			case obs_cudaprof.SpanKindKernel:
				hl = "kernel"
			case obs_cudaprof.SpanKindIKETStage:
				if d, _ := sp.Attrs["iket_depth"].(int); d == 0 {
					hl = "warp"
				} else {
					hl = "sub_stage"
				}
			}
		}
		if hl != "" {
			byHierarchy[hl]++
		}
	}
	return byHierarchy, byKind
}

// enforceSpanCap truncates excess sub_stage and warp spans from the tail if
// maxSpans > 0 and len(spans) > maxSpans, preserving all session, step, host,
// layer, and kernel spans.
func enforceSpanCap(spans []obs_cudaprof.Span, maxSpans int) ([]obs_cudaprof.Span, bool) {
	if maxSpans <= 0 || len(spans) <= maxSpans {
		return spans, false
	}
	drop := len(spans) - maxSpans
	keep := make([]bool, len(spans))
	for i := range keep {
		keep[i] = true
	}
	for pass := 0; pass < 2 && drop > 0; pass++ {
		wantLevel := "sub_stage"
		if pass == 1 {
			wantLevel = "warp"
		}
		for i := len(spans) - 1; i >= 0 && drop > 0; i-- {
			if !keep[i] {
				continue
			}
			hl, _ := spans[i].Attrs["cuda.hierarchy_level"].(string)
			if hl == wantLevel {
				keep[i] = false
				drop--
			}
		}
	}
	out := make([]obs_cudaprof.Span, 0, maxSpans)
	for i := range spans {
		if keep[i] && len(out) < maxSpans {
			out = append(out, spans[i])
		}
	}
	if len(out) > 0 && (out[0].ParentID == "" || out[0].Name == "llama_infer.session") {
		out[0].Attrs["session.max_spans_truncated"] = true
	}
	return out, true
}

// stepHierarchyToOTLP segments tr across the chronological custom kernel and
// sandwiched cuBLASLt GEMM operations of sh and returns a 6-level OTel span hierarchy:
//   - Level 0 (capture): llama_infer.session (when opts.EmitSessionSpan is true)
//   - Level 1 (prefill / step): llama_infer.step.prefill or llama_infer.step.decode
//   - Level 2 (layer): llama_infer.embedding, llama_infer.layer.00..NN, llama_infer.lm_head
//   - Level 3 (kernel): cuda.kernel.Serve* and sandwiched cuda.kernel.cublaslt.*
//   - Level 4 (iket_stage, iket_depth=0): per-warp coarse stage spans
//   - Level 5 (iket_stage, iket_depth=1): per-warp fine intra-kernel sub-stage spans
func (s *serveStep) stepHierarchyToOTLP(
	sh serveShape,
	tr *iket.Trace,
	opts *ServeStepOTLPOptions,
) ([]obs_cudaprof.Span, []iket.OTLPStageSummary, error) {
	if s == nil {
		return nil, nil, errors.New("serve step: nil step")
	}
	expected := s.expectedStepOps(sh)
	var gemmTicks [][2]uint64
	if opts != nil && len(opts.GEMMTicks) > 0 {
		gemmTicks = opts.GEMMTicks
	} else if s.iket != nil && len(s.iket.lastGEMMTicks) > 0 {
		gemmTicks = s.iket.lastGEMMTicks
	}
	if err := segmentTraceIntoExpectedOpsWithGEMMTicks(tr, expected, gemmTicks); err != nil {
		return nil, nil, err
	}
	cov := s.iketGraphAttributionCoverage(expected, opts)

	cal := defaultStepCalibration(tr)
	if opts != nil && opts.Calibration != nil {
		cal = opts.Calibration
	} else if s.iket != nil && s.iket.cal != nil {
		cal = s.iket.cal
	}

	var traceOpts IKETTraceOptions
	if opts != nil && opts.TraceOpts != nil {
		traceOpts = *opts.TraceOpts
	} else {
		var err error
		traceOpts, err = traceOptionsFromSettings(s.runtimeSnapshot)
		if err != nil {
			return nil, nil, err
		}
	}

	traceID := "4bf92f3577b34da6a3ce929d0e0e4736"
	sessionSpanID := ""
	stepIdx := 0
	batchRows := sh.rows
	phase := "decode"
	if sh.tiles || sh.rows > 1 {
		phase = "prefill"
	}
	if opts != nil {
		if opts.TraceID != "" {
			traceID = opts.TraceID
		} else if s.iket != nil && s.iket.traceID != "" {
			traceID = s.iket.traceID
		}
		if opts.SessionSpanID != "" {
			sessionSpanID = opts.SessionSpanID
		} else if s.iket != nil && s.iket.sessionSpanID != "" {
			sessionSpanID = s.iket.sessionSpanID
		}
		stepIdx = opts.StepIndex
		if opts.BatchRows > 0 {
			batchRows = opts.BatchRows
		}
		if opts.Phase != "" {
			phase = opts.Phase
		}
	}
	if sessionSpanID == "" {
		sessionSpanID = deriveServeHexID("session:"+traceID, 8)
	}
	stepSpanID := deriveServeHexID(fmt.Sprintf("step:%s:%d:%s:%d", traceID, stepIdx, phase, sh.rows), 8)

	var (
		graphReplay bool
		launchMode  string
	)
	if opts != nil && (opts.GraphReplay || opts.LaunchMode != "") {
		launchMode = opts.LaunchMode
		graphReplay = opts.GraphReplay || launchMode == "graph"
	} else if tr != nil && len(tr.GraphLaunches) > 0 {
		graphReplay = true
		launchMode = "graph"
	} else if s.iket != nil && s.iket.hasLastGraph {
		graphReplay = s.iket.lastGraphHit
	} else if !s.eager && s.graphs[s.captureKey(sh)] != nil {
		graphReplay = true
	}
	if launchMode == "" {
		if graphReplay {
			launchMode = "graph"
		} else {
			launchMode = "eager"
		}
	}
	stepGridID := traceGridID(tr)
	if opts != nil && opts.GridID != 0 {
		stepGridID = opts.GridID
	}

	precision := s.precisionString()
	gemmDtype := "bf16"
	elemBytes := 2
	outBytes := 2
	if s.fp8 {
		gemmDtype = "fp8_e4m3"
		elemBytes = 1
		outBytes = 4
	}

	type layerGroup struct {
		section    string
		layerType  string
		layerIndex int
		ops        []*serveExpectedOp
	}
	var layers []*layerGroup
	for _, op := range expected {
		if len(layers) == 0 || layers[len(layers)-1].section != op.layerSection {
			layers = append(layers, &layerGroup{
				section:    op.layerSection,
				layerType:  op.layerType,
				layerIndex: op.layerIndex,
			})
		}
		layers[len(layers)-1].ops = append(layers[len(layers)-1].ops, op)
	}

	_, _, _, peakDRAMGBps := s.detectGPUInfo(opts)
	paramsB, modelWeightBytes := s.modelParamsAndWeightBytes()

	var (
		stepStartNs          uint64
		stepEndNs            uint64
		totalCustomNs        uint64
		totalGEMMNs          uint64
		totalGEMMFlops       int64
		totalGEMMBytes       int64
		customKernelCount    int
		gemmCount            int
		stepMaxWarpSkewNs    int64
		stepTotalWarpsTraced int
		allSummaries         []iket.OTLPStageSummary
		bodySpans            []obs_cudaprof.Span
		stitchedKernels      []iket.StitchedKernel
	)

	emitLayers := traceOpts.Level != IKETLevelStep
	emitKernels := emitLayers && traceOpts.Level != IKETLevelLayer

	stepExtID := s.lastExternalID
	if opts != nil && opts.StepExternalID != 0 {
		stepExtID = opts.StepExternalID
	}
	if stepExtID == 0 {
		stepExtID = uint64(stepIdx + 1)
	}
	waveID := s.lastWave.ID
	waveReqs := s.lastWave.RequestIDs
	if opts != nil {
		if opts.WaveID != 0 {
			waveID = opts.WaveID
		}
		if len(opts.WaveRequestIDs) > 0 {
			waveReqs = opts.WaveRequestIDs
		}
	}

	// Build a lookup from op name -> external ID if a cudaprof.StepSummary is provided.
	opExtIDs := make(map[string]uint64)
	hasStepSummary := opts != nil && opts.StepSummary != nil
	if hasStepSummary {
		for _, rec := range opts.StepSummary.Records {
			if rec.ExternalID != 0 && rec.Op != "" {
				opExtIDs[rec.Op] = rec.ExternalID
			}
		}
	}

	for lOrd, lg := range layers {
		layerSpanID := deriveServeHexID(fmt.Sprintf("layer:%s:%s:%d:%s", traceID, stepSpanID, lOrd, lg.section), 8)
		var (
			layerStartNs       uint64
			layerEndNs         uint64
			layerCustomNs      uint64
			layerGEMMNs        uint64
			layerAttnNs        uint64
			layerMLPNs         uint64
			layerGEMMFlops     int64
			layerGEMMBytes     int64
			layerMaxWarpSkewNs int64
			layerChildSpans    []obs_cudaprof.Span
		)

		for opOrd, op := range lg.ops {
			opStartNs := cal.MapTimestamp(op.minStartTick)
			opEndNs := cal.MapTimestamp(op.maxEndTick)
			if opEndNs <= opStartNs {
				opEndNs = opStartNs + 1
			}
			opDurNs := opEndNs - opStartNs

			if layerStartNs == 0 || opStartNs < layerStartNs {
				layerStartNs = opStartNs
			}
			if opEndNs > layerEndNs {
				layerEndNs = opEndNs
			}
			if stepStartNs == 0 || opStartNs < stepStartNs {
				stepStartNs = opStartNs
			}
			if opEndNs > stepEndNs {
				stepEndNs = opEndNs
			}

			switch op.subsys {
			case "attn":
				layerAttnNs += opDurNs
			case "mlp":
				layerMLPNs += opDurNs
			}

			kernExtID := stepExtID
			if hasStepSummary {
				if id, ok := opExtIDs[op.opName]; ok {
					kernExtID = id
				} else if id, ok := opExtIDs[op.kernelName]; ok {
					kernExtID = id
				} else if len(opExtIDs) > 0 {
					kernExtID = 0
				}
			}

			kernelSpanID := deriveServeHexID(fmt.Sprintf("kernel:%s:%s:%d:%s", traceID, layerSpanID, opOrd, op.opName), 8)
			if op.isGEMM {
				gemmCount++
				totalGEMMNs += opDurNs
				layerGEMMNs += opDurNs
				flops := int64(2) * int64(op.gemmM) * int64(op.gemmN) * int64(op.gemmK)
				totalGEMMFlops += flops
				layerGEMMFlops += flops
				gemmBytes := int64(elemBytes)*(int64(op.gemmK)*int64(op.gemmN)+int64(op.gemmM)*int64(op.gemmK)) +
					int64(outBytes)*int64(op.gemmM)*int64(op.gemmN)
				totalGEMMBytes += gemmBytes
				layerGEMMBytes += gemmBytes
				tflops := float64(flops) / float64(opDurNs) / 1e3
				dramGBps := float64(gemmBytes) / float64(opDurNs)

				stitchedKernels = append(stitchedKernels, iket.StitchedKernel{
					Name:          op.kernelName,
					Op:            op.opName,
					ExternalID:    kernExtID,
					DeviceStartNs: opStartNs,
					DeviceEndNs:   opEndNs,
				})

				if emitKernels {
					layerChildSpans = append(layerChildSpans, obs_cudaprof.Span{
						TraceID:  traceID,
						SpanID:   kernelSpanID,
						ParentID: layerSpanID,
						Name:     op.spanName,
						Start:    opStartNs,
						End:      opEndNs,
						Attrs: map[string]any{
							"span_kind":               obs_cudaprof.SpanKindKernel,
							"cuda.hierarchy_level":    "kernel",
							"engine":                  "llama-infer",
							"engine.path":             "handwritten",
							"phase":                   phase,
							"precision":               precision,
							"layer.index":             lg.layerIndex,
							"layer.section":           lg.section,
							"subsystem":               op.subsys,
							"kernel.category":         "cublaslt_gemm",
							"kernel.name":             op.kernelName,
							"kernel.op":               op.opName,
							"kernel.role":             serveKernelRole(op.opName),
							"external_id":             int64(kernExtID),
							"cupti.external_id":       int64(kernExtID),
							"graph_replay":            graphReplay,
							"launch_mode":             launchMode,
							"grid_id":                 stepGridID,
							"gemm.m":                  op.gemmM,
							"gemm.n":                  op.gemmN,
							"gemm.k":                  op.gemmK,
							"gemm.dtype":              gemmDtype,
							"gemm.flops":              flops,
							"gemm.bytes":              gemmBytes,
							"gemm.duration_ns":        int64(opDurNs),
							"gemm.achieved_tflops":    tflops,
							"gemm.achieved_dram_gbps": dramGBps,
							"gemm.timing_source":      op.gemmTimingSource,
							"start_tick":              int64(op.minStartTick),
							"end_tick":                int64(op.maxEndTick),
						},
					})
				}
				continue
			}

			customKernelCount++
			totalCustomNs += opDurNs
			layerCustomNs += opDurNs

			singleTrace := &iket.Trace{
				Meta:              tr.Meta,
				StringTable:       tr.StringTable,
				LocationTable:     tr.LocationTable,
				XLib:              tr.XLib,
				TimerResolutionNs: tr.TimerResolutionNs,
				Launches: []iket.Launch{
					{
						GridID:     int(stepGridID),
						KernelName: op.kernelName,
						GridDimX:   op.grid[0],
						GridDimY:   op.grid[1],
						GridDimZ:   op.grid[2],
						BlockDimX:  op.block[0],
						BlockDimY:  op.block[1],
						BlockDimZ:  op.block[2],
						Ranges:     op.ranges,
						Markers:    stageMarkers(tr, op.ranges),
					},
				},
			}
			iketSpans, summaries, err := iket.TraceToOTLPSpans(
				traceID,
				kernelSpanID,
				singleTrace,
				cal,
				&iket.OTLPOptions{
					TickResolutionNs: tr.TimerResolutionNs,
					Engine:           "llama-infer",
					Concurrency:      1,
					Edges:            serveIKETEdges,
				},
			)
			if err != nil {
				return nil, nil, err
			}
			for _, sp := range iketSpans {
				sp.Attrs["engine.path"] = "handwritten"
			}
			allSummaries = append(allSummaries, summaries...)

			var minStageStartNs, maxStageEndNs uint64
			for _, sp := range iketSpans {
				if minStageStartNs == 0 || sp.Start < minStageStartNs {
					minStageStartNs = sp.Start
				}
				if sp.End > maxStageEndNs {
					maxStageEndNs = sp.End
				}
			}
			stitchedKernels = append(stitchedKernels, iket.StitchedKernel{
				Name:          op.kernelName,
				Op:            op.opName,
				ExternalID:    kernExtID,
				DeviceStartNs: opStartNs,
				DeviceEndNs:   opEndNs,
				StageCount:    len(iketSpans),
				MinStageStart: minStageStartNs,
				MaxStageEnd:   maxStageEndNs,
			})

			var kernelMaxSkew int64
			for _, sum := range summaries {
				skew := int64(sum.WarpSkewNs)
				if skew > kernelMaxSkew {
					kernelMaxSkew = skew
				}
				if skew > layerMaxWarpSkewNs {
					layerMaxWarpSkewNs = skew
				}
				if skew > stepMaxWarpSkewNs {
					stepMaxWarpSkewNs = skew
				}
			}

			filteredWarpSpans, totalWarps, emittedWarps := filterKernelWarpSpans(
				iketSpans, op, tr, lg.layerIndex, traceOpts,
			)
			stepTotalWarpsTraced += totalWarps

			if emitKernels {
				kernelAttrs := map[string]any{
					"span_kind":             obs_cudaprof.SpanKindKernel,
					"cuda.hierarchy_level":  "kernel",
					"engine":                "llama-infer",
					"engine.path":           "handwritten",
					"phase":                 phase,
					"precision":             precision,
					"layer.index":           lg.layerIndex,
					"layer.section":         lg.section,
					"subsystem":             op.subsys,
					"kernel.category":       "custom_cuda",
					"kernel.name":           op.kernelName,
					"kernel.op":             op.opName,
					"kernel.role":           serveKernelRole(op.opName),
					"kernel.coarse_stage":   op.coarseStage,
					"external_id":           int64(kernExtID),
					"cupti.external_id":     int64(kernExtID),
					"graph_replay":          graphReplay,
					"launch_mode":           launchMode,
					"grid_id":               stepGridID,
					"grid_dim_x":            op.grid[0],
					"grid_dim_y":            op.grid[1],
					"grid_dim_z":            op.grid[2],
					"block_dim_x":           op.block[0],
					"block_dim_y":           op.block[1],
					"block_dim_z":           op.block[2],
					"iket.warp_count":       totalWarps,
					"iket.emitted_warps":    emittedWarps,
					"iket.all_warps":        traceOpts.EmitsAllWarps(),
					"iket.warp_ranges":      len(iketSpans),
					"iket.max_warp_skew_ns": kernelMaxSkew,
					"start_tick":            int64(op.minStartTick),
					"end_tick":              int64(op.maxEndTick),
				}
				maps.Copy(kernelAttrs, obs_cudaprof.IKETDAGAttrs(iketSpans))
				maps.Copy(kernelAttrs, obs_cudaprof.IKETWaveAttrs(iketSpans))
				for _, sum := range summaries {
					kernelAttrs["iket."+sum.StageName+".min_ns"] = int64(sum.MinDurNs)
					kernelAttrs["iket."+sum.StageName+".p50_ns"] = int64(sum.P50DurNs)
					kernelAttrs["iket."+sum.StageName+".p99_ns"] = int64(sum.P99DurNs)
					kernelAttrs["iket."+sum.StageName+".max_ns"] = int64(sum.MaxDurNs)
					if sum.StageName == op.coarseStage {
						kernelAttrs["iket.kernel_total.min_ns"] = int64(sum.MinDurNs)
						kernelAttrs["iket.kernel_total.p50_ns"] = int64(sum.P50DurNs)
						kernelAttrs["iket.kernel_total.p99_ns"] = int64(sum.P99DurNs)
						kernelAttrs["iket.kernel_total.max_ns"] = int64(sum.MaxDurNs)
						kernelAttrs["iket.max_warp_skew_ns"] = int64(sum.WarpSkewNs)
					}
					if cat := canonicalIKETStageCategory(sum.StageName); cat != "" {
						kernelAttrs["iket."+cat+".min_ns"] = int64(sum.MinDurNs)
						kernelAttrs["iket."+cat+".p50_ns"] = int64(sum.P50DurNs)
						kernelAttrs["iket."+cat+".p99_ns"] = int64(sum.P99DurNs)
						kernelAttrs["iket."+cat+".max_ns"] = int64(sum.MaxDurNs)
					}
					if traceOpts.Payloads && sum.PayloadCount > 0 {
						kernelAttrs["iket."+sum.StageName+".payload_min"] = sum.PayloadMin
						kernelAttrs["iket."+sum.StageName+".payload_p50"] = sum.PayloadP50
						kernelAttrs["iket."+sum.StageName+".payload_max"] = sum.PayloadMax
					}
				}

				layerChildSpans = append(layerChildSpans, obs_cudaprof.Span{
					TraceID:  traceID,
					SpanID:   kernelSpanID,
					ParentID: layerSpanID,
					Name:     op.spanName,
					Start:    opStartNs,
					End:      opEndNs,
					Attrs:    kernelAttrs,
				})
				layerChildSpans = append(layerChildSpans, filteredWarpSpans...)
			}
		}

		layerDurNs := max(layerEndNs-layerStartNs, 1)
		layerTFLOPS := float64(layerGEMMFlops) / float64(layerDurNs) / 1e3
		layerDRAMGBps := float64(layerGEMMBytes) / float64(layerDurNs)
		layerBWPct := layerDRAMGBps / peakDRAMGBps * 100.0
		if emitLayers {
			layerSpan := obs_cudaprof.Span{
				TraceID:  traceID,
				SpanID:   layerSpanID,
				ParentID: stepSpanID,
				Name:     lg.section,
				Start:    layerStartNs,
				End:      max(layerEndNs, layerStartNs+1),
				Attrs: map[string]any{
					"span_kind":                 obs_cudaprof.SpanKindLayer,
					"cuda.hierarchy_level":      "layer",
					"engine":                    "llama-infer",
					"engine.path":               "handwritten",
					"phase":                     phase,
					"precision":                 precision,
					"llama.model.params_b":      paramsB,
					"llama.model.weight_bytes":  modelWeightBytes,
					"layer.index":               lg.layerIndex,
					"layer.type":                lg.layerType,
					"layer.duration_ns":         int64(layerDurNs),
					"layer.custom_kernel_ns":    int64(layerCustomNs),
					"layer.gemm_ns":             int64(layerGEMMNs),
					"layer.attn_ns":             int64(layerAttnNs),
					"layer.mlp_ns":              int64(layerMLPNs),
					"layer.custom_kernel_share": float64(layerCustomNs) / float64(layerDurNs),
					"layer.gemm_share":          float64(layerGEMMNs) / float64(layerDurNs),
					"layer.max_warp_skew_ns":    layerMaxWarpSkewNs,
					"layer.gemm_flops":          layerGEMMFlops,
					"layer.gemm_bytes":          layerGEMMBytes,
					"layer.achieved_tflops":     layerTFLOPS,
					"cuda.achieved_dram_gbps":   layerDRAMGBps,
					"cuda.roofline_bw_pct":      layerBWPct,
				},
			}
			bodySpans = append(bodySpans, layerSpan)
			bodySpans = append(bodySpans, layerChildSpans...)
		}
	}

	var hostStartNs, hostLaunchEndNs, hostEndNs, hostEndRawNs, hostEndRawErrNs uint64
	if opts != nil {
		hostStartNs = opts.HostStartNs
		hostLaunchEndNs = opts.HostLaunchEndNs
		hostEndNs = opts.HostEndNs
		if opts.HostEnd.MonoNs == hostEndNs {
			hostEndRawNs, hostEndRawErrNs = opts.HostEnd.RawNs, opts.HostEnd.ErrNs
		}
	}
	stitch := &iket.CausalStepStitch{
		WaveID:          waveID,
		RequestIDs:      waveReqs,
		StepExternalID:  stepExtID,
		HostStartNs:     hostStartNs,
		HostLaunchEndNs: hostLaunchEndNs,
		HostEndNs:       hostEndNs,
		HostEndRawNs:    hostEndRawNs,
		HostEndRawErrNs: hostEndRawErrNs,
		Calibration:     *cal,
		Kernels:         stitchedKernels,
	}
	if err := stitch.Validate(); err != nil {
		return nil, nil, err
	}

	extCoverage := stitch.ExternalCorrelationCoverage
	unmatchedKernels := stitch.UnmatchedKernels
	if hasStepSummary {
		extCoverage = opts.StepSummary.ExternalCorrelationCoverage
		unmatchedKernels = opts.StepSummary.UnmatchedKernels
	}

	stepDurNs := max(stepEndNs-stepStartNs, 1)
	stepDRAMGBps := float64(totalGEMMBytes) / float64(stepDurNs)
	stepBWPct := stepDRAMGBps / peakDRAMGBps * 100.0
	stepSpanKind := obs_cudaprof.SpanKindStep
	stepSpanName := "llama_infer.step.decode"
	if phase == "prefill" {
		stepSpanKind = obs_cudaprof.SpanKindPrefill
		stepSpanName = "llama_infer.step.prefill"
	}
	stepAttrs := map[string]any{
		"span_kind":                          stepSpanKind,
		"cuda.hierarchy_level":               "step",
		"engine":                             "llama-infer",
		"engine.path":                        "handwritten",
		"phase":                              phase,
		"precision":                          precision,
		"llama.model.params_b":               paramsB,
		"llama.model.weight_bytes":           modelWeightBytes,
		"step.index":                         stepIdx,
		"batch_rows":                         batchRows,
		"padded_rows":                        sh.rows,
		"output_rows":                        sh.outputs,
		"single_rows":                        sh.singles,
		"tiled_prefill":                      sh.tiles,
		"graph_replay":                       graphReplay,
		"launch_mode":                        launchMode,
		"grid_id":                            stepGridID,
		"step.duration_ns":                   int64(stepDurNs),
		"step.custom_kernel_ns":              int64(totalCustomNs),
		"step.gemm_ns":                       int64(totalGEMMNs),
		"step.custom_kernel_share":           float64(totalCustomNs) / float64(stepDurNs),
		"step.gemm_share":                    float64(totalGEMMNs) / float64(stepDurNs),
		"step.gemm_flops":                    totalGEMMFlops,
		"step.gemm_bytes":                    totalGEMMBytes,
		"step.achieved_tflops":               float64(totalGEMMFlops) / float64(stepDurNs) / 1e3,
		"cuda.achieved_dram_gbps":            stepDRAMGBps,
		"cuda.roofline_bw_pct":               stepBWPct,
		"step.custom_kernel_count":           customKernelCount,
		"step.gemm_count":                    gemmCount,
		"step.max_warp_skew_ns":              stepMaxWarpSkewNs,
		"iket.locations":                     len(tr.LocationTable),
		"iket.total_warps_traced":            stepTotalWarpsTraced,
		"external_id":                        int64(stepExtID),
		"cupti.external_id":                  int64(stepExtID),
		"external_correlation_coverage":      extCoverage,
		"step.external_correlation_coverage": extCoverage,
	}
	if waveID > 0 {
		stepAttrs["wave.id"] = int64(waveID)
	}
	if len(waveReqs) > 0 {
		stepAttrs["wave.request_ids"] = strings.Join(waveReqs, ",")
	}
	if len(unmatchedKernels) > 0 {
		stepAttrs["unmatched_kernels"] = strings.Join(unmatchedKernels, ",")
	}
	if hostStartNs > 0 && stepStartNs > 0 {
		stepAttrs["host.start_ns"] = int64(hostStartNs)
		stitch.HostToDeviceGap.ApplyAttrs(stepAttrs, "host_to_device_gap")
		stitch.HostToDeviceGap.ApplyAttrs(stepAttrs, "step.host_to_device_gap")
	}
	if hostLaunchEndNs > 0 {
		stepAttrs["host.launch_end_ns"] = int64(hostLaunchEndNs)
	}
	if hostEndNs > 0 && stepEndNs > 0 {
		stepAttrs["host.end_ns"] = int64(hostEndNs)
		stitch.DeviceToHostGap.ApplyAttrs(stepAttrs, "device_to_host_gap")
		stitch.DeviceToHostGap.ApplyAttrs(stepAttrs, "step.device_to_host_gap")
	}
	stepAttrs["iket.graph_launches_seen"] = int64(cov.GraphLaunchesSeen)
	stepAttrs["iket.graph_launches_timed"] = int64(cov.GraphLaunchesTimed)
	stepAttrs["iket.gemm_nodes_seen"] = int64(cov.GEMMNodesSeen)
	stepAttrs["iket.gemm_nodes_timed"] = int64(cov.GEMMNodesTimed)
	stepAttrs["iket.graph_launch_coverage"] = cov.LaunchCoverage
	stepAttrs["iket.gemm_node_coverage"] = cov.GEMMNodeCoverage
	stepAttrs["iket.gemm_timing_source"] = cov.TimingSource
	stepAttrs["iket.graph_attribution_completeness"] = cov.Completeness

	s.stepPlan.stamp(stepAttrs, sh)

	stepSpan := obs_cudaprof.Span{
		TraceID:  traceID,
		SpanID:   stepSpanID,
		ParentID: sessionSpanID,
		Name:     stepSpanName,
		Start:    stepStartNs,
		End:      max(stepEndNs, stepStartNs+1),
		Attrs:    stepAttrs,
	}
	if opts != nil {
		for k, v := range opts.StepAttrs {
			stepSpan.Attrs[k] = v
		}
	}

	out := make([]obs_cudaprof.Span, 0, len(bodySpans)+2)
	if opts == nil || opts.EmitSessionSpan {
		sessionOpts := opts
		if sessionOpts == nil {
			sessionOpts = &ServeStepOTLPOptions{Calibration: cal, TotalWarpsTraced: stepTotalWarpsTraced, TraceOpts: &traceOpts}
		} else if sessionOpts.Calibration == nil || sessionOpts.TotalWarpsTraced == 0 {
			cp := *sessionOpts
			if cp.Calibration == nil {
				cp.Calibration = cal
			}
			if cp.TotalWarpsTraced == 0 {
				cp.TotalWarpsTraced = stepTotalWarpsTraced
			}
			sessionOpts = &cp
		}
		out = append(out, s.buildSessionSpan(traceID, sessionSpanID, stepStartNs, stepEndNs, sessionOpts))
	}
	out = append(out, stepSpan)
	out = append(out, bodySpans...)
	s.enrichServingSpansBestEffort(out, sh)
	if traceOpts.MaxSpans > 0 && len(out) > traceOpts.MaxSpans {
		out, _ = enforceSpanCap(out, traceOpts.MaxSpans)
	}
	requestOwned := opts != nil && opts.requestOwned
	var snap *servesettings.Snapshot
	if requestOwned {
		snap = opts.requestSnapshot
	} else {
		snap = s.runtimeSnapshot
	}
	if snap != nil {
		step := uint64(0)
		if !requestOwned {
			step = s.traceStepID
		}
		if opts != nil {
			step = uint64(opts.StepIndex)
		}
		if !requestOwned && (!s.traceSelectionValid || s.traceSelectionStep != step || s.traceSelectionGeneration != snap.Generation) {
			now := time.Now()
			var ttft, itl time.Duration
			if !s.traceTTFTStart.IsZero() {
				ttft = now.Sub(s.traceTTFTStart)
			}
			if !s.traceITLStart.IsZero() {
				itl = now.Sub(s.traceITLStart)
			}
			events := len(out)
			for _, span := range out {
				events += len(span.Events)
			}
			s.traceSelectionKeep, s.traceSampleRate, s.traceReason = s.selectServeTraceStep(snap, step, now, ttft, itl, events)
			s.traceSelectionValid, s.traceSelectionStep, s.traceSelectionGeneration = true, step, snap.Generation
		}
		if !requestOwned && !s.traceSelectionKeep {
			return nil, allSummaries, nil
		}
		sampleRate, reason := 1, "request"
		if !requestOwned {
			sampleRate, reason = s.traceSampleRate, s.traceReason
		}
		for i := range out {
			attrs := out[i].Attrs
			if attrs == nil {
				attrs = make(map[string]any)
				out[i].Attrs = attrs
			}
			attrs["settings.generation"] = snap.Generation
			attrs["settings.activation_generation"] = snap.ActivationGeneration
			attrs["settings.warm_duration_ms"] = snap.WarmDurationMS
			attrs["settings.scheduler_version"] = snap.Scheduler.Version
			attrs["settings.prefill_version"] = snap.Prefill.Version
			attrs["settings.tracing_version"] = snap.Tracing.Version
			if !requestOwned {
				attrs["graph.eager_fallback"] = s.graphFallback
				attrs["decode_rows"], attrs["prefill_rows"] = s.traceDecodeRows, s.tracePromptRows
			}
			attrs["step_id"] = step
			attrs["SampleRate"], attrs["trace.selection_reason"] = sampleRate, reason
			attrs["iket.sub_stages_compiled"] = !s.iketNoSubStages
			for j := range out[i].Events {
				if out[i].Events[j].Attrs == nil {
					out[i].Events[j].Attrs = make(map[string]any)
				}
				out[i].Events[j].Attrs["SampleRate"] = sampleRate
			}
		}
	}

	return out, allSummaries, nil
}

func (s *serveStep) writeStepOTLPJSONL(
	w io.Writer,
	sh serveShape,
	tr *iket.Trace,
	opts *ServeStepOTLPOptions,
) ([]obs_cudaprof.Span, error) {
	spans, _, err := s.stepHierarchyToOTLP(sh, tr, opts)
	if err != nil {
		return nil, err
	}
	if len(spans) == 0 {
		return nil, nil
	}
	if err := obs_cudaprof.WriteSpansJSONL(w, spans); err != nil {
		return nil, err
	}
	return spans, nil
}

func (s *serveStep) writeStepPerfetto(
	w io.Writer,
	sh serveShape,
	tr *iket.Trace,
	opts *ServeStepOTLPOptions,
) ([]obs_cudaprof.Span, error) {
	spans, _, err := s.stepHierarchyToOTLP(sh, tr, opts)
	if err != nil {
		return nil, err
	}
	if len(spans) == 0 {
		return nil, nil
	}
	if err := obs_cudaprof.WritePerfetto(w, spans); err != nil {
		return nil, err
	}
	return spans, nil
}

func (s *serveStep) writeStepOTLPTraces(
	w io.Writer,
	sh serveShape,
	tr *iket.Trace,
	opts *ServeStepOTLPOptions,
	encOpts *obs_cudaprof.EncodeOptions,
) ([]obs_cudaprof.Span, error) {
	spans, _, err := s.stepHierarchyToOTLP(sh, tr, opts)
	if err != nil {
		return nil, err
	}
	if len(spans) == 0 {
		return nil, nil
	}
	if err := obs_cudaprof.WriteTraces(w, spans, encOpts); err != nil {
		return nil, err
	}
	return spans, nil
}

func (s *serveStep) exportStepOTLP(ctx context.Context, sh serveShape, batchRows int, graphHit bool) error {
	if s == nil || s.iket == nil || s.iket.selectionSet && !s.iket.selected {
		return nil
	}
	otlpOut, perfettoOut := s.iket.otlpOut, s.iket.perfettoOut
	if s.runtimeSnapshot != nil {
		t, err := effectiveServeTracingSettings(s.runtimeSnapshot)
		if err != nil {
			return err
		}
		otlpOut, perfettoOut = t.IKETOTLPOut, t.IKETPerfettoOut
	}
	if otlpOut == "" && perfettoOut == "" {
		return nil
	}
	tr, err := s.drainSelectedIKET("llama_serve_step")
	if err != nil {
		return err
	}
	if s.iket.cal == nil {
		s.iket.cal = defaultStepCalibration(tr)
	}
	stepCal := s.iket.stepCalibration(s.dev, s.stream, s.lastHostEndNs)
	phase := s.tracePhase
	if phase == "" {
		phase = "decode"
		if sh.tiles || sh.rows != sh.outputs || sh.rows != sh.singles {
			phase = "prefill"
		}
	}
	launchMode := "eager"
	if graphHit {
		launchMode = "graph"
	}
	traceOpts, err := traceOptionsFromSettings(s.runtimeSnapshot)
	if err != nil {
		return err
	}
	if reqOpts, ok := IKETTraceOptionsFromContext(ctx); ok {
		traceOpts = reqOpts
	}
	var pfBaseName string
	var totalWarps int
	if traceOpts.Perfetto && otlpOut != "" && perfettoOut == "" {
		pfPath := strings.TrimSuffix(otlpOut, filepath.Ext(otlpOut)) + ".pftrace"
		if tw, _, pfErr := writeSessionPerfettoTrace(pfPath, tr); pfErr == nil {
			pfBaseName = filepath.Base(pfPath)
			totalWarps = tw
		}
	}
	emitSession := !s.iket.sessionEmitted
	opts := &ServeStepOTLPOptions{
		TraceID:           s.iket.traceID,
		SessionSpanID:     s.iket.sessionSpanID,
		EmitSessionSpan:   emitSession,
		StepIndex:         int(s.traceStepID),
		Phase:             phase,
		BatchRows:         batchRows,
		GraphReplay:       graphHit,
		LaunchMode:        launchMode,
		GridID:            traceGridID(tr),
		Calibration:       stepCal,
		TraceOpts:         &traceOpts,
		PerfettoTracePath: pfBaseName,
		TotalWarpsTraced:  totalWarps,
		WaveID:            s.lastWave.ID,
		WaveRequestIDs:    s.lastWave.RequestIDs,
		StepExternalID:    s.lastExternalID,
		HostStartNs:       s.lastHostStartNs,
		HostLaunchEndNs:   s.lastHostLaunchEndNs,
		HostEndNs:         s.lastHostEndNs,
		HostEnd:           s.lastHostEnd,
	}
	s.iket.stepSeq++

	spans, _, err := s.stepHierarchyToOTLP(sh, tr, opts)
	if err != nil {
		return err
	}

	if len(spans) == 0 {
		return nil
	}
	if s.telemetry != nil {
		attrs, _ := s.telemetry.spanWindow()
		for i := range spans {
			if spans[i].Attrs["span_kind"] == "step" {
				for k, v := range attrs {
					spans[i].Attrs[k] = v
				}
			}
		}
	}

	if otlpOut != "" {
		f, err := os.OpenFile(otlpOut, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			return err
		}
		err = obs_cudaprof.WriteSpansJSONL(f, spans)
		closeErr := f.Close()
		if err != nil {
			return err
		}
		if closeErr != nil {
			return closeErr
		}
	}
	if perfettoOut != "" {
		s.iket.perfettoSpans = append(s.iket.perfettoSpans, spans...)
		if len(s.iket.perfettoSpans) > 0 && s.iket.perfettoSpans[0].ParentID == "" {
			for i := range spans {
				if spans[i].End > s.iket.perfettoSpans[0].End {
					s.iket.perfettoSpans[0].End = spans[i].End
				}
			}
		}
		pf, err := os.OpenFile(perfettoOut, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
		if err != nil {
			return err
		}
		err = obs_cudaprof.WritePerfetto(pf, s.iket.perfettoSpans)
		closeErr := pf.Close()
		if err != nil {
			return err
		}
		if closeErr != nil {
			return closeErr
		}
	}
	s.iket.sessionEmitted = true
	return nil
}

// serveRequestTrace is the device side of per-request tracing: a ring of
// trace buffers, the pinned words a step writes to serve_iket_prof, and a
// goroutine that decodes and exports traced steps. A traced step points
// serve_iket_prof at a ring buffer with an 8-byte copy on the step stream
// before launch; an untraced step points it at nothing. Every IKET macro in
// serve.cu returns early through serve_iket_active_prof() when the pointer
// is null. A CUDA graph captures kernel parameters, not the value of the
// global, so replays need no re-capture.
type serveRequestTrace struct {
	flight            *serveFlightRecorder
	flightSlots       chan int
	flightCalibration json.RawMessage
	step              *serveStep
	cfg               iket.Config
	ring              *traceRing
	bufs              []cuda.Slice[byte]
	hosts             []cuda.HostAllocation[byte]
	template          cuda.Slice[byte]
	// words holds 0 and then the address of each buffer; one holds the
	// sub-stage flag. Steps copy from them asynchronously, so they never
	// change.
	words    cuda.HostAllocation[uint64]
	one      cuda.HostAllocation[uint32]
	profAddr driver.DevicePtr
	cur      uint64 // the value last written to serve_iket_prof

	jobs  chan *serveTraceJob
	raws  chan rawTraceJob // steps copied out of the ring, awaiting decode
	spare chan []byte      // copy buffers; nil until first used
	queue *decodedTraceQueue
	done  chan struct{}

	// decodeRaw decodes a step's copied-out trace buffer. Tests replace it
	// to stall the decoder.
	decodeRaw func(raw []byte) (*iket.Trace, error)

	stepExports atomic.Int64 // span hierarchies built by finishJob
}

// A serveTraceJob is one traced step on its way to export.
type serveTraceJob struct {
	snapshot       *servesettings.Snapshot
	id             int64
	slot           int
	sub            bool
	sh             serveShape
	plan           *serveStepTrace
	members        []stepTraceMember
	hostStartNs    uint64
	flightStartNs  int64
	flightEndNs    int64
	hostEndNs      uint64
	flightTracked  bool
	testDelayTicks [2]uint64
}

// newServeRequestTrace returns the host side of request tracing for step s:
// a ring of ring buffer indexes, the job channel and the bounded export
// queue. enableRequestTrace adds the device buffers.
func newServeRequestTrace(s *serveStep, cfg iket.Config, ring int) *serveRequestTrace {
	rt := &serveRequestTrace{
		step:  s,
		cfg:   cfg,
		ring:  newTraceRing(ring),
		jobs:  make(chan *serveTraceJob, ring),
		raws:  make(chan rawTraceJob, requestTraceDecodeBacklog),
		spare: make(chan []byte, requestTraceDecodeBacklog),
		queue: newDecodedTraceQueue(requestTraceExportQueue),
		done:  make(chan struct{}),
	}
	for range requestTraceDecodeBacklog {
		rt.spare <- nil
	}
	rt.decodeRaw = rt.decode
	return rt
}

// enableRequestTrace allocates ring device buffers in the IKET buffer
// layout and starts the export goroutine. The kernels must be compiled
// with IKET.
func (s *serveStep) enableRequestTrace(ring int) error {
	if s == nil || s.mod == nil || s.arena == nil {
		return errors.New("serve step: uninitialized step")
	}
	if s.iket != nil {
		return errors.New("serve step: request tracing conflicts with LLAMA_SERVE_IKET tracing")
	}
	if ring <= 0 {
		ring = 2
	}
	cfg := defaultServeIKETDeepConfig()
	raw, err := iket.NewBuffer(cfg)
	if err != nil {
		return fmt.Errorf("serve request trace: %w", err)
	}
	rt := newServeRequestTrace(s, cfg, ring)
	rt.template = cuda.AllocIn[byte](s.arena, "serve-trace-template", len(raw))
	for i := range ring {
		rt.bufs = append(rt.bufs, cuda.AllocIn[byte](s.arena, fmt.Sprintf("serve-trace-buffer-%d", i), len(raw)))
	}
	if err := s.arena.Err(); err != nil {
		return fmt.Errorf("serve request trace: allocate: %w", err)
	}
	err = s.dev.WithContext(func() error {
		var err error
		if rt.words, err = cuda.AllocHost[uint64](1 + ring); err != nil {
			return err
		}
		if rt.one, err = cuda.AllocHost[uint32](1); err != nil {
			return err
		}
		for range ring {
			h, err := cuda.AllocHost[byte](len(raw))
			if err != nil {
				return err
			}
			rt.hosts = append(rt.hosts, h)
		}
		return nil
	})
	if err == nil {
		words := rt.words.Slice()
		words[0] = 0
		for i, b := range rt.bufs {
			words[1+i] = uint64(b.Ptr())
		}
		rt.one.Slice()[0] = 1
		err = rt.template.CopyFromHost(raw)
	}
	if err == nil {
		err = s.mod.WithGlobal("serve_iket_prof", func(d driver.DevicePtr, n uint) error {
			if n != 8 {
				return fmt.Errorf("serve_iket_prof is %d bytes, want 8", n)
			}
			rt.profAddr = d
			return nil
		})
	}
	if err == nil {
		err = setServeIKETProfGlobal(s.mod, 0)
	}
	if err != nil {
		return errors.Join(fmt.Errorf("serve request trace: %w", err), rt.freeHost())
	}
	go rt.decodeLoop()
	go rt.exportLoop()
	s.reqTrace = rt
	return nil
}

// plan uses the serving stepSeq, shared with cudaprof step_N. Flight mode
// considers every step while request-header export keeps its own budgets.
func (rt *serveRequestTrace) plan(id uint64, sh serveShape, p *serveStepTrace) *serveTraceJob {
	if p == nil {
		p = &serveStepTrace{}
	}
	immutable := *p
	immutable.members = append([]stepTraceMember(nil), p.members...)
	immutable.requestIDs = append([]string(nil), p.requestIDs...)
	immutable.bindings = append([]traceRowBinding(nil), p.bindings...)
	immutable.outputs = append([]int(nil), p.outputs...)
	immutable.singles = append([]int(nil), p.singles...)
	p = &immutable
	var slot int
	var members []stepTraceMember
	tracked := false
	if rt.flight != nil {
		if err := rt.flight.plan(id, p.requestIDs); err != nil {
			rt.flight.report(err)
		} else {
			tracked = true
		}
		select {
		case slot = <-rt.flightSlots:
		default:
			if tracked {
				rt.flight.abandon(p.requestIDs)
			}
			rt.flight.mu.Lock()
			rt.flight.suppressed++
			rt.flight.mu.Unlock()
			for _, m := range p.members {
				if m.trace.joinStepForPhase(int64(id), m.phase) {
					m.trace.suppressStep(traceSuppressRingFull)
				}
			}
			return nil
		}
		for _, m := range p.members {
			if m.trace.joinStepForPhase(int64(id), m.phase) {
				members = append(members, m)
			}
		}
		if len(members) > 0 && !members[0].trace.tracer.allowStep(time.Now()) {
			for _, m := range members {
				m.trace.suppressStep(traceSuppressStepRate)
			}
			members = nil
		}
	} else {
		if len(p.members) == 0 {
			return nil
		}
		slot, members = planTracedStep(int64(id), p.members, rt.ring, time.Now())
		if slot < 0 {
			return nil
		}
	}
	job := &serveTraceJob{id: int64(id), slot: slot, sh: sh, plan: p, members: members, sub: rt.flight != nil, flightTracked: tracked}
	if rt.step != nil {
		job.snapshot = rt.step.runtimeSnapshot
	}

	for _, m := range members {
		job.sub = job.sub || m.trace.SubStages
	}
	return job
}

func (rt *serveRequestTrace) releaseSlot(slot int) {
	if rt.flight != nil {
		rt.flightSlots <- slot
	} else {
		rt.ring.release(slot)
	}
}

// beforeLaunch resets the job's buffer and points serve_iket_prof at it,
// or, for an untraced step, at nothing. The caller holds the device
// context.
func (rt *serveRequestTrace) beforeLaunch(stream *cuda.Stream, job *serveTraceJob) error {
	raw := stream.Raw()
	want := 0
	if job != nil {
		buf := rt.bufs[job.slot]
		if err := buf.Ptr().CopyFromDeviceAsync(rt.template.Ptr(), uint(buf.Len()), raw); err != nil {
			return fmt.Errorf("reset trace buffer: %w", err)
		}
		if job.sub {
			// Header byte offset 60 is the sub-stage flag read by serve_iket_sub_begin() in serve.cu.
			if err := (buf.Ptr() + 60).CopyFromHostAsyncPtr(unsafe.Pointer(&rt.one.Slice()[0]), 4, raw); err != nil {
				return fmt.Errorf("set sub-stage flag: %w", err)
			}
		}
		want = 1 + job.slot
		job.hostStartNs = uint64(time.Now().UnixNano())
	}
	words := rt.words.Slice()
	if words[want] == rt.cur {
		return nil
	}
	if err := rt.profAddr.CopyFromHostAsyncPtr(unsafe.Pointer(&words[want]), 8, raw); err != nil {
		return fmt.Errorf("set serve_iket_prof: %w", err)
	}
	rt.cur = words[want]
	return nil
}

// afterLaunch copies the job's buffer to pinned host memory on the step
// stream. The caller holds the device context.
func (rt *serveRequestTrace) afterLaunch(stream *cuda.Stream, job *serveTraceJob) error {
	buf, host := rt.bufs[job.slot], rt.hosts[job.slot].Slice()
	if err := buf.Ptr().CopyToHostAsyncPtr(unsafe.Pointer(&host[0]), uint(buf.Len()), stream.Raw()); err != nil {
		return fmt.Errorf("drain trace buffer: %w", err)
	}
	return nil
}

// submit hands the job of a synchronized step to the decode goroutine.
// The channel holds as many jobs as there are buffers, so it never blocks.
func (rt *serveRequestTrace) submit(job *serveTraceJob, err error) {
	if err != nil {
		if rt.flight != nil && job.flightTracked {
			rt.flight.abandon(job.plan.requestIDs)
		}
		rt.releaseSlot(job.slot)
		rt.finishJob(&decodedTraceJob{job: job, err: fmt.Errorf("step %d: %w", job.id, err)})
		return
	}
	rt.jobs <- job
}

// A decodedTraceJob is a traced step whose buffer has been decoded and
// released.
type decodedTraceJob struct {
	job      *serveTraceJob
	tr       *iket.Trace
	err      error
	decodeNs int64
}

// A rawTraceJob is a traced step whose buffer has been copied out of its
// ring slot.
type rawTraceJob struct {
	job *serveTraceJob
	raw []byte
}

// requestTraceDecodeBacklog is the number of copied-out step buffers that
// may await decode. decodeLoop frees a ring slot as soon as it copies the
// slot's pinned buffer, so a slot is held while its step runs and is copied,
// not while the step is decoded: decoding a step takes about as long as
// running the next one on an L4 host (9 to 18 ms), and a ring of 2 that
// waited for it suppressed steps as ring_full whenever decode ran a step
// late. With every copy awaiting decode, decodeLoop waits for one, holding
// its slot, and the ring fills and suppresses later steps as before; it
// never blocks serving. Each copy is the size of a ring buffer (12.6 MB for
// defaultServeIKETDeepConfig) and is allocated on first use, in pageable
// memory rather than the device and pinned memory a deeper ring would take.
const requestTraceDecodeBacklog = 4

// decodeLoop copies each traced step's buffer out of its ring slot and frees
// the slot at once, leaving decode to decodeCopies and the slower span
// building to exportLoop.
func (rt *serveRequestTrace) decodeLoop() {
	go rt.decodeCopies()
	defer close(rt.raws)
	for job := range rt.jobs {
		if rt.flight != nil {
			if err := rt.flight.record(context.Background(), iket.TailStep{ID: uint64(job.id), StartNs: job.flightStartNs, EndNs: job.flightEndNs, RequestIDs: job.plan.requestIDs, RequestLinks: flightRequestLinks(job.plan.bindings), IKET: rt.hosts[job.slot].Slice(), Calibration: rt.flightCalibration, TestDelayTicks: job.testDelayTicks}, job.flightTracked); err != nil {
				rt.flight.report(err)
			}
		}

		if rt.flight != nil && len(job.members) == 0 {
			rt.releaseSlot(job.slot)
			continue
		}
		raw := append(<-rt.spare, rt.hosts[job.slot].Slice()...)
		rt.releaseSlot(job.slot)
		rt.raws <- rawTraceJob{job: job, raw: raw}
	}
}

// decodeCopies decodes the buffers decodeLoop copies out and returns each
// copy for reuse.
func (rt *serveRequestTrace) decodeCopies() {
	defer rt.queue.close()
	for r := range rt.raws {
		start := time.Now()
		tr, err := rt.decodeRaw(r.raw)
		if err != nil {
			err = fmt.Errorf("step %d: %w", r.job.id, err)
		}
		rt.spare <- r.raw[:0]
		rt.enqueueDecoded(&decodedTraceJob{job: r.job, tr: tr, err: err, decodeNs: time.Since(start).Nanoseconds()})
	}
}

// enqueueDecoded follows slot release. Header export overload is independent of
// the retained flight snapshot, and every refused header reservation is closed.
// It never blocks: a step that finds the queue full goes unexported, and each
// of its requests counts the suppression.
func (rt *serveRequestTrace) enqueueDecoded(d *decodedTraceJob) {
	if rt.queue.put(d) {
		return
	}
	reason := traceSuppressExportQueue
	if rt.flight != nil {
		reason = "flight_export_queue"
	}
	for _, m := range d.job.members {
		m.trace.suppressStep(reason)
	}
	if rt.flight != nil {
		rt.flight.report(errors.New("serve flight recorder: header export queue capacity exceeded"))
	}
}

func (rt *serveRequestTrace) exportLoop() {
	defer close(rt.done)
	for {
		d, ok := rt.queue.get()
		if !ok {
			return
		}
		rt.finishJob(d)
	}
}

// requestTraceExportQueue is the capacity of the request-only export queue.
// Each queued step holds a decoded IKET trace, and the queue drains only as
// fast as exportLoop builds spans, so a full queue means export is that many
// steps behind and admitting steps faster than it writes them; a deeper queue
// would hold more memory and write traces later without exporting more. 32 is
// 1.6 s of the default budget of 20 traced steps a second, and about 20 s of
// export on an L4 host, where a step of Llama-3.2-1B with sub-stages takes
// about 0.6 s to export.
//
// A full queue refuses the newest step, as ring_full and step_rate do, rather
// than revoking a step it has accepted: the oldest is the next one exportLoop
// takes, and its requests have been waiting on it longest.
const requestTraceExportQueue = 32

// A decodedTraceQueue never waits for exportLoop. It holds at most limit
// jobs; zero means no limit.
type decodedTraceQueue struct {
	limit  int
	mu     sync.Mutex
	cond   *sync.Cond
	q      []*decodedTraceJob
	closed bool
}

func newDecodedTraceQueue(limit int) *decodedTraceQueue {
	q := &decodedTraceQueue{limit: limit}
	q.cond = sync.NewCond(&q.mu)
	return q
}

// put adds d unless the queue is closed or full, and reports whether it did.
func (q *decodedTraceQueue) put(d *decodedTraceJob) bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.closed || q.limit > 0 && len(q.q) >= q.limit {
		return false
	}
	q.q = append(q.q, d)
	q.cond.Signal()
	return true
}

func (q *decodedTraceQueue) close() {
	q.mu.Lock()
	q.closed = true
	q.cond.Signal()
	q.mu.Unlock()
}

// get returns the next job, or false once the queue is closed and empty.
func (q *decodedTraceQueue) get() (*decodedTraceJob, bool) {
	q.mu.Lock()
	defer q.mu.Unlock()
	for len(q.q) == 0 && !q.closed {
		q.cond.Wait()
	}
	if len(q.q) == 0 {
		return nil, false
	}
	d := q.q[0]
	q.q[0] = nil
	q.q = q.q[1:]
	return d, true
}

func (rt *serveRequestTrace) decode(raw []byte) (*iket.Trace, error) {
	// Clear the sub-stage flag before iket.Decode validates header reserved == 0.
	if len(raw) >= 64 {
		binary.LittleEndian.PutUint32(raw[60:64], 0)
	}
	return iket.Decode(raw, iket.LaunchInfo{
		KernelName: "llama_serve_step",
		Grid:       rt.cfg.Grid,
		Block:      rt.cfg.Block,
		Names:      serveIKETStageNames(),
	})
}

// finishJob gives each member the step's spans, or the error that lost
// them. The step's device trace is the same for every member, so it builds
// the span hierarchy once for each distinct set of trace options and
// gives each member a copy in its own trace (see memberStepSpans).
// Building it per member made the export cost of a step grow with its
// members: a step of 16 traced requests took 11 s to export on an L4 host.
func (rt *serveRequestTrace) finishJob(d *decodedTraceJob) {
	job, tr, err := d.job, d.tr, d.err
	start := time.Now()
	p := job.plan
	phase := "mixed"
	switch {
	case p.prefillRows == 0:
		phase = "decode"
	case p.decodeRows == 0:
		phase = "prefill"
	}
	type stepExport struct {
		spans, full []obs_cudaprof.Span
		err         error
	}
	exports := map[IKETTraceOptions]*stepExport{}
	// The template trace stands in for each member's until memberStepSpans
	// moves the spans into it.
	traceID := deriveServeHexID(fmt.Sprintf("request-step:%d", job.id), 16)
	parentID := deriveServeHexID("session:"+traceID, 8)
	for _, m := range job.members {
		if err != nil {
			m.trace.endStep(nil, err)
			continue
		}
		e := exports[m.trace.opts]
		if e == nil {
			e = new(stepExport)
			exports[m.trace.opts] = e
			rt.stepExports.Add(1)
			minTick, _ := traceTickBounds(tr)
			fullOpts := m.trace.opts
			fullOpts.Level = IKETLevelFull
			fullOpts.MaxSpans = 0
			fullOpts.HasLayerFilter = false
			exportOpts := &ServeStepOTLPOptions{
				requestOwned:    true,
				requestSnapshot: job.snapshot,
				TraceID:         traceID,
				SessionSpanID:   parentID,
				StepIndex:       int(job.id),
				Phase:           phase,
				BatchRows:       p.decodeRows + p.prefillRows,
				Calibration:     &iket.ClockCalibration{HostBaseNs: job.hostStartNs, DeviceBaseNs: minTick, Scale: 1},
				TraceOpts:       &fullOpts,
				StepAttrs: map[string]any{
					"serve.decode_rows":         p.decodeRows,
					"serve.prompt_rows":         p.prefillRows,
					"serve.prompts":             p.prompts,
					"serve.traced_requests":     len(job.members),
					"iket.sub_stages_enabled":   job.sub,
					"iket.recorded_grid":        fmt.Sprintf("%dx%dx%d", rt.cfg.Grid[0], rt.cfg.Grid[1], rt.cfg.Grid[2]),
					"host.calibrated_clock":     false,
					"serve.trace_decode_ns":     d.decodeNs,
					"serve.trace_export_lag_ns": start.UnixNano() - int64(job.hostStartNs),
				},
			}
			spans, _, serr := rt.step.stepHierarchyToOTLP(job.sh, tr, exportOpts)
			if serr == nil {
				// Tag batch.row only; memberStepSpans adds request.id.
				tagWarpRows(spans, p.decodeRows+p.prefillRows, p.outputs, stepTraceMember{})
				for i := range spans {
					if spans[i].Attrs["span_kind"] == "step" || spans[i].Attrs["span_kind"] == "prefill" {
						spans[i].Links = requestRowLinks(p.bindings)
					}
				}
				if m.trace.opts.Perfetto {
					e.full = spans
				}
				e.spans, serr = filterRequestTrace(spans, m.trace.opts)
			}
			if serr != nil {
				e.err = fmt.Errorf("step %d: %w", job.id, serr)
			}
		}
		if e.err != nil {
			m.trace.endStep(nil, e.err)
			continue
		}
		m.trace.endStepFull(memberStepSpans(e.spans, parentID, m), memberStepSpans(e.full, parentID, m), nil)
	}
}

// memberStepSpans returns a copy of a traced step's spans, built in a
// template trace whose step span has parent parentID, moved into member
// m's trace: the copies take m's trace ID, span IDs derived from the
// template's and m's request span ID, and m's request span as the step
// span's parent; a capture_id naming a template span names its copy. The
// step span gets m's row, request.id and phase, and
// the warp spans on m's rows get its request.id. The template spans are
// not changed.
func memberStepSpans(template []obs_cudaprof.Span, parentID string, m stepTraceMember) []obs_cudaprof.Span {
	if template == nil {
		return nil
	}
	ids := make(map[string]string, len(template)+1)
	ids[parentID] = m.trace.SpanID
	for _, s := range template {
		ids[s.SpanID] = deriveServeHexID(s.SpanID+":"+m.trace.TraceID+":"+m.trace.SpanID, 8)
	}
	out := make([]obs_cudaprof.Span, len(template))
	for i, s := range template {
		s.TraceID = m.trace.TraceID
		s.SpanID = ids[s.SpanID]
		if id, ok := ids[s.ParentID]; ok {
			s.ParentID = id
		}
		s.Attrs = maps.Clone(s.Attrs)
		if v, ok := s.Attrs["capture_id"].(string); ok {
			if id, ok := ids[v]; ok {
				s.Attrs["capture_id"] = id
			}
		}
		switch s.Attrs["span_kind"] {
		case "step", "prefill":
			s.Attrs["batch.row"] = m.firstRow
			s.Attrs["request.id"] = m.trace.RequestID
			s.Attrs["request.rows"] = m.rows
			s.Attrs["request.phase"] = m.phase
		case obs_cudaprof.SpanKindIKETStage:
			if row, ok := s.Attrs["batch.row"].(int); ok && m.firstRow <= row && row < m.firstRow+m.rows {
				s.Attrs["request.id"] = m.trace.RequestID
			}
		}
		out[i] = s
	}
	return out
}

// close stops the goroutines after they export the queued steps, and frees
// host memory. No step may be running.
func (rt *serveRequestTrace) close() error {
	close(rt.jobs)
	<-rt.done
	var err error
	if rt.flight != nil {
		err = rt.flight.close()
	}
	return errors.Join(err, rt.freeHost())
}

func (rt *serveRequestTrace) freeHost() error {
	var err error
	for _, h := range rt.hosts {
		err = errors.Join(err, h.Close())
	}
	return errors.Join(err, rt.words.Close(), rt.one.Close())
}

// exportFailedStep keeps an error record even when a failed device operation
// prevents draining IKET. It must never replace the original device error.
func (s *serveStep) exportFailedStep(_ context.Context, sh serveShape, batchRows int, deviceErr error) {
	if deviceErr == nil || s == nil {
		return
	}
	t := s.tracingSettings()
	if !t.TailKeepOnError {
		return
	}
	traceID, sessionID := "", ""
	if s.iket != nil {
		if s.runtimeSnapshot == nil {
			t.IKETOTLPOut, t.IKETPerfettoOut = s.iket.otlpOut, s.iket.perfettoOut
		}
		traceID = s.iket.traceID
		if s.iket.sessionEmitted {
			sessionID = s.iket.sessionSpanID
		}
	}
	now, clockErr := iket.MonotonicNanos()
	if clockErr != nil {
		log.Printf("serve error trace clock: %v", clockErr)
		return
	}
	if traceID == "" {
		traceID = deriveServeHexID(fmt.Sprintf("failed-serve:%d:%d", os.Getpid(), now), 16)
	}
	start := s.lastHostStartNs
	if start == 0 || start > now {
		start = now
	}
	phase := s.tracePhase
	if phase == "" {
		phase = "decode"
	}
	attrs := map[string]any{
		"engine": "llama-infer", "engine.path": "handwritten", "span_kind": obs_cudaprof.SpanKindStep,
		"phase": phase, "step_id": s.traceStepID, "step.index": s.traceStepID,
		"batch_rows": batchRows, "padded_rows": sh.rows,
		"decode_rows": s.traceDecodeRows, "prefill_rows": s.tracePromptRows,
		"error": true, "SampleRate": 1, "trace.selection_reason": "error",
	}
	s.stepPlan.stamp(attrs, sh)
	if snap := s.runtimeSnapshot; snap != nil {
		attrs["settings.generation"] = snap.Generation
		attrs["settings.activation_generation"] = snap.ActivationGeneration
		attrs["settings.warm_duration_ms"] = snap.WarmDurationMS
		attrs["settings.scheduler_version"] = snap.Scheduler.Version
		attrs["settings.prefill_version"] = snap.Prefill.Version
		attrs["settings.tracing_version"] = snap.Tracing.Version
	}
	span := obs_cudaprof.Span{TraceID: traceID, SpanID: deriveServeHexID(fmt.Sprintf("failed-step:%s:%d", traceID, s.traceStepID), 8), ParentID: sessionID, Name: "llama_infer.step." + phase, Start: start, End: max(start+1, now), Attrs: attrs, Status: 2, Message: deviceErr.Error()}
	if t.IKETOTLPOut != "" {
		if err := writeFailedStepJSONL(t.IKETOTLPOut, span); err != nil {
			log.Printf("serve error trace: %v", err)
		}
	}
	if t.IKETPerfettoOut != "" {
		spans := []obs_cudaprof.Span{span}
		if s.iket != nil {
			s.iket.perfettoSpans = append(s.iket.perfettoSpans, span)
			spans = s.iket.perfettoSpans
		}
		f, err := os.OpenFile(t.IKETPerfettoOut, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0600)
		if err == nil {
			err = errors.Join(obs_cudaprof.WritePerfetto(f, spans), f.Close())
		}
		if err != nil {
			log.Printf("serve error trace: %v", err)
		}
	}
}

func writeFailedStepJSONL(path string, span obs_cudaprof.Span) error {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0600)
	if err != nil {
		return err
	}
	return errors.Join(obs_cudaprof.WriteSpansJSONL(f, []obs_cudaprof.Span{span}), f.Close())
}

// stageMarkers returns the markers of tr that lie inside one of ranges on
// the same warp and under the same name, as SERVE_IKET_SUB_PAYLOAD records
// a register payload inside its stage.
func stageMarkers(tr *iket.Trace, ranges []iket.Range) []iket.Marker {
	type key struct{ loc, name int }
	byKey := make(map[key][]iket.Range)
	for _, r := range ranges {
		k := key{r.PrimaryLocIdx(), r.RangeNameIdx}
		byKey[k] = append(byKey[k], r)
	}
	var out []iket.Marker
	add := func(ms []iket.Marker) {
		for _, m := range ms {
			for _, r := range byKey[key{m.LocIdx, m.MarkerNameIdx}] {
				if m.Timestamp >= r.StartTs && m.Timestamp <= r.EndTs {
					out = append(out, m)
					break
				}
			}
		}
	}
	for _, l := range tr.Launches {
		add(l.Markers)
	}
	for _, k := range slices.Sorted(maps.Keys(tr.GraphLaunches)) {
		for _, l := range tr.GraphLaunches[k] {
			add(l.Markers)
		}
	}
	return out
}
