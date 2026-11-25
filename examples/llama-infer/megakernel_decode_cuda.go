//go:build !darwin && !tpu

package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"sync/atomic"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"

	"github.com/tmc/lib/nvidia/x/tile/mega"
)

const (
	serveMegaThreads   = 256
	serveMegaThreadsM8 = 512
	serveMegaProfSlots = 11

	// serveMegaSyncBudget bounds each grid-barrier wait in device time.
	// It is far above a legitimate wait, which lasts as long as the
	// slowest CTA's share of one stage; it exists so that a grid with a
	// CTA that never arrives exits with stepdesc.AbortDeadline instead of
	// holding the GPU.
	serveMegaSyncBudget = uint64(time.Second)
)

// Indices into ServePersistentDecodeMegakernel's optional prof_ns array (CTA 0
// thread 0 %globaltimer nanosecond accumulators when prof_ns != nullptr).
const (
	serveMegaProfGridBarrier = iota
	serveMegaProfEmbed
	serveMegaProfInNorm
	serveMegaProfQKV
	serveMegaProfRoPEKV
	serveMegaProfGQAAttn
	serveMegaProfOProj
	serveMegaProfPostNorm
	serveMegaProfGateUpSwiGLU
	serveMegaProfDownProj
	serveMegaProfFinalNorm
)

// serveMegakernel holds the compiled persistent cooperative decode megakernel
// and device-resident staging buffers for M <= serveMegaMaxRows decode steps in serveStep.
type serveMegakernel struct {
	mod        *cuda.Module
	fn         *cuda.Kernel
	grid       mega.CooperativeGrid
	fnM8       *cuda.Kernel
	gridM8     mega.CooperativeGrid
	arena      *cuda.Arena
	layerDescs cuda.Slice[uint64]
	readyEpoch cuda.Slice[uint64]
	profBuf    cuda.Slice[uint64]
	// abort is the kernel's abort word, in mapped host memory so that the
	// host reads it after a step without a copy and can store a cause
	// while the grid runs.
	abort        cuda.MappedAllocation[uint32]
	syncBudgetNs uint64
	// head runs greedy steps' LM head and argmax inside the kernel,
	// folding each row's best (logit, index) key into headBest.
	head         bool
	fp8          bool
	headBest     cuda.Slice[uint64]
	enableProf   bool
	omitSync     int32
	omitResidual int32
}

func newServeMegakernel(s *serveStep) (_ *serveMegakernel, resultErr error) {
	name := "serve_megakernel.cu"
	if s.fp8 {
		name = "serve_megakernel_fp8.cu"
	}
	compiled, err := nvrtc.Compile(serveMegakernelSourceFor(s.fp8),
		nvrtc.WithName(name),
		nvrtc.WithDeviceArch(s.dev),
	)
	if err != nil {
		return nil, fmt.Errorf("compile serve megakernel: %w", err)
	}
	mod, err := loadCUDAProgram(s.dev, compiled)
	if err != nil {
		return nil, fmt.Errorf("load serve megakernel: %w", err)
	}
	fn, err := mod.Function("ServePersistentDecodeMegakernel")
	if err != nil {
		_ = mod.Close()
		return nil, fmt.Errorf("bind ServePersistentDecodeMegakernel: %w", err)
	}

	smCount, err := s.dev.Attribute(driver.DevAttrMultiprocessorCount)
	if err != nil {
		_ = mod.Close()
		return nil, fmt.Errorf("megakernel SM count: %w", err)
	}
	var maxActiveRaw int32
	err = s.dev.WithContext(func() error {
		var occErr error
		maxActiveRaw, occErr = fn.Raw().MaxActiveBlocksPerMultiprocessor(serveMegaThreads, 0)
		return occErr
	})
	if err != nil {
		_ = mod.Close()
		return nil, fmt.Errorf("megakernel occupancy: %w", err)
	}
	// A grid sized from a guessed occupancy could hold CTAs that are
	// never resident, so a count of zero is refused, not rounded up.
	maxActive := int(maxActiveRaw)
	requestedCTAs := maxActive * smCount
	grid, err := mega.PrepareCooperativeGrid(uint32(requestedCTAs), serveMegaThreads, 0, maxActive, smCount)
	if err != nil {
		_ = mod.Close()
		return nil, fmt.Errorf("prepare cooperative grid: %w", err)
	}

	var fnM8 *cuda.Kernel
	var gridM8 mega.CooperativeGrid
	if f8, err8 := mod.Function("ServePersistentDecodeMegakernelM8"); err8 == nil {
		var maxActiveM8Raw int32
		err8 = s.dev.WithContext(func() error {
			var occErr error
			maxActiveM8Raw, occErr = f8.Raw().MaxActiveBlocksPerMultiprocessor(serveMegaThreadsM8, 0)
			return occErr
		})
		if err8 == nil && maxActiveM8Raw > 0 {
			maxActiveM8 := int(maxActiveM8Raw)
			if g8, gErr := mega.PrepareCooperativeGrid(uint32(maxActiveM8*smCount), serveMegaThreadsM8, 0, maxActiveM8, smCount); gErr == nil {
				fnM8 = f8
				gridM8 = g8
			}
		}
	}

	a := cuda.NewTrackedArena(s.dev, nil)
	m := &serveMegakernel{
		mod:          mod,
		fn:           fn,
		grid:         grid,
		fnM8:         fnM8,
		gridM8:       gridM8,
		arena:        a,
		syncBudgetNs: serveMegaSyncBudget,
		fp8:          s.fp8,
	}
	defer func() {
		if resultErr != nil {
			_ = m.close()
		}
	}()

	numLayers := len(s.layers)
	descWords := 9
	if s.fp8 {
		descWords = 14
	}
	m.layerDescs = cuda.AllocIn[uint64](a, "serve-mega-layer-descs", numLayers*descWords)
	m.readyEpoch = cuda.AllocIn[uint64](a, "serve-mega-ready-epoch", 1)
	m.profBuf = cuda.AllocIn[uint64](a, "serve-mega-prof-ns", serveMegaProfSlots)
	m.headBest = cuda.AllocIn[uint64](a, "serve-mega-head-best", serveMegaMaxRows)
	if err := a.Err(); err != nil {
		return nil, fmt.Errorf("allocate megakernel buffers: %w", err)
	}
	maxCTAs := max(int(grid.CTAs), int(gridM8.CTAs))
	if m.abort, err = cuda.AllocMapped[uint32](s.dev, serveMegaAbortCTA0+maxCTAs); err != nil {
		return nil, fmt.Errorf("allocate megakernel abort word: %w", err)
	}

	hostDescs := make([]uint64, numLayers*descWords)
	for i, l := range s.layers {
		base := i * descWords
		hostDescs[base+0] = uint64(l.inNorm)
		hostDescs[base+1] = uint64(l.postNorm)
		hostDescs[base+2] = uint64(l.qNorm)
		hostDescs[base+3] = uint64(l.kNorm)
		hostDescs[base+4] = uint64(l.qkvBias)
		hostDescs[base+5] = uint64(l.qkv)
		hostDescs[base+6] = uint64(l.o)
		hostDescs[base+7] = uint64(l.gateUp)
		hostDescs[base+8] = uint64(l.down)
		if s.fp8 {
			hostDescs[base+9] = uint64(l.qkvScale)
			hostDescs[base+10] = uint64(l.oScale)
			hostDescs[base+11] = uint64(l.gateUpScale)
			hostDescs[base+12] = uint64(l.downScale)
			hostDescs[base+13] = uint64(math.Float32bits(l.inMinW)) | (uint64(math.Float32bits(l.postMinW)) << 32)
		}
	}
	if err := m.layerDescs.CopyFromHost(hostDescs); err != nil {
		return nil, fmt.Errorf("upload megakernel layer descriptors: %w", err)
	}
	if err := m.readyEpoch.CopyFromHost([]uint64{0}); err != nil {
		return nil, fmt.Errorf("init megakernel ready epoch: %w", err)
	}
	if err := m.profBuf.CopyFromHost(make([]uint64, serveMegaProfSlots)); err != nil {
		return nil, fmt.Errorf("init megakernel prof buffer: %w", err)
	}
	return m, nil
}

func (m *serveMegakernel) gridCTAs(rows int) uint32 {
	if rows == 8 && m.fnM8 != nil {
		return m.gridM8.CTAs
	}
	if rows <= 1 && m.grid.MultiProcessorCount > 0 && uint32(m.grid.MultiProcessorCount) < m.grid.CTAs {
		return uint32(m.grid.MultiProcessorCount)
	}
	return m.grid.CTAs
}

func (m *serveMegakernel) ops(s *serveStep, sh serveShape) []serveOp {
	rows, mo := sh.rows, sh.outputs
	cfg := &s.cfg
	R := s.maxRows
	io := func(i int) cuda.Slice[int32] { return s.io.Slice(i*R, (i+1)*R) }
	tokens, slots, pos, outIdx, outTokens := io(ioTokens), io(ioSlots), io(ioPos), io(ioOutputs), io(ioOut)
	k := func(fn *cuda.Kernel) *cuda.Launcher { return cuda.OwnedKernel(fn).On(s.stream) }
	h, inter, hd := cfg.HiddenSize, cfg.IntermediateSize, cfg.HeadDim()
	qH, kvH := cfg.NumAttentionHeads, cfg.NumKeyValueHeads
	layers, maxSeq := int32(cfg.NumHiddenLayers), int32(cfg.MaxSeqLen)
	scale := float32(1 / math.Sqrt(float64(hd)))

	var profPtr driver.DevicePtr
	if m.enableProf {
		profPtr = m.profBuf.Ptr()
	}
	ctas := m.gridCTAs(rows)
	launchFn := m.fn
	threadsPerCTA := uint32(m.grid.ThreadsPerCTA)
	if rows == 8 && m.fnM8 != nil {
		launchFn = m.fnM8
		threadsPerCTA = uint32(m.gridM8.ThreadsPerCTA)
	}
	// The in-kernel head serves greedy steps only; a sampled step needs
	// the logits, so it keeps the GEMM and the sampling launches.
	head := m.head && mo > 0 && !sh.sampled
	var lmHead, headScale, headBest, headOut driver.DevicePtr
	var headVocab int32
	if head {
		lmHead, headScale, headBest, headOut, headVocab = s.lmHead, s.headScale, m.headBest.Ptr(), outTokens.Ptr(), int32(cfg.VocabSize)
	}

	// The first time a shape runs, serveStep.graphFor captures this launch
	// into the shape's CUDA graph, and every later step of that shape
	// replays it with the arguments captured. Four of them are knobs:
	// syncBudgetNs, profPtr (from enableProf), omitSync and omitResidual.
	// All four are constant in production. Only tests change them, by
	// three assignments: m.syncBudgetNs in TestServeMegakernelAbortNative,
	// and enableProf and omitResidual in TestServeMegakernelL4Qualification,
	// which set eager mode beside them. Nothing sets omitSync.
	//
	// A setter that can run while serving must either reset the captured
	// graphs (serveStep.resetCapturedGraphs) or pass its value through
	// memory the kernel reads, as the host does with the abort word, never
	// as a frozen launch argument, which a replay would ignore.
	ops := []serveOp{
		{
			name: "megakernel-decode",
			run: func() error {
				kPool, vPool, blockTable, maxBlocks := s.prefixPoolArgs()
				// Cooperative, so the driver refuses a grid whose CTAs
				// cannot all be resident instead of starting one whose
				// grid barrier waits out its budget.
				launcher := k(launchFn).
					Grid(ctas, 1, 1).
					Block(threadsPerCTA, 1, 1).
					WithCooperative(true)
				if m.fp8 {
					return launcher.Launch(
						s.embed,
						tokens,
						slots,
						pos,
						outIdx,
						m.layerDescs,
						s.norm,
						s.invFreq,
						s.kCache,
						s.vCache,
						s.x,
						s.qkv,
						s.attn,
						s.act,
						s.normX,
						m.readyEpoch,
						profPtr,
						m.abort.DevicePtr(),
						m.syncBudgetNs,
						lmHead,
						headScale,
						headVocab,
						headBest,
						headOut,
						int32(rows),
						int32(mo),
						int32(h),
						int32(inter),
						int32(qH),
						int32(kvH),
						int32(hd),
						maxSeq,
						layers,
						cfg.RmsNormEps,
						scale,
						m.omitSync,
						m.omitResidual,
						kPool,
						vPool,
						blockTable,
						maxBlocks,
					)
				}
				return launcher.Launch(
					s.embed,
					tokens,
					slots,
					pos,
					outIdx,
					m.layerDescs,
					s.norm,
					s.invFreq,
					s.kCache,
					s.vCache,
					s.x,
					s.qkv,
					s.attn,
					s.act,
					s.normX,
					m.readyEpoch,
					profPtr,
					m.abort.DevicePtr(),
					m.syncBudgetNs,
					lmHead,
					headVocab,
					headBest,
					headOut,
					int32(rows),
					int32(mo),
					int32(h),
					int32(inter),
					int32(qH),
					int32(kvH),
					int32(hd),
					maxSeq,
					layers,
					cfg.RmsNormEps,
					scale,
					m.omitSync,
					m.omitResidual,
					kPool,
					vPool,
					blockTable,
					maxBlocks,
				)
			},
		},
	}
	if mo == 0 || head {
		return ops
	}
	vocab := cfg.VocabSize
	headGEMMIdx := len(s.layers) * 4
	if m.fp8 {
		var noSlots cuda.Slice[int32]
		ops = append(ops,
			serveOp{"final-norm-quant", func() error {
				return k(s.k.QuantRowsFP8).Grid(uint32(mo), 1, 1).Block(256, 1, 1).
					Launch(s.normX, noSlots, driver.DevicePtr(0), float32(0), s.normXFP8, s.outScales, int32(h), float32(1))
			}},
			serveOp{"lm-head", func() error {
				if err := s.gemmAt(headGEMMIdx, s.headP[mo], s.normXFP8.Ptr(), s.lmHead, s.logits.Ptr()); err != nil {
					return err
				}
				if !s.scaleLogits {
					return nil
				}
				return k(s.k.ScaleLogitsFP8).Grid(uint32((vocab/4+255)/256), uint32(mo), 1).Block(256, 1, 1).
					Launch(s.logits, s.outScales, s.headScale, int32(vocab))
			}},
			serveOp{"argmax", func() error {
				var wScale driver.DevicePtr
				if !s.scaleLogits {
					wScale = s.headScale
				}
				return k(s.k.Argmax).Grid(uint32(mo), 1, 1).Block(1024, 1, 1).Launch(s.logits, wScale, outTokens, int32(vocab))
			}},
		)
	} else {
		ops = append(ops,
			serveOp{"lm-head", func() error {
				return s.gemmAt(headGEMMIdx, s.headP[mo], s.normX.Ptr(), s.lmHead, s.logits.Ptr())
			}},
			serveOp{"argmax", func() error {
				return k(s.k.Argmax).Grid(uint32(mo), 1, 1).Block(1024, 1, 1).Launch(s.logits, driver.DevicePtr(0), outTokens, int32(vocab))
			}},
		)
	}
	if sh.sampled {
		ops = append(ops, s.sampleOps(mo, outTokens)...)
	}
	return ops
}

// abortWhenDone stores stepdesc.AbortHostRequest into the abort word when
// ctx is done, unless the grid has stored a cause, so that a running step
// stops at its next grid barrier instead of running to its end. The step
// then fails for every row, so ctx must belong to the batch owner: engine
// shutdown, which cancels the scheduler's work context. It must never be
// one request's context, whose cancellation or deadline would abort the
// other requests in its batch.
//
// The returned stop disarms it and returns once no store can follow. Call
// it after the stream has synchronized and before takeAbort.
func (m *serveMegakernel) abortWhenDone(ctx context.Context) (stop func()) {
	if m == nil || m.abort.Len() == 0 || ctx.Done() == nil {
		return func() {}
	}
	stored := make(chan struct{})
	unregister := context.AfterFunc(ctx, func() {
		defer close(stored)
		atomic.CompareAndSwapUint32(&m.abort.HostSlice()[0], 0, mega.AbortHostRequest)
	})
	return func() {
		if !unregister() {
			<-stored
		}
	}
}

// takeAbort returns an error naming the cause if the last launch, a step
// of the given rows, stopped on a nonzero abort word, and then clears the
// word and the ready counter the stopped grid left mid-epoch. It zeroes
// the per-CTA barrier counts after every step, so the next launch's record
// starts empty. It must run after the stream has synchronized.
//
// The grid is derived from rows rather than recorded by ops, which runs
// only when a step is captured or launched eagerly: a replayed graph
// launches the grid it was captured with, which gridCTAs(rows) gives.
func (m *serveMegakernel) takeAbort(rows int) error {
	if m == nil || m.abort.Len() == 0 {
		return nil
	}
	w := m.abort.HostSlice()
	if atomic.LoadUint32(&w[0]) == 0 {
		clear(w[serveMegaAbortCTA0:])
		return nil
	}
	err := serveMegaAbort(slices.Clone(w), int(m.gridCTAs(rows)))
	if rerr := m.readyEpoch.CopyFromHost([]uint64{0}); rerr != nil {
		return errors.Join(err, fmt.Errorf("reset megakernel ready epoch: %w", rerr))
	}
	clear(w[1:])
	atomic.StoreUint32(&w[0], 0)
	return err
}

func (m *serveMegakernel) close() error {
	if m == nil {
		return nil
	}
	var err error
	if ferr := m.abort.Close(); ferr != nil {
		err = ferr
	}
	if m.arena != nil {
		err = m.arena.Close()
		m.arena = nil
	}
	if m.mod != nil {
		if cerr := m.mod.Close(); cerr != nil && err == nil {
			err = cerr
		}
		m.mod = nil
	}
	return err
}
