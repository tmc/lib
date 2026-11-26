//go:build !darwin && !tpu

package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"time"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"

	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	cudasample "github.com/tmc/lib/nvidia/x/nn/sample"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// GPUWeights aliases GPUModelWeights for tensor-parallel sharding helpers.
type GPUWeights = GPUModelWeights

func readBF16WeightSliceToHost(srcDev *cuda.Device, ws WeightSlice) ([]uint16, error) {
	if ws.Len() == 0 {
		return nil, nil
	}
	if ws.DType() != WeightBF16 {
		return nil, fmt.Errorf("tpShardGPUWeights: weight dtype %v, want bfloat16", ws.DType())
	}
	out := make([]uint16, ws.Len())
	if srcDev != nil {
		if err := srcDev.WithContext(func() error { return ws.half.CopyToHost(out) }); err != nil {
			return nil, err
		}
		return out, nil
	}
	if err := ws.half.CopyToHost(out); err != nil {
		return nil, err
	}
	return out, nil
}

func allocBF16WeightSlice(arena *cuda.Arena, name string, host []uint16) (WeightSlice, error) {
	if len(host) == 0 {
		return WeightSlice{dtype: WeightBF16}, nil
	}
	s := cuda.AllocIn[uint16](arena, name, len(host))
	if err := arena.Err(); err != nil {
		return WeightSlice{}, err
	}
	if err := s.CopyFromHost(host); err != nil {
		return WeightSlice{}, err
	}
	return WeightSlice{dtype: WeightBF16, elems: len(host), half: s}, nil
}

type tpHostLayerShard struct {
	inNorm, postNorm  []uint16
	qNorm, kNorm      []uint16
	wq, wk, wv, wo    []uint16
	wGate, wUp, wDown []uint16
}

type tpHostWeightsShard struct {
	embedHost []uint16
	normHost  []uint16
	headHost  []uint16
	tiedHead  bool
	layers    []tpHostLayerShard
}

// tpExtractHostShard reads w from device memory and extracts rank's sharded
// bfloat16 weights into host memory without allocating on any GPU.
func tpExtractHostShard(w *GPUWeights, cfg ModelConfig, rank, tp int) (*tpHostWeightsShard, error) {
	if w == nil {
		return nil, errors.New("tpShardGPUWeights: nil weights")
	}
	if _, err := tpShardModelConfig(cfg, tp); err != nil {
		return nil, err
	}
	if rank < 0 || rank >= tp {
		return nil, fmt.Errorf("tpShardGPUWeights: rank %d out of range [0, %d)", rank, tp)
	}
	if w.DType() != WeightBF16 || len(w.Layers) == 0 {
		return nil, errors.New("tpShardGPUWeights: requires bfloat16 layer weights")
	}

	h := cfg.HiddenSize
	headDim := cfg.HeadDim()
	qDim := cfg.NumAttentionHeads * headDim
	kvDim := cfg.NumKeyValueHeads * headDim
	inter := cfg.IntermediateSize

	embedHost, err := readBF16WeightSliceToHost(nil, w.EmbedTokens)
	if err != nil {
		return nil, fmt.Errorf("tpShardGPUWeights: embed: %w", err)
	}
	normHost, err := readBF16WeightSliceToHost(nil, w.Norm)
	if err != nil {
		return nil, fmt.Errorf("tpShardGPUWeights: norm: %w", err)
	}
	tiedHead := w.LMHead.Ptr() == w.EmbedTokens.Ptr()
	var headHost []uint16
	if !tiedHead {
		headHost, err = readBF16WeightSliceToHost(nil, w.LMHead)
		if err != nil {
			return nil, fmt.Errorf("tpShardGPUWeights: lm_head: %w", err)
		}
	}

	hostLayers := make([]tpHostLayerShard, len(w.Layers))
	for i, l := range w.Layers {
		if hostLayers[i].inNorm, err = readBF16WeightSliceToHost(nil, l.InputNorm); err != nil {
			return nil, fmt.Errorf("tpShardGPUWeights: layer %d in_norm: %w", i, err)
		}
		if hostLayers[i].postNorm, err = readBF16WeightSliceToHost(nil, l.PostNorm); err != nil {
			return nil, fmt.Errorf("tpShardGPUWeights: layer %d post_norm: %w", i, err)
		}
		if hostLayers[i].qNorm, err = readBF16WeightSliceToHost(nil, l.QNorm); err != nil {
			return nil, fmt.Errorf("tpShardGPUWeights: layer %d q_norm: %w", i, err)
		}
		if hostLayers[i].kNorm, err = readBF16WeightSliceToHost(nil, l.KNorm); err != nil {
			return nil, fmt.Errorf("tpShardGPUWeights: layer %d k_norm: %w", i, err)
		}
		wqFull, err := readBF16WeightSliceToHost(nil, l.WQ)
		if err != nil {
			return nil, fmt.Errorf("tpShardGPUWeights: layer %d wq: %w", i, err)
		}
		if hostLayers[i].wq, err = tpShardRowsBF16(wqFull, qDim, h, rank, tp); err != nil {
			return nil, fmt.Errorf("tpShardGPUWeights: layer %d wq shard: %w", i, err)
		}
		wqFull = nil

		wkFull, err := readBF16WeightSliceToHost(nil, l.WK)
		if err != nil {
			return nil, fmt.Errorf("tpShardGPUWeights: layer %d wk: %w", i, err)
		}
		if hostLayers[i].wk, err = tpShardRowsBF16(wkFull, kvDim, h, rank, tp); err != nil {
			return nil, fmt.Errorf("tpShardGPUWeights: layer %d wk shard: %w", i, err)
		}
		wkFull = nil

		wvFull, err := readBF16WeightSliceToHost(nil, l.WV)
		if err != nil {
			return nil, fmt.Errorf("tpShardGPUWeights: layer %d wv: %w", i, err)
		}
		if hostLayers[i].wv, err = tpShardRowsBF16(wvFull, kvDim, h, rank, tp); err != nil {
			return nil, fmt.Errorf("tpShardGPUWeights: layer %d wv shard: %w", i, err)
		}
		wvFull = nil

		woFull, err := readBF16WeightSliceToHost(nil, l.WO)
		if err != nil {
			return nil, fmt.Errorf("tpShardGPUWeights: layer %d wo: %w", i, err)
		}
		if hostLayers[i].wo, err = tpShardColsBF16(woFull, h, qDim, rank, tp); err != nil {
			return nil, fmt.Errorf("tpShardGPUWeights: layer %d wo shard: %w", i, err)
		}
		woFull = nil

		wGateFull, err := readBF16WeightSliceToHost(nil, l.WGate)
		if err != nil {
			return nil, fmt.Errorf("tpShardGPUWeights: layer %d w_gate: %w", i, err)
		}
		if hostLayers[i].wGate, err = tpShardRowsBF16(wGateFull, inter, h, rank, tp); err != nil {
			return nil, fmt.Errorf("tpShardGPUWeights: layer %d w_gate shard: %w", i, err)
		}
		wGateFull = nil

		wUpFull, err := readBF16WeightSliceToHost(nil, l.WUp)
		if err != nil {
			return nil, fmt.Errorf("tpShardGPUWeights: layer %d w_up: %w", i, err)
		}
		if hostLayers[i].wUp, err = tpShardRowsBF16(wUpFull, inter, h, rank, tp); err != nil {
			return nil, fmt.Errorf("tpShardGPUWeights: layer %d w_up shard: %w", i, err)
		}
		wUpFull = nil

		wDownFull, err := readBF16WeightSliceToHost(nil, l.WDown)
		if err != nil {
			return nil, fmt.Errorf("tpShardGPUWeights: layer %d w_down: %w", i, err)
		}
		if hostLayers[i].wDown, err = tpShardColsBF16(wDownFull, h, inter, rank, tp); err != nil {
			return nil, fmt.Errorf("tpShardGPUWeights: layer %d w_down shard: %w", i, err)
		}
	}

	return &tpHostWeightsShard{
		embedHost: embedHost,
		normHost:  normHost,
		headHost:  headHost,
		tiedHead:  tiedHead,
		layers:    hostLayers,
	}, nil
}

// tpUploadHostShard uploads a pre-extracted host weight shard onto dev. When
// separateStaging is true, WQ, WK, WV, WGate, and WUp are allocated in a
// separate stagingArena that releaseTPStagingWeights frees once newServeStep
// has packed them into its contiguous QKV and GateUp buffers.
func tpUploadHostShard(hs *tpHostWeightsShard, rank int, dev *cuda.Device, tracker *cuda.Tracker, separateStaging bool) (_ *GPUWeights, _ *cuda.Arena, err error) {
	if hs == nil {
		return nil, nil, errors.New("tpShardGPUWeights: nil host shard")
	}
	if dev == nil {
		return nil, nil, errors.New("tpShardGPUWeights: nil device")
	}
	arena := cuda.NewTrackedArena(dev, tracker)
	stagingArena := arena
	if separateStaging {
		stagingArena = cuda.NewTrackedArena(dev, tracker)
	}
	out := &GPUModelWeights{
		dtype:  WeightBF16,
		arena:  arena,
		Layers: make([]GPULayerWeights, len(hs.layers)),
	}
	defer func() {
		if err != nil {
			if separateStaging && stagingArena != nil {
				_ = stagingArena.Close()
			}
			out.Free()
		}
	}()

	err = dev.WithContext(func() error {
		var uerr error
		if out.EmbedTokens, uerr = allocBF16WeightSlice(arena, "tp-embed", hs.embedHost); uerr != nil {
			return uerr
		}
		if out.Norm, uerr = allocBF16WeightSlice(arena, "tp-norm", hs.normHost); uerr != nil {
			return uerr
		}
		if hs.tiedHead {
			out.LMHead = out.EmbedTokens
		} else if out.LMHead, uerr = allocBF16WeightSlice(arena, "tp-lm-head", hs.headHost); uerr != nil {
			return uerr
		}
		for i, hl := range hs.layers {
			var gl GPULayerWeights
			if gl.InputNorm, uerr = allocBF16WeightSlice(arena, "tp-in-norm", hl.inNorm); uerr != nil {
				return uerr
			}
			if gl.PostNorm, uerr = allocBF16WeightSlice(arena, "tp-post-norm", hl.postNorm); uerr != nil {
				return uerr
			}
			if gl.QNorm, uerr = allocBF16WeightSlice(arena, "tp-q-norm", hl.qNorm); uerr != nil {
				return uerr
			}
			if gl.KNorm, uerr = allocBF16WeightSlice(arena, "tp-k-norm", hl.kNorm); uerr != nil {
				return uerr
			}
			if gl.WQ, uerr = allocBF16WeightSlice(stagingArena, "tp-wq", hl.wq); uerr != nil {
				return uerr
			}
			if gl.WK, uerr = allocBF16WeightSlice(stagingArena, "tp-wk", hl.wk); uerr != nil {
				return uerr
			}
			if gl.WV, uerr = allocBF16WeightSlice(stagingArena, "tp-wv", hl.wv); uerr != nil {
				return uerr
			}
			if gl.WO, uerr = allocBF16WeightSlice(arena, "tp-wo", hl.wo); uerr != nil {
				return uerr
			}
			if gl.WGate, uerr = allocBF16WeightSlice(stagingArena, "tp-wgate", hl.wGate); uerr != nil {
				return uerr
			}
			if gl.WUp, uerr = allocBF16WeightSlice(stagingArena, "tp-wup", hl.wUp); uerr != nil {
				return uerr
			}
			if gl.WDown, uerr = allocBF16WeightSlice(arena, "tp-wdown", hl.wDown); uerr != nil {
				return uerr
			}
			out.Layers[i] = gl
		}
		return nil
	})
	if err != nil {
		return nil, nil, fmt.Errorf("tpShardGPUWeights: upload rank %d: %w", rank, err)
	}
	if !separateStaging {
		stagingArena = nil
	}
	return out, stagingArena, nil
}

// tpShardGPUWeights shards w for rank r of tp (1 or 2) onto dev:
//   - WQ, WK, WV, WGate, WUp are sharded by output rows (head / intermediate dimension).
//   - WO and WDown are sharded by input columns.
//   - EmbedTokens, InputNorm, PostNorm, Norm, and LMHead are replicated.
func tpShardGPUWeights(w *GPUWeights, cfg ModelConfig, rank, tp int, dev *cuda.Device, tracker *cuda.Tracker) (_ *GPUWeights, err error) {
	out, _, err := tpShardGPUWeightsWithStaging(w, cfg, rank, tp, dev, tracker, false)
	return out, err
}

// tpShardGPUWeightsWithStaging shards w for rank r of tp onto dev. When
// separateStaging is true, WQ, WK, WV, WGate, and WUp are allocated in a
// separate stagingArena that releaseTPStagingWeights frees once newServeStep
// has packed them into its contiguous QKV and GateUp buffers.
func tpShardGPUWeightsWithStaging(w *GPUWeights, cfg ModelConfig, rank, tp int, dev *cuda.Device, tracker *cuda.Tracker, separateStaging bool) (_ *GPUWeights, _ *cuda.Arena, err error) {
	if dev == nil {
		return nil, nil, errors.New("tpShardGPUWeights: nil device")
	}
	hs, err := tpExtractHostShard(w, cfg, rank, tp)
	if err != nil {
		return nil, nil, err
	}
	return tpUploadHostShard(hs, rank, dev, tracker, separateStaging)
}

// releaseTPStagingWeights frees the temporary unpacked WQ, WK, WV, WGate, WUp
// staging arena after newServeStep has packed them into contiguous QKV and
// GateUp buffers.
func releaseTPStagingWeights(w *GPUModelWeights, stagingArena *cuda.Arena) error {
	var err error
	if stagingArena != nil {
		err = stagingArena.Close()
	}
	if w != nil {
		for i := range w.Layers {
			w.Layers[i].WQ = WeightSlice{}
			w.Layers[i].WK = WeightSlice{}
			w.Layers[i].WV = WeightSlice{}
			w.Layers[i].WGate = WeightSlice{}
			w.Layers[i].WUp = WeightSlice{}
		}
	}
	return err
}

// releaseUnshardedTPWeights frees the unsharded model arena on GPU 0 and marks
// w as TP-sharded so stale single-GPU engine forward paths refuse cleanly.
// Because it runs before Rank 0's serveStep is constructed to bound GPU 0 peak
// memory, it is destructive to w if Rank 0 construction subsequently fails
// (which is a fatal server startup error either way).
func releaseUnshardedTPWeights(w *GPUModelWeights) {
	if w == nil {
		return
	}
	dtype := w.dtype
	w.Free()
	*w = GPUModelWeights{
		dtype:     dtype,
		tpSharded: true,
	}
}

// serveTPStep coordinates single-process TP=2 execution across two ranks using
// rankgroup.Group and rankgroup.DeviceAllReduce.
type serveTPStep struct {
	group        *ncclx.Group
	allReduce    *ncclx.DeviceAllReduce
	ownedDev1    *cuda.Device
	ranks        [2]*serveStep
	weights      [2]*GPUModelWeights
	partial      [2]cuda.Slice[float32]
	oNoAccumP    [2]map[int]*servePlan
	downNoAccumP [2]map[int]*servePlan
	syncEvents   [2]driver.Event
	shardedCfg   ModelConfig
	gpuvis       *serveTPGPUVisRuntime
}

func newServeTPStepWithSettingsIKET(dev *cuda.Device, tracker *cuda.Tracker, w *GPUModelWeights, cfg ModelConfig, slots int, snapshot *servesettings.Snapshot, withIKET bool) (*serveStep, error) {
	tp, err := newServeTPStep(dev, nil, tracker, w, cfg, slots, snapshot, withIKET)
	if err != nil {
		return nil, err
	}
	return tp.ranks[0], nil
}

func newServeTPStep(dev0 *cuda.Device, explicitDevs []*cuda.Device, tracker *cuda.Tracker, w *GPUModelWeights, cfg ModelConfig, slots int, snapshot *servesettings.Snapshot, withIKET bool) (_ *serveTPStep, err error) {
	if snapshot == nil {
		snapshot = defaultServeSettingsSnapshot()
	}
	if w == nil || w.fp8 || snapshot.Model.WeightDType == "fp8" {
		return nil, errors.New("serve tp=2: requires bfloat16 serving weights")
	}
	shardedCfg, err := tpShardModelConfig(cfg, 2)
	if err != nil {
		return nil, fmt.Errorf("serve tp=2: %w", err)
	}

	tp := &serveTPStep{shardedCfg: shardedCfg}
	defer func() {
		if err != nil {
			_ = tp.closeAll()
		}
	}()
	if err := tp.validateSettings(snapshot); err != nil {
		return nil, err
	}
	if withIKET {
		return nil, errors.New("serve tp=2: request and IKET tracing are not supported with tensor_parallel=2")
	}

	if len(explicitDevs) == 2 {
		if explicitDevs[0].Ordinal() == explicitDevs[1].Ordinal() {
			tp.group, err = ncclx.OnDevice(explicitDevs[0], 2, ncclx.Streams)
		} else {
			tp.group, err = ncclx.OnDevices(explicitDevs)
		}
	} else {
		count, cerr := cuda.DeviceCount()
		if cerr != nil {
			return nil, fmt.Errorf("serve tp=2: device count: %w", cerr)
		}
		if count >= 2 {
			peerOrd := 1
			if dev0.Ordinal() == 1 {
				peerOrd = 0
			}
			dev1, derr := cuda.NewDevice(peerOrd)
			if derr != nil {
				return nil, fmt.Errorf("serve tp=2: open peer device %d: %w", peerOrd, derr)
			}
			tp.ownedDev1 = dev1
			tp.group, err = ncclx.OnDevices([]*cuda.Device{dev0, dev1})
		} else {
			tp.group, err = ncclx.OnDevice(dev0, 2, ncclx.Streams)
		}
	}
	if err != nil {
		return nil, fmt.Errorf("serve tp=2: rankgroup: %w", err)
	}

	if err := tp.group.Do(func() error {
		var aerr error
		tp.allReduce, aerr = ncclx.NewDeviceAllReduce(tp.group)
		return aerr
	}); err != nil {
		return nil, fmt.Errorf("serve tp=2: all-reduce init: %w", err)
	}

	h := shardedCfg.HiddenSize
	qDim := shardedCfg.NumAttentionHeads * shardedCfg.HeadDim()
	inter := shardedCfg.IntermediateSize

	buildRank := func(r int, hs *tpHostWeightsShard, rankTracker *cuda.Tracker) error {
		devR := tp.group.Device(r)
		wR, stagingArena, werr := tpUploadHostShard(hs, r, devR, rankTracker, true)
		if werr != nil {
			return fmt.Errorf("serve tp=2: rank %d weights: %w", r, werr)
		}
		tp.weights[r] = wR

		var stepR *serveStep
		stepErr := devR.WithContext(func() error {
			var serr error
			stepR, serr = newServeStepWithSettingsIKET(devR, rankTracker, wR, shardedCfg, slots, snapshot, false)
			return serr
		})
		stageFreeErr := releaseTPStagingWeights(wR, stagingArena)
		if stepErr != nil {
			return fmt.Errorf("serve tp=2: rank %d step: %w", r, stepErr)
		}
		if stageFreeErr != nil {
			_ = stepR.close()
			return fmt.Errorf("serve tp=2: rank %d free staging weights: %w", r, stageFreeErr)
		}
		tp.ranks[r] = stepR

		if err := devR.WithContext(func() error {
			var perr error
			tp.partial[r], perr = cuda.Alloc[float32](devR, stepR.maxRows*h)
			if perr != nil {
				return perr
			}
			tp.syncEvents[r], perr = driver.NewEvent(driver.EventDisableTiming)
			if perr != nil {
				return perr
			}
			tp.oNoAccumP[r] = make(map[int]*servePlan)
			tp.downNoAccumP[r] = make(map[int]*servePlan)
			for _, m := range mega.PadWidths(stepR.maxRows) {
				if tp.oNoAccumP[r][m], perr = newServePlan(stepR.lt, m, h, qDim, false, true); perr != nil {
					return perr
				}
				if tp.downNoAccumP[r][m], perr = newServePlan(stepR.lt, m, h, inter, false, true); perr != nil {
					return perr
				}
			}
			return nil
		}); err != nil {
			return fmt.Errorf("serve tp=2: rank %d plans: %w", r, err)
		}
		return nil
	}

	// 1. Extract Rank 1's shard from w on dev0. When Rank 1 resides on a
	// distinct peer GPU (dev1), upload and build Rank 1 immediately so host
	// RAM only holds one rank's shard at a time while dev0 allocates 0 bytes.
	hs1, err := tpExtractHostShard(w, cfg, 1, 2)
	if err != nil {
		return nil, fmt.Errorf("serve tp=2: rank 1 weights: %w", err)
	}
	if tp.group.Device(1).Ordinal() != tp.group.Device(0).Ordinal() {
		if err := buildRank(1, hs1, nil); err != nil {
			return nil, err
		}
		hs1 = nil
	}

	// 2. Extract Rank 0's shard into host memory, then immediately free the
	// unsharded model w on dev0 BEFORE uploading Rank 0's shard to dev0.
	hs0, err := tpExtractHostShard(w, cfg, 0, 2)
	if err != nil {
		return nil, fmt.Errorf("serve tp=2: rank 0 weights: %w", err)
	}
	releaseUnshardedTPWeights(w)

	// 3. In 1-GPU stream fallback mode, build Rank 1 now that w is freed.
	// It lives on dev0, so dev0's tracker accounts for it.
	if hs1 != nil {
		if err := buildRank(1, hs1, tracker); err != nil {
			return nil, err
		}
		hs1 = nil
	}

	// 4. Upload and build Rank 0 on dev0 now that w's unsharded arena is gone.
	if err := buildRank(0, hs0, tracker); err != nil {
		return nil, err
	}
	hs0 = nil

	tp.ranks[0].tp = tp
	tp.syncSettings(snapshot)
	return tp, nil
}

func (tp *serveTPStep) validateSettings(next *servesettings.Snapshot) error {
	if tp == nil {
		return nil
	}
	return validateTPSettings(next)
}

func (tp *serveTPStep) syncSettings(next *servesettings.Snapshot) {
	if tp == nil || next == nil {
		return
	}
	for _, sr := range tp.ranks {
		if sr == nil {
			continue
		}
		sr.tiled = sr.prefillTile > 0 && !next.Prefill.UntiledAttention
		sr.eager = true
		sr.hostTiming = next.Tracing.HostTiming
		sr.runtimeSnapshot = next
	}
}

func (tp *serveTPStep) setScaleLogits(on bool) error {
	for _, r := range tp.ranks {
		if r != nil {
			r.scaleLogits = on
		}
	}
	return nil
}

func (tp *serveTPStep) run(ctx context.Context, rows []serveRow, outputs []int, sample []cudasample.SampleRowParams) ([]int32, error) {
	r0, r1 := tp.ranks[0], tp.ranks[1]
	n := len(rows)
	if n == 0 || n > r0.maxRows || len(outputs) > serveOutputRows {
		return nil, fmt.Errorf("serve tp=2 step: %d rows, %d outputs", n, len(outputs))
	}
	r0.mu.Lock()
	defer r0.mu.Unlock()
	if r := tp.gpuvis; r != nil && r.sampler.quarantined != nil {
		return nil, r.sampler.quarantined
	}

	var (
		ht          serveHostTiming
		t0          time.Time
		wallStart   time.Time
		measureHost = r0.hostTiming || r0.stepLog != nil
	)
	if measureHost {
		ht.rows = n
		ht.outputs = len(outputs)
		t0 = time.Now()
		wallStart = t0
	}

	sh, err := r0.layout(rows, outputs)
	if err != nil {
		return nil, err
	}
	sh1, err := r1.layout(rows, outputs)
	if err != nil {
		return nil, err
	}
	if sh != sh1 {
		return nil, fmt.Errorf("serve tp=2 step: rank layout mismatch %+v != %+v", sh, sh1)
	}
	// Rank 0 owns the replicated full-vocabulary head. Sampling consumes
	// the request seed and generation offset unchanged; ranks do not have
	// independent random streams.
	if len(sample) > 0 && sh.outputs > 0 {
		if r0.sampleHost == nil {
			r0.sampleHost = make([]cudasample.SampleRowParams, serveOutputRows)
		}
		sh.sampled = layoutSample(r0.sampleHost[:sh.outputs], sample)
		if sh.sampled {
			if err := r0.dev.WithContext(r0.ensureSampler); err != nil {
				return nil, err
			}
		}
	}
	if measureHost {
		ht.pack = time.Since(t0)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	r0.stepSeq++
	r1.stepSeq = r0.stepSeq

	m, mo, ms := sh.rows, sh.outputs, sh.singles
	R := r0.maxRows
	cfg := &tp.shardedCfg
	h, inter, hd := cfg.HiddenSize, cfg.IntermediateSize, cfg.HeadDim()
	normThreads := uint32(h / 8)
	qH, kvH := cfg.NumAttentionHeads, cfg.NumKeyValueHeads
	layers, maxSeq := int32(cfg.NumHiddenLayers), int32(cfg.MaxSeqLen)
	scale := float32(1 / math.Sqrt(float64(hd)))
	var noRows cuda.Slice[int32]
	splits := r0.attentionSplits(m)
	var noScale driver.DevicePtr

	resPtrs := []driver.DevicePtr{r0.x.Ptr(), r1.x.Ptr()}
	sendPtrs := []driver.DevicePtr{tp.partial[0].Ptr(), tp.partial[1].Ptr()}

	runAllReduceResidual := func() error {
		for r, sr := range tp.ranks {
			if err := sr.dev.WithContext(func() error {
				if err := tp.syncEvents[r].Record(sr.stream.Raw()); err != nil {
					return err
				}
				return tp.group.Stream(r).WaitEvent(tp.syncEvents[r], 0)
			}); err != nil {
				return err
			}
		}
		if err := tp.allReduce.AllReduceResidual(resPtrs, sendPtrs, resPtrs, m*h); err != nil {
			return err
		}
		for r, sr := range tp.ranks {
			if err := sr.dev.WithContext(func() error {
				if err := tp.syncEvents[r].Record(tp.group.Stream(r)); err != nil {
					return err
				}
				return sr.stream.Raw().WaitEvent(tp.syncEvents[r], 0)
			}); err != nil {
				return err
			}
		}
		return nil
	}

	var gpuMs float64
	err = tp.group.Do(func() error {
		if tp.gpuvis != nil {
			tp.gpuvis.begin(tp)
		}
		if r0.stepLog != nil && r0.evStart != nil {
			if err := r0.dev.WithContext(func() error {
				return r0.evStart.Record(r0.stream)
			}); err != nil {
				return err
			}
		}
		if measureHost {
			t0 = time.Now()
		}
		for _, sr := range tp.ranks {
			if err := sr.dev.WithContext(func() error {
				return sr.io.Slice(0, ioOut*R).CopyFromHostAsync(sr.hostIO, sr.stream)
			}); err != nil {
				return err
			}
		}
		if sh.sampled {
			if err := r0.dev.WithContext(func() error {
				return r0.sampler.params.Slice(0, mo).CopyFromHostAsync(r0.sampleHost[:mo], r0.stream)
			}); err != nil {
				return err
			}
		}
		if measureHost {
			ht.h2d = time.Since(t0)
			t0 = time.Now()
		}
		for rank, sr := range tp.ranks {
			if err := sr.dev.WithContext(func() error {
				tokens := sr.io.Slice(ioTokens*R, (ioTokens+1)*R)
				k := cuda.OwnedKernel(sr.k.Embed).On(sr.stream)
				launch := func() error {
					return k.Grid(uint32(m), 1, 1).Block(256, 1, 1).Launch(sr.embed, tokens, sr.x, int32(h))
				}
				if rank == 0 {
					return tp.gpuvis.profileLaunch(ctx, sr.stream, launch)
				}
				return launch()
			}); err != nil {
				return err
			}
		}

		for i := range r0.layers {
			for r, sr := range tp.ranks {
				l := sr.layers[i]
				if err := sr.dev.WithContext(func() error {
					io := func(idx int) cuda.Slice[int32] { return sr.io.Slice(idx*R, (idx+1)*R) }
					slots, pos := io(ioSlots), io(ioPos)
					tiles, single, ntiles := io(ioTiles), io(ioSingle), sr.io.Slice(ioTiles*R+R-1, ioTiles*R+R)
					k := func(fn *cuda.Kernel) *cuda.Launcher { return cuda.OwnedKernel(fn).On(sr.stream) }

					if err := k(sr.k.RMSNorm).Grid(uint32(m), 1, 1).Block(normThreads, 1, 1).
						Launch(sr.x, noRows, l.inNorm, sr.normX, int32(h), cfg.RmsNormEps); err != nil {
						return err
					}
					if err := sr.gemmAt(i*4+0, sr.qkvP[m], sr.normX.Ptr(), l.qkv, sr.qkv.Ptr()); err != nil {
						return err
					}
					if err := k(sr.k.RoPEStore).Grid(uint32(m), 1, 1).Block(256, 1, 1).
						Launch(sr.qkv, sr.invFreq, slots, pos, noScale, noScale, l.qNorm, l.kNorm, l.qkvBias, cfg.RmsNormEps, sr.kCache, sr.vCache, int32(qH), int32(kvH), int32(hd), maxSeq, int32(i), layers); err != nil {
						return err
					}
					if ms > 0 {
						if err := k(sr.attention).Grid(uint32(kvH), uint32(ms), uint32(splits)).Block(serveAttentionThreads, 1, 1).
							Launch(sr.qkv, sr.kCache, sr.vCache, single, slots, pos, sr.attn, sr.partial, int32(qH), int32(kvH), int32(hd), maxSeq, int32(i), layers, scale, noScale, noScale, noScale, int32(0)); err != nil {
							return err
						}
					}
					if ms > 0 && splits > 1 {
						if err := k(sr.k.AttentionCombine).Grid(uint32(kvH), uint32(ms), 1).Block(256, 1, 1).
							Launch(sr.partial, single, sr.attn, int32(qH), int32(kvH), int32(hd), int32(splits)); err != nil {
							return err
						}
					}
					if sh.tiles {
						if err := k(sr.k.prefillAttention(sr.prefillKernel)).Grid(uint32(kvH), uint32(m/2), 1).Block(128, 1, 1).
							Launch(sr.qkv, sr.kCache, sr.vCache, slots, pos, tiles, ntiles, sr.attn, int32(qH), int32(kvH), maxSeq, int32(i), layers, scale, noScale, noScale, noScale, int32(0)); err != nil {
							return err
						}
					}
					return sr.gemmAt(i*4+1, tp.oNoAccumP[r][m], sr.attn.Ptr(), l.o, tp.partial[r].Ptr())
				}); err != nil {
					return err
				}
			}

			if err := runAllReduceResidual(); err != nil {
				return err
			}

			for r, sr := range tp.ranks {
				l := sr.layers[i]
				if err := sr.dev.WithContext(func() error {
					k := func(fn *cuda.Kernel) *cuda.Launcher { return cuda.OwnedKernel(fn).On(sr.stream) }
					if err := k(sr.k.RMSNorm).Grid(uint32(m), 1, 1).Block(normThreads, 1, 1).
						Launch(sr.x, noRows, l.postNorm, sr.normX, int32(h), cfg.RmsNormEps); err != nil {
						return err
					}
					if err := sr.gemmAt(i*4+2, sr.guP[m], sr.normX.Ptr(), l.gateUp, sr.gu.Ptr()); err != nil {
						return err
					}
					if err := k(sr.k.SwiGLU).Grid(uint32((inter/4+255)/256), uint32(m), 1).Block(256, 1, 1).
						Launch(sr.gu, sr.act, int32(inter)); err != nil {
						return err
					}
					return sr.gemmAt(i*4+3, tp.downNoAccumP[r][m], sr.act.Ptr(), l.down, tp.partial[r].Ptr())
				}); err != nil {
					return err
				}
			}

			if err := runAllReduceResidual(); err != nil {
				return err
			}
		}

		if mo > 0 {
			vocab := cfg.VocabSize
			headGEMMIdx := len(r0.layers) * 4
			if err := r0.dev.WithContext(func() error {
				outIdx := r0.io.Slice(ioOutputs*R, (ioOutputs+1)*R)
				outTokens := r0.io.Slice(ioOut*R, (ioOut+1)*R)
				k := func(fn *cuda.Kernel) *cuda.Launcher { return cuda.OwnedKernel(fn).On(r0.stream) }
				if err := k(r0.k.RMSNorm).Grid(uint32(mo), 1, 1).Block(normThreads, 1, 1).
					Launch(r0.x, outIdx, r0.norm, r0.normX, int32(h), cfg.RmsNormEps); err != nil {
					return err
				}
				if err := r0.gemmAt(headGEMMIdx, r0.headP[mo], r0.normX.Ptr(), r0.lmHead, r0.logits.Ptr()); err != nil {
					return err
				}
				if err := k(r0.k.Argmax).Grid(uint32(mo), 1, 1).Block(1024, 1, 1).
					Launch(r0.logits, noScale, outTokens, int32(vocab)); err != nil {
					return err
				}
				if sh.sampled {
					for _, op := range r0.sampleOps(mo, outTokens) {
						if err := op.run(); err != nil {
							return fmt.Errorf("%s: %w", op.name, err)
						}
					}
				}
				return r0.io.Slice(ioOut*R, ioOut*R+mo).CopyToHostAsync(r0.out[:mo], r0.stream)
			}); err != nil {
				return err
			}
		}
		if measureHost {
			ht.launch = time.Since(t0)
			t0 = time.Now()
		}
		if r0.stepLog != nil && r0.evEnd != nil {
			if err := r0.dev.WithContext(func() error {
				return r0.evEnd.Record(r0.stream)
			}); err != nil {
				return err
			}
		}

		if tp.gpuvis != nil {
			tp.gpuvis.end(tp)
		}
		for _, sr := range tp.ranks {
			if err := sr.stream.Synchronize(context.Background()); err != nil {
				return err
			}
		}
		if err := tp.group.Synchronize(); err != nil {
			return err
		}
		if measureHost {
			ht.syncWait = time.Since(t0)
		}
		if r0.stepLog != nil && r0.evStart != nil && r0.evEnd != nil {
			_ = r0.dev.WithContext(func() error {
				if d, evErr := r0.evEnd.ElapsedSince(r0.evStart); evErr == nil {
					gpuMs = float64(d.Nanoseconds()) / 1e6
				}
				return nil
			})
		}
		return nil
	})
	if tp.gpuvis != nil {
		tp.gpuvis.finish(tp, err)
	}
	if err != nil {
		return nil, fmt.Errorf("serve tp=2 step: %w", err)
	}
	r0.finishServeTraceStep(ctx, sh, len(rows), nil)
	if r0.hostTiming {
		r0.hostTimings = append(r0.hostTimings, ht)
	}
	if r0.stepLog != nil {
		r0.lastExec = &serveStepExecStats{
			wallStart:    wallStart,
			wallEnd:      time.Now(),
			gpuMs:        gpuMs,
			shape:        sh,
			graphOrEager: "eager",
			launchCount:  len(r0.ops(sh)),
			ht:           ht,
		}
	}
	return append([]int32(nil), r0.out[:len(outputs)]...), nil
}

// closePeer releases rank 1, all TP=2 plans/buffers, the all-reducer, the
// rankgroup, and both ranks' sharded weight arenas (while rank 0's serveStep
// is closed by its own close() caller).
func (tp *serveTPStep) closePeer() error {
	if tp == nil {
		return nil
	}
	var errs []error
	if tp.gpuvis != nil {
		if tp.group != nil {
			tp.group.SetObserver(nil)
		}
		if err := tp.gpuvis.close(); err != nil {
			if tp.gpuvis.sampler.close != nil {
				return err
			}
			errs = append(errs, err)
		} else {
			tp.gpuvis = nil
		}
	}
	if tp.group == nil {
		if tp.ownedDev1 != nil {
			errs = append(errs, tp.ownedDev1.Close())
			tp.ownedDev1 = nil
		}
		return errors.Join(errs...)
	}
	for r := range 2 {
		devR := tp.group.Device(r)
		for _, p := range tp.oNoAccumP[r] {
			errs = append(errs, p.close())
		}
		tp.oNoAccumP[r] = nil
		for _, p := range tp.downNoAccumP[r] {
			errs = append(errs, p.close())
		}
		tp.downNoAccumP[r] = nil
		if tp.partial[r].Ptr() != 0 {
			errs = append(errs, devR.WithContext(tp.partial[r].Close))
			tp.partial[r] = cuda.Slice[float32]{}
		}
		if tp.syncEvents[r] != 0 {
			ev := tp.syncEvents[r]
			tp.syncEvents[r] = 0
			errs = append(errs, devR.WithContext(ev.Close))
		}
	}
	if tp.ranks[1] != nil {
		errs = append(errs, tp.ranks[1].close())
		tp.ranks[1] = nil
	}
	for r := range 2 {
		if tp.weights[r] != nil {
			tp.weights[r].Free()
			tp.weights[r] = nil
		}
	}
	if tp.allReduce != nil {
		errs = append(errs, tp.allReduce.Close())
		tp.allReduce = nil
	}
	if tp.group != nil {
		errs = append(errs, tp.group.Close())
		tp.group = nil
	}
	if tp.ownedDev1 != nil {
		errs = append(errs, tp.ownedDev1.Close())
		tp.ownedDev1 = nil
	}
	return errors.Join(errs...)
}

func (tp *serveTPStep) closeAll() error {
	if tp == nil {
		return nil
	}
	r0 := tp.ranks[0]
	tp.ranks[0] = nil
	var err error
	if r0 != nil {
		err = r0.close()
	} else {
		err = tp.closePeer()
	}
	return err
}
