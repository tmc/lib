// SPDX-License-Identifier: Apache-2.0

package ep

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"sync"

	"github.com/tmc/lib/nvidia/x/nn/moe"
)

const (
	dispatchHeaderBytes       = 5 // [flags:1][entryCount:4]
	flagOverflow        uint8 = 1 << 0
	flagDedup           uint8 = 1 << 1

	combineHeaderBytes = 8 // [executedRoutes:4][itemCount:4]
)

// RankWorker executes expert-parallel MoE routing, dispatch, local sharded
// expert evaluation, combine, and live EPLB weight shuffling for a single rank.
// It holds only its own rank's physical expert shards, never the full cluster
// expert table.
type RankWorker struct {
	mu sync.RWMutex

	cfg      Config
	rank     int
	exchange Exchange
	router   *moe.GroupedTopKRouter

	slotsPerRank      int
	physicalToLogical []int32
	logicalToPhysical [][]int32
	localShards       []ExpertWeights
}

// NewRankWorker constructs a worker for rank using exchange, global
// physical-to-logical placement, and only this rank's localShards.
func NewRankWorker(
	cfg Config,
	rank int,
	exchange Exchange,
	placement []int32,
	localShards []ExpertWeights,
) (*RankWorker, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if rank < 0 || rank >= cfg.WorldSize {
		return nil, fmt.Errorf("ep: rank %d out of range [0, %d)", rank, cfg.WorldSize)
	}
	if exchange == nil {
		return nil, fmt.Errorf("ep: exchange must not be nil")
	}
	if exchange.WorldSize() != cfg.WorldSize {
		return nil, fmt.Errorf("ep: exchange worldSize %d != config WorldSize %d", exchange.WorldSize(), cfg.WorldSize)
	}
	if len(placement) < cfg.NumLogicalExperts {
		return nil, fmt.Errorf("ep: placement len %d < NumLogicalExperts %d", len(placement), cfg.NumLogicalExperts)
	}
	if len(placement)%cfg.WorldSize != 0 {
		return nil, fmt.Errorf("ep: placement len %d must be divisible by WorldSize %d", len(placement), cfg.WorldSize)
	}
	l2p, err := buildLogicalToPhysical(placement, cfg.NumLogicalExperts)
	if err != nil {
		return nil, err
	}
	slotsPerRank := len(placement) / cfg.WorldSize
	if len(localShards) != slotsPerRank {
		return nil, fmt.Errorf("ep: rank %d got %d local shards, want %d", rank, len(localShards), slotsPerRank)
	}
	shards := make([]ExpertWeights, slotsPerRank)
	base := rank * slotsPerRank
	for s := 0; s < slotsPerRank; s++ {
		if err := localShards[s].Validate(); err != nil {
			return nil, fmt.Errorf("ep: rank %d local shard %d: %w", rank, s, err)
		}
		if localShards[s].HiddenDim != cfg.HiddenDim {
			return nil, fmt.Errorf("ep: rank %d local shard %d HiddenDim %d != %d", rank, s, localShards[s].HiddenDim, cfg.HiddenDim)
		}
		wantLogical := int(placement[base+s])
		if localShards[s].LogicalID != wantLogical {
			return nil, fmt.Errorf("ep: rank %d local slot %d has LogicalID %d, placement wants %d", rank, s, localShards[s].LogicalID, wantLogical)
		}
		shards[s] = localShards[s].Clone()
	}

	router, err := moe.NewGroupedTopKRouter(moe.MoEConfig{
		NumRoutedExperts: cfg.NumLogicalExperts,
		TopK:             cfg.TopK,
		HiddenDim:        cfg.HiddenDim,
	})
	if err != nil {
		return nil, err
	}

	p2l := make([]int32, len(placement))
	copy(p2l, placement)

	return &RankWorker{
		cfg:               cfg,
		rank:              rank,
		exchange:          exchange,
		router:            router,
		slotsPerRank:      slotsPerRank,
		physicalToLogical: p2l,
		logicalToPhysical: l2p,
		localShards:       shards,
	}, nil
}

// Rank returns this worker's rank index.
func (w *RankWorker) Rank() int { return w.rank }

// Config returns the worker's configuration.
func (w *RankWorker) Config() Config { return w.cfg }

// LocalShardCount returns the number of physical expert shards stored on this rank.
func (w *RankWorker) LocalShardCount() int {
	w.mu.RLock()
	defer w.mu.RUnlock()
	return len(w.localShards)
}

// LocalExpertIDs returns the logical expert IDs currently stored in this rank's
// local physical slots.
func (w *RankWorker) LocalExpertIDs() []int32 {
	w.mu.RLock()
	defer w.mu.RUnlock()
	out := make([]int32, len(w.localShards))
	for i, s := range w.localShards {
		out[i] = int32(s.LogicalID)
	}
	return out
}

// PhysicalToLogical returns a copy of the current global placement table.
func (w *RankWorker) PhysicalToLogical() []int32 {
	w.mu.RLock()
	defer w.mu.RUnlock()
	return append([]int32(nil), w.physicalToLogical...)
}

// LogicalToPhysical returns a deep copy of the current logical-to-physical map.
func (w *RankWorker) LogicalToPhysical() [][]int32 {
	w.mu.RLock()
	defer w.mu.RUnlock()
	return cloneLogicalToPhysical(w.logicalToPhysical)
}

// SetBiases updates the per-expert load-balancing routing biases.
func (w *RankWorker) SetBiases(biases []float32) error {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.router.SetBiases(biases)
}

// Biases returns a copy of the per-expert routing biases.
func (w *RankWorker) Biases() []float32 {
	w.mu.RLock()
	defer w.mu.RUnlock()
	return w.router.Biases()
}

// ForwardStep routes localTokens, exchanges dispatched activations across all
// ranks (deduplicating tokens sent to the same destination rank when
// DedupByRank is enabled), evaluates this rank's local expert shards, sums
// same-token weighted outputs on the remote rank before combine, and returns
// the reconstructed outputs and step metrics.
func (w *RankWorker) ForwardStep(
	ctx context.Context,
	localTokens [][]float32,
	localRouterLogits [][]float32,
) ([][]float32, StepStats, error) {
	if len(localTokens) != len(localRouterLogits) {
		return nil, StepStats{}, fmt.Errorf("ep: rank %d len(localTokens) %d != len(localRouterLogits) %d", w.rank, len(localTokens), len(localRouterLogits))
	}
	for t, tok := range localTokens {
		if len(tok) != w.cfg.HiddenDim {
			return nil, StepStats{}, fmt.Errorf("ep: rank %d token %d len %d != HiddenDim %d", w.rank, t, len(tok), w.cfg.HiddenDim)
		}
	}
	for t, row := range localRouterLogits {
		if len(row) != w.cfg.NumLogicalExperts {
			return nil, StepStats{}, fmt.Errorf("ep: rank %d logits[%d] len %d != NumLogicalExperts %d", w.rank, t, len(row), w.cfg.NumLogicalExperts)
		}
	}

	w.mu.RLock()
	defer w.mu.RUnlock()

	numPhysical := len(w.physicalToLogical)
	routes, dropped, rerouted, localOverflow, err := routeLocalBatch(
		w.cfg, w.rank, w.router, w.logicalToPhysical, numPhysical, localRouterLogits,
	)
	if err != nil {
		return nil, StepStats{}, err
	}

	stats := StepStats{
		DroppedRoutes:  dropped,
		ReroutedRoutes: rerouted,
	}

	outboundDispatch, dispatchActualRemote, dispatchNaiveRemote := encodeDispatchAll(
		w.cfg, w.rank, w.slotsPerRank, localTokens, routes, localOverflow,
	)

	inboundDispatch, err := w.exchange.AllToAll(ctx, w.rank, outboundDispatch)
	if err != nil {
		return nil, stats, fmt.Errorf("ep: rank %d dispatch all-to-all: %w", w.rank, err)
	}

	for src, pkt := range inboundDispatch {
		if len(pkt) < dispatchHeaderBytes {
			return nil, stats, fmt.Errorf("ep: rank %d dispatch packet from rank %d truncated (%d bytes)", w.rank, src, len(pkt))
		}
		if pkt[0]&flagOverflow != 0 {
			return nil, stats, fmt.Errorf("ep: rank %d observed capacity overflow from rank %d: %w", w.rank, src, ErrCapacityExceeded)
		}
	}

	type combineEntry struct {
		tokenIdx uint32
		vec      []float32
	}
	combinePerSrc := make([][]combineEntry, w.cfg.WorldSize)
	incomingRoutesPerSrc := make([]int, w.cfg.WorldSize)
	myExecutedRoutes := 0

	for src, pkt := range inboundDispatch {
		entries, routeCount, err := decodeDispatchPacket(pkt, w.cfg.HiddenDim)
		if err != nil {
			return nil, stats, fmt.Errorf("ep: rank %d decode dispatch from rank %d: %w", w.rank, src, err)
		}
		incomingRoutesPerSrc[src] = routeCount
		myExecutedRoutes += routeCount

		list := make([]combineEntry, 0, len(entries))
		for _, ent := range entries {
			acc := make([]float32, w.cfg.HiddenDim)
			for _, ref := range ent.routes {
				if int(ref.localSlot) >= len(w.localShards) {
					return nil, stats, fmt.Errorf("ep: rank %d invalid local slot %d from rank %d", w.rank, ref.localSlot, src)
				}
				y, err := w.localShards[ref.localSlot].Eval(ent.hidden)
				if err != nil {
					return nil, stats, fmt.Errorf("ep: rank %d eval slot %d: %w", w.rank, ref.localSlot, err)
				}
				for d := 0; d < w.cfg.HiddenDim; d++ {
					acc[d] += ref.weight * y[d]
				}
			}
			list = append(list, combineEntry{tokenIdx: ent.tokenIdx, vec: acc})
		}
		combinePerSrc[src] = list
	}

	outboundCombine := make([][]byte, w.cfg.WorldSize)
	combineActualRemote := 0
	combineNaiveRemote := 0
	itemBytes := 4 + 4*w.cfg.HiddenDim
	for dst := 0; dst < w.cfg.WorldSize; dst++ {
		items := combinePerSrc[dst]
		pkt := make([]byte, combineHeaderBytes+len(items)*itemBytes)
		binary.LittleEndian.PutUint32(pkt[0:4], uint32(myExecutedRoutes))
		binary.LittleEndian.PutUint32(pkt[4:8], uint32(len(items)))
		off := combineHeaderBytes
		for _, it := range items {
			binary.LittleEndian.PutUint32(pkt[off:off+4], it.tokenIdx)
			off += 4
			for d := 0; d < w.cfg.HiddenDim; d++ {
				binary.LittleEndian.PutUint32(pkt[off:off+4], math.Float32bits(it.vec[d]))
				off += 4
			}
		}
		outboundCombine[dst] = pkt
		if dst != w.rank {
			combineActualRemote += len(pkt)
			combineNaiveRemote += combineHeaderBytes + incomingRoutesPerSrc[dst]*itemBytes
		}
	}

	inboundCombine, err := w.exchange.AllToAll(ctx, w.rank, outboundCombine)
	if err != nil {
		return nil, stats, fmt.Errorf("ep: rank %d combine all-to-all: %w", w.rank, err)
	}

	out := make([][]float32, len(localTokens))
	for t := range out {
		out[t] = make([]float32, w.cfg.HiddenDim)
	}
	perRank := make([]int, w.cfg.WorldSize)
	for src, pkt := range inboundCombine {
		if len(pkt) < combineHeaderBytes {
			return nil, stats, fmt.Errorf("ep: rank %d combine packet from rank %d truncated (%d bytes)", w.rank, src, len(pkt))
		}
		execCount := int(binary.LittleEndian.Uint32(pkt[0:4]))
		itemCount := int(binary.LittleEndian.Uint32(pkt[4:8]))
		perRank[src] = execCount
		if len(pkt) != combineHeaderBytes+itemCount*itemBytes {
			return nil, stats, fmt.Errorf("ep: rank %d combine packet from rank %d len %d != expected %d", w.rank, src, len(pkt), combineHeaderBytes+itemCount*itemBytes)
		}
		off := combineHeaderBytes
		for i := 0; i < itemCount; i++ {
			tokIdx := int(binary.LittleEndian.Uint32(pkt[off : off+4]))
			off += 4
			if tokIdx < 0 || tokIdx >= len(out) {
				return nil, stats, fmt.Errorf("ep: rank %d combine token index %d out of range [0, %d)", w.rank, tokIdx, len(out))
			}
			for d := 0; d < w.cfg.HiddenDim; d++ {
				v := math.Float32frombits(binary.LittleEndian.Uint32(pkt[off : off+4]))
				off += 4
				out[tokIdx][d] += v
			}
		}
	}

	stats.WireBytesSent = dispatchActualRemote + combineActualRemote
	stats.NaiveWireBytes = dispatchNaiveRemote + combineNaiveRemote
	if stats.NaiveWireBytes > 0 {
		stats.DedupSavingsRatio = 1.0 - float64(stats.WireBytesSent)/float64(stats.NaiveWireBytes)
	}
	stats.PerRankTokens = perRank
	stats.MaxLoadSkew = computeMaxLoadSkew(perRank)
	return out, stats, nil
}

type slotWeight struct {
	localSlot uint32
	weight    float32
}

type dispatchEntry struct {
	tokenIdx uint32
	hidden   []float32
	routes   []slotWeight
}

func encodeDispatchAll(
	cfg Config,
	rank int,
	slotsPerRank int,
	localTokens [][]float32,
	routes []routedChoice,
	overflow bool,
) (outbound [][]byte, actualRemoteBytes, naiveRemoteBytes int) {
	outbound = make([][]byte, cfg.WorldSize)
	if overflow {
		for dst := 0; dst < cfg.WorldSize; dst++ {
			pkt := make([]byte, dispatchHeaderBytes)
			pkt[0] = flagOverflow
			outbound[dst] = pkt
		}
		return outbound, 0, 0
	}

	perDst := make([][]routedChoice, cfg.WorldSize)
	for _, rc := range routes {
		dst := rc.physicalSlot / slotsPerRank
		perDst[dst] = append(perDst[dst], rc)
	}

	// Single-route entry wire size: [tokenIdx:4][numRoutes:2][hidden:4H][localSlot:4][weight:4].
	singleRouteBytes := 6 + 4*cfg.HiddenDim + 8

	for dst := 0; dst < cfg.WorldSize; dst++ {
		dstRoutes := perDst[dst]
		var entries []dispatchEntry
		if cfg.DedupByRank {
			idxByToken := make(map[int]int, len(dstRoutes))
			for _, rc := range dstRoutes {
				sw := slotWeight{
					localSlot: uint32(rc.physicalSlot % slotsPerRank),
					weight:    rc.weight,
				}
				if pos, ok := idxByToken[rc.tokenIdx]; ok {
					entries[pos].routes = append(entries[pos].routes, sw)
				} else {
					idxByToken[rc.tokenIdx] = len(entries)
					entries = append(entries, dispatchEntry{
						tokenIdx: uint32(rc.tokenIdx),
						hidden:   localTokens[rc.tokenIdx],
						routes:   []slotWeight{sw},
					})
				}
			}
		} else {
			entries = make([]dispatchEntry, len(dstRoutes))
			for i, rc := range dstRoutes {
				entries[i] = dispatchEntry{
					tokenIdx: uint32(rc.tokenIdx),
					hidden:   localTokens[rc.tokenIdx],
					routes: []slotWeight{{
						localSlot: uint32(rc.physicalSlot % slotsPerRank),
						weight:    rc.weight,
					}},
				}
			}
		}

		totalBytes := dispatchHeaderBytes
		for _, ent := range entries {
			totalBytes += 6 + 4*cfg.HiddenDim + 8*len(ent.routes)
		}
		pkt := make([]byte, totalBytes)
		if cfg.DedupByRank {
			pkt[0] = flagDedup
		}
		binary.LittleEndian.PutUint32(pkt[1:5], uint32(len(entries)))
		off := dispatchHeaderBytes
		for _, ent := range entries {
			binary.LittleEndian.PutUint32(pkt[off:off+4], ent.tokenIdx)
			binary.LittleEndian.PutUint16(pkt[off+4:off+6], uint16(len(ent.routes)))
			off += 6
			for d := 0; d < cfg.HiddenDim; d++ {
				binary.LittleEndian.PutUint32(pkt[off:off+4], math.Float32bits(ent.hidden[d]))
				off += 4
			}
			for _, sw := range ent.routes {
				binary.LittleEndian.PutUint32(pkt[off:off+4], sw.localSlot)
				binary.LittleEndian.PutUint32(pkt[off+4:off+8], math.Float32bits(sw.weight))
				off += 8
			}
		}
		outbound[dst] = pkt
		if dst != rank {
			actualRemoteBytes += len(pkt)
			naiveRemoteBytes += dispatchHeaderBytes + len(dstRoutes)*singleRouteBytes
		}
	}
	return outbound, actualRemoteBytes, naiveRemoteBytes
}

func decodeDispatchPacket(pkt []byte, hiddenDim int) ([]dispatchEntry, int, error) {
	if len(pkt) < dispatchHeaderBytes {
		return nil, 0, fmt.Errorf("dispatch packet too short (%d bytes)", len(pkt))
	}
	entryCount := int(binary.LittleEndian.Uint32(pkt[1:5]))
	off := dispatchHeaderBytes
	entries := make([]dispatchEntry, 0, entryCount)
	totalRoutes := 0
	for i := 0; i < entryCount; i++ {
		if off+6+4*hiddenDim > len(pkt) {
			return nil, 0, fmt.Errorf("dispatch entry %d header truncated", i)
		}
		tokIdx := binary.LittleEndian.Uint32(pkt[off : off+4])
		numRoutes := int(binary.LittleEndian.Uint16(pkt[off+4 : off+6]))
		off += 6
		if numRoutes < 1 {
			return nil, 0, fmt.Errorf("dispatch entry %d has 0 routes", i)
		}
		hidden := make([]float32, hiddenDim)
		for d := 0; d < hiddenDim; d++ {
			hidden[d] = math.Float32frombits(binary.LittleEndian.Uint32(pkt[off : off+4]))
			off += 4
		}
		if off+8*numRoutes > len(pkt) {
			return nil, 0, fmt.Errorf("dispatch entry %d routes truncated", i)
		}
		routes := make([]slotWeight, numRoutes)
		for r := 0; r < numRoutes; r++ {
			routes[r] = slotWeight{
				localSlot: binary.LittleEndian.Uint32(pkt[off : off+4]),
				weight:    math.Float32frombits(binary.LittleEndian.Uint32(pkt[off+4 : off+8])),
			}
			off += 8
		}
		totalRoutes += numRoutes
		entries = append(entries, dispatchEntry{
			tokenIdx: tokIdx,
			hidden:   hidden,
			routes:   routes,
		})
	}
	if off != len(pkt) {
		return nil, 0, fmt.Errorf("dispatch packet has %d trailing bytes", len(pkt)-off)
	}
	return entries, totalRoutes, nil
}

func cloneLogicalToPhysical(src [][]int32) [][]int32 {
	out := make([][]int32, len(src))
	for i := range src {
		out[i] = append([]int32(nil), src[i]...)
	}
	return out
}
