package cudamega

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"strings"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nccl"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudaerrors"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/nccldev"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

const (
	iketTrainGINGradSyncID   uint16 = 180
	iketServeGINExpertSyncID uint16 = 280

	maxGINWindowSlots = 16
	ginWindowBytes    = 4096
)

// ginDeviceHeader includes [nccldev.TableSource] (defining struct nccldevTable
// and struct nccldevGinDesc) and defines single-GPU loopback test-double
// helpers (ginLoopbackPutSignal, ginLoopbackWaitSignal, ginLoopbackFlush).
// These helpers operate on local device windows via nccldevLocal /
// nccldevWindowSize and do not invoke NCCL network RMA.
const ginDeviceHeader = `typedef void* ncclWindow_t;
` + nccldev.TableSource + `
__device__ __forceinline__ void ginLoopbackPutSignal(
    const nccldevTable* t,
    const nccldevGinDesc* d,
    int data_win,
    int sig_win,
    unsigned int offset_bytes,
    unsigned int payload,
    unsigned int sig_idx,
    unsigned long long sig_inc
) {
    if (t == nullptr || t->magic != 0x5744434eu || d == nullptr || d->magic != 0x47494e44u) {
        return;
    }
    if (sig_idx < d->signal0 || sig_idx >= d->signal0 + d->signalCount) {
        return;
    }
    if (data_win >= 0 && (unsigned int)data_win < t->nwindows) {
        void* data_base = nccldevLocal(t, data_win);
        unsigned long long data_size = nccldevWindowSize(t, data_win);
        if (data_base != nullptr && offset_bytes + sizeof(unsigned int) <= data_size) {
            unsigned int* dst = (unsigned int*)((unsigned char*)data_base + offset_bytes);
            *dst = payload;
        }
    }
    __threadfence_system();
    if (sig_win >= 0 && (unsigned int)sig_win < t->nwindows) {
        void* sig_base = nccldevLocal(t, sig_win);
        unsigned long long sig_size = nccldevWindowSize(t, sig_win);
        unsigned int rel_sig = sig_idx - d->signal0;
        if (sig_base != nullptr && (rel_sig + 1u) * sizeof(unsigned long long) <= sig_size) {
            unsigned long long* sig_ptr = (unsigned long long*)sig_base + rel_sig;
            atomicAdd(sig_ptr, sig_inc);
        }
    }
}

__device__ __forceinline__ bool ginLoopbackWaitSignal(
    const nccldevTable* t,
    const nccldevGinDesc* d,
    int sig_win,
    unsigned int sig_idx,
    unsigned long long target_val
) {
    if (t == nullptr || t->magic != 0x5744434eu || d == nullptr || d->magic != 0x47494e44u) {
        return false;
    }
    if (sig_idx < d->signal0 || sig_idx >= d->signal0 + d->signalCount) {
        return false;
    }
    if (sig_win < 0 || (unsigned int)sig_win >= t->nwindows) {
        return false;
    }
    void* sig_base = nccldevLocal(t, sig_win);
    unsigned long long sig_size = nccldevWindowSize(t, sig_win);
    unsigned int rel_sig = sig_idx - d->signal0;
    if (sig_base == nullptr || (rel_sig + 1u) * sizeof(unsigned long long) > sig_size) {
        return false;
    }
    const volatile unsigned long long* sig_ptr = (const volatile unsigned long long*)sig_base + rel_sig;
    unsigned int spins = 0u;
    while (*sig_ptr < target_val) {
        if (++spins > 1000000u) {
            return false;
        }
        asm volatile("nanosleep.u32 32;");
    }
    return true;
}

__device__ __forceinline__ void ginLoopbackFlush() {
    __threadfence_system();
}
`

// A GINBackend selects how the GIN phases of [PartitionedProgram.GINKernelSource]
// move data.
type GINBackend int

const (
	// BackendLoopback, the default, emits single-GPU test-double helpers
	// (ginLoopbackPutSignal, ginLoopbackWaitSignal, ginLoopbackFlush) that
	// store into local device windows and never invoke NCCL. Its source
	// compiles with NVRTC alone and runs under [LaunchPartitionedProgramGIN].
	BackendLoopback GINBackend = iota
	// BackendNCCLGin emits calls to the NCCL 2.31 device API
	// (ncclGin_C_init, ncclGinPut with a signal to the peer rank's window,
	// ncclGinReadSignal, ncclGinWaitSignal, ncclGinFlush) through
	// [nccldev.HeaderName]. Its source must be built with
	// [nccldev.Toolchain.CompileAndLink] and launched with
	// [LaunchPartitionedProgramNCCLGin] on a communicator with an active
	// GIN backend.
	BackendNCCLGin
)

func (b GINBackend) String() string {
	switch b {
	case BackendLoopback:
		return "loopback"
	case BackendNCCLGin:
		return "nccl-gin"
	}
	return fmt.Sprintf("GINBackend(%d)", int(b))
}

// GINCollectiveSpec configures in-kernel NCCL 2.31 GIN RMA synchronization
// phases inside a [PartitionedProgram].
//
// Under [BackendNCCLGin], the train phase waits on signal Desc.Signal0 and
// the serve phase on Desc.Signal0+1, so SignalCount must be at least 2, and
// SignalWindowSlot is unused: NCCL owns GIN signals.
type GINCollectiveSpec struct {
	Desc             nccldev.GinDescriptor
	NRanks           uint32
	PeerRank         uint32
	DataWindowSlot   uint32
	SignalWindowSlot uint32
	Backend          GINBackend
}

// Validate checks that s has a valid [nccldev.GinDescriptor], a valid peer
// rank within the communicator/signal bounds, and distinct data and signal
// window slots within the table capacity.
func (s GINCollectiveSpec) Validate() error {
	if _, err := s.Desc.Bytes(); err != nil {
		return fmt.Errorf("cudamega: invalid GIN descriptor: %w", err)
	}
	if s.Desc.SignalCount <= 0 {
		return errors.New("cudamega: GIN descriptor SignalCount must be > 0")
	}
	if s.NRanks > 0 {
		if s.PeerRank >= s.NRanks {
			return fmt.Errorf("cudamega: GIN PeerRank %d out of range [0, %d)", s.PeerRank, s.NRanks)
		}
	} else if int(s.PeerRank) >= s.Desc.SignalCount {
		return fmt.Errorf("cudamega: GIN PeerRank %d out of range [0, %d)", s.PeerRank, s.Desc.SignalCount)
	}
	if s.DataWindowSlot >= maxGINWindowSlots {
		return fmt.Errorf("cudamega: GIN DataWindowSlot %d out of range [0, %d)", s.DataWindowSlot, maxGINWindowSlots)
	}
	if s.SignalWindowSlot >= maxGINWindowSlots {
		return fmt.Errorf("cudamega: GIN SignalWindowSlot %d out of range [0, %d)", s.SignalWindowSlot, maxGINWindowSlots)
	}
	if s.DataWindowSlot == s.SignalWindowSlot {
		return fmt.Errorf("cudamega: GIN DataWindowSlot and SignalWindowSlot must differ (both %d)", s.DataWindowSlot)
	}
	switch s.Backend {
	case BackendLoopback:
	case BackendNCCLGin:
		if s.NRanks < 2 {
			return fmt.Errorf("cudamega: GIN backend %v needs NRanks >= 2, have %d", s.Backend, s.NRanks)
		}
		if s.Desc.SignalCount < 2 {
			return fmt.Errorf("cudamega: GIN backend %v needs SignalCount >= 2, have %d", s.Backend, s.Desc.SignalCount)
		}
	default:
		return fmt.Errorf("cudamega: unknown GIN backend %v", s.Backend)
	}
	return nil
}

// GINPhaseEventNames returns the deterministic 16-bit [cudaprofile] event ID
// name table for p augmented with the in-kernel GIN collective synchronization
// phases ("train_GINGradSync" at ID 180 and "serve_GINExpertSync" at ID 280).
func (p *PartitionedProgram) GINPhaseEventNames(spec GINCollectiveSpec) (map[uint16]string, error) {
	names, err := p.PhaseEventNames()
	if err != nil {
		return nil, err
	}
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	names[iketTrainGINGradSyncID] = "train_GINGradSync"
	names[iketServeGINExpertSyncID] = "serve_GINExpertSync"
	return names, nil
}

// GINIKETDAG constructs and validates the compile-time region dependency graph
// ([iket.DAG]) for p augmented with in-kernel GIN RMA synchronization
// regions ("train_GINGradSync" and "serve_GINExpertSync") and their put/wait
// and flush dependency edges.
func (p *PartitionedProgram) GINIKETDAG(spec GINCollectiveSpec) (*iket.DAG, error) {
	dag, err := p.IKETDAG()
	if err != nil {
		return nil, err
	}
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	for _, reg := range []string{"train_GINGradSync", "serve_GINExpertSync"} {
		if !slices.Contains(dag.Regions, reg) {
			dag.Regions = append(dag.Regions, reg)
		}
	}
	firstTrain := formatIKETPhaseName("train_", p.TrainPhases[0].Name)
	lastTrain := formatIKETPhaseName("train_", p.TrainPhases[len(p.TrainPhases)-1].Name)
	if err := dag.AddEdge(firstTrain, "train_GINGradSync", "grad_gin", "gin_put_wait"); err != nil {
		return nil, err
	}
	if err := dag.AddEdge("train_GINGradSync", lastTrain, "grad_gin", "gin_flush"); err != nil {
		return nil, err
	}

	firstServe := formatIKETPhaseName("serve_", p.ServePhases[0].Name)
	lastServe := formatIKETPhaseName("serve_", p.ServePhases[len(p.ServePhases)-1].Name)
	if err := dag.AddEdge(firstServe, "serve_GINExpertSync", "expert_gin", "gin_put_wait"); err != nil {
		return nil, err
	}
	if err := dag.AddEdge("serve_GINExpertSync", lastServe, "expert_gin", "gin_flush"); err != nil {
		return nil, err
	}

	if err := dag.Validate(); err != nil {
		return nil, err
	}
	return dag, nil
}

// SimulateGINIKETTrace synthesizes a deterministic [iket.Trace] for
// p across the CTAs assigned by p.Split, including timed range events for the
// in-kernel GIN collective stages ("train_GINGradSync" and "serve_GINExpertSync").
func (p *PartitionedProgram) SimulateGINIKETTrace(spec GINCollectiveSpec) (*iket.Trace, error) {
	if err := p.validate(); err != nil {
		return nil, err
	}
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	names, err := p.GINPhaseEventNames(spec)
	if err != nil {
		return nil, err
	}

	totalCTAs := p.Split.TotalCTAs()
	blocksPerSM := p.Split.BlocksPerSM
	var trainCTAs, serveCTAs, simCTAs []uint32
	for cta := uint32(0); cta < totalCTAs; cta++ {
		switch p.Split.RoleForCTA(cta) {
		case RoleTrain:
			trainCTAs = append(trainCTAs, cta)
		case RoleServe:
			serveCTAs = append(serveCTAs, cta)
		case RoleSim:
			simCTAs = append(simCTAs, cta)
		}
	}

	var events []cudaprofile.Event
	ctaFreeNs := make([]uint64, totalCTAs)
	lastTrainEndNs := make([]uint64, p.TrainSteps)

	type stepTagKey struct {
		block int
		start uint64
		name  string
	}
	stepTags := make(map[stepTagKey]int64)
	lastTrainName := formatIKETPhaseName("train_", p.TrainPhases[len(p.TrainPhases)-1].Name)
	lastServeName := formatIKETPhaseName("serve_", p.ServePhases[len(p.ServePhases)-1].Name)

	simRole := func(roleCTAs []uint32, phases []PhaseSpec, steps uint32, baseID, ginSyncID, doneID uint16, initialNs uint64, isTrain, isServe bool) {
		stepStartNs := initialNs
		for _, cta := range roleCTAs {
			ctaFreeNs[cta] = stepStartNs
		}
		phaseEndNs := make([]uint64, len(phases))

		for s := uint32(0); s < steps; s++ {
			for i := range phaseEndNs {
				phaseEndNs[i] = stepStartNs
			}
			var maxStepEndNs uint64 = stepStartNs
			var ginEndNs uint64
			for phIdx, ph := range phases {
				depReadyNs := stepStartNs
				for _, dep := range ph.Deps {
					if ready := phaseEndNs[dep] + 10; ready > depReadyNs {
						depReadyNs = ready
					}
				}
				if phIdx == len(phases)-1 && ginSyncID != 0 && ginEndNs+10 > depReadyNs {
					depReadyNs = ginEndNs + 10
				}
				if isServe && phIdx == len(phases)-1 && int(s) < len(lastTrainEndNs) {
					if ready := lastTrainEndNs[s] + 10; ready > depReadyNs {
						depReadyNs = ready
					}
				}
				var pEnd uint64 = depReadyNs
				for t := uint32(0); t < ph.NumTasks; t++ {
					cta := roleCTAs[int(t)%len(roleCTAs)]
					startNs := max(depReadyNs, ctaFreeNs[cta])
					durNs := uint64(100) + uint64(phIdx)*20 + uint64(t%4)*5
					endNs := startNs + durNs
					events = append(events, cudaprofile.Event{
						Start: startNs,
						End:   endNs,
						SM:    cta / blocksPerSM,
						Block: cta,
						Warp:  0,
						ID:    baseID + uint16(phIdx),
					})
					if phIdx == len(phases)-1 && t == 0 {
						if isTrain {
							stepTags[stepTagKey{block: int(cta), start: startNs, name: lastTrainName}] = int64(s)
						} else if isServe {
							stepTags[stepTagKey{block: int(cta), start: startNs, name: lastServeName}] = int64(s)
						}
					}
					ctaFreeNs[cta] = endNs + 5
					if endNs > pEnd {
						pEnd = endNs
					}
				}

				if phIdx == 0 && ginSyncID != 0 {
					ginReadyNs := pEnd + 10
					ginEndNs = ginReadyNs
					ginTasks := ph.NumTasks
					lastTasks := phases[len(phases)-1].NumTasks
					if int(ph.NumTasks) > len(roleCTAs) && lastTasks < ginTasks {
						ginTasks = lastTasks
					}
					for t := uint32(0); t < ginTasks; t++ {
						cta := roleCTAs[int(t)%len(roleCTAs)]
						gStart := max(ginReadyNs, ctaFreeNs[cta])
						gDur := uint64(60) + uint64(t%4)*5
						gEnd := gStart + gDur
						events = append(events, cudaprofile.Event{
							Start: gStart,
							End:   gEnd,
							SM:    cta / blocksPerSM,
							Block: cta,
							Warp:  0,
							ID:    ginSyncID,
						})
						ctaFreeNs[cta] = gEnd + 5
						if gEnd > ginEndNs {
							ginEndNs = gEnd
						}
					}
					pEnd = ginEndNs
				}

				phaseEndNs[phIdx] = pEnd
				if isTrain && phIdx == len(phases)-1 {
					lastTrainEndNs[s] = pEnd
				}
				if pEnd > maxStepEndNs {
					maxStepEndNs = pEnd
				}
			}
			markCTA := roleCTAs[int(s)%len(roleCTAs)]
			markNs := max(maxStepEndNs+10, ctaFreeNs[markCTA])
			events = append(events, cudaprofile.Event{
				Start: markNs,
				End:   markNs,
				SM:    markCTA / blocksPerSM,
				Block: markCTA,
				Warp:  0,
				ID:    doneID,
			})
			ctaFreeNs[markCTA] = markNs + 5
			stepStartNs = markNs + 20
			for _, cta := range roleCTAs {
				if ctaFreeNs[cta] < stepStartNs {
					ctaFreeNs[cta] = stepStartNs
				}
			}
		}
	}

	simRole(trainCTAs, p.TrainPhases, p.TrainSteps, iketTrainPhaseBaseID, iketTrainGINGradSyncID, iketTrainStepDoneID, 1000, true, false)
	simRole(serveCTAs, p.ServePhases, p.ServeTokens, iketServePhaseBaseID, iketServeGINExpertSyncID, iketServeTokenDoneID, 1050, false, true)
	simRole(simCTAs, p.SimPhases, p.SimFrames, iketSimPhaseBaseID, 0, iketSimFrameDoneID, 1100, false, false)

	slices.SortFunc(events, func(a, b cudaprofile.Event) int {
		if a.SM != b.SM {
			return cmp.Compare(a.SM, b.SM)
		}
		if a.Start != b.Start {
			return cmp.Compare(a.Start, b.Start)
		}
		if a.Block != b.Block {
			return cmp.Compare(a.Block, b.Block)
		}
		if a.Warp != b.Warp {
			return cmp.Compare(a.Warp, b.Warp)
		}
		if a.ID != b.ID {
			return cmp.Compare(a.ID, b.ID)
		}
		return cmp.Compare(a.End, b.End)
	})

	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{
			Rings:    int(p.Split.TotalSMs()),
			Capacity: len(events),
		},
		Events: events,
	}

	grid := [3]int{int(totalCTAs), 1, 1}
	block := [3]int{int(p.Split.ThreadsPerCTA), 1, 1}
	it, err := iket.FromSpanTrace(tr, "cudamega_partitioned_tri_worker_gin", grid, block, names)
	if err != nil {
		return nil, err
	}
	for i, r := range it.Launches[0].Ranges {
		loc := it.LocationTable[r.LocIdx]
		name := it.StringTable[r.RangeNameIdx]
		if step, ok := stepTags[stepTagKey{block: loc.BlockX, start: r.StartTs, name: name}]; ok {
			if err := it.SetRangePayload(0, i, iket.PayloadUint64, step); err != nil {
				return nil, err
			}
		}
	}
	return it, nil
}

// Kernel-parameter tails and per-phase GIN calls of the two backends. The
// calls are spliced into the traced worker after the first phase of the
// train and serve roles.
const (
	ginLoopbackParams    = ""
	ginLoopbackTrainCall = `                if (threadIdx.x == 0u && win_table_bytes != nullptr && gin_desc_bytes != nullptr) {
                    const nccldevTable* wtab = (const nccldevTable*)win_table_bytes;
                    const nccldevGinDesc* gdesc = (const nccldevGinDesc*)gin_desc_bytes;
                    unsigned int sig0 = gdesc->signal0;
                    ginLoopbackPutSignal(wtab, gdesc, GIN_DATA_SLOT, GIN_SIGNAL_SLOT, (step & 63u) * 4u, step + 1u + GIN_PEER_RANK, sig0, 1ull);
                    ginLoopbackWaitSignal(wtab, gdesc, GIN_SIGNAL_SLOT, sig0, 1ull);
                    ginLoopbackFlush();
                }
`
	ginLoopbackServeCall = `                if (threadIdx.x == 0u && win_table_bytes != nullptr && gin_desc_bytes != nullptr) {
                    const nccldevTable* wtab = (const nccldevTable*)win_table_bytes;
                    const nccldevGinDesc* gdesc = (const nccldevGinDesc*)gin_desc_bytes;
                    unsigned int sig1 = gdesc->signal0 + (gdesc->signalCount > 1u ? 1u : 0u);
                    ginLoopbackPutSignal(wtab, gdesc, GIN_DATA_SLOT, GIN_SIGNAL_SLOT, 256u + (tok_step & 63u) * 4u, tok_step + 1u + GIN_PEER_RANK, sig1, 1ull);
                    ginLoopbackWaitSignal(wtab, gdesc, GIN_SIGNAL_SLOT, sig1, 1ull);
                    ginLoopbackFlush();
                }
`

	ginNCCLParams = `,
    const ncclDevComm* __restrict__ gin_comm,
    unsigned int gin_put_enable`
	// Only the first task of a step's first phase exchanges with the peer,
	// so each rank puts exactly once per step and per signal, and the
	// peer's cumulative signal reaches step+1 at step.
	ginNCCLTrainCall = `                if (threadIdx.x == 0u && local_task == 0u && win_table_bytes != nullptr && gin_desc_bytes != nullptr && gin_comm != nullptr) {
                    const nccldevTable* wtab = (const nccldevTable*)win_table_bytes;
                    const nccldevGinDesc* gdesc = (const nccldevGinDesc*)gin_desc_bytes;
                    unsigned int sig0 = gdesc->signal0;
                    unsigned int payload = GIN_TRAIN_TAG | (((unsigned int)wtab->rank & 0xffu) << 16) | ((step + 1u) & 0xffffu);
                    if (!ginNCCLPutWaitFlush(gin_comm, wtab, gdesc, GIN_DATA_SLOT, GIN_PEER_RANK, sig0, (step & 63u) * 4u, payload, (unsigned long long)step + 1ull, gin_put_enable)) {
                        atomicAdd(counters + GIN_TIMEOUT_COUNTER, 1u);
                    }
                }
`
	ginNCCLServeCall = `                if (threadIdx.x == 0u && local_task == 0u && win_table_bytes != nullptr && gin_desc_bytes != nullptr && gin_comm != nullptr) {
                    const nccldevTable* wtab = (const nccldevTable*)win_table_bytes;
                    const nccldevGinDesc* gdesc = (const nccldevGinDesc*)gin_desc_bytes;
                    unsigned int sig1 = gdesc->signal0 + 1u;
                    unsigned int payload = GIN_SERVE_TAG | (((unsigned int)wtab->rank & 0xffu) << 16) | ((tok_step + 1u) & 0xffffu);
                    if (!ginNCCLPutWaitFlush(gin_comm, wtab, gdesc, GIN_DATA_SLOT, GIN_PEER_RANK, sig1, 256u + (tok_step & 63u) * 4u, payload, (unsigned long long)tok_step + 1ull, gin_put_enable)) {
                        atomicAdd(counters + GIN_TIMEOUT_COUNTER, 1u);
                    }
                }
`
)

// Layout of the [BackendNCCLGin] data window: a 512-byte receive area
// (64 train words, then 64 serve words) written by the peer, and at
// ginStageOffset the staging words a rank puts from.
const (
	ginTrainTag       = 0x47000000 // "G": train payload tag
	ginServeTag       = 0x53000000 // "S": serve payload tag
	ginStageOffset    = 2048
	ginReceiveWords   = 128
	ginTimeoutCounter = 13 // index in the worker's counters array; 8 is the yield word
)

// ginNCCLDeviceHeader includes [nccldev.HeaderName] (the NCCL device API
// and [nccldev.TableSource]) and defines ginNCCLPutWaitFlush, which stages
// payload in the local data window, puts it into the same offset of the
// peer's window with a signal increment, polls the local signal with a
// bound, and calls ncclGinWaitSignal once the signal has arrived and
// ncclGinFlush. It reports whether the signal arrived; it never blocks
// without bound.
var ginNCCLDeviceHeader = `#include "` + nccldev.HeaderName + `"
` + fmt.Sprintf(`constexpr unsigned int GIN_TRAIN_TAG = %#xu;
constexpr unsigned int GIN_SERVE_TAG = %#xu;
constexpr unsigned int GIN_STAGE_OFFSET = %du;
constexpr unsigned int GIN_TIMEOUT_COUNTER = %du;
constexpr unsigned int GIN_BACKEND_MASK = %#xu;
`, ginTrainTag, ginServeTag, ginStageOffset, ginTimeoutCounter, nccldev.GinBackendMaskAll) + `constexpr unsigned int GIN_WAIT_SPINS = 1u << 20;

__device__ __forceinline__ bool ginNCCLPutWaitFlush(
    const ncclDevComm* comm,
    const nccldevTable* t,
    const nccldevGinDesc* d,
    int data_win,
    unsigned int peer,
    unsigned int sig_idx,
    unsigned int offset_bytes,
    unsigned int payload,
    unsigned long long target,
    unsigned int do_put
) {
    if (t == nullptr || t->magic != 0x5744434eu || d == nullptr || d->magic != 0x47494e44u) {
        return false;
    }
    if (sig_idx < d->signal0 || sig_idx >= d->signal0 + d->signalCount) {
        return false;
    }
    if (data_win < 0 || (unsigned int)data_win >= t->nwindows || peer >= (unsigned int)t->nranks) {
        return false;
    }
    if (offset_bytes + sizeof(unsigned int) > GIN_STAGE_OFFSET ||
        nccldevWindowSize(t, data_win) < 2ull * GIN_STAGE_OFFSET) {
        return false;
    }
    ncclWindow_t win = nccldevWindowHandle(t, data_win);
    ncclCoopAny coop;
    ncclCoopAnyInitThread(&coop);
    alignas(ncclGin_C) char gbuf[sizeof(ncclGin_C)];
    ncclGin_C* gin = reinterpret_cast<ncclGin_C*>(gbuf);
    ncclGin_C_init(gin, GIN_BACKEND_MASK, *comm, (int)d->contextIndex);
    if (do_put != 0u) {
        unsigned int* stage = (unsigned int*)((unsigned char*)nccldevLocal(t, data_win) + GIN_STAGE_OFFSET + offset_bytes);
        *stage = payload;
        ncclGinPut(gin, ncclTeamWorld(*comm), (int)peer,
            win, offset_bytes, win, GIN_STAGE_OFFSET + offset_bytes, sizeof(unsigned int),
            true, sig_idx, ncclGinSignalInc, 1, false, 0, coop, false, nullptr,
            cuda::thread_scope_thread, cuda::thread_scope_device);
    }
    bool arrived = false;
    for (unsigned int spins = 0u; spins < GIN_WAIT_SPINS; ++spins) {
        if (ncclGinReadSignal(gin, sig_idx, 64, cuda::memory_order_acquire) >= target) {
            arrived = true;
            break;
        }
        __nanosleep(256);
    }
    if (arrived) {
        ncclGinWaitSignal(gin, coop, sig_idx, target, 64, cuda::memory_order_acquire);
    }
    ncclGinFlush(gin, coop, cuda::memory_order_acq_rel);
    return arrived;
}
`

// GINKernelSource emits the CUDA C++17 source for p instrumented with
// [cudaprofile.Header] and GIN synchronization phases reading canonical
// [nccldev.TableSource] descriptors (nccldevTable, nccldevGinDesc), and
// returns the source and entry symbol ("cudamega_partitioned_tri_worker_gin").
//
// Under [BackendLoopback] the phases call the single-GPU test doubles
// ginLoopbackPutSignal, ginLoopbackWaitSignal and ginLoopbackFlush, and the
// source compiles with NVRTC alone. Under [BackendNCCLGin] they call the
// NCCL device API, the kernel takes two more parameters (the device
// communicator and a put-enable flag), and the source must be linked with
// libnccl_device.ltoir by [nccldev.Toolchain.CompileAndLink].
func (p *PartitionedProgram) GINKernelSource(spec GINCollectiveSpec) (source string, entryName string, err error) {
	if err := p.validate(); err != nil {
		return "", "", err
	}
	if err := spec.Validate(); err != nil {
		return "", "", err
	}
	tracedSrc, _, err := p.TracedKernelSource()
	if err != nil {
		return "", "", err
	}
	const ginEntry = "cudamega_partitioned_tri_worker_gin"

	slotConsts := fmt.Sprintf(
		"constexpr unsigned int GIN_PEER_RANK = %du;\nconstexpr int GIN_DATA_SLOT = %d;\nconstexpr int GIN_SIGNAL_SLOT = %d;\n",
		spec.PeerRank,
		spec.DataWindowSlot,
		spec.SignalWindowSlot,
	)

	header, params, trainCall, serveCall := ginDeviceHeader, ginLoopbackParams, ginLoopbackTrainCall, ginLoopbackServeCall
	if spec.Backend == BackendNCCLGin {
		header, params, trainCall, serveCall = ginNCCLDeviceHeader, ginNCCLParams, ginNCCLTrainCall, ginNCCLServeCall
	}

	replacements := []struct {
		name string
		old  string
		new  string
	}{
		{
			name: "entry signature",
			old: `extern "C" __global__ void cudamega_partitioned_tri_worker_iket(
    float* w32,
    float* m,
    float* v,
    float* grad,
    unsigned short* w_bf16,
    const int* data_tokens,
    const int* prompt_tokens,
    float* loss_hist,
    int* served_tokens,
    unsigned int* frame_checksums,
    unsigned char* frame_rgb,
    unsigned int* counters,
    int* phase_done,
    unsigned int* yield_acks,
    unsigned int n_weights,
    unsigned int n_data,
    unsigned int n_prompt,
    unsigned char* __restrict__ prof_buf
) {`,
			new: `extern "C" __global__ void cudamega_partitioned_tri_worker_gin(
    float* w32,
    float* m,
    float* v,
    float* grad,
    unsigned short* w_bf16,
    const int* data_tokens,
    const int* prompt_tokens,
    float* loss_hist,
    int* served_tokens,
    unsigned int* frame_checksums,
    unsigned char* frame_rgb,
    unsigned int* counters,
    int* phase_done,
    unsigned int* yield_acks,
    unsigned int n_weights,
    unsigned int n_data,
    unsigned int n_prompt,
    unsigned char* __restrict__ prof_buf,
    const unsigned char* __restrict__ win_table_bytes,
    const unsigned char* __restrict__ gin_desc_bytes` + params + `
) {`,
		},
		{
			name: "train GIN grad sync",
			old: `            __syncthreads();
            if (threadIdx.x < 32u) {
                for (int w = 0; w < 1024 && cudaprofile_now() <= iket_tok.start; ++w) {}
            }
            if (threadIdx.x < 32u) cudaprofile_range_end(prof_buf, iket_tok);
            if (threadIdx.x == 0u) {
                __threadfence();
                int prev_done = atomicAdd(train_done + (step * TRAIN_NUM_PHASES + ph), 1);`,
			new: `            __syncthreads();
            if (threadIdx.x < 32u) {
                for (int w = 0; w < 1024 && cudaprofile_now() <= iket_tok.start; ++w) {}
            }
            if (threadIdx.x < 32u) cudaprofile_range_end(prof_buf, iket_tok);
            if (ph == 0u) {
                cudaprofile_token gin_tok = cudaprofile_sentinel_token(0u);
                if (threadIdx.x < 32u) {
                    unsigned long long prev_end = cudaprofile_now();
                    for (int w = 0; w < 1024 && cudaprofile_now() <= prev_end; ++w) {}
                    gin_tok = cudaprofile_range_start(180u);
                }
` + trainCall + `                if (threadIdx.x < 32u) {
                    for (int w = 0; w < 1024 && cudaprofile_now() <= gin_tok.start; ++w) {}
                    cudaprofile_range_end(prof_buf, gin_tok);
                }
            }
            if (threadIdx.x == 0u) {
                __threadfence();
                int prev_done = atomicAdd(train_done + (step * TRAIN_NUM_PHASES + ph), 1);`,
		},
		{
			name: "serve GIN expert sync",
			old: `            __syncthreads();
            if (threadIdx.x < 32u) {
                for (int w = 0; w < 1024 && cudaprofile_now() <= iket_tok.start; ++w) {}
            }
            if (threadIdx.x < 32u) cudaprofile_range_end(prof_buf, iket_tok);
            if (threadIdx.x == 0u) {
                __threadfence();
                int prev_serve = atomicAdd(serve_done + (tok_step * SERVE_NUM_PHASES + ph), 1);`,
			new: `            __syncthreads();
            if (threadIdx.x < 32u) {
                for (int w = 0; w < 1024 && cudaprofile_now() <= iket_tok.start; ++w) {}
            }
            if (threadIdx.x < 32u) cudaprofile_range_end(prof_buf, iket_tok);
            if (ph == 0u) {
                cudaprofile_token gin_tok = cudaprofile_sentinel_token(0u);
                if (threadIdx.x < 32u) {
                    unsigned long long prev_end = cudaprofile_now();
                    for (int w = 0; w < 1024 && cudaprofile_now() <= prev_end; ++w) {}
                    gin_tok = cudaprofile_range_start(280u);
                }
` + serveCall + `                if (threadIdx.x < 32u) {
                    for (int w = 0; w < 1024 && cudaprofile_now() <= gin_tok.start; ++w) {}
                    cudaprofile_range_end(prof_buf, gin_tok);
                }
            }
            if (threadIdx.x == 0u) {
                __threadfence();
                int prev_serve = atomicAdd(serve_done + (tok_step * SERVE_NUM_PHASES + ph), 1);`,
		},
	}

	ginSrc := tracedSrc
	for _, rep := range replacements {
		if !strings.Contains(ginSrc, rep.old) {
			return "", "", fmt.Errorf("cudamega: GINKernelSource missing %s anchor", rep.name)
		}
		ginSrc = strings.Replace(ginSrc, rep.old, rep.new, 1)
	}

	return header + "\n" + slotConsts + "\n" + ginSrc, ginEntry, nil
}

// LaunchPartitionedProgramGIN compiles [PartitionedProgram.GINKernelSource]
// for target via nvrtcx, allocates device loopback RMA data and signal windows,
// launches ONE persistent kernel on dev and stream with in-kernel GIN RMA and
// live [cudaprofile] instrumentation, and returns the [PartitionedIKETReceipt].
//
// It runs only [BackendLoopback]; a spec selecting [BackendNCCLGin] is
// refused, never emulated: launch it with [LaunchPartitionedProgramNCCLGin].
func LaunchPartitionedProgramGIN(
	ctx context.Context,
	dev *cuda.Device,
	stream *cuda.Stream,
	target string,
	prog *PartitionedProgram,
	spec GINCollectiveSpec,
	profCfg cudaprofile.Config,
	initWeights []float32,
	dataTokens []int32,
	promptTokens []int32,
) (*PartitionedIKETReceipt, error) {
	if spec.Backend != BackendLoopback {
		return nil, fmt.Errorf("cudamega: GIN backend %v cannot run under LaunchPartitionedProgramGIN; use LaunchPartitionedProgramNCCLGin", spec.Backend)
	}
	l := ginLaunch{
		ctx: ctx, dev: dev, stream: stream, target: target, prog: prog, spec: spec, profCfg: profCfg,
		initWeights: initWeights, dataTokens: dataTokens, promptTokens: promptTokens,
	}
	if err := l.check(); err != nil {
		return nil, err
	}
	names, dag, source, entry, hostProfBuf, err := l.prepare()
	if err != nil {
		return nil, err
	}

	cm, err := compilePartitionedKernel(l.ctx, source, l.target)
	if err != nil {
		return nil, err
	}
	mod, err := cm.LoadModule(dev)
	if err != nil {
		var pending io.Closer
		if errors.As(err, &pending) {
			err = errors.Join(err, pending.Close())
		}
		return nil, fmt.Errorf("cudamega: load GIN partitioned module: %w", err)
	}
	defer func() {
		_ = mod.Close()
	}()
	kernel, err := mod.Function(entry)
	if err != nil {
		return nil, fmt.Errorf("cudamega: resolve GIN kernel %q: %w", entry, err)
	}

	receipt, _, err := l.run(kernel, entry, names, dag, hostProfBuf, func(track func(func() error)) ([]unsafe.Pointer, error) {
		// Allocate GIN loopback data and signal windows on device.
		dGinDataWin, err := cudamem.Alloc[byte](dev, ginWindowBytes)
		if err != nil {
			return nil, err
		}
		track(dGinDataWin.Free)
		if err := dGinDataWin.CopyFromHost(make([]byte, ginWindowBytes)); err != nil {
			return nil, err
		}

		dGinSigWin, err := cudamem.Alloc[byte](dev, ginWindowBytes)
		if err != nil {
			return nil, err
		}
		track(dGinSigWin.Free)
		if err := dGinSigWin.CopyFromHost(make([]byte, ginWindowBytes)); err != nil {
			return nil, err
		}

		nranks := int32(spec.NRanks)
		if nranks <= 0 {
			nranks = 1
		}
		windows := make([]nccldev.Window, maxGINWindowSlots)
		windows[spec.DataWindowSlot] = nccldev.Window{
			Base: dGinDataWin.Ptr(),
			Size: ginWindowBytes,
		}
		windows[spec.SignalWindowSlot] = nccldev.Window{
			Base: dGinSigWin.Ptr(),
			Size: ginWindowBytes,
		}
		winTab := &nccldev.WindowTable{
			Props:   nccl.CommProperties{Rank: 0, NRanks: nranks},
			Lsa:     nccl.Team{Rank: 0, NRanks: 1},
			Windows: windows,
		}
		pWinTable, pGinDesc, err := uploadGINDescriptors(dev, spec, winTab.Descriptor(), track)
		if err != nil {
			return nil, err
		}
		return []unsafe.Pointer{unsafe.Pointer(pWinTable), unsafe.Pointer(pGinDesc)}, nil
	})
	return receipt, err
}

// GINResources are the NCCL resources a [BackendNCCLGin] launch binds to
// the kernel. Every rank of Comm launches with its own resources.
type GINResources struct {
	// Comm is the communicator whose GIN capability is checked before
	// anything is compiled or launched.
	Comm nccl.Comm
	// Session is a device communicator created with GIN signals and at
	// least one GIN context; the spec's descriptor must lie within them.
	Session *nccldev.DevCommSession
	// Windows holds the symmetric data window at the spec's
	// DataWindowSlot, of at least 4096 bytes. The caller zeroes it on
	// every rank before any rank launches.
	Windows *nccldev.WindowTable
	// Toolchain compiles and links the kernel with libnccl_device.ltoir.
	Toolchain nccldev.Toolchain
	// DisablePut makes the kernel issue no puts while still polling its
	// signals, so that a run's waits time out: the no-put control.
	DisablePut bool
}

// A GINReceipt is the result of a [LaunchPartitionedProgramNCCLGin] run.
type GINReceipt struct {
	*PartitionedIKETReceipt
	// Received holds the first 128 words of the local data window after
	// the run: word s (s < 64) is what the peer put at train step s, and
	// word 64+t what it put at serve token t (both modulo 64). The peer
	// writes 0x47RRssss for train and 0x53RRssss for serve, where RR is
	// its world rank and ssss is the step or token plus one.
	Received []uint32
	// WaitTimeouts counts GIN waits whose signal did not arrive within the
	// kernel's spin bound.
	WaitTimeouts int
}

// LaunchPartitionedProgramNCCLGin links [PartitionedProgram.GINKernelSource]
// for spec, which must select [BackendNCCLGin], with res.Toolchain for
// target (a physical architecture such as "sm_90a"), launches ONE
// persistent kernel on dev and stream that exchanges a word per train
// step and serve token with spec.PeerRank over NCCL GIN, and returns the
// [GINReceipt].
//
// It returns an error wrapping [cudaerrors.ErrUnsupported] when res.Comm
// reports no active GIN backend; it never falls back to the loopback
// test double. Every rank of res.Comm must launch, since each waits for
// its peer's puts (with a bound; see [GINReceipt.WaitTimeouts]). The GIN
// signals of res.Session count puts cumulatively, so a session supports
// one positive launch; a [GINResources.DisablePut] control run before it
// leaves the signals at zero.
func LaunchPartitionedProgramNCCLGin(
	ctx context.Context,
	dev *cuda.Device,
	stream *cuda.Stream,
	target string,
	prog *PartitionedProgram,
	spec GINCollectiveSpec,
	res GINResources,
	profCfg cudaprofile.Config,
	initWeights []float32,
	dataTokens []int32,
	promptTokens []int32,
) (*GINReceipt, error) {
	if spec.Backend != BackendNCCLGin {
		return nil, fmt.Errorf("cudamega: LaunchPartitionedProgramNCCLGin needs backend %v, have %v", BackendNCCLGin, spec.Backend)
	}
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	if res.Session == nil {
		return nil, errors.New("cudamega: NCCL GIN launch needs a device communicator session")
	}
	if res.Windows == nil {
		return nil, errors.New("cudamega: NCCL GIN launch needs a window table")
	}
	l := ginLaunch{
		ctx: ctx, dev: dev, stream: stream, target: target, prog: prog, spec: spec, profCfg: profCfg,
		initWeights: initWeights, dataTokens: dataTokens, promptTokens: promptTokens,
	}
	if err := l.check(); err != nil {
		return nil, err
	}
	gc, err := nccldev.QueryGinCapability(res.Comm)
	if err != nil {
		return nil, fmt.Errorf("cudamega: %w", err)
	}
	if err := requireGIN(gc); err != nil {
		return nil, err
	}
	data, err := checkGINResources(spec, res)
	if err != nil {
		return nil, err
	}
	names, dag, source, entry, hostProfBuf, err := l.prepare()
	if err != nil {
		return nil, err
	}

	cubin, err := res.Toolchain.CompileAndLink(source, l.target,
		nvrtcx.WithFlag("--fmad=false"),
		nvrtcx.WithFlag("--ftz=false"),
	)
	if err != nil {
		return nil, fmt.Errorf("cudamega: link NCCL GIN partitioned kernel for %s: %w", l.target, err)
	}
	mod, err := cuda.LoadModule(dev, cubin)
	if err != nil {
		return nil, fmt.Errorf("cudamega: load NCCL GIN partitioned module: %w", err)
	}
	defer func() {
		_ = mod.Close()
	}()
	kernel, err := mod.Function(entry)
	if err != nil {
		return nil, fmt.Errorf("cudamega: resolve NCCL GIN kernel %q: %w", entry, err)
	}

	receipt, counters, err := l.run(kernel, entry, names, dag, hostProfBuf, func(track func(func() error)) ([]unsafe.Pointer, error) {
		pWinTable, pGinDesc, err := uploadGINDescriptors(dev, spec, res.Windows.Descriptor(), track)
		if err != nil {
			return nil, err
		}
		commBytes := res.Session.Bytes()
		dComm, err := cudamem.Alloc[byte](dev, len(commBytes))
		if err != nil {
			return nil, err
		}
		track(dComm.Free)
		if err := dComm.CopyFromHost(commBytes); err != nil {
			return nil, err
		}
		pComm := dComm.Ptr()
		putEnable := uint32(1)
		if res.DisablePut {
			putEnable = 0
		}
		return []unsafe.Pointer{
			unsafe.Pointer(pWinTable),
			unsafe.Pointer(pGinDesc),
			unsafe.Pointer(&pComm),
			unsafe.Pointer(&putEnable),
		}, nil
	})
	if err != nil {
		return nil, err
	}
	received := make([]uint32, ginReceiveWords)
	err = dev.WithContext(func() error {
		return data.Base.CopyToHostPtr(unsafe.Pointer(&received[0]), 4*ginReceiveWords)
	})
	if err != nil {
		return nil, fmt.Errorf("cudamega: read GIN data window: %w", err)
	}
	return &GINReceipt{
		PartitionedIKETReceipt: receipt,
		Received:               received,
		WaitTimeouts:           int(counters[ginTimeoutCounter]),
	}, nil
}

// checkGINResources checks res, whose Session and Windows are non-nil,
// against spec and returns the data window.
func checkGINResources(spec GINCollectiveSpec, res GINResources) (nccldev.Window, error) {
	if int(spec.DataWindowSlot) >= len(res.Windows.Windows) {
		return nccldev.Window{}, fmt.Errorf("cudamega: GIN DataWindowSlot %d out of range [0, %d)", spec.DataWindowSlot, len(res.Windows.Windows))
	}
	w := res.Windows.Windows[spec.DataWindowSlot]
	if w.Size < ginWindowBytes {
		return nccldev.Window{}, fmt.Errorf("cudamega: GIN data window is %d bytes, need %d", w.Size, ginWindowBytes)
	}
	if w.Base == 0 || w.Handle == 0 {
		return nccldev.Window{}, errors.New("cudamega: GIN data window is not registered")
	}
	if got := res.Windows.Props.NRanks; got != int32(spec.NRanks) {
		return nccldev.Window{}, fmt.Errorf("cudamega: GIN spec has %d ranks, communicator %d", spec.NRanks, got)
	}
	if res.Windows.Props.Rank == int32(spec.PeerRank) {
		return nccldev.Window{}, fmt.Errorf("cudamega: GIN PeerRank %d is the local rank", spec.PeerRank)
	}
	have, err := res.Session.GinDescriptor(spec.Desc.WindowIndex, spec.Desc.Context)
	if err != nil {
		return nccldev.Window{}, fmt.Errorf("cudamega: %w", err)
	}
	lo, hi := int(have.Signal0), int(have.Signal0)+have.SignalCount
	if s0 := int(spec.Desc.Signal0); s0 < lo || s0+spec.Desc.SignalCount > hi {
		return nccldev.Window{}, fmt.Errorf("cudamega: GIN signals [%d, %d) outside the session's [%d, %d)",
			s0, s0+spec.Desc.SignalCount, lo, hi)
	}
	return w, nil
}

// requireGIN returns an error wrapping [cudaerrors.ErrUnsupported] unless c
// reports an active device GIN backend.
func requireGIN(c nccldev.GinCapability) error {
	if c.Supported() && c.GinType != nccl.GinTypeNone {
		return nil
	}
	return fmt.Errorf("cudamega: no active NCCL GIN backend (type %v, supported %t, host RMA %t): %w",
		c.GinType, c.Supported(), c.HostRMASupport, cudaerrors.ErrUnsupported)
}

// uploadGINDescriptors copies the window table and spec's GIN descriptor to
// dev and returns pointers to their device addresses for kernel arguments.
func uploadGINDescriptors(dev *cuda.Device, spec GINCollectiveSpec, hostWinTable []byte, track func(func() error)) (*driver.DevicePtr, *driver.DevicePtr, error) {
	dWinTable, err := cudamem.Alloc[byte](dev, len(hostWinTable))
	if err != nil {
		return nil, nil, err
	}
	track(dWinTable.Free)
	if err := dWinTable.CopyFromHost(hostWinTable); err != nil {
		return nil, nil, err
	}

	hostGinDesc, err := spec.Desc.Bytes()
	if err != nil {
		return nil, nil, err
	}

	dGinDesc, err := cudamem.Alloc[byte](dev, len(hostGinDesc))
	if err != nil {
		return nil, nil, err
	}
	track(dGinDesc.Free)
	if err := dGinDesc.CopyFromHost(hostGinDesc); err != nil {
		return nil, nil, err
	}
	pWinTable := dWinTable.Ptr()
	pGinDesc := dGinDesc.Ptr()
	return &pWinTable, &pGinDesc, nil
}

// A ginLaunch holds the arguments both GIN launchers share.
type ginLaunch struct {
	ctx          context.Context
	dev          *cuda.Device
	stream       *cuda.Stream
	target       string
	prog         *PartitionedProgram
	spec         GINCollectiveSpec
	profCfg      cudaprofile.Config
	initWeights  []float32
	dataTokens   []int32
	promptTokens []int32
}

// check validates l and fills in its defaults.
func (l *ginLaunch) check() error {
	if l.ctx == nil {
		l.ctx = context.Background()
	}
	if err := l.ctx.Err(); err != nil {
		return err
	}
	if l.dev == nil {
		return errors.New("cudamega: nil cuda.Device")
	}
	if l.stream == nil {
		return errors.New("cudamega: nil cuda.Stream")
	}
	if err := l.prog.validate(); err != nil {
		return err
	}
	if err := l.spec.Validate(); err != nil {
		return err
	}
	if l.profCfg.Rings == 0 && l.profCfg.Capacity == 0 {
		l.profCfg = cudaprofile.Config{Rings: 64, Capacity: 4096}
	} else if l.profCfg.Rings == 0 && l.profCfg.Capacity > 0 {
		l.profCfg.Rings = 64
	} else if l.profCfg.Rings > 0 && l.profCfg.Capacity == 0 {
		l.profCfg.Capacity = 4096
	}
	if _, err := l.profCfg.Size(); err != nil {
		return fmt.Errorf("cudamega: invalid profile config: %w", err)
	}
	l.target = strings.TrimSpace(l.target)
	if _, _, _, err := Target(l.target).Capability(); err != nil {
		return fmt.Errorf("cudamega: invalid target %q: %w", l.target, err)
	}
	if len(l.initWeights) == 0 {
		return errors.New("cudamega: initWeights must not be empty")
	}
	for i, w := range l.initWeights {
		if math.IsNaN(float64(w)) || math.IsInf(float64(w), 0) {
			return fmt.Errorf("cudamega: initWeights[%d] is non-finite", i)
		}
	}
	if len(l.dataTokens) == 0 {
		return errors.New("cudamega: dataTokens must not be empty")
	}
	if len(l.promptTokens) == 0 {
		return errors.New("cudamega: promptTokens must not be empty")
	}
	return nil
}

// prepare returns the event names, DAG, kernel source, entry and host
// profile buffer of l.
func (l *ginLaunch) prepare() (names map[uint16]string, dag *iket.DAG, source, entry string, hostProfBuf []byte, err error) {
	if names, err = l.prog.GINPhaseEventNames(l.spec); err != nil {
		return
	}
	if dag, err = l.prog.GINIKETDAG(l.spec); err != nil {
		return
	}
	if source, entry, err = l.prog.GINKernelSource(l.spec); err != nil {
		return
	}
	hostProfBuf, err = cudaprofile.NewBuffer(l.profCfg)
	return
}

// run allocates the worker's buffers, calls tail to allocate the
// backend's and return its kernel arguments (registering each free with
// track), launches kernel once, and decodes the result. It returns the
// worker's counters with the receipt.
func (l *ginLaunch) run(
	kernel *cuda.Kernel,
	entry string,
	names map[uint16]string,
	dag *iket.DAG,
	hostProfBuf []byte,
	tail func(track func(func() error)) ([]unsafe.Pointer, error),
) (*PartitionedIKETReceipt, []uint32, error) {
	ctx, dev, stream, prog := l.ctx, l.dev, l.stream, l.prog
	initWeights, dataTokens, promptTokens := l.initWeights, l.dataTokens, l.promptTokens
	nWeights := len(initWeights)
	nData := len(dataTokens)
	nPrompt := len(promptTokens)

	var frees []func() error
	defer func() {
		for i := len(frees) - 1; i >= 0; i-- {
			_ = frees[i]()
		}
	}()
	track := func(free func() error) { frees = append(frees, free) }

	dWeights, err := cudamem.Alloc[float32](dev, nWeights)
	if err != nil {
		return nil, nil, err
	}
	track(dWeights.Free)
	if err := dWeights.CopyFromHost(initWeights); err != nil {
		return nil, nil, err
	}

	zerosF32 := make([]float32, nWeights)
	dM, err := cudamem.Alloc[float32](dev, nWeights)
	if err != nil {
		return nil, nil, err
	}
	track(dM.Free)
	if err := dM.CopyFromHost(zerosF32); err != nil {
		return nil, nil, err
	}

	dV, err := cudamem.Alloc[float32](dev, nWeights)
	if err != nil {
		return nil, nil, err
	}
	track(dV.Free)
	if err := dV.CopyFromHost(zerosF32); err != nil {
		return nil, nil, err
	}

	dGrad, err := cudamem.Alloc[float32](dev, nWeights)
	if err != nil {
		return nil, nil, err
	}
	track(dGrad.Free)
	if err := dGrad.CopyFromHost(zerosF32); err != nil {
		return nil, nil, err
	}

	initBF16 := make([]uint16, nWeights)
	for i, w := range initWeights {
		initBF16[i] = encodeBF16RNE(w)
	}
	dBF16, err := cudamem.Alloc[uint16](dev, nWeights)
	if err != nil {
		return nil, nil, err
	}
	track(dBF16.Free)
	if err := dBF16.CopyFromHost(initBF16); err != nil {
		return nil, nil, err
	}

	dData, err := cudamem.Alloc[int32](dev, nData)
	if err != nil {
		return nil, nil, err
	}
	track(dData.Free)
	if err := dData.CopyFromHost(dataTokens); err != nil {
		return nil, nil, err
	}

	dPrompt, err := cudamem.Alloc[int32](dev, nPrompt)
	if err != nil {
		return nil, nil, err
	}
	track(dPrompt.Free)
	if err := dPrompt.CopyFromHost(promptTokens); err != nil {
		return nil, nil, err
	}

	dLossHist, err := cudamem.Alloc[float32](dev, int(prog.TrainSteps))
	if err != nil {
		return nil, nil, err
	}
	track(dLossHist.Free)
	if err := dLossHist.CopyFromHost(make([]float32, prog.TrainSteps)); err != nil {
		return nil, nil, err
	}

	dServedTokens, err := cudamem.Alloc[int32](dev, int(prog.ServeTokens))
	if err != nil {
		return nil, nil, err
	}
	track(dServedTokens.Free)
	if err := dServedTokens.CopyFromHost(make([]int32, prog.ServeTokens)); err != nil {
		return nil, nil, err
	}

	dFrameChecksums, err := cudamem.Alloc[uint32](dev, int(prog.SimFrames))
	if err != nil {
		return nil, nil, err
	}
	track(dFrameChecksums.Free)
	if err := dFrameChecksums.CopyFromHost(make([]uint32, prog.SimFrames)); err != nil {
		return nil, nil, err
	}

	dFrameRGB, err := cudamem.Alloc[byte](dev, partitionFrameBytes)
	if err != nil {
		return nil, nil, err
	}
	track(dFrameRGB.Free)
	if err := dFrameRGB.CopyFromHost(make([]byte, partitionFrameBytes)); err != nil {
		return nil, nil, err
	}

	dCounters, err := cudamem.Alloc[uint32](dev, 16)
	if err != nil {
		return nil, nil, err
	}
	track(dCounters.Free)
	if err := dCounters.CopyFromHost(make([]uint32, 16)); err != nil {
		return nil, nil, err
	}

	totalPhaseSlots := int(prog.TrainSteps)*len(prog.TrainPhases) +
		int(prog.ServeTokens)*len(prog.ServePhases) +
		int(prog.SimFrames)*len(prog.SimPhases)
	dPhaseDone, err := cudamem.Alloc[int32](dev, totalPhaseSlots)
	if err != nil {
		return nil, nil, err
	}
	track(dPhaseDone.Free)
	if err := dPhaseDone.CopyFromHost(make([]int32, totalPhaseSlots)); err != nil {
		return nil, nil, err
	}

	dProfBuf, err := cudamem.Alloc[byte](dev, len(hostProfBuf))
	if err != nil {
		return nil, nil, err
	}
	track(dProfBuf.Free)
	if err := dProfBuf.CopyFromHost(hostProfBuf); err != nil {
		return nil, nil, err
	}

	tailArgs, err := tail(track)
	if err != nil {
		return nil, nil, err
	}

	gridCTAs := prog.Split.TotalCTAs()
	if gridCTAs > 16 {
		gridCTAs = 12
	}
	if gridCTAs < 3 {
		gridCTAs = 3
	}

	pW32 := dWeights.Ptr()
	pM := dM.Ptr()
	pV := dV.Ptr()
	pGrad := dGrad.Ptr()
	pBF16 := dBF16.Ptr()
	pData := dData.Ptr()
	pPrompt := dPrompt.Ptr()
	pLossHist := dLossHist.Ptr()
	pServedTokens := dServedTokens.Ptr()
	pFrameChecksums := dFrameChecksums.Ptr()
	pFrameRGB := dFrameRGB.Ptr()
	pCounters := dCounters.Ptr()
	pPhaseDone := dPhaseDone.Ptr()
	var pNoAcks driver.DevicePtr // no yield acks: this launch has no handle to pause it
	uWeights := uint32(nWeights)
	uData := uint32(nData)
	uPrompt := uint32(nPrompt)
	pProfBuf := dProfBuf.Ptr()

	args := append([]unsafe.Pointer{
		unsafe.Pointer(&pW32),
		unsafe.Pointer(&pM),
		unsafe.Pointer(&pV),
		unsafe.Pointer(&pGrad),
		unsafe.Pointer(&pBF16),
		unsafe.Pointer(&pData),
		unsafe.Pointer(&pPrompt),
		unsafe.Pointer(&pLossHist),
		unsafe.Pointer(&pServedTokens),
		unsafe.Pointer(&pFrameChecksums),
		unsafe.Pointer(&pFrameRGB),
		unsafe.Pointer(&pCounters),
		unsafe.Pointer(&pPhaseDone),
		unsafe.Pointer(&pNoAcks),
		unsafe.Pointer(&uWeights),
		unsafe.Pointer(&uData),
		unsafe.Pointer(&uPrompt),
		unsafe.Pointer(&pProfBuf),
	}, tailArgs...)

	err = stream.WithHandle(func(rawStream driver.Stream) error {
		return kernel.Launch(
			[3]uint32{gridCTAs, 1, 1},
			[3]uint32{prog.Split.ThreadsPerCTA, 1, 1},
			0,
			rawStream,
			args,
		)
	})
	if err != nil {
		return nil, nil, fmt.Errorf("cudamega: launch GIN persistent partitioned kernel: %w", err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		return nil, nil, fmt.Errorf("cudamega: synchronize GIN persistent partitioned kernel: %w", err)
	}

	counters := make([]uint32, 16)
	if err := dCounters.CopyToHost(counters); err != nil {
		return nil, nil, err
	}
	if counters[7] != 0 {
		return nil, nil, fmt.Errorf("cudamega: GIN persistent partitioned kernel aborted with code %d", counters[7])
	}

	lossHist := make([]float32, prog.TrainSteps)
	if err := dLossHist.CopyToHost(lossHist); err != nil {
		return nil, nil, err
	}
	updatedWeights := make([]float32, nWeights)
	if err := dWeights.CopyToHost(updatedWeights); err != nil {
		return nil, nil, err
	}
	workingBF16 := make([]uint16, nWeights)
	if err := dBF16.CopyToHost(workingBF16); err != nil {
		return nil, nil, err
	}
	servedTokens := make([]int32, prog.ServeTokens)
	if err := dServedTokens.CopyToHost(servedTokens); err != nil {
		return nil, nil, err
	}
	frameChecksums := make([]uint32, prog.SimFrames)
	if err := dFrameChecksums.CopyToHost(frameChecksums); err != nil {
		return nil, nil, err
	}
	frameRGB := make([]byte, partitionFrameBytes)
	if err := dFrameRGB.CopyToHost(frameRGB); err != nil {
		return nil, nil, err
	}
	if err := dProfBuf.CopyToHost(hostProfBuf); err != nil {
		return nil, nil, err
	}

	tr, err := cudaprofile.Decode(hostProfBuf)
	var dropErr *cudaprofile.DropError
	if err != nil && !errors.As(err, &dropErr) {
		return nil, nil, fmt.Errorf("cudamega: decode profile buffer: %w", err)
	}

	iketTrace, err := iket.FromSpanTrace(
		tr,
		entry,
		[3]int{int(gridCTAs), 1, 1},
		[3]int{int(prog.Split.ThreadsPerCTA), 1, 1},
		names,
	)
	if err != nil {
		return nil, nil, fmt.Errorf("cudamega: build GIN IKET trace: %w", err)
	}
	if err := prog.stampGPUCrossRolePayloads(iketTrace); err != nil {
		return nil, nil, fmt.Errorf("cudamega: stamp GIN cross-role payloads: %w", err)
	}
	regions, err := iketTrace.SummarizeRegions()
	if err != nil {
		return nil, nil, fmt.Errorf("cudamega: summarize GIN IKET regions: %w", err)
	}
	edges, violations, err := dag.CheckTrace(iketTrace)
	if err != nil {
		return nil, nil, fmt.Errorf("cudamega: check GIN IKET DAG: %w", err)
	}

	runReceipt := &PartitionedRunReceipt{
		KernelLaunches: 1,
		TrainStepsDone: int(counters[3]),
		TrainTasksDone: int(counters[4]),
		ServeTasksDone: int(counters[5]),
		SimFramesDone:  int(counters[6]),
		InitialLoss:    lossHist[0],
		FinalLoss:      lossHist[len(lossHist)-1],
		LossHistory:    lossHist,
		UpdatedWeights: updatedWeights,
		WorkingBF16:    workingBF16,
		ServedTokens:   servedTokens,
		FrameChecksums: frameChecksums,
		LastFrameRGB:   frameRGB,
		FrameWidth:     partitionFrameWidth,
		FrameHeight:    partitionFrameHeight,
	}

	return &PartitionedIKETReceipt{
		Run:        runReceipt,
		Profile:    tr,
		IKET:       iketTrace,
		DAG:        dag,
		Regions:    regions,
		Edges:      edges,
		Violations: violations,
	}, counters, nil
}
