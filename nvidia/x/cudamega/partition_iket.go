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
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

const (
	iketTrainPhaseBaseID uint16 = 100
	iketTrainStepDoneID  uint16 = 199
	iketServePhaseBaseID uint16 = 200
	iketServeTokenDoneID uint16 = 299
	iketSimPhaseBaseID   uint16 = 300
	iketSimFrameDoneID   uint16 = 399
)

func sanitizeIKETName(s string) string {
	s = strings.TrimSpace(s)
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c >= 0x21 && c <= 0x7e {
			b.WriteByte(c)
		} else {
			b.WriteByte('_')
		}
	}
	out := b.String()
	if out == "" {
		return "phase"
	}
	return out
}

func formatIKETPhaseName(rolePrefix, phaseName string) string {
	full := rolePrefix + sanitizeIKETName(phaseName)
	if len(full) > iket.MaxEventNameLen {
		full = full[:iket.MaxEventNameLen]
	}
	return full
}

// PhaseEventNames returns the deterministic 16-bit [cudaprofile] event ID name
// table for all role phases and completion markers of p.
func (p *PartitionedProgram) PhaseEventNames() (map[uint16]string, error) {
	if err := p.validate(); err != nil {
		return nil, err
	}
	names := make(map[uint16]string, len(p.TrainPhases)+len(p.ServePhases)+len(p.SimPhases)+3)
	for i, ph := range p.TrainPhases {
		names[iketTrainPhaseBaseID+uint16(i)] = formatIKETPhaseName("train_", ph.Name)
	}
	names[iketTrainStepDoneID] = "train_step_done"

	for i, ph := range p.ServePhases {
		names[iketServePhaseBaseID+uint16(i)] = formatIKETPhaseName("serve_", ph.Name)
	}
	names[iketServeTokenDoneID] = "serve_token_done"

	for i, ph := range p.SimPhases {
		names[iketSimPhaseBaseID+uint16(i)] = formatIKETPhaseName("sim_", ph.Name)
	}
	names[iketSimFrameDoneID] = "sim_frame_done"

	return names, nil
}

// IKETDAG constructs and validates the compile-time region dependency graph
// ([iket.DAG]) for p across the Train, Serve, and Sim roles, including
// the live BF16 weight publication edge from the final training phase to the
// final serving phase.
func (p *PartitionedProgram) IKETDAG() (*iket.DAG, error) {
	if err := p.validate(); err != nil {
		return nil, err
	}
	d, err := iket.NewDAG("cudamega_partitioned")
	if err != nil {
		return nil, err
	}

	addRolePhases := func(roleName string, phases []PhaseSpec) error {
		prefix := roleName + "_"
		depLabel := roleName + "_dep"
		for _, ph := range phases {
			reg := formatIKETPhaseName(prefix, ph.Name)
			if !slices.Contains(d.Regions, reg) {
				d.Regions = append(d.Regions, reg)
			}
		}
		for _, ph := range phases {
			target := formatIKETPhaseName(prefix, ph.Name)
			for _, dep := range ph.Deps {
				source := formatIKETPhaseName(prefix, phases[dep].Name)
				if err := d.AddEdge(source, target, depLabel, "phase_barrier"); err != nil {
					return err
				}
			}
		}
		return nil
	}

	if err := addRolePhases("train", p.TrainPhases); err != nil {
		return nil, err
	}
	if err := addRolePhases("serve", p.ServePhases); err != nil {
		return nil, err
	}
	if err := addRolePhases("sim", p.SimPhases); err != nil {
		return nil, err
	}

	if len(p.TrainPhases) > 0 && len(p.ServePhases) > 0 {
		lastTrain := formatIKETPhaseName("train_", p.TrainPhases[len(p.TrainPhases)-1].Name)
		lastServe := formatIKETPhaseName("serve_", p.ServePhases[len(p.ServePhases)-1].Name)
		if err := d.AddEdge(lastTrain, lastServe, "w_bf16", "ld_volatile_bf16"); err != nil {
			return nil, err
		}
	}

	if err := d.Validate(); err != nil {
		return nil, err
	}
	return d, nil
}

// SimulateIKETTrace synthesizes a deterministic [iket.Trace] for p
// across the CTAs assigned by p.Split, recording timed phase ranges on each
// role's CTAs (respecting topological phase barriers) and instant completion
// markers for each training step, served token, and rendered simulation frame.
func (p *PartitionedProgram) SimulateIKETTrace() (*iket.Trace, error) {
	if err := p.validate(); err != nil {
		return nil, err
	}
	names, err := p.PhaseEventNames()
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
	markerTags := make(map[stepTagKey]int64)

	simRole := func(roleCTAs []uint32, phases []PhaseSpec, steps uint32, baseID, doneID uint16, initialNs uint64, isTrain, isServe bool) {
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
			for phIdx, ph := range phases {
				depReadyNs := stepStartNs
				for _, dep := range ph.Deps {
					if ready := phaseEndNs[dep] + 10; ready > depReadyNs {
						depReadyNs = ready
					}
				}
				if isServe && phIdx == len(phases)-1 && int(s) < len(lastTrainEndNs) {
					if ready := lastTrainEndNs[s] + 10; ready > depReadyNs {
						depReadyNs = ready
					}
				}
				var pEnd uint64 = depReadyNs
				evID := baseID + uint16(phIdx)
				phaseName := names[evID]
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
						ID:    evID,
					})
					stepTags[stepTagKey{block: int(cta), start: startNs, name: phaseName}] = int64(s)
					ctaFreeNs[cta] = endNs + 5
					if endNs > pEnd {
						pEnd = endNs
					}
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
			markerTags[stepTagKey{block: int(markCTA), start: markNs, name: names[doneID]}] = int64(s)
			ctaFreeNs[markCTA] = markNs + 5
			stepStartNs = markNs + 20
			for _, cta := range roleCTAs {
				if ctaFreeNs[cta] < stepStartNs {
					ctaFreeNs[cta] = stepStartNs
				}
			}
		}
	}

	simRole(trainCTAs, p.TrainPhases, p.TrainSteps, iketTrainPhaseBaseID, iketTrainStepDoneID, 1000, true, false)
	simRole(serveCTAs, p.ServePhases, p.ServeTokens, iketServePhaseBaseID, iketServeTokenDoneID, 1050, false, true)
	simRole(simCTAs, p.SimPhases, p.SimFrames, iketSimPhaseBaseID, iketSimFrameDoneID, 1100, false, false)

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
	it, err := iket.FromSpanTrace(tr, "cudamega_partitioned_tri_worker", grid, block, names)
	if err != nil {
		return nil, err
	}
	for i, r := range it.Launches[0].Ranges {
		loc := it.LocationTable[r.LocIdx]
		name := it.StringTable[r.RangeNameIdx]
		if step, ok := stepTags[stepTagKey{block: loc.BlockX, start: r.StartTs, name: name}]; ok {
			if err := it.SetRangePayload(0, i, iket.PayloadUI32, step); err != nil {
				return nil, err
			}
		}
	}
	for i := range it.Launches[0].Markers {
		m := &it.Launches[0].Markers[i]
		loc := it.LocationTable[m.LocIdx]
		name := it.StringTable[m.MarkerNameIdx]
		if step, ok := markerTags[stepTagKey{block: loc.BlockX, start: m.Timestamp, name: name}]; ok {
			m.PayloadType = iket.PayloadUI32
			m.PayloadVal = iket.Uint64Payload(uint64(step))
		}
	}
	return it, nil
}

// stampGPUCrossRolePayloads preserves compatibility for callers in this
// package (such as partition_gin.go) that have not yet migrated to device
// IKET payload emission.
func (p *PartitionedProgram) stampGPUCrossRolePayloads(it *iket.Trace) error {
	if it == nil || len(it.Launches) == 0 || len(p.TrainPhases) == 0 || len(p.ServePhases) == 0 {
		return nil
	}
	lastTrainSpec := p.TrainPhases[len(p.TrainPhases)-1]
	lastServeSpec := p.ServePhases[len(p.ServePhases)-1]
	lastTrainName := formatIKETPhaseName("train_", lastTrainSpec.Name)
	lastServeName := formatIKETPhaseName("serve_", lastServeSpec.Name)
	trainTasksPerStep := max(1, int(lastTrainSpec.NumTasks))
	serveTasksPerStep := max(1, int(lastServeSpec.NumTasks))

	type idxStart struct {
		idx   int
		start uint64
	}
	var trainRanges, serveRanges []idxStart
	for i, r := range it.Launches[0].Ranges {
		if r.PayloadType != iket.PayloadNone {
			continue
		}
		if r.RangeNameIdx < 0 || r.RangeNameIdx >= len(it.StringTable) {
			continue
		}
		switch it.StringTable[r.RangeNameIdx] {
		case lastTrainName:
			trainRanges = append(trainRanges, idxStart{idx: i, start: r.StartTs})
		case lastServeName:
			serveRanges = append(serveRanges, idxStart{idx: i, start: r.StartTs})
		}
	}
	sortIdx := func(a, b idxStart) int {
		if a.start != b.start {
			return cmp.Compare(a.start, b.start)
		}
		return cmp.Compare(a.idx, b.idx)
	}
	slices.SortFunc(trainRanges, sortIdx)
	slices.SortFunc(serveRanges, sortIdx)

	for k, tr := range trainRanges {
		if k%trainTasksPerStep == trainTasksPerStep-1 {
			step := int64(k / trainTasksPerStep)
			if err := it.SetRangePayload(0, tr.idx, iket.PayloadUI32, step); err != nil {
				return err
			}
		}
	}
	for k, sr := range serveRanges {
		if k%serveTasksPerStep == 0 {
			step := int64(k / serveTasksPerStep)
			if err := it.SetRangePayload(0, sr.idx, iket.PayloadUI32, step); err != nil {
				return err
			}
		}
	}
	return nil
}

// TracedKernelSource emits the NVRTC CUDA C++17 source for p instrumented with
// [cudaprofile.Header] and [iket.Header] range tokens across all
// Train, Serve, and Sim phases (passing step/tok_step/frame as device payloads
// via iket.cuh) and point markers at each step, token, and frame completion,
// returning the source and entry symbol ("cudamega_partitioned_tri_worker_iket").
func (p *PartitionedProgram) TracedKernelSource() (source string, entryName string, err error) {
	baseSrc, _, err := p.KernelSource()
	if err != nil {
		return "", "", err
	}
	const tracedEntry = "cudamega_partitioned_tri_worker_iket"

	replacements := []struct {
		name string
		old  string
		new  string
	}{
		{
			name: "entry signature",
			old: `extern "C" __global__ void cudamega_partitioned_tri_worker(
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
    unsigned int n_prompt
) {`,
			new: `extern "C" __global__ void cudamega_partitioned_tri_worker_iket(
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
) {
    unsigned char* __restrict__ iket_buf = (CUDAMEGA_IKET_BUF_OFFSET != 0ull && prof_buf != nullptr) ? (prof_buf + CUDAMEGA_IKET_BUF_OFFSET) : nullptr;
    if (threadIdx.x < 32u) iket_warp_begin(iket_buf);`,
		},
		{
			name: "train range start",
			old: `            const unsigned int step = s_step;
            const unsigned int ph = s_phase;
            const unsigned int local_task = s_local_task;
            const unsigned int num_tasks = TRAIN_PHASE_TASKS[ph];`,
			new: `            const unsigned int step = s_step;
            const unsigned int ph = s_phase;
            const unsigned int local_task = s_local_task;
            const unsigned int num_tasks = TRAIN_PHASE_TASKS[ph];
            cudaprofile_token iket_tok = cudaprofile_sentinel_token(0u);
            iket_range_token dev_iket_tok = iket_sentinel_token(0u);
            if (threadIdx.x < 32u) {
                iket_tok = cudaprofile_range_start((unsigned short)(100u + ph));
                dev_iket_tok = iket_range_start(iket_buf, (unsigned short)(100u + ph), step);
            }`,
		},
		{
			name: "train range end and step mark",
			old: `            __syncthreads();
            if (threadIdx.x == 0u) {
                __threadfence();
                int prev_done = atomicAdd(train_done + (step * TRAIN_NUM_PHASES + ph), 1);
                atomicAdd(train_tasks_done, 1u);
                if (ph == TRAIN_NUM_PHASES - 1u && (unsigned int)(prev_done + 1) == num_tasks) {
                    atomicAdd(train_steps_done, 1u);
                }
            }
            __syncthreads();`,
			new: `            if (threadIdx.x < 32u) {
                __syncwarp();
                for (int w = 0; w < 1024 && cudaprofile_now() <= iket_tok.start; ++w) {}
                iket_range_end(iket_buf, dev_iket_tok, step);
            }
            __syncthreads();
            if (threadIdx.x < 32u) {
                for (int w = 0; w < 1024 && cudaprofile_now() <= iket_tok.start; ++w) {}
            }
            if (threadIdx.x < 32u) cudaprofile_range_end(prof_buf, iket_tok);
            if (threadIdx.x == 0u) {
                __threadfence();
                int prev_done = atomicAdd(train_done + (step * TRAIN_NUM_PHASES + ph), 1);
                atomicAdd(train_tasks_done, 1u);
                if (ph == TRAIN_NUM_PHASES - 1u && (unsigned int)(prev_done + 1) == num_tasks) {
                    atomicAdd(train_steps_done, 1u);
                    cudaprofile_mark(prof_buf, 199u);
                    iket_mark(iket_buf, 199u, step);
                }
            }
            __syncthreads();`,
		},
		{
			name: "serve range start",
			old: `            const unsigned int tok_step = s_step;
            const unsigned int ph = s_phase;
            const unsigned int local_task = s_local_task;`,
			new: `            const unsigned int tok_step = s_step;
            const unsigned int ph = s_phase;
            const unsigned int local_task = s_local_task;
            if (ph == SERVE_NUM_PHASES - 1u && tok_step < TRAIN_STEPS) {
                if (threadIdx.x == 0u) {
                    if (!wait_phase_slot(train_done, tok_step * TRAIN_NUM_PHASES + (TRAIN_NUM_PHASES - 1u), (int)TRAIN_PHASE_TASKS[TRAIN_NUM_PHASES - 1u], abort_code)) {
                        s_stop = 1u;
                    }
                }
                __syncthreads();
                if (s_stop != 0u) break;
            }
            cudaprofile_token iket_tok = cudaprofile_sentinel_token(0u);
            iket_range_token dev_iket_tok = iket_sentinel_token(0u);
            if (threadIdx.x < 32u) {
                iket_tok = cudaprofile_range_start((unsigned short)(200u + ph));
                dev_iket_tok = iket_range_start(iket_buf, (unsigned short)(200u + ph), tok_step);
            }`,
		},
		{
			name: "serve range end and token mark",
			old: `            __syncthreads();
            if (threadIdx.x == 0u) {
                __threadfence();
                atomicAdd(serve_done + (tok_step * SERVE_NUM_PHASES + ph), 1);
                atomicAdd(serve_tasks_done, 1u);
            }
            __syncthreads();`,
			new: `            if (threadIdx.x < 32u) {
                __syncwarp();
                for (int w = 0; w < 1024 && cudaprofile_now() <= iket_tok.start; ++w) {}
                iket_range_end(iket_buf, dev_iket_tok, tok_step);
            }
            __syncthreads();
            if (threadIdx.x < 32u) {
                for (int w = 0; w < 1024 && cudaprofile_now() <= iket_tok.start; ++w) {}
            }
            if (threadIdx.x < 32u) cudaprofile_range_end(prof_buf, iket_tok);
            if (threadIdx.x == 0u) {
                __threadfence();
                int prev_serve = atomicAdd(serve_done + (tok_step * SERVE_NUM_PHASES + ph), 1);
                atomicAdd(serve_tasks_done, 1u);
                if (ph == SERVE_NUM_PHASES - 1u && (unsigned int)(prev_serve + 1) == SERVE_PHASE_TASKS[ph]) {
                    cudaprofile_mark(prof_buf, 299u);
                    iket_mark(iket_buf, 299u, tok_step);
                }
            }
            __syncthreads();`,
		},
		{
			name: "sim range start",
			old: `            const unsigned int frame = s_step;
            const unsigned int ph = s_phase;
            const unsigned int local_task = s_local_task;
            const unsigned int num_tasks = SIM_PHASE_TASKS[ph];`,
			new: `            const unsigned int frame = s_step;
            const unsigned int ph = s_phase;
            const unsigned int local_task = s_local_task;
            const unsigned int num_tasks = SIM_PHASE_TASKS[ph];
            cudaprofile_token iket_tok = cudaprofile_sentinel_token(0u);
            iket_range_token dev_iket_tok = iket_sentinel_token(0u);
            if (threadIdx.x < 32u) {
                iket_tok = cudaprofile_range_start((unsigned short)(300u + ph));
                dev_iket_tok = iket_range_start(iket_buf, (unsigned short)(300u + ph), frame);
            }`,
		},
		{
			name: "sim range end and frame mark",
			old: `            __syncthreads();
            if (threadIdx.x == 0u) {
                __threadfence();
                int prev_done = atomicAdd(sim_done + (frame * SIM_NUM_PHASES + ph), 1);
                if (ph == SIM_NUM_PHASES - 1u && (unsigned int)(prev_done + 1) == num_tasks) {
                    atomicAdd(sim_frames_done, 1u);
                }
            }
            __syncthreads();`,
			new: `            if (threadIdx.x < 32u) {
                __syncwarp();
                for (int w = 0; w < 1024 && cudaprofile_now() <= iket_tok.start; ++w) {}
                iket_range_end(iket_buf, dev_iket_tok, frame);
            }
            __syncthreads();
            if (threadIdx.x < 32u) {
                for (int w = 0; w < 1024 && cudaprofile_now() <= iket_tok.start; ++w) {}
            }
            if (threadIdx.x < 32u) cudaprofile_range_end(prof_buf, iket_tok);
            if (threadIdx.x == 0u) {
                __threadfence();
                int prev_done = atomicAdd(sim_done + (frame * SIM_NUM_PHASES + ph), 1);
                if (ph == SIM_NUM_PHASES - 1u && (unsigned int)(prev_done + 1) == num_tasks) {
                    atomicAdd(sim_frames_done, 1u);
                    cudaprofile_mark(prof_buf, 399u);
                    iket_mark(iket_buf, 399u, frame);
                }
            }
            __syncthreads();`,
		},
		{
			name: "kernel exit",
			old:  `    (void)s_smid;`,
			new: `    if (threadIdx.x < 32u) iket_warp_end(iket_buf);
    (void)s_smid;`,
		},
	}

	traced := baseSrc
	for _, rep := range replacements {
		if !strings.Contains(traced, rep.old) {
			return "", "", fmt.Errorf("cudamega: TracedKernelSource missing %s anchor", rep.name)
		}
		traced = strings.Replace(traced, rep.old, rep.new, 1)
	}

	const iketOffsetGuard = "#ifndef CUDAMEGA_IKET_BUF_OFFSET\n#define CUDAMEGA_IKET_BUF_OFFSET 0ull\n#endif\n"
	return cudaprofile.Header + "\n" + iket.Header + "\n" + iketOffsetGuard + traced, tracedEntry, nil
}

// PartitionedIKETReceipt pairs a [PartitionedRunReceipt] with the live
// in-kernel [cudaprofile.Trace], [iket.Trace], region summaries,
// and compile-time [iket.DAG] edge summaries captured during the run.
type PartitionedIKETReceipt struct {
	Run        *PartitionedRunReceipt
	Profile    *cudaprofile.Trace
	IKET       *iket.Trace
	DAG        *iket.DAG
	Regions    []iket.RegionSummary
	Edges      []iket.DAGEdgeSummary
	Violations []iket.DAGViolation
}

// LaunchPartitionedProgramIKET compiles [PartitionedProgram.TracedKernelSource]
// for target via nvrtcx, launches ONE persistent kernel on dev and stream with
// a live [cudaprofile] ring buffer, and returns the resulting
// [PartitionedIKETReceipt].
func LaunchPartitionedProgramIKET(
	ctx context.Context,
	dev *cuda.Device,
	stream *cuda.Stream,
	target string,
	prog *PartitionedProgram,
	profCfg cudaprofile.Config,
	initWeights []float32,
	dataTokens []int32,
	promptTokens []int32,
) (*PartitionedIKETReceipt, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if dev == nil {
		return nil, errors.New("cudamega: nil cuda.Device")
	}
	if stream == nil {
		return nil, errors.New("cudamega: nil cuda.Stream")
	}
	if err := prog.validate(); err != nil {
		return nil, err
	}
	if profCfg.Rings == 0 && profCfg.Capacity == 0 {
		profCfg = cudaprofile.Config{Rings: 64, Capacity: 4096}
	} else if profCfg.Rings == 0 && profCfg.Capacity > 0 {
		profCfg.Rings = 64
	} else if profCfg.Rings > 0 && profCfg.Capacity == 0 {
		profCfg.Capacity = 4096
	}
	if _, err := profCfg.Size(); err != nil {
		return nil, fmt.Errorf("cudamega: invalid profile config: %w", err)
	}
	target = strings.TrimSpace(target)
	if _, _, _, err := Target(target).Capability(); err != nil {
		return nil, fmt.Errorf("cudamega: invalid target %q: %w", target, err)
	}
	if len(initWeights) == 0 {
		return nil, errors.New("cudamega: initWeights must not be empty")
	}
	for i, w := range initWeights {
		if math.IsNaN(float64(w)) || math.IsInf(float64(w), 0) {
			return nil, fmt.Errorf("cudamega: initWeights[%d] is non-finite", i)
		}
	}
	if len(dataTokens) == 0 {
		return nil, errors.New("cudamega: dataTokens must not be empty")
	}
	if len(promptTokens) == 0 {
		return nil, errors.New("cudamega: promptTokens must not be empty")
	}

	names, err := prog.PhaseEventNames()
	if err != nil {
		return nil, err
	}
	dag, err := prog.IKETDAG()
	if err != nil {
		return nil, err
	}
	source, entry, err := prog.TracedKernelSource()
	if err != nil {
		return nil, err
	}
	hostProfBuf, err := cudaprofile.NewBuffer(profCfg)
	if err != nil {
		return nil, err
	}

	gridCTAs := prog.Split.TotalCTAs()
	if gridCTAs > 16 {
		gridCTAs = 12
	}
	if gridCTAs < 3 {
		gridCTAs = 3
	}

	iketGrid := [3]int{int(gridCTAs), 1, 1}
	iketBlock := [3]int{int(prog.Split.ThreadsPerCTA), 1, 1}
	hostIKETBuf, err := iket.NewBuffer(iket.Config{
		Grid:             iketGrid,
		Block:            iketBlock,
		MaxEventsPerWarp: max(512, profCfg.Capacity),
	})
	if err != nil {
		return nil, fmt.Errorf("cudamega: allocate IKET buffer: %w", err)
	}
	profLen := len(hostProfBuf)
	source = fmt.Sprintf("#define CUDAMEGA_IKET_BUF_OFFSET %dull\n", profLen) + source

	cm, err := compilePartitionedKernel(ctx, source, target)
	if err != nil {
		return nil, err
	}
	mod, err := cm.LoadModule(dev)
	if err != nil {
		var pending io.Closer
		if errors.As(err, &pending) {
			err = errors.Join(err, pending.Close())
		}
		return nil, fmt.Errorf("cudamega: load traced partitioned module: %w", err)
	}
	defer func() {
		_ = mod.Close()
	}()
	kernel, err := mod.Function(entry)
	if err != nil {
		return nil, fmt.Errorf("cudamega: resolve traced kernel %q: %w", entry, err)
	}

	nWeights := len(initWeights)
	nData := len(dataTokens)
	nPrompt := len(promptTokens)

	var frees []func() error
	defer func() {
		for i := len(frees) - 1; i >= 0; i-- {
			_ = frees[i]()
		}
	}()

	dWeights, err := cudamem.Alloc[float32](dev, nWeights)
	if err != nil {
		return nil, err
	}
	frees = append(frees, dWeights.Free)
	if err := dWeights.CopyFromHost(initWeights); err != nil {
		return nil, err
	}

	zerosF32 := make([]float32, nWeights)
	dM, err := cudamem.Alloc[float32](dev, nWeights)
	if err != nil {
		return nil, err
	}
	frees = append(frees, dM.Free)
	if err := dM.CopyFromHost(zerosF32); err != nil {
		return nil, err
	}

	dV, err := cudamem.Alloc[float32](dev, nWeights)
	if err != nil {
		return nil, err
	}
	frees = append(frees, dV.Free)
	if err := dV.CopyFromHost(zerosF32); err != nil {
		return nil, err
	}

	dGrad, err := cudamem.Alloc[float32](dev, nWeights)
	if err != nil {
		return nil, err
	}
	frees = append(frees, dGrad.Free)
	if err := dGrad.CopyFromHost(zerosF32); err != nil {
		return nil, err
	}

	initBF16 := make([]uint16, nWeights)
	for i, w := range initWeights {
		initBF16[i] = encodeBF16RNE(w)
	}
	dBF16, err := cudamem.Alloc[uint16](dev, nWeights)
	if err != nil {
		return nil, err
	}
	frees = append(frees, dBF16.Free)
	if err := dBF16.CopyFromHost(initBF16); err != nil {
		return nil, err
	}

	dData, err := cudamem.Alloc[int32](dev, nData)
	if err != nil {
		return nil, err
	}
	frees = append(frees, dData.Free)
	if err := dData.CopyFromHost(dataTokens); err != nil {
		return nil, err
	}

	dPrompt, err := cudamem.Alloc[int32](dev, nPrompt)
	if err != nil {
		return nil, err
	}
	frees = append(frees, dPrompt.Free)
	if err := dPrompt.CopyFromHost(promptTokens); err != nil {
		return nil, err
	}

	dLossHist, err := cudamem.Alloc[float32](dev, int(prog.TrainSteps))
	if err != nil {
		return nil, err
	}
	frees = append(frees, dLossHist.Free)
	if err := dLossHist.CopyFromHost(make([]float32, prog.TrainSteps)); err != nil {
		return nil, err
	}

	dServedTokens, err := cudamem.Alloc[int32](dev, int(prog.ServeTokens))
	if err != nil {
		return nil, err
	}
	frees = append(frees, dServedTokens.Free)
	if err := dServedTokens.CopyFromHost(make([]int32, prog.ServeTokens)); err != nil {
		return nil, err
	}

	dFrameChecksums, err := cudamem.Alloc[uint32](dev, int(prog.SimFrames))
	if err != nil {
		return nil, err
	}
	frees = append(frees, dFrameChecksums.Free)
	if err := dFrameChecksums.CopyFromHost(make([]uint32, prog.SimFrames)); err != nil {
		return nil, err
	}

	dFrameRGB, err := cudamem.Alloc[byte](dev, partitionFrameBytes)
	if err != nil {
		return nil, err
	}
	frees = append(frees, dFrameRGB.Free)
	if err := dFrameRGB.CopyFromHost(make([]byte, partitionFrameBytes)); err != nil {
		return nil, err
	}

	dCounters, err := cudamem.Alloc[uint32](dev, 16)
	if err != nil {
		return nil, err
	}
	frees = append(frees, dCounters.Free)
	if err := dCounters.CopyFromHost(make([]uint32, 16)); err != nil {
		return nil, err
	}

	totalPhaseSlots := int(prog.TrainSteps)*len(prog.TrainPhases) +
		int(prog.ServeTokens)*len(prog.ServePhases) +
		int(prog.SimFrames)*len(prog.SimPhases)
	dPhaseDone, err := cudamem.Alloc[int32](dev, totalPhaseSlots)
	if err != nil {
		return nil, err
	}
	frees = append(frees, dPhaseDone.Free)
	if err := dPhaseDone.CopyFromHost(make([]int32, totalPhaseSlots)); err != nil {
		return nil, err
	}

	combinedHostBuf := make([]byte, profLen+len(hostIKETBuf))
	copy(combinedHostBuf[:profLen], hostProfBuf)
	copy(combinedHostBuf[profLen:], hostIKETBuf)
	dProfBuf, err := cudamem.Alloc[byte](dev, len(combinedHostBuf))
	if err != nil {
		return nil, err
	}
	frees = append(frees, dProfBuf.Free)
	if err := dProfBuf.CopyFromHost(combinedHostBuf); err != nil {
		return nil, err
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

	args := []unsafe.Pointer{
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
	}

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
		return nil, fmt.Errorf("cudamega: launch traced persistent partitioned kernel: %w", err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		return nil, fmt.Errorf("cudamega: synchronize traced persistent partitioned kernel: %w", err)
	}

	counters := make([]uint32, 16)
	if err := dCounters.CopyToHost(counters); err != nil {
		return nil, err
	}
	if counters[7] != 0 {
		return nil, fmt.Errorf("cudamega: traced persistent partitioned kernel aborted with code %d", counters[7])
	}

	lossHist := make([]float32, prog.TrainSteps)
	if err := dLossHist.CopyToHost(lossHist); err != nil {
		return nil, err
	}
	updatedWeights := make([]float32, nWeights)
	if err := dWeights.CopyToHost(updatedWeights); err != nil {
		return nil, err
	}
	workingBF16 := make([]uint16, nWeights)
	if err := dBF16.CopyToHost(workingBF16); err != nil {
		return nil, err
	}
	servedTokens := make([]int32, prog.ServeTokens)
	if err := dServedTokens.CopyToHost(servedTokens); err != nil {
		return nil, err
	}
	frameChecksums := make([]uint32, prog.SimFrames)
	if err := dFrameChecksums.CopyToHost(frameChecksums); err != nil {
		return nil, err
	}
	frameRGB := make([]byte, partitionFrameBytes)
	if err := dFrameRGB.CopyToHost(frameRGB); err != nil {
		return nil, err
	}
	if err := dProfBuf.CopyToHost(combinedHostBuf); err != nil {
		return nil, err
	}
	copy(hostProfBuf, combinedHostBuf[:profLen])
	copy(hostIKETBuf, combinedHostBuf[profLen:])

	tr, err := cudaprofile.Decode(hostProfBuf)
	var dropErr *cudaprofile.DropError
	if err != nil && !errors.As(err, &dropErr) {
		return nil, fmt.Errorf("cudamega: decode profile buffer: %w", err)
	}

	iketTrace, err := iket.Decode(hostIKETBuf, iket.LaunchInfo{
		ContextID:  0,
		GridID:     1,
		KernelName: entry,
		Grid:       iketGrid,
		Block:      iketBlock,
		Names:      names,
	})
	var iketDropErr *iket.DropError
	if err != nil && !errors.As(err, &iketDropErr) {
		return nil, fmt.Errorf("cudamega: decode IKET buffer: %w", err)
	}
	regions, err := iketTrace.SummarizeRegions()
	if err != nil {
		return nil, fmt.Errorf("cudamega: summarize IKET regions: %w", err)
	}
	edges, violations, err := dag.CheckTrace(iketTrace)
	if err != nil {
		return nil, fmt.Errorf("cudamega: check IKET DAG: %w", err)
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
	}, nil
}
