package main

import (
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

const (
	// skewBarrierWindowNanos is the maximum start-time tolerance for matching
	// non-overlapping collective launches across ranks into one barrier when
	// ranks have brief arrival skew or short collective kernels.
	skewBarrierWindowNanos = int64(500_000) // 500 us
	// skewNVTXWindowNanos is the maximum start-time spread when two ranks
	// share the same NVTX scope name for a collective barrier.
	skewNVTXWindowNanos = int64(5_000_000) // 5 ms
	// skewMaxEvents bounds the number of Cross-Rank Skew events embedded in HTML.
	skewMaxEvents = 500
)

// rankIdentity captures per-rank and GPU hardware identity for a TP/DP worker.
type rankIdentity struct {
	TPRank      int    `json:"tp_rank"`
	LocalRank   int    `json:"local_rank"`
	WorldSize   int    `json:"world_size"`
	DeviceID    uint32 `json:"device_id"`
	GPUUUID     string `json:"gpu_uuid,omitempty"`
	PID         uint32 `json:"pid,omitempty"`
	Journal     string `json:"journal,omitempty"`
	ProcessName string `json:"process_name,omitempty"`
	Label       string `json:"label"`
	hasRank     bool
	hasDevice   bool
}

// multiRankInfo aggregates resolved per-rank identity keyed by device, PID,
// and journal so overview and simplified export share one source of truth.
type multiRankInfo struct {
	WorldSize int
	Ranks     []rankIdentity
	ByDevice  map[uint32]rankIdentity
	ByPID     map[uint32]rankIdentity
	ByJournal map[string]rankIdentity
}

func (m *multiRankInfo) active() bool {
	return m != nil && (len(m.Ranks) >= 2 || m.WorldSize >= 2)
}

func (m *multiRankInfo) labelForDevice(dev uint32) string {
	if m != nil {
		if r, ok := m.ByDevice[dev]; ok && r.Label != "" {
			return r.Label
		}
	}
	return fmt.Sprintf("GPU %d", dev)
}

func (m *multiRankInfo) rankForDevice(dev uint32) (rankIdentity, bool) {
	if m == nil {
		return rankIdentity{}, false
	}
	r, ok := m.ByDevice[dev]
	return r, ok
}

func (m *multiRankInfo) rankFor(pid uint32, journal string, dev uint32) (rankIdentity, bool) {
	if m == nil {
		return rankIdentity{}, false
	}
	if pid != 0 {
		if r, ok := m.ByPID[pid]; ok {
			return r, true
		}
	}
	if journal != "" {
		if r, ok := m.ByJournal[journal]; ok {
			return r, true
		}
	}
	r, ok := m.ByDevice[dev]
	return r, ok
}

func (m *multiRankInfo) rankIndexFor(pid uint32, journal string, dev uint32) (int, bool) {
	if m == nil {
		return -1, false
	}
	if pid != 0 {
		for i, r := range m.Ranks {
			if r.PID == pid {
				return i, true
			}
		}
	}
	if journal != "" {
		for i, r := range m.Ranks {
			if r.Journal == journal {
				return i, true
			}
		}
	}
	for i, r := range m.Ranks {
		if r.DeviceID == dev {
			return i, true
		}
	}
	return -1, false
}

// timelineRankStat holds per-rank GPU duty and exposed NVLink collective stats.
type timelineRankStat struct {
	TPRank         int     `json:"tp_rank"`
	LocalRank      int     `json:"local_rank"`
	WorldSize      int     `json:"world_size"`
	DeviceID       uint32  `json:"device_id"`
	GPUUUID        string  `json:"gpu_uuid,omitempty"`
	PID            uint32  `json:"pid,omitempty"`
	Label          string  `json:"label"`
	BusyNanos      int64   `json:"busy_ns"`
	DutyPct        float64 `json:"duty_pct"`
	CommNanos      int64   `json:"comm_ns"`
	ExposedCommNs  int64   `json:"exposed_comm_ns"`
	ExposedCommPct float64 `json:"exposed_comm_pct"`
	KernelCount    int     `json:"kernel_count"`
	CommCount      int     `json:"comm_count"`
}

// timelineSkewEvent represents one matched cross-rank collective barrier with
// arrival skew (max(start_r) - min(start_r)) and straggler attribution.
type timelineSkewEvent struct {
	Op                  string `json:"op"`
	Kernel              string `json:"kernel"`
	Label               string `json:"label"`
	Start               int64  `json:"start_ns"`     // earliest rank arrival (relative to origin)
	MaxStart            int64  `json:"max_start_ns"` // straggler rank arrival (relative to origin)
	End                 int64  `json:"end_ns"`       // latest rank completion (relative to origin)
	SkewNanos           int64  `json:"skew_ns"`
	SkewText            string `json:"skew_text"`
	EarlyRank           int    `json:"early_rank"`
	StragglerRank       int    `json:"straggler_rank"`
	StragglerDevice     uint32 `json:"straggler_device"`
	StragglerPID        uint32 `json:"straggler_pid,omitempty"`
	StragglerLabel      string `json:"straggler_label"`
	ParticipatingRanks  int    `json:"participating_ranks"`
	WorldSize           int    `json:"world_size"`
	NVTXScope           string `json:"nvtx_scope,omitempty"`
	StragglerHostLabel  string `json:"straggler_host_label,omitempty"`
	StragglerSiteID     string `json:"straggler_site_id,omitempty"`
	StragglerHostStart  int64  `json:"straggler_host_start_ns,omitempty"`
	StragglerHostEnd    int64  `json:"straggler_host_end_ns,omitempty"`
	StragglerIdleNanos  int64  `json:"straggler_idle_ns,omitempty"`
	StragglerGapStart   int64  `json:"straggler_gap_start_ns,omitempty"`
	StragglerGapEnd     int64  `json:"straggler_gap_end_ns,omitempty"`
	StragglerRefID      string `json:"straggler_ref_id,omitempty"`
}

// isCollectiveKernelName reports whether a lowercased CUDA kernel name is a
// collective / NVLink communication kernel, including NCCL and GB300/SGLang
// custom NVLink / Multimem / NVLS / symmetric-memory collectives.
func isCollectiveKernelName(low string) bool {
	// Exclude metadata preparation kernels (e.g. moeA2APrepareDispatchKernel,
	// moeA2APrepareCombineKernel) so they are not counted as collectives.
	if strings.Contains(low, "prepare_dispatch") ||
		strings.Contains(low, "prepare_combine") ||
		strings.Contains(low, "preparedispatch") ||
		strings.Contains(low, "preparecombine") {
		return false
	}
	return strings.Contains(low, "nccl") ||
		strings.Contains(low, "nvshmem") ||
		strings.Contains(low, "deep_ep") ||
		strings.Contains(low, "allreduce") ||
		strings.Contains(low, "all_reduce") ||
		strings.Contains(low, "allgather") ||
		strings.Contains(low, "all_gather") ||
		strings.Contains(low, "reducescatter") ||
		strings.Contains(low, "reduce_scatter") ||
		strings.Contains(low, "alltoall") ||
		strings.Contains(low, "all_to_all") ||
		strings.Contains(low, "all2all") ||
		strings.Contains(low, "moe_a2a") ||
		strings.Contains(low, "moea2a") ||
		strings.Contains(low, "moe_alltoall") ||
		strings.Contains(low, "moealltoall") ||
		strings.Contains(low, "ep_dispatch") ||
		strings.Contains(low, "ep_combine") ||
		strings.Contains(low, "low_latency_dispatch") ||
		strings.Contains(low, "low_latency_combine") ||
		strings.Contains(low, "cached_notify_dispatch") ||
		strings.Contains(low, "cached_notify_combine") ||
		strings.Contains(low, "internode_ll") ||
		strings.Contains(low, "a2a_dispatch") ||
		strings.Contains(low, "a2a_combine") ||
		strings.Contains(low, "custom_all_reduce") ||
		strings.Contains(low, "custom_ar_") ||
		strings.Contains(low, "2shot_pull") ||
		strings.Contains(low, "two_shot") ||
		strings.Contains(low, "cross_device_reduce") ||
		strings.Contains(low, "multimem") ||
		strings.Contains(low, "nvls") ||
		strings.Contains(low, "symm_mem") ||
		strings.Contains(low, "mscclpp") ||
		strings.Contains(low, "broadcast")
}

// collectiveOpShortName extracts a concise collective operation name for
// Cross-Rank Skew labels (e.g. "AllReduce", "AllGather", "ReduceScatter").
func collectiveOpShortName(name string) string {
	low := strings.ToLower(name)
	switch {
	case strings.Contains(low, "allreduce") || strings.Contains(low, "all_reduce") || strings.Contains(low, "cross_device_reduce"):
		return "AllReduce"
	case strings.Contains(low, "allgather") || strings.Contains(low, "all_gather"):
		return "AllGather"
	case strings.Contains(low, "reducescatter") || strings.Contains(low, "reduce_scatter"):
		return "ReduceScatter"
	case strings.Contains(low, "alltoall") || strings.Contains(low, "all_to_all"):
		return "AllToAll"
	case strings.Contains(low, "broadcast"):
		return "Broadcast"
	case strings.Contains(low, "multimem") || strings.Contains(low, "nvls"):
		return "NVLS Collective"
	default:
		return "Collective"
	}
}

func formatSkewDuration(ns int64) string {
	switch {
	case ns <= 0:
		return "0 ns"
	case ns < 1_000:
		return fmt.Sprintf("%d ns", ns)
	case ns < 1_000_000:
		if ns%1_000 == 0 {
			return fmt.Sprintf("%d us", ns/1_000)
		}
		return fmt.Sprintf("%.1f us", float64(ns)/1e3)
	case ns < 1_000_000_000:
		return fmt.Sprintf("%.2f ms", float64(ns)/1e6)
	default:
		return fmt.Sprintf("%.2f s", float64(ns)/1e9)
	}
}

func formatRankLabel(tpRank int, deviceID uint32) string {
	return fmt.Sprintf("TP Rank %d (GPU %d)", tpRank, deviceID)
}

// ---------------------------------------------------------------------------
// Per-rank & GPU identity extraction

type rawRankMeta struct {
	TPRank    *int              `json:"tp_rank,omitempty"`
	Rank      *int              `json:"rank,omitempty"`
	LocalRank *int              `json:"local_rank,omitempty"`
	WorldSize int               `json:"world_size,omitempty"`
	TPSize    int               `json:"tp_size,omitempty"`
	DeviceID  *uint32           `json:"device_id,omitempty"`
	Device    *uint32           `json:"device,omitempty"`
	GPUIndex  *uint32           `json:"gpu_index,omitempty"`
	GPUUUID   string            `json:"gpu_uuid,omitempty"`
	UUID      string            `json:"uuid,omitempty"`
	PID       uint32            `json:"pid,omitempty"`
	Process   uint32            `json:"process,omitempty"`
	Journal   string            `json:"journal,omitempty"`
	Command   string            `json:"command,omitempty"`
	Env       map[string]string `json:"env,omitempty"`
}

// resolveMultiRankFromRecords extracts and infers per-rank and GPU identity
// from capture metadata, process signals, and decoded timeline.Records.
func resolveMultiRankFromRecords(cap *cudaprof.Capture, records timeline.Records, procMap map[uint32]hostProcessInfo) *multiRankInfo {
	b := newMultiRankBuilder()
	b.ingestCaptureMetadata(cap)
	b.ingestProcessMap(procMap)

	journalPID := make(map[string]uint32)
	for _, j := range records.Journals {
		if j.Name != "" && j.Process != 0 {
			journalPID[j.Name] = uint32(j.Process)
		}
	}
	for _, c := range records.Calls {
		if c.Journal != "" && c.Process != 0 {
			if _, ok := journalPID[c.Journal]; !ok {
				journalPID[c.Journal] = c.Process
			}
		}
	}
	for _, r := range records.Ranges {
		if r.Journal != "" && r.Process != 0 {
			if _, ok := journalPID[r.Journal]; !ok {
				journalPID[r.Journal] = r.Process
			}
		}
	}
	for _, a := range records.Activities {
		if a.Start < 0 || a.End <= a.Start {
			continue
		}
		pid := journalPID[a.Journal]
		b.observeDevice(a.Device, pid, a.Journal)
	}
	for _, g := range records.Graphs {
		if g.Start < 0 || g.End <= g.Start {
			continue
		}
		pid := journalPID[g.Journal]
		b.observeDevice(g.Device, pid, g.Journal)
	}
	return b.finalize()
}

// resolveMultiRankFromTraceRecords extracts and infers per-rank and GPU
// identity from capture metadata, process signals, and export traceRecords.
func resolveMultiRankFromTraceRecords(cap *cudaprof.Capture, records []traceRecord, procMap map[uint32]hostProcessInfo) *multiRankInfo {
	b := newMultiRankBuilder()
	b.ingestCaptureMetadata(cap)
	b.ingestProcessMap(procMap)

	journalPID := make(map[string]uint32)
	for _, r := range records {
		pid := r.rec.ProcessID
		if pid == 0 && r.process != 0 {
			pid = uint32(r.process)
		}
		if r.journal != "" && pid != 0 {
			if _, ok := journalPID[r.journal]; !ok {
				journalPID[r.journal] = pid
			}
		}
	}
	for _, r := range records {
		if r.kind != trackDevice {
			continue
		}
		if r.rec.Kind != cupti.ActivityKindKernel && r.rec.Kind != cupti.ActivityKindConcurrentKernel &&
			r.rec.Kind != cupti.ActivityKindGraphTrace && r.rec.Kind != cupti.ActivityKindMemcpy &&
			r.rec.Kind != cupti.ActivityKindMemset {
			continue
		}
		pid := r.rec.ProcessID
		if pid == 0 && r.process != 0 {
			pid = uint32(r.process)
		}
		if pid == 0 {
			pid = journalPID[r.journal]
		}
		b.observeDevice(r.rec.DeviceID, pid, r.journal)
	}
	return b.finalize()
}

type multiRankBuilder struct {
	worldSize    int
	explicitRank bool
	byDevice     map[uint32]*rankIdentity
	byPID        map[uint32]*rankIdentity
	byJournal    map[string]*rankIdentity
	deviceUUID   map[uint32]string
	pidToDevice  map[uint32]uint32
	pidToJournal map[uint32]string
	journalToDev map[string]uint32
	devPIDs      map[uint32]map[uint32]bool
	observedDevs map[uint32]bool
	pendingMetas []rankIdentity
}

func newMultiRankBuilder() *multiRankBuilder {
	return &multiRankBuilder{
		byDevice:     make(map[uint32]*rankIdentity),
		byPID:        make(map[uint32]*rankIdentity),
		byJournal:    make(map[string]*rankIdentity),
		deviceUUID:   make(map[uint32]string),
		pidToDevice:  make(map[uint32]uint32),
		pidToJournal: make(map[uint32]string),
		journalToDev: make(map[string]uint32),
		devPIDs:      make(map[uint32]map[uint32]bool),
		observedDevs: make(map[uint32]bool),
	}
}

func (b *multiRankBuilder) observeDevice(dev uint32, pid uint32, journal string) {
	b.observedDevs[dev] = true
	if pid != 0 {
		if _, ok := b.pidToDevice[pid]; !ok {
			b.pidToDevice[pid] = dev
		}
		if b.devPIDs[dev] == nil {
			b.devPIDs[dev] = make(map[uint32]bool)
		}
		b.devPIDs[dev][pid] = true
		if journal != "" {
			if _, ok := b.pidToJournal[pid]; !ok {
				b.pidToJournal[pid] = journal
			}
		}
	}
	if journal != "" {
		if _, ok := b.journalToDev[journal]; !ok {
			b.journalToDev[journal] = dev
		}
	}
}

func (b *multiRankBuilder) addRawMeta(rm rawRankMeta) {
	id := rankIdentity{}
	if rm.TPRank != nil {
		id.TPRank = *rm.TPRank
		id.hasRank = true
	} else if rm.Rank != nil {
		id.TPRank = *rm.Rank
		id.hasRank = true
	}
	if rm.LocalRank != nil {
		id.LocalRank = *rm.LocalRank
		if !id.hasRank {
			id.TPRank = *rm.LocalRank
			id.hasRank = true
		}
	} else if id.hasRank {
		id.LocalRank = id.TPRank
	}
	if rm.WorldSize > b.worldSize {
		b.worldSize = rm.WorldSize
	}
	if rm.TPSize > b.worldSize {
		b.worldSize = rm.TPSize
	}
	id.WorldSize = rm.WorldSize
	if id.WorldSize == 0 {
		id.WorldSize = rm.TPSize
	}
	switch {
	case rm.DeviceID != nil:
		id.DeviceID = *rm.DeviceID
		id.hasDevice = true
	case rm.Device != nil:
		id.DeviceID = *rm.Device
		id.hasDevice = true
	case rm.GPUIndex != nil:
		id.DeviceID = *rm.GPUIndex
		id.hasDevice = true
	}
	id.GPUUUID = rm.GPUUUID
	if id.GPUUUID == "" {
		id.GPUUUID = rm.UUID
	}
	id.PID = rm.PID
	if id.PID == 0 {
		id.PID = rm.Process
	}
	id.Journal = rm.Journal

	if len(rm.Env) > 0 {
		b.applyEnvToIdentity(&id, rm.Env)
	}
	if rm.Command != "" {
		if name := readableProcessName(rm.Command); name != "" {
			id.ProcessName = name
		}
		b.applyTextToIdentity(&id, rm.Command)
	}
	if id.hasDevice && id.GPUUUID != "" {
		b.deviceUUID[id.DeviceID] = id.GPUUUID
	}
	if id.hasRank {
		b.explicitRank = true
	}
	if id.hasRank || id.hasDevice || id.PID != 0 || id.Journal != "" || id.GPUUUID != "" {
		b.pendingMetas = append(b.pendingMetas, id)
	}
}

func (b *multiRankBuilder) applyEnvToIdentity(id *rankIdentity, env map[string]string) {
	parseIntEnv := func(keys ...string) (int, bool) {
		for _, k := range keys {
			if v, ok := env[k]; ok && strings.TrimSpace(v) != "" {
				if n, err := strconv.Atoi(strings.TrimSpace(v)); err == nil && n >= 0 {
					return n, true
				}
			}
		}
		return 0, false
	}
	if !id.hasRank {
		if r, ok := parseIntEnv("TP_RANK", "SGLANG_TP_RANK", "RANK", "OMPI_COMM_WORLD_RANK", "PMI_RANK"); ok {
			id.TPRank = r
			id.hasRank = true
		}
	}
	if lr, ok := parseIntEnv("LOCAL_RANK", "OMPI_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID"); ok {
		id.LocalRank = lr
		if !id.hasRank {
			id.TPRank = lr
			id.hasRank = true
		}
	}
	if ws, ok := parseIntEnv("WORLD_SIZE", "TP_SIZE", "SGLANG_TP_SIZE", "OMPI_COMM_WORLD_SIZE"); ok && ws > 0 {
		if ws > id.WorldSize {
			id.WorldSize = ws
		}
		if ws > b.worldSize {
			b.worldSize = ws
		}
	}
	if !id.hasDevice {
		if d, ok := parseIntEnv("DEVICE_ID", "CUDA_DEVICE", "GPU_ID"); ok {
			id.DeviceID = uint32(d)
			id.hasDevice = true
		} else if vis := strings.TrimSpace(env["CUDA_VISIBLE_DEVICES"]); vis != "" {
			parts := strings.Split(vis, ",")
			idx := id.LocalRank
			if len(parts) == 1 {
				idx = 0
			}
			if idx >= 0 && idx < len(parts) {
				tok := strings.TrimSpace(parts[idx])
				if n, err := strconv.Atoi(tok); err == nil && n >= 0 {
					id.DeviceID = uint32(n)
					id.hasDevice = true
				} else if strings.HasPrefix(tok, "GPU-") && id.GPUUUID == "" {
					id.GPUUUID = tok
				}
			}
		}
	}
	if id.GPUUUID == "" {
		if u := strings.TrimSpace(env["GPU_UUID"]); u != "" {
			id.GPUUUID = u
		}
	}
}

func (b *multiRankBuilder) applyTextToIdentity(id *rankIdentity, text string) {
	tp, lr, ws, dev, uuid, hasRank, hasDev := parseRankFromText(text)
	if hasRank && !id.hasRank {
		id.TPRank = tp
		id.LocalRank = lr
		id.hasRank = true
	}
	if ws > id.WorldSize {
		id.WorldSize = ws
	}
	if ws > b.worldSize {
		b.worldSize = ws
	}
	if hasDev && !id.hasDevice {
		id.DeviceID = dev
		id.hasDevice = true
	}
	if uuid != "" && id.GPUUUID == "" {
		id.GPUUUID = uuid
	}
}

func (b *multiRankBuilder) ingestCaptureMetadata(cap *cudaprof.Capture) {
	if cap == nil {
		return
	}
	// 1. Dedicated rank metadata files if present.
	for _, name := range []string{"rank-metadata.json", "ranks.json", "multirank.json"} {
		data, ok := cap.Files[name]
		if !ok || len(data) == 0 {
			continue
		}
		var list []rawRankMeta
		if err := json.Unmarshal(data, &list); err == nil && len(list) > 0 {
			for _, rm := range list {
				b.addRawMeta(rm)
			}
			continue
		}
		var wrapped struct {
			WorldSize int           `json:"world_size"`
			TPSize    int           `json:"tp_size"`
			Ranks     []rawRankMeta `json:"ranks"`
			Workers   []rawRankMeta `json:"workers"`
		}
		if err := json.Unmarshal(data, &wrapped); err == nil {
			if wrapped.WorldSize > b.worldSize {
				b.worldSize = wrapped.WorldSize
			}
			if wrapped.TPSize > b.worldSize {
				b.worldSize = wrapped.TPSize
			}
			for _, rm := range wrapped.Ranks {
				b.addRawMeta(rm)
			}
			for _, rm := range wrapped.Workers {
				b.addRawMeta(rm)
			}
		}
	}

	// 2. capture-status.json: worker_generations, target_environment (env, devices/gpus, ranks).
	if data, ok := cap.Files["capture-status.json"]; ok && len(data) > 0 {
		var env struct {
			Status struct {
				TargetPID         uint32 `json:"target_pid"`
				WorkerGenerations []struct {
					Process uint64            `json:"process"`
					Command string            `json:"command"`
					Env     map[string]string `json:"env"`
					TPRank  *int              `json:"tp_rank"`
					Device  *uint32           `json:"device_id"`
					GPUUUID string            `json:"gpu_uuid"`
				} `json:"worker_generations"`
				TargetEnvironment *struct {
					WorldSize int               `json:"world_size"`
					TPSize    int               `json:"tp_size"`
					Env       map[string]string `json:"env"`
					Ranks     []rawRankMeta     `json:"ranks"`
					Devices   []struct {
						ID      *uint32 `json:"device_id"`
						Index   *uint32 `json:"index"`
						UUID    string  `json:"uuid"`
						GPUUUID string  `json:"gpu_uuid"`
					} `json:"devices"`
					GPUs []struct {
						ID      *uint32 `json:"device_id"`
						Index   *uint32 `json:"index"`
						UUID    string  `json:"uuid"`
						GPUUUID string  `json:"gpu_uuid"`
					} `json:"gpus"`
				} `json:"target_environment"`
			} `json:"status"`
		}
		if err := json.Unmarshal(data, &env); err == nil {
			if te := env.Status.TargetEnvironment; te != nil {
				if te.WorldSize > b.worldSize {
					b.worldSize = te.WorldSize
				}
				if te.TPSize > b.worldSize {
					b.worldSize = te.TPSize
				}
				for _, rm := range te.Ranks {
					b.addRawMeta(rm)
				}
				if len(te.Env) > 0 {
					rm := rawRankMeta{PID: env.Status.TargetPID, Env: te.Env}
					b.addRawMeta(rm)
				}
				for _, d := range te.Devices {
					uuid := d.GPUUUID
					if uuid == "" {
						uuid = d.UUID
					}
					if uuid == "" {
						continue
					}
					if d.ID != nil {
						b.deviceUUID[*d.ID] = uuid
					} else if d.Index != nil {
						b.deviceUUID[*d.Index] = uuid
					}
				}
				for _, d := range te.GPUs {
					uuid := d.GPUUUID
					if uuid == "" {
						uuid = d.UUID
					}
					if uuid == "" {
						continue
					}
					if d.ID != nil {
						b.deviceUUID[*d.ID] = uuid
					} else if d.Index != nil {
						b.deviceUUID[*d.Index] = uuid
					}
				}
			}
			for _, wg := range env.Status.WorkerGenerations {
				if wg.Process == 0 && wg.Command == "" && wg.TPRank == nil && len(wg.Env) == 0 {
					continue
				}
				b.addRawMeta(rawRankMeta{
					PID:      uint32(wg.Process),
					Command:  wg.Command,
					Env:      wg.Env,
					TPRank:   wg.TPRank,
					DeviceID: wg.Device,
					GPUUUID:  wg.GPUUUID,
				})
			}
		}
		// Also read process_completeness.generations (populated by f503516ee6
		// with refreshed setproctitle command lines such as sglang::scheduler_TP0).
		status := captureExportStatus(cap)
		pc := status.ProcessCompleteness
		if pc == nil {
			pc = deriveProcessCompleteness(status)
		}
		if pc != nil {
			for _, g := range pc.Generations {
				if g.Process == 0 || g.Command == "" {
					continue
				}
				b.addRawMeta(rawRankMeta{
					PID:     uint32(g.Process),
					Command: g.Command,
				})
			}
		}
	}
}

func (b *multiRankBuilder) ingestProcessMap(procMap map[uint32]hostProcessInfo) {
	for pid, p := range procMap {
		if p.Name == "" {
			continue
		}
		tp, lr, ws, dev, uuid, hasRank, hasDev := parseRankFromText(p.Name)
		if !hasRank && !hasDev && uuid == "" {
			continue
		}
		rm := rawRankMeta{PID: pid, WorldSize: ws, GPUUUID: uuid}
		if hasRank {
			rm.TPRank = &tp
			rm.LocalRank = &lr
		}
		if hasDev {
			rm.DeviceID = &dev
		}
		b.addRawMeta(rm)
	}
}

func (b *multiRankBuilder) finalize() *multiRankInfo {
	// Detect single-GPU (or shared-device) multi-process captures such as GB10 TP4,
	// where multiple worker PIDs share the same device ID.
	sharedDeviceMultiProcess := false
	for _, pids := range b.devPIDs {
		if len(pids) > 1 {
			sharedDeviceMultiProcess = true
			break
		}
	}
	if sharedDeviceMultiProcess {
		return b.finalizeSharedDeviceMultiProcess()
	}

	// Resolve any pending metadata records onto devices.
	for _, m := range b.pendingMetas {
		if !m.hasDevice {
			if m.PID != 0 {
				if dev, ok := b.pidToDevice[m.PID]; ok {
					m.DeviceID = dev
					m.hasDevice = true
				}
			}
		}
		if !m.hasDevice && m.Journal != "" {
			if dev, ok := b.journalToDev[m.Journal]; ok {
				m.DeviceID = dev
				m.hasDevice = true
			}
		}
		if !m.hasDevice && m.hasRank {
			// Fall back to DeviceID == LocalRank when no explicit device mapping exists.
			m.DeviceID = uint32(m.LocalRank)
			m.hasDevice = true
		}
		if !m.hasDevice {
			continue
		}
		cur := b.byDevice[m.DeviceID]
		if cur == nil {
			cp := m
			b.byDevice[m.DeviceID] = &cp
			cur = &cp
		} else {
			if m.hasRank && !cur.hasRank {
				cur.TPRank = m.TPRank
				cur.LocalRank = m.LocalRank
				cur.hasRank = true
			}
			if m.WorldSize > cur.WorldSize {
				cur.WorldSize = m.WorldSize
			}
			if m.GPUUUID != "" && cur.GPUUUID == "" {
				cur.GPUUUID = m.GPUUUID
			}
			if m.PID != 0 && cur.PID == 0 {
				cur.PID = m.PID
			}
			if m.Journal != "" && cur.Journal == "" {
				cur.Journal = m.Journal
			}
			if m.ProcessName != "" && cur.ProcessName == "" {
				cur.ProcessName = m.ProcessName
			}
		}
		if cur.PID != 0 {
			b.byPID[cur.PID] = cur
		}
		if cur.Journal != "" {
			b.byJournal[cur.Journal] = cur
		}
	}

	// Ensure every observed GPU device has an entry when multi-GPU or explicit ranks exist.
	allDevs := make(map[uint32]bool)
	for d := range b.observedDevs {
		allDevs[d] = true
	}
	for d := range b.byDevice {
		allDevs[d] = true
	}
	if len(allDevs) < 2 && !b.explicitRank {
		return nil
	}

	devList := make([]uint32, 0, len(allDevs))
	for d := range allDevs {
		devList = append(devList, d)
	}
	sort.Slice(devList, func(i, j int) bool { return devList[i] < devList[j] })

	worldSize := b.worldSize
	if len(devList) > worldSize {
		worldSize = len(devList)
	}

	// Reverse-map device -> PID/journal from observed calls/activities if missing.
	devToPID := make(map[uint32]uint32)
	for pid, dev := range b.pidToDevice {
		if existing, ok := devToPID[dev]; !ok || pid < existing {
			devToPID[dev] = pid
		}
	}
	devToJournal := make(map[uint32]string)
	for j, dev := range b.journalToDev {
		if existing, ok := devToJournal[dev]; !ok || j < existing {
			devToJournal[dev] = j
		}
	}

	info := &multiRankInfo{
		WorldSize: worldSize,
		ByDevice:  make(map[uint32]rankIdentity, len(devList)),
		ByPID:     make(map[uint32]rankIdentity, len(devList)),
		ByJournal: make(map[string]rankIdentity, len(devList)),
	}

	for idx, dev := range devList {
		cur := b.byDevice[dev]
		var id rankIdentity
		if cur != nil {
			id = *cur
		} else {
			id = rankIdentity{DeviceID: dev, hasDevice: true}
		}
		if !id.hasRank {
			id.TPRank = idx
			id.LocalRank = idx
			id.hasRank = true
		}
		if id.WorldSize < worldSize {
			id.WorldSize = worldSize
		}
		if id.GPUUUID == "" {
			id.GPUUUID = b.deviceUUID[dev]
		}
		if id.PID == 0 {
			id.PID = devToPID[dev]
		}
		if id.Journal == "" {
			id.Journal = devToJournal[dev]
		}
		if id.ProcessName != "" {
			id.Label = fmt.Sprintf("%s (GPU %d)", id.ProcessName, id.DeviceID)
		} else {
			id.Label = formatRankLabel(id.TPRank, id.DeviceID)
		}
		info.Ranks = append(info.Ranks, id)
		info.ByDevice[id.DeviceID] = id
		if id.PID != 0 {
			info.ByPID[id.PID] = id
		}
		if id.Journal != "" {
			info.ByJournal[id.Journal] = id
		}
	}

	sort.Slice(info.Ranks, func(i, j int) bool {
		if info.Ranks[i].TPRank != info.Ranks[j].TPRank {
			return info.Ranks[i].TPRank < info.Ranks[j].TPRank
		}
		return info.Ranks[i].DeviceID < info.Ranks[j].DeviceID
	})
	return info
}

func (b *multiRankBuilder) finalizeSharedDeviceMultiProcess() *multiRankInfo {
	byPIDMeta := make(map[uint32]*rankIdentity)
	byJournalMeta := make(map[string]*rankIdentity)
	mergeMeta := func(dst *rankIdentity, m rankIdentity) {
		if m.hasRank && !dst.hasRank {
			dst.TPRank = m.TPRank
			dst.LocalRank = m.LocalRank
			dst.hasRank = true
		}
		if m.WorldSize > dst.WorldSize {
			dst.WorldSize = m.WorldSize
		}
		if m.GPUUUID != "" && dst.GPUUUID == "" {
			dst.GPUUUID = m.GPUUUID
		}
		if m.Journal != "" && dst.Journal == "" {
			dst.Journal = m.Journal
		}
		if m.ProcessName != "" && dst.ProcessName == "" {
			dst.ProcessName = m.ProcessName
		}
	}
	for _, m := range b.pendingMetas {
		if m.PID != 0 {
			if cur := byPIDMeta[m.PID]; cur == nil {
				cp := m
				byPIDMeta[m.PID] = &cp
			} else {
				mergeMeta(cur, m)
			}
		}
		if m.Journal != "" {
			if cur := byJournalMeta[m.Journal]; cur == nil {
				cp := m
				byJournalMeta[m.Journal] = &cp
			} else {
				mergeMeta(cur, m)
			}
		}
	}

	type devPID struct {
		dev uint32
		pid uint32
	}
	var pairs []devPID
	for dev, pids := range b.devPIDs {
		for pid := range pids {
			pairs = append(pairs, devPID{dev: dev, pid: pid})
		}
	}
	if len(pairs) < 2 {
		return nil
	}
	sort.Slice(pairs, func(i, j int) bool {
		if pairs[i].dev != pairs[j].dev {
			return pairs[i].dev < pairs[j].dev
		}
		return pairs[i].pid < pairs[j].pid
	})

	worldSize := b.worldSize
	if len(pairs) > worldSize {
		worldSize = len(pairs)
	}
	multiDev := len(b.observedDevs) > 1

	ranks := make([]rankIdentity, 0, len(pairs))
	for idx, dp := range pairs {
		id := rankIdentity{
			DeviceID:  dp.dev,
			PID:       dp.pid,
			Journal:   b.pidToJournal[dp.pid],
			GPUUUID:   b.deviceUUID[dp.dev],
			hasDevice: true,
		}
		if m := byPIDMeta[dp.pid]; m != nil {
			mergeMeta(&id, *m)
		}
		if id.Journal != "" {
			if m := byJournalMeta[id.Journal]; m != nil {
				mergeMeta(&id, *m)
			}
		}
		if !id.hasRank {
			id.TPRank = idx
			id.LocalRank = idx
		}
		if id.WorldSize < worldSize {
			id.WorldSize = worldSize
		}
		switch {
		case id.ProcessName != "":
			if multiDev {
				id.Label = fmt.Sprintf("%s (GPU %d)", id.ProcessName, id.DeviceID)
			} else {
				id.Label = id.ProcessName
			}
		case id.hasRank:
			if multiDev {
				id.Label = formatRankLabel(id.TPRank, id.DeviceID)
			} else {
				id.Label = fmt.Sprintf("TP Rank %d (pid %d)", id.TPRank, id.PID)
			}
		default:
			if multiDev {
				id.Label = fmt.Sprintf("pid%d (GPU %d)", id.PID, id.DeviceID)
			} else {
				id.Label = fmt.Sprintf("pid%d", id.PID)
			}
		}
		ranks = append(ranks, id)
	}

	sort.Slice(ranks, func(i, j int) bool {
		if ranks[i].hasRank != ranks[j].hasRank {
			return ranks[i].hasRank
		}
		if ranks[i].TPRank != ranks[j].TPRank {
			return ranks[i].TPRank < ranks[j].TPRank
		}
		if ranks[i].ProcessName != ranks[j].ProcessName {
			return ranks[i].ProcessName < ranks[j].ProcessName
		}
		if ranks[i].DeviceID != ranks[j].DeviceID {
			return ranks[i].DeviceID < ranks[j].DeviceID
		}
		return ranks[i].PID < ranks[j].PID
	})

	info := &multiRankInfo{
		WorldSize: worldSize,
		Ranks:     ranks,
		ByDevice:  make(map[uint32]rankIdentity, len(b.observedDevs)),
		ByPID:     make(map[uint32]rankIdentity, len(ranks)),
		ByJournal: make(map[string]rankIdentity, len(ranks)),
	}
	for _, id := range ranks {
		if _, exists := info.ByDevice[id.DeviceID]; !exists {
			info.ByDevice[id.DeviceID] = id
		}
		if id.PID != 0 {
			info.ByPID[id.PID] = id
		}
		if id.Journal != "" {
			info.ByJournal[id.Journal] = id
		}
	}
	return info
}

// applyMultiRankToProcesses updates TP worker process entries in procMap so
// they display cleanly as "TP Rank 0 (GPU 0)" .. "TP Rank N-1 (GPU N-1)"
// instead of opaque "PID N" when multi-rank metadata is present.
func applyMultiRankToProcesses(procMap map[uint32]hostProcessInfo, mr *multiRankInfo) {
	if mr == nil || !mr.active() || len(procMap) == 0 {
		return
	}
	for pid, r := range mr.ByPID {
		p, ok := procMap[pid]
		if !ok {
			continue
		}
		// Never overwrite pure Tokenizer/Detokenizer/Scheduler roles unless they have no CUDA.
		if (p.Role == "Tokenizer" || p.Role == "Detokenizer" || p.Role == "Scheduler") && !strings.Contains(strings.ToLower(p.Name), "tp") {
			continue
		}
		tp := r.TPRank
		lr := r.LocalRank
		dev := r.DeviceID
		p.Role = fmt.Sprintf("TP Rank %d", r.TPRank)
		p.Label = r.Label
		p.TPRank = &tp
		p.LocalRank = &lr
		p.WorldSize = r.WorldSize
		p.DeviceID = &dev
		p.GPUUUID = r.GPUUUID
		procMap[pid] = p
	}
}

// parseRankFromText extracts rank/world/device/GPU UUID hints from process
// names, command lines, or env-style tokens (e.g. "sglang::tp_worker_2",
// "--tp-rank 2 --tp-size 4", "TP_RANK=1 LOCAL_RANK=1 GPU-1234").
func parseRankFromText(text string) (tpRank, localRank, worldSize int, deviceID uint32, gpuUUID string, hasRank, hasDev bool) {
	if text == "" {
		return
	}
	// Extract GPU UUID if present (e.g. GPU-1234abcd-...).
	if idx := strings.Index(text, "GPU-"); idx >= 0 {
		rest := text[idx:]
		end := len(rest)
		for i := 0; i < len(rest); i++ {
			c := rest[i]
			if !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-') {
				end = i
				break
			}
		}
		if end > 4 {
			gpuUUID = rest[:end]
		}
	}

	low := strings.ToLower(text)
	// Tokenize on whitespace, commas, semicolons, slashes, colons (keeping '=' intact first).
	fields := strings.FieldsFunc(low, func(r rune) bool {
		return r == ' ' || r == '\t' || r == ',' || r == ';' || r == '(' || r == ')' || r == '[' || r == ']'
	})
	for i := 0; i < len(fields); i++ {
		f := fields[i]
		// Handle "--tp-rank 2" two-token flags.
		if i+1 < len(fields) {
			if n, err := strconv.Atoi(fields[i+1]); err == nil && n >= 0 {
				switch f {
				case "--tp-rank", "--tp_rank", "--rank":
					tpRank, localRank, hasRank = n, n, true
					i++
					continue
				case "--local-rank", "--local_rank":
					localRank = n
					if !hasRank {
						tpRank, hasRank = n, true
					}
					i++
					continue
				case "--tp-size", "--tp_size", "--world-size", "--world_size":
					if n > worldSize {
						worldSize = n
					}
					i++
					continue
				case "--device", "--device-id", "--gpu":
					deviceID, hasDev = uint32(n), true
					i++
					continue
				}
			}
		}

		// Handle key=value or key:value or key_N patterns inside token.
		if k, v, ok := strings.Cut(f, "="); ok {
			if n, err := strconv.Atoi(strings.TrimSpace(v)); err == nil && n >= 0 {
				switch strings.TrimLeft(k, "-") {
				case "tp_rank", "tp-rank", "sglang_tp_rank", "rank":
					tpRank, localRank, hasRank = n, n, true
				case "local_rank", "local-rank":
					localRank = n
					if !hasRank {
						tpRank, hasRank = n, true
					}
				case "world_size", "world-size", "tp_size", "tp-size", "tp":
					if n > worldSize {
						worldSize = n
					}
				case "device_id", "device", "gpu_id", "gpu":
					deviceID, hasDev = uint32(n), true
				}
			}
			continue
		}

		// Handle compact process names like "sglang::tp_worker_2", "sglang::tp_rank_1", "scheduler_tp3", "rank2".
		for _, prefix := range []string{"tp_rank_", "tp-rank-", "tp_rank:", "tp_worker_", "tp-worker-", "tp_worker:", "worker_rank_", "rank_", "rank-"} {
			if idx := strings.Index(f, prefix); idx >= 0 {
				if n, ok := leadingInt(f[idx+len(prefix):]); ok {
					tpRank, localRank, hasRank = n, n, true
					break
				}
			}
		}
		if !hasRank {
			// Handle "tp0".."tp7" suffix after delimiter like "::tp2" or "_tp2" or exact "tp2".
			for _, sep := range []string{"::tp", "_tp", "-tp"} {
				if idx := strings.Index(f, sep); idx >= 0 {
					if n, ok := leadingInt(f[idx+len(sep):]); ok {
						tpRank, localRank, hasRank = n, n, true
						break
					}
				}
			}
		}
	}
	return
}

func leadingInt(s string) (int, bool) {
	end := 0
	for end < len(s) && s[end] >= '0' && s[end] <= '9' {
		end++
	}
	if end == 0 {
		return 0, false
	}
	n, err := strconv.Atoi(s[:end])
	if err != nil || n < 0 {
		return 0, false
	}
	return n, true
}

// ---------------------------------------------------------------------------
// Per-rank GPU duty & exposed NVLink collective time calculation

// computeRankStats computes per-rank GPU busy %, collective time, and exposed
// (non-overlapped) NVLink collective % across the unified timeline span.
// Maps are keyed by rank index in mr.Ranks so both multi-GPU and shared-GPU
// multi-process captures remain isolated per rank.
func computeRankStats(mr *multiRankInfo, span int64, rankAll, rankComm, rankComp map[int][]rawInterval, rankCounts, rankCommCounts map[int]int) []timelineRankStat {
	if mr == nil || !mr.active() {
		return nil
	}
	out := make([]timelineRankStat, 0, len(mr.Ranks))
	for idx, r := range mr.Ranks {
		allMerged := mergeRawIntervals(rankAll[idx])
		commMerged := mergeRawIntervals(rankComm[idx])
		compMerged := mergeRawIntervals(rankComp[idx])

		var busyNs, commNs int64
		for _, iv := range allMerged {
			busyNs += iv.end - iv.start
		}
		for _, iv := range commMerged {
			commNs += iv.end - iv.start
		}
		overlapNs := intervalOverlapNanos(commMerged, compMerged)
		exposedNs := commNs - overlapNs
		if exposedNs < 0 {
			exposedNs = 0
		}
		var dutyPct, exposedPct float64
		if span > 0 {
			dutyPct = float64(busyNs) * 100 / float64(span)
			if dutyPct > 100 {
				dutyPct = 100
			}
			exposedPct = float64(exposedNs) * 100 / float64(span)
			if exposedPct > 100 {
				exposedPct = 100
			}
		}
		out = append(out, timelineRankStat{
			TPRank:         r.TPRank,
			LocalRank:      r.LocalRank,
			WorldSize:      r.WorldSize,
			DeviceID:       r.DeviceID,
			GPUUUID:        r.GPUUUID,
			PID:            r.PID,
			Label:          r.Label,
			BusyNanos:      busyNs,
			DutyPct:        dutyPct,
			CommNanos:      commNs,
			ExposedCommNs:  exposedNs,
			ExposedCommPct: exposedPct,
			KernelCount:    rankCounts[idx],
			CommCount:      rankCommCounts[idx],
		})
	}
	return out
}

// intervalOverlapNanos returns the total overlapping duration between two
// sorted, disjoint interval slices in O(len(a)+len(b)).
func intervalOverlapNanos(a, b []rawInterval) int64 {
	var total int64
	i, j := 0, 0
	for i < len(a) && j < len(b) {
		s := a[i].start
		if b[j].start > s {
			s = b[j].start
		}
		e := a[i].end
		if b[j].end < e {
			e = b[j].end
		}
		if e > s {
			total += e - s
		}
		if a[i].end < b[j].end {
			i++
		} else {
			j++
		}
	}
	return total
}

// ---------------------------------------------------------------------------
// Cross-Rank Skew detection & straggler attribution

type collectiveArrival struct {
	rank      int
	device    uint32
	pid       uint32
	start     int64 // relative to origin
	end       int64 // relative to origin
	name      string
	op        string
	nvtxScope string
	refID     string
}

// computeCrossRankSkew matches collective barriers across ranks by overlapping
// time window / NVTX scope, computes arrival skew max(start_r)-min(start_r),
// identifies the straggler rank, and links to that rank's Host · Python or
// pre-barrier idle stall.
func computeCrossRankSkew(
	mr *multiRankInfo,
	arrivals []collectiveArrival,
	hostSpans []hostTimelineSpan,
	deviceMerged map[uint32][]rawInterval, // relative to origin
) []timelineSkewEvent {
	if mr == nil || !mr.active() || len(arrivals) < 2 {
		return nil
	}

	sorted := make([]collectiveArrival, len(arrivals))
	copy(sorted, arrivals)
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].start != sorted[j].start {
			return sorted[i].start < sorted[j].start
		}
		if sorted[i].rank != sorted[j].rank {
			return sorted[i].rank < sorted[j].rank
		}
		return sorted[i].end < sorted[j].end
	})

	type barrierCluster struct {
		op        string
		kernel    string
		nvtxScope string
		minStart  int64
		maxStart  int64
		maxEnd    int64
		byRank    map[int]collectiveArrival
	}

	var clusters []*barrierCluster
	for _, a := range sorted {
		var target *barrierCluster
		for ci := len(clusters) - 1; ci >= 0; ci-- {
			c := clusters[ci]
			if _, has := c.byRank[a.rank]; has {
				continue
			}
			if c.op != a.op && c.op != "Collective" && a.op != "Collective" {
				continue
			}
			overlaps := a.start <= c.maxEnd
			withinWindow := a.start <= c.maxEnd+skewBarrierWindowNanos
			sameNVTX := a.nvtxScope != "" && c.nvtxScope == a.nvtxScope && a.start-c.minStart <= skewNVTXWindowNanos
			if overlaps || withinWindow || sameNVTX {
				target = c
				break
			}
			if a.start-c.maxEnd > skewNVTXWindowNanos {
				break
			}
		}
		if target == nil {
			clusters = append(clusters, &barrierCluster{
				op:        a.op,
				kernel:    a.name,
				nvtxScope: a.nvtxScope,
				minStart:  a.start,
				maxStart:  a.start,
				maxEnd:    a.end,
				byRank:    map[int]collectiveArrival{a.rank: a},
			})
			continue
		}
		target.byRank[a.rank] = a
		if a.start < target.minStart {
			target.minStart = a.start
		}
		if a.start > target.maxStart {
			target.maxStart = a.start
		}
		if a.end > target.maxEnd {
			target.maxEnd = a.end
		}
		if target.nvtxScope == "" && a.nvtxScope != "" {
			target.nvtxScope = a.nvtxScope
		}
	}

	var events []timelineSkewEvent
	for _, c := range clusters {
		if len(c.byRank) < 2 {
			continue
		}
		earlyRank := -1
		stragglerRank := -1
		var earlyArr, stragglerArr collectiveArrival
		for r, arr := range c.byRank {
			if earlyRank == -1 || arr.start < earlyArr.start || (arr.start == earlyArr.start && r < earlyRank) {
				earlyRank = r
				earlyArr = arr
			}
			if stragglerRank == -1 || arr.start > stragglerArr.start || (arr.start == stragglerArr.start && r < stragglerRank) {
				stragglerRank = r
				stragglerArr = arr
			}
		}
		skewNs := stragglerArr.start - earlyArr.start
		skewText := formatSkewDuration(skewNs)
		stragglerLabel := fmt.Sprintf("Rank %d", stragglerRank)
		label := fmt.Sprintf("%s skew %s (straggler: %s)", c.op, skewText, stragglerLabel)

		ev := timelineSkewEvent{
			Op:                 c.op,
			Kernel:             c.kernel,
			Label:              label,
			Start:              c.minStart,
			MaxStart:           c.maxStart,
			End:                c.maxEnd,
			SkewNanos:          skewNs,
			SkewText:           skewText,
			EarlyRank:          earlyRank,
			StragglerRank:      stragglerRank,
			StragglerDevice:    stragglerArr.device,
			StragglerPID:       stragglerArr.pid,
			StragglerLabel:     stragglerLabel,
			ParticipatingRanks: len(c.byRank),
			WorldSize:          mr.WorldSize,
			NVTXScope:          c.nvtxScope,
			StragglerRefID:     stragglerArr.refID,
		}

		// Link to straggler rank's pre-barrier GPU idle gap.
		if merged := deviceMerged[stragglerArr.device]; len(merged) > 0 {
			if gs, ge, ok := findPreBarrierGap(merged, stragglerArr.start); ok {
				ev.StragglerGapStart = gs
				ev.StragglerGapEnd = ge
				ev.StragglerIdleNanos = ge - gs
			}
		}

		// Link to straggler rank's Host · Python (or Host · Go / API stall) span
		// overlapping the pre-barrier stall window [windowStart, stragglerArr.start].
		winStart := c.minStart - skewNs
		if ev.StragglerGapStart > 0 && ev.StragglerGapStart < winStart {
			winStart = ev.StragglerGapStart
		}
		if winStart < 0 {
			winStart = 0
		}
		if hs, ok := findStragglerHostSpan(hostSpans, stragglerArr.pid, winStart, stragglerArr.start); ok {
			ev.StragglerHostLabel = hs.Label
			ev.StragglerSiteID = hs.SiteID
			ev.StragglerHostStart = hs.Start
			ev.StragglerHostEnd = hs.End
		}

		events = append(events, ev)
	}

	if len(events) > skewMaxEvents {
		sort.Slice(events, func(i, j int) bool {
			if events[i].SkewNanos != events[j].SkewNanos {
				return events[i].SkewNanos > events[j].SkewNanos
			}
			return events[i].Start < events[j].Start
		})
		events = events[:skewMaxEvents]
	}
	sort.Slice(events, func(i, j int) bool {
		if events[i].Start != events[j].Start {
			return events[i].Start < events[j].Start
		}
		return events[i].End < events[j].End
	})
	return events
}

// findPreBarrierGap locates the idle gap on a device immediately preceding
// barrierStart (i.e. [prevBusyEnd, barrierStart]).
func findPreBarrierGap(merged []rawInterval, barrierStart int64) (gapStart, gapEnd int64, ok bool) {
	var prevEnd int64 = -1
	for _, iv := range merged {
		if iv.end <= barrierStart {
			prevEnd = iv.end
			continue
		}
		if iv.start >= barrierStart {
			break
		}
		// Barrier falls inside a merged interval (no gap before it).
		return 0, 0, false
	}
	if prevEnd >= 0 && barrierStart > prevEnd {
		return prevEnd, barrierStart, true
	}
	return 0, 0, false
}

// findStragglerHostSpan finds the best host span explaining a straggler rank's
// delayed arrival in [winStart, barrierStart], preferring spans belonging to
// stragglerPID.
func findStragglerHostSpan(spans []hostTimelineSpan, stragglerPID uint32, winStart, barrierStart int64) (hostTimelineSpan, bool) {
	var best hostTimelineSpan
	var bestScore int64
	found := false
	for _, s := range spans {
		if s.End <= winStart || s.Start >= barrierStart {
			continue
		}
		ovStart := s.Start
		if winStart > ovStart {
			ovStart = winStart
		}
		ovEnd := s.End
		if barrierStart < ovEnd {
			ovEnd = barrierStart
		}
		ov := ovEnd - ovStart
		if ov <= 0 {
			continue
		}
		score := ov
		if stragglerPID != 0 && s.Process == stragglerPID {
			score += 1_000_000_000 // strongly prefer the straggler's own PID
		}
		if !found || score > bestScore {
			best = s
			bestScore = score
			found = true
		}
	}
	return best, found
}

// attachMultiRank enriches tl with TP Rank 0..N-1 stream labels, per-rank GPU
// duty % & exposed NVLink comm % stats, and matched Cross-Rank Skew barriers.
func (tl *overviewTimeline) attachMultiRank(mr *multiRankInfo, records timeline.Records, links []timeline.Correlation) {
	if tl == nil || tl.Empty || mr == nil || !mr.active() {
		return
	}
	distinctDevs := make(map[uint32]bool)
	for _, r := range mr.Ranks {
		distinctDevs[r.DeviceID] = true
	}
	if len(distinctDevs) > 1 {
		tl.MultiDevice = true
	}
	tl.WorldSize = mr.WorldSize

	streamsPerRank := make(map[int]int)
	for _, st := range tl.Streams {
		if idx, ok := mr.rankIndexFor(st.Process, st.Journal, st.Device); ok {
			streamsPerRank[idx]++
		}
	}
	for i := range tl.Streams {
		st := &tl.Streams[i]
		if idx, ok := mr.rankIndexFor(st.Process, st.Journal, st.Device); ok {
			r := mr.Ranks[idx]
			tp := r.TPRank
			st.TPRank = &tp
			if st.ProcessName == "" && r.ProcessName != "" {
				st.ProcessName = r.ProcessName
			}
			if st.Process != 0 && !tl.MultiDevice {
				st.Label = fmt.Sprintf("%s · S%d", r.Label, st.Stream)
			} else if streamsPerRank[idx] <= 1 {
				st.Label = r.Label
			} else {
				st.Label = fmt.Sprintf("%s · S%d", r.Label, st.Stream)
			}
		}
	}
	sort.Slice(tl.Streams, func(i, j int) bool {
		ri, rj := int(tl.Streams[i].Device), int(tl.Streams[j].Device)
		if tl.Streams[i].TPRank != nil {
			ri = *tl.Streams[i].TPRank
		}
		if tl.Streams[j].TPRank != nil {
			rj = *tl.Streams[j].TPRank
		}
		if ri != rj {
			return ri < rj
		}
		if tl.Streams[i].Process != tl.Streams[j].Process {
			return tl.Streams[i].Process < tl.Streams[j].Process
		}
		if tl.Streams[i].Device != tl.Streams[j].Device {
			return tl.Streams[i].Device < tl.Streams[j].Device
		}
		return tl.Streams[i].Stream < tl.Streams[j].Stream
	})

	journalPID := make(map[string]uint32, len(records.Journals))
	for _, j := range records.Journals {
		if j.Name != "" && j.Process != 0 {
			journalPID[j.Name] = uint32(j.Process)
		}
	}

	rankAll := make(map[int][]rawInterval)
	rankComm := make(map[int][]rawInterval)
	rankComp := make(map[int][]rawInterval)
	rankCounts := make(map[int]int)
	rankCommCounts := make(map[int]int)
	deviceAll := make(map[uint32][]rawInterval)
	var arrivals []collectiveArrival

	for i, a := range records.Activities {
		if a.Start < 0 || a.End <= a.Start {
			continue
		}
		relStart := a.Start - tl.OriginNanos
		relEnd := a.End - tl.OriginNanos
		iv := rawInterval{start: relStart, end: relEnd}
		deviceAll[a.Device] = append(deviceAll[a.Device], iv)

		ridx, ok := mr.rankIndexFor(journalPID[a.Journal], a.Journal, a.Device)
		if !ok {
			continue
		}
		rankAll[ridx] = append(rankAll[ridx], iv)
		rankCounts[ridx]++

		fam := classifyOverviewKernelFamily(a.Subtype, a.Name)
		if fam == "comm" {
			rankComm[ridx] = append(rankComm[ridx], iv)
			rankCommCounts[ridx]++
			r := mr.Ranks[ridx]
			nvtxScope := ""
			if i < len(links) && links[i].Range >= 0 && links[i].Range < len(records.Ranges) {
				nvtxScope = formatScopeLabel(records.Ranges[links[i].Range].Name)
			}
			demName := demangleKernelName(a.Name)
			arrivals = append(arrivals, collectiveArrival{
				rank:      r.TPRank,
				device:    a.Device,
				pid:       r.PID,
				start:     relStart,
				end:       relEnd,
				name:      demName,
				op:        collectiveOpShortName(demName),
				nvtxScope: nvtxScope,
				refID:     overviewRefID(cudaprof.Reference{Journal: a.Journal, Kind: "activity", Index: i}),
			})
		} else {
			rankComp[ridx] = append(rankComp[ridx], iv)
		}
	}

	tl.Ranks = computeRankStats(mr, tl.SpanNanos, rankAll, rankComm, rankComp, rankCounts, rankCommCounts)

	deviceMerged := make(map[uint32][]rawInterval, len(deviceAll))
	for dev, ivs := range deviceAll {
		deviceMerged[dev] = mergeRawIntervals(ivs)
	}
	tl.SkewEvents = computeCrossRankSkew(mr, arrivals, tl.HostSpans, deviceMerged)
	if len(tl.SkewEvents) > 0 {
		tl.Summary.SkewBarrierCount = len(tl.SkewEvents)
		best := tl.SkewEvents[0]
		for _, ev := range tl.SkewEvents[1:] {
			if ev.SkewNanos > best.SkewNanos {
				best = ev
			}
		}
		tl.Summary.MaxSkewNanos = best.SkewNanos
		tl.Summary.MaxSkewText = best.SkewText
		tl.Summary.MaxSkewStraggler = best.StragglerLabel
	}
}
