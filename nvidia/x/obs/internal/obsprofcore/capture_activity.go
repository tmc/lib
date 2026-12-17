package obsprofcore

import (
	"cmp"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"sort"
	"strconv"

	"github.com/google/pprof/profile"
)

// ActivityRecord represents a parsed GPU activity record (kernel execution or memory copy)
// from a CUPTI journal or execution capture.
type ActivityRecord struct {
	Process             uint64    `json:"process,omitempty"`
	Subtype             string    `json:"subtype"`
	Name                string    `json:"name,omitempty"`
	Valid               bool      `json:"valid"`
	Start               uint64    `json:"start"`
	End                 uint64    `json:"end"`
	Bytes               uint64    `json:"bytes,omitempty"`
	Queued              uint64    `json:"queued,omitempty"`
	Submitted           uint64    `json:"submitted,omitempty"`
	CopyKind            uint8     `json:"copy_kind,omitempty"`
	Device              uint32    `json:"device"`
	Context             uint32    `json:"context,omitempty"`
	Stream              uint32    `json:"stream,omitempty"`
	Correlation         uint32    `json:"correlation,omitempty"`
	RuntimeCorrelation  uint32    `json:"runtime_correlation,omitempty"`
	GridDim             [3]uint32 `json:"grid,omitempty"`
	BlockDim            [3]uint32 `json:"block,omitempty"`
	RegistersPerThread  uint32    `json:"registers_per_thread,omitempty"`
	DynamicSharedMemory uint32    `json:"dynamic_shared_memory,omitempty"`
	GraphID             uint32    `json:"graph_id,omitempty"`
	GraphNodeID         uint64    `json:"graph_node_id,omitempty"`

	// ModuleID is the driver's number for the module the kernel was loaded
	// from, or zero when the producer could not tell. A kernel activity
	// record names only the kernel, so two builds of one graph produce
	// records that are otherwise identical; this is what charges a sample to
	// the build that ran.
	ModuleID uint32 `json:"module_id,omitempty"`

	// ModuleSHA256 is the hex sha256 of the stored image of module ModuleID,
	// stamped by the reader after the capture, or empty when the image was
	// not stored or the kernel has no module. ModuleID is a number the driver
	// reuses from run to run; this names the exact code that ran.
	ModuleSHA256 string `json:"module_sha256,omitempty"`

	// Cluster and the fields after it are the rest of a kernel's launch
	// geometry. Cluster is nil when the producer did not report them, which
	// an older agent does not; then the other four are unknown, not zero.
	// A reported cluster of 0,0,0 is a launch that set no cluster.
	Cluster              *[3]uint32 `json:"cluster,omitempty"`
	StaticSharedMemory   uint32     `json:"static_shared_memory,omitempty"`
	LocalMemoryPerThread uint32     `json:"local_memory_per_thread,omitempty"`
	LocalMemoryTotal     uint64     `json:"local_memory_total,omitempty"`
	LaunchType           uint32     `json:"launch_type,omitempty"`

	// DeviceLaunched reports that CUPTI marked the kernel as part of a
	// graph launched from the device. It is nil when the producer did not
	// say, as one built against CUDA 12 or running without argument capture
	// does not.
	DeviceLaunched *bool `json:"device_launched,omitempty"`

	// Args is the parameter bytes the kernel was launched with, joined by
	// correlation id after the capture, or nil when the capture did not
	// collect arguments or holds none for this launch. A kernel a graph
	// replay launched is joined instead to the snapshot of its graph node
	// in effect at the replay; Args.Graph says which.
	Args *KernelArgs `json:"args,omitempty"`

	// Value is the byte a memset wrote, set only when Subtype is "memset".
	// It carries omitempty like its neighbours, so a memset of zero -- the
	// common case -- is indistinguishable from an absent value; the subtype
	// is what says the field means anything.
	Value uint32 `json:"value,omitempty"`

	// External correlation fields, set only when Subtype is
	// "external_correlation". Such a record is not device work: it is the
	// producer reporting that the framework pushed ExternalID onto the
	// ExternalKind stack while the native correlation ID in Correlation was
	// live. It carries no interval, so it becomes no sample.
	ExternalKind uint32 `json:"external_kind,omitempty"`
	ExternalID   uint64 `json:"external_id,omitempty"`

	// OverheadKind and ObjectKind are set only when Subtype is "overhead".
	// ObjectKind is load-bearing rather than decorative: a CUPTI overhead
	// names an object, which is usually a host thread, and Device is
	// meaningful only when ObjectKind is a device, a context or a stream.
	// Reading Device without it turns every process-scoped overhead into one
	// belonging to device 0.
	OverheadKind uint32 `json:"overhead_kind,omitempty"`
	ObjectKind   uint32 `json:"object_kind,omitempty"`

	// SyncType and CudaEventID are set only when Subtype is "sync". A
	// synchronization record carries a context and a stream and no device at
	// all, so Device on one of these is zero because nothing filled it, not
	// because the sync was on device 0.
	SyncType    uint32 `json:"sync_type,omitempty"`
	CudaEventID uint32 `json:"cuda_event_id,omitempty"`

	// NVTX marker fields, set only when Subtype is "marker". A range is two
	// records sharing MarkerID on one thread: CUPTI reports the open and the
	// close separately, so no single record holds a duration. Pairing needs
	// the process and thread as well as the id, because ids are unique only
	// within the thread that emitted them.
	ProcessID    uint32 `json:"process_id,omitempty"`
	ThreadID     uint32 `json:"thread_id,omitempty"`
	MarkerDomain string `json:"marker_domain,omitempty"`
	MarkerID     uint32 `json:"marker_id,omitempty"`
	MarkerFlags  uint32 `json:"marker_flags,omitempty"`
}

// NVTX marker flags, as CUPTI reports them in CUpti_ActivityMarker2.flags.
const (
	markerFlagInstantaneous = 1 << 0
	markerFlagStart         = 1 << 1
	markerFlagEnd           = 1 << 2
)

// APIRecord is one host call into the CUDA driver or runtime API. Its
// timestamps are host times, not device times. Correlation is the id CUPTI
// also stamps on the device work the call launched, which is what joins that
// work back to the host thread and moment that launched it.
type APIRecord struct {
	Domain      string `json:"domain"`
	CallbackID  uint32 `json:"callback_id"`
	Start       uint64 `json:"start"`
	End         uint64 `json:"end"`
	ProcessID   uint32 `json:"process_id"`
	ThreadID    uint32 `json:"thread_id"`
	Correlation uint32 `json:"correlation"`
	ReturnValue uint32 `json:"return_value"`
}

// nvtxRange is one paired NVTX range: a name, the host thread that pushed
// it, and the host window it was open.
type nvtxRange struct {
	name     string
	pid, tid uint32
	start    uint64
	end      uint64
}

// nvtxRanges pairs the marker records in activities into ranges.
//
// Journal order is drain order, which several producer threads interleave, so
// pairing sorts by time first. Opens are stacked per (process, thread, id,
// domain): the same id reopened before its close is a legitimate nested range,
// and matching the close to the most recent open is what keeps the nesting
// right. An unpaired close, or an open the target never closed, contributes no
// range -- a window with only one end is not a window.
func nvtxRanges(activities []ActivityRecord) []nvtxRange {
	var markers []ActivityRecord
	for _, a := range activities {
		if a.Subtype == "marker" && a.Valid {
			markers = append(markers, a)
		}
	}
	if len(markers) == 0 {
		return nil
	}
	sort.SliceStable(markers, func(i, j int) bool { return markers[i].Start < markers[j].Start })

	type key struct {
		pid, tid, id uint32
		domain       string
	}
	open := map[key][]ActivityRecord{}
	var out []nvtxRange
	for _, m := range markers {
		k := key{pid: m.ProcessID, tid: m.ThreadID, id: m.MarkerID, domain: m.MarkerDomain}
		switch {
		case m.MarkerFlags&markerFlagStart != 0:
			open[k] = append(open[k], m)
		case m.MarkerFlags&markerFlagEnd != 0:
			stack := open[k]
			if len(stack) == 0 {
				continue
			}
			start := stack[len(stack)-1]
			open[k] = stack[:len(stack)-1]
			out = append(out, nvtxRange{name: nvtxName(start), pid: m.ProcessID, tid: m.ThreadID, start: start.Start, end: m.End})
		}
		// An instantaneous marker is a point, not a window, so it encloses
		// nothing and is not a range.
	}
	return out
}

// nvtxName qualifies a range name with its NVTX domain, because two domains
// may use the same range name for unrelated work.
func nvtxName(m ActivityRecord) string {
	if m.MarkerDomain == "" {
		return m.Name
	}
	return m.MarkerDomain + "/" + m.Name
}

// nvtxThreadKey identifies one host thread for NVTX range lookup.
type nvtxThreadKey struct {
	pid, tid uint32
}

// nvtxThreadRanges holds a single host thread's NVTX ranges sorted by
// (start asc, end desc) together with prefixMaxEnd[i] = max_{j<=i} ranges[j].end.
// That lets labels() binary-search for start <= t and stop scanning backwards
// as soon as prefixMaxEnd[i] <= t, turning O(N_activities * N_ranges) into
// O(N_activities * (log N_ranges + nesting_depth)).
type nvtxThreadRanges struct {
	ranges       []nvtxRange
	prefixMaxEnd []uint64
}

type nvtxIndex map[nvtxThreadKey]nvtxThreadRanges

func newNVTXIndex(ranges []nvtxRange) nvtxIndex {
	if len(ranges) == 0 {
		return nil
	}
	byThread := make(map[nvtxThreadKey][]nvtxRange)
	for _, r := range ranges {
		k := nvtxThreadKey{pid: r.pid, tid: r.tid}
		byThread[k] = append(byThread[k], r)
	}
	idx := make(nvtxIndex, len(byThread))
	for k, rs := range byThread {
		// Outermost first: an enclosing range opens no later than the range it
		// encloses, and where two open together the longer one is the outer.
		sort.SliceStable(rs, func(i, j int) bool {
			if rs[i].start != rs[j].start {
				return rs[i].start < rs[j].start
			}
			return rs[i].end > rs[j].end
		})
		prefixMax := make([]uint64, len(rs))
		var maxEnd uint64
		for i, r := range rs {
			if r.end > maxEnd {
				maxEnd = r.end
			}
			prefixMax[i] = maxEnd
		}
		idx[k] = nvtxThreadRanges{ranges: rs, prefixMaxEnd: prefixMax}
	}
	return idx
}

// labels returns the names of every range open on host thread (pid, tid) at
// host time t, outermost first.
func (idx nvtxIndex) labels(pid, tid uint32, t uint64) []string {
	tr, ok := idx[nvtxThreadKey{pid: pid, tid: tid}]
	if !ok || len(tr.ranges) == 0 {
		return nil
	}
	// First index with start > t; all candidates have index < upper.
	upper := sort.Search(len(tr.ranges), func(i int) bool {
		return tr.ranges[i].start > t
	})
	var names []string
	for i := upper - 1; i >= 0 && tr.prefixMaxEnd[i] > t; i-- {
		if t < tr.ranges[i].end {
			names = append(names, tr.ranges[i].name)
		}
	}
	if len(names) == 0 {
		return nil
	}
	// Walking backwards reversed the (start asc, end desc) order; restore it.
	slices.Reverse(names)
	return names
}

// launchIndex holds the host API calls of a capture by correlation id.
type launchIndex map[uint32][]APIRecord

func newLaunchIndex(apis []APIRecord) launchIndex {
	idx := make(launchIndex)
	for _, a := range apis {
		if a.Correlation != 0 {
			idx[a.Correlation] = append(idx[a.Correlation], a)
		}
	}
	return idx
}

// launch returns the host call that launched a, or the reason it cannot.
//
// NVTX ranges are pushed and popped on the host around the launch call, while
// the device may run the work long after the range closed: behind an
// asynchronous queue, or as a node of a graph replayed later. So what places
// device work in a range is the host start of the API call that launched it,
// found through the correlation id CUPTI stamps on both, and the range must be
// open on that call's thread. A kernel that ran as a graph node carries the
// correlation of the graph launch that replayed it, if the capture recorded
// one, so the same join places it under the range around that launch.
//
// There is no fallback to the device start time. That is the attribution this
// join replaces, and the range it picks is wrong exactly when the device runs
// behind the host. Work the join cannot place is reported with a reason.
//
// A runtime call and the driver call it makes share one correlation id and one
// thread, so several records for an id are one launch, and the earliest start
// is the outermost call. Records for one id on different threads are not one
// launch, and the join refuses to choose between them.
func (idx launchIndex) launch(a ActivityRecord) (APIRecord, string) {
	if a.Correlation == 0 && a.RuntimeCorrelation == 0 {
		return APIRecord{}, "no correlation id"
	}
	calls := idx[a.Correlation]
	if len(calls) == 0 && a.RuntimeCorrelation != 0 {
		calls = idx[a.RuntimeCorrelation]
	}
	// Correlation ids are per process. Activity from a worker process carries
	// its pid, and only that process's calls can have launched it.
	if a.Process != 0 {
		var own []APIRecord
		for _, c := range calls {
			if uint64(c.ProcessID) == a.Process {
				own = append(own, c)
			}
		}
		calls = own
	}
	if len(calls) == 0 {
		return APIRecord{}, "no api record"
	}
	first := calls[0]
	for _, c := range calls[1:] {
		if c.ProcessID != first.ProcessID || c.ThreadID != first.ThreadID {
			return APIRecord{}, "api records on different threads"
		}
		if c.Start < first.Start {
			first = c
		}
	}
	return first, ""
}

// UnmarshalJSON unmarshals an ActivityRecord from JSON. It supports array
// dimensions (grid, block, grid_dim, block_dim) and coordinate fields
// (grid_x, grid_y, grid_z, block_x, block_y, block_z), as well as label shorthand
// aliases (registers, smem).
func (a *ActivityRecord) UnmarshalJSON(data []byte) error {
	type Alias ActivityRecord
	var raw struct {
		Alias
		GridDimRaw  *[3]uint32 `json:"grid_dim"`
		BlockDimRaw *[3]uint32 `json:"block_dim"`
		GridX       uint32     `json:"grid_x"`
		GridY       uint32     `json:"grid_y"`
		GridZ       uint32     `json:"grid_z"`
		BlockX      uint32     `json:"block_x"`
		BlockY      uint32     `json:"block_y"`
		BlockZ      uint32     `json:"block_z"`
		Registers   uint32     `json:"registers"`
		Smem        uint32     `json:"smem"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	*a = ActivityRecord(raw.Alias)
	if raw.GridDimRaw != nil {
		a.GridDim = *raw.GridDimRaw
	}
	if a.GridDim == [3]uint32{0, 0, 0} && (raw.GridX != 0 || raw.GridY != 0 || raw.GridZ != 0) {
		a.GridDim = [3]uint32{raw.GridX, raw.GridY, raw.GridZ}
	}
	if raw.BlockDimRaw != nil {
		a.BlockDim = *raw.BlockDimRaw
	}
	if a.BlockDim == [3]uint32{0, 0, 0} && (raw.BlockX != 0 || raw.BlockY != 0 || raw.BlockZ != 0) {
		a.BlockDim = [3]uint32{raw.BlockX, raw.BlockY, raw.BlockZ}
	}
	if a.RegistersPerThread == 0 && raw.Registers != 0 {
		a.RegistersPerThread = raw.Registers
	}
	if a.DynamicSharedMemory == 0 && raw.Smem != 0 {
		a.DynamicSharedMemory = raw.Smem
	}
	return nil
}

// MarshalJSON marshals an ActivityRecord, omitting launch geometry and register metrics
// for non-kernel activities or when zero.
func (a ActivityRecord) MarshalJSON() ([]byte, error) {
	type Alias ActivityRecord
	if a.Subtype != "kernel" && a.GridDim == [3]uint32{0, 0, 0} && a.BlockDim == [3]uint32{0, 0, 0} && a.RegistersPerThread == 0 && a.DynamicSharedMemory == 0 {
		var raw struct {
			Alias
			GridDim             any `json:"grid,omitempty"`
			BlockDim            any `json:"block,omitempty"`
			RegistersPerThread  any `json:"registers_per_thread,omitempty"`
			DynamicSharedMemory any `json:"dynamic_shared_memory,omitempty"`
		}
		raw.Alias = Alias(a)
		return json.Marshal(raw)
	}
	return json.Marshal(Alias(a))
}

// AttachKernelLabels adds kernel launch geometry and register allocation labels
// ('grid', 'block', 'registers', 'smem') to the provided label map, and
// 'module_id' when the producer knew which module the kernel came from, and
// 'module_sha256' when that module's image was stored and hashed.
// When the producer reported the extended geometry it also adds 'cluster',
// 'static_smem', 'local_mem_per_thread' and 'launch_type', and when it copied
// the launch's arguments, 'args_path' and 'args_hex', or 'args_absent' with
// the reason it has no bytes.
// If labels is nil or rec is not a kernel, AttachKernelLabels does nothing.
func AttachKernelLabels(labels map[string][]string, rec ActivityRecord) {
	if labels == nil || rec.Subtype != "kernel" {
		return
	}
	labels["grid"] = []string{fmt.Sprintf("%d,%d,%d", rec.GridDim[0], rec.GridDim[1], rec.GridDim[2])}
	labels["block"] = []string{fmt.Sprintf("%d,%d,%d", rec.BlockDim[0], rec.BlockDim[1], rec.BlockDim[2])}
	labels["registers"] = []string{strconv.FormatUint(uint64(rec.RegistersPerThread), 10)}
	labels["smem"] = []string{strconv.FormatUint(uint64(rec.DynamicSharedMemory), 10)}
	// Graph attribution is present only for kernels that ran as nodes of a
	// CUDA graph. A zero graphId is CUPTI's "not a graph node", so the labels
	// are omitted entirely rather than set to zero: their presence is the
	// signal, and a zero-valued label would make every launch look graph-like.
	if rec.GraphID != 0 {
		labels["graph_id"] = []string{strconv.FormatUint(uint64(rec.GraphID), 10)}
	}
	if rec.GraphNodeID != 0 {
		labels["graph_node_id"] = []string{strconv.FormatUint(rec.GraphNodeID, 10)}
	}
	// Absent rather than zero, for the same reason as the graph labels: a
	// producer that could not follow the kernel back to a module says
	// nothing, and a consumer splitting its tables by module counts those
	// records in none of them and says how many there were.
	if rec.ModuleID != 0 {
		labels["module_id"] = []string{strconv.FormatUint(uint64(rec.ModuleID), 10)}
	}
	if rec.ModuleSHA256 != "" {
		labels["module_sha256"] = []string{rec.ModuleSHA256}
	}
	if c := rec.Cluster; c != nil {
		labels["cluster"] = []string{fmt.Sprintf("%d,%d,%d", c[0], c[1], c[2])}
		labels["static_smem"] = []string{strconv.FormatUint(uint64(rec.StaticSharedMemory), 10)}
		labels["local_mem_per_thread"] = []string{strconv.FormatUint(uint64(rec.LocalMemoryPerThread), 10)}
		labels["launch_type"] = []string{strconv.FormatUint(uint64(rec.LaunchType), 10)}
	}
	if a := rec.Args; a != nil {
		labels["args_path"] = []string{a.Path}
		if a.Hex != "" {
			labels["args_hex"] = []string{a.Hex}
		}
		if a.Absent != "" {
			labels["args_absent"] = []string{a.Absent}
		}
	}
}

func (a *ActivityRecord) validInterval() bool {
	return a.Valid && a.End >= a.Start && a.End-a.Start <= math.MaxInt64
}

type graphKey struct {
	process             uint64
	device, context, id uint32
}

func (a *ActivityRecord) graphKey(targetPID uint64) graphKey {
	pid := a.Process
	if pid == 0 {
		pid = targetPID
	}
	return graphKey{pid, a.Device, a.Context, a.GraphID}
}

// graphNodes indexes device work only for graphs with replay envelopes.
// Journal order is drain order. A node from another replay of the same
// graph cannot account for time inside this envelope.
func graphNodes(activities []ActivityRecord, targetPID uint64) map[graphKey][]*ActivityRecord {
	nodes := make(map[graphKey][]*ActivityRecord)
	for i := range activities {
		a := &activities[i]
		if a.Subtype == "graph_trace" && a.GraphID != 0 && a.validInterval() {
			nodes[a.graphKey(targetPID)] = nil
		}
	}
	if len(nodes) == 0 {
		return nil
	}
	for i := range activities {
		a := &activities[i]
		if a.GraphID == 0 || !a.validInterval() {
			continue
		}
		switch a.Subtype {
		case "kernel", "memcpy", "memset":
			k := a.graphKey(targetPID)
			if list, ok := nodes[k]; ok {
				nodes[k] = append(list, a)
			}
		}
	}
	for _, list := range nodes {
		slices.SortFunc(list, func(a, b *ActivityRecord) int { return cmp.Compare(a.Start, b.Start) })
	}
	return nodes
}

func (a *ActivityRecord) containsNode(nodes []*ActivityRecord) bool {
	i := sort.Search(len(nodes), func(i int) bool { return nodes[i].Start >= a.Start })
	for _, node := range nodes[i:] {
		if node.Start >= a.End {
			break
		}
		if node.End <= a.End {
			return true
		}
	}
	return false
}

// BuildActivityProfile converts a slice of ActivityRecord entries into a pprof Profile.
// Kernel samples are annotated with launch geometry and register labels
// ('grid', 'block', 'registers', 'smem'), and with 'graph_id' and
// 'graph_node_id' when the kernel ran as a node of a CUDA graph.
// A replay with no recorded nodes contributes its duration to kernel_time
// as a graph_trace sample.
//
// When activities carry NVTX markers, each sample is labelled 'nvtx' with the
// ranges open on the host thread that launched it, at the moment it was
// launched, outermost first. The launch is found among apis by correlation id.
// A sample whose launch cannot be found is labelled 'nvtx_unassigned' with
// the reason instead, never placed by its device time.
func BuildActivityProfile(session string, targetPID uint64, activities []ActivityRecord, apis []APIRecord) *profile.Profile {
	p, _ := BuildActivityProfileIndex(session, targetPID, activities, apis)
	return p
}

// BuildActivityProfileIndex builds the profile BuildActivityProfile builds and
// additionally reports, for each sample, the index in activities the sample was
// projected from. Callers that attribute samples back to native records need
// that association from the projection itself: the profile holds fewer samples
// than there are records, and which records were skipped is this function's
// decision, not one a caller can safely re-derive.
func BuildActivityProfileIndex(session string, targetPID uint64, activities []ActivityRecord, apis []APIRecord) (*profile.Profile, []int) {
	indices := make([]int, 0, len(activities))
	p := &profile.Profile{
		SampleType: []*profile.ValueType{
			{Type: "kernel_time", Unit: "nanoseconds"},
			{Type: "copy_time", Unit: "nanoseconds"},
			{Type: "copy_bytes", Unit: "bytes"},
			{Type: "activity", Unit: "count"},
		},
		// Without this pprof opens the last sample type, "activity", which is
		// a launch count and not a duration. Every consumer would otherwise
		// have to remember -sample_index=0 to see device time.
		DefaultSampleType: "kernel_time",
		Sample:            make([]*profile.Sample, 0, len(activities)),
	}
	// NVTX ranges are paired once for the whole capture: the marker records
	// that define them are interleaved with the device work they enclose, so
	// the windows have to be known before any activity can be placed in them.
	ranges := nvtxRanges(activities)
	nvtxIdx := newNVTXIndex(ranges)
	var launches launchIndex
	if len(nvtxIdx) > 0 {
		launches = newLaunchIndex(apis)
	}
	nodes := graphNodes(activities, targetPID)
	functions := make(map[string]*profile.Function)
	locations := make(map[string]*profile.Location)
	var nextFunctionID uint64 = 1
	var nextLocationID uint64 = 1
	targetPIDStr := strconv.FormatUint(targetPID, 10)
	for recordIndex, activity := range activities {
		if !activity.validInterval() {
			continue
		}
		switch activity.Subtype {
		case "marker", "capture_range", "unified_memory", "external_correlation", "overhead", "sync":
			// Annotations and host activity contribute no device time.
			continue
		case "graph_trace":
			// Charge a replay or its nodes, never both.
			if activity.containsNode(nodes[activity.graphKey(targetPID)]) {
				continue
			}
		}
		value := []int64{0, 0, 0, 1}
		if activity.Subtype == "kernel" || activity.Subtype == "graph_trace" {
			value[0] = int64(activity.End - activity.Start)
		} else if activity.Subtype == "memcpy" || activity.Subtype == "memset" {
			value[1] = int64(activity.End - activity.Start)
			value[2] = int64(activity.Bytes)
		}
		pidStr := targetPIDStr
		if activity.Process != 0 {
			pidStr = strconv.FormatUint(activity.Process, 10)
		}
		labels := map[string][]string{
			"subtype":             {activity.Subtype},
			"name":                {activity.Name},
			"session":             {session},
			"pid":                 {pidStr},
			"device":              {strconv.FormatUint(uint64(activity.Device), 10)},
			"context":             {strconv.FormatUint(uint64(activity.Context), 10)},
			"stream":              {strconv.FormatUint(uint64(activity.Stream), 10)},
			"correlation":         {strconv.FormatUint(uint64(activity.Correlation), 10)},
			"runtime_correlation": {strconv.FormatUint(uint64(activity.RuntimeCorrelation), 10)},
			"queued":              {strconv.FormatUint(activity.Queued, 10)},
			"submitted":           {strconv.FormatUint(activity.Submitted, 10)},
			"copy_kind":           {strconv.FormatUint(uint64(activity.CopyKind), 10)},
		}
		// The NVTX ranges open around this activity's launch, outermost
		// first. The label is absent rather than empty when the launch was
		// inside none, so that pprof's -tagfocus separates "outside every
		// range" from "inside a range whose name happens to be empty";
		// nvtx_unassigned separates both from "launch not found". A capture
		// with no ranges has nothing to assign and gets neither.
		if len(nvtxIdx) > 0 {
			if call, reason := launches.launch(activity); reason != "" {
				labels["nvtx_unassigned"] = []string{reason}
			} else if names := nvtxIdx.labels(call.ProcessID, call.ThreadID, call.Start); len(names) > 0 {
				labels["nvtx"] = names
			}
		}
		if activity.Subtype == "kernel" {
			AttachKernelLabels(labels, activity)
		} else if activity.Subtype == "graph_trace" && activity.GraphID != 0 {
			labels["graph_id"] = []string{strconv.FormatUint(uint64(activity.GraphID), 10)}
		}
		name := activity.Name
		if activity.Subtype == "memcpy" && name == "" {
			name = "cudaMemcpy"
		}
		if activity.Subtype == "memset" && name == "" {
			name = "cudaMemset"
		}
		if activity.Subtype == "graph_trace" && name == "" {
			name = "cuda_graph"
			if activity.GraphID != 0 {
				name = fmt.Sprintf("cuda_graph_%d", activity.GraphID)
			}
		}
		fn := functions[name]
		if fn == nil {
			fn = &profile.Function{ID: nextFunctionID, Name: name, SystemName: name}
			nextFunctionID++
			functions[name] = fn
			p.Function = append(p.Function, fn)
		}
		loc := locations[name]
		if loc == nil {
			loc = &profile.Location{ID: nextLocationID, Address: 0, Line: []profile.Line{{Function: fn}}}
			nextLocationID++
			locations[name] = loc
			p.Location = append(p.Location, loc)
		}
		p.Sample = append(p.Sample, &profile.Sample{Value: value, Label: labels, Location: []*profile.Location{loc}})
		indices = append(indices, recordIndex)
	}
	return p, indices
}
