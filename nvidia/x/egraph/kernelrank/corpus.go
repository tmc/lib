package kernelrank

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaroofline"
)

// Schema is the corpus record version [Read] accepts.
const Schema = 2

// A Decision is one measured choice: candidates that were run on the same
// device under the same toolchain and timed at the same boundary. Losers
// stay in the record; a corpus of winners cannot score a ranking.
type Decision struct {
	Schema     int         `json:"schema"`
	ID         string      `json:"id"`         // unique within the corpus
	Experiment string      `json:"experiment"` // unit of a leave-one-out split
	Workload   Workload    `json:"workload"`
	Device     Device      `json:"device"`
	Toolchain  Toolchain   `json:"toolchain"`
	Boundary   Boundary    `json:"boundary"`
	Control    *Control    `json:"control,omitempty"`
	Noise      *Noise      `json:"noise,omitempty"`
	Candidates []Candidate `json:"candidates"`
	Provenance Provenance  `json:"provenance"`
}

// A Workload names what every candidate of a decision computes.
type Workload struct {
	Label  string           `json:"label"`
	Shapes map[string]int64 `json:"shapes,omitempty"`

	// Unmodelled lists what differs between the candidates that no feature
	// in this package describes. A model cannot rank on it; a reader of a
	// declined pair should look here first.
	Unmodelled []string `json:"unmodelled,omitempty"`
}

// A Device identifies the GPU by product name, as NVML reports it. An
// architecture does not name a memory system, so it is never the key.
type Device struct {
	Product string `json:"product"`
	Arch    string `json:"arch"`
	Driver  string `json:"driver,omitempty"`

	// Marking says how the identification above is known.
	Marking Marking `json:"marking"`

	// Facts are device capacities recorded with the corpus because no
	// package in the tree holds them. Each carries its basis.
	Facts map[string]Fact `json:"facts,omitempty"`
}

// A Fact is one device number and where it came from.
type Fact struct {
	Value float64 `json:"value"`
	Basis Basis   `json:"basis"`
	Note  string  `json:"note"`

	// Source names what produced the rows a measured fact was computed
	// from, in terms a reader of the repository can follow: the probe
	// package, its commit, the arm and the run. SourceSHA256 identifies
	// the bytes. A fact marked measured without both is rejected, and so
	// is a Source that is a path on someone's machine.
	Source       string `json:"source,omitempty"`
	SourceSHA256 string `json:"source_sha256,omitempty"`
}

// A Toolchain records what compiled and observed the candidates.
type Toolchain struct {
	Compiler string  `json:"compiler"`
	Flags    string  `json:"flags,omitempty"`
	Profiler string  `json:"profiler,omitempty"`
	Marking  Marking `json:"marking"`
}

// Boundary kinds.
const (
	KernelSum  = "kernel_sum"  // sum of the listed kernels' device durations, as a profiler reports them
	KernelSpan = "kernel_span" // latest block exit minus earliest block entry, read by the kernel from the device timer; no launch overhead
	DeviceSpan = "device_span" // first to last device activity, idle included
	Wall       = "wall"        // host clock around the step
)

// A Boundary says what a sample's nanoseconds enclose and how they were
// read. Two samples at different boundaries are different quantities.
type Boundary struct {
	Kind    string  `json:"kind"`
	Method  string  `json:"method"`
	Marking Marking `json:"marking"`
	// SubmitGaps reports that the samples include device idle time while
	// the host submits the next launch, so launch count is a cost.
	SubmitGaps bool `json:"submit_gaps,omitempty"`
}

// A Control is a kernel that ran unchanged beside every candidate of a
// decision. Its spread, and its gap to the candidate it repeats, enter
// the decision's noise floor.
type Control struct {
	Kernel string `json:"kernel"`

	// Candidate names the candidate this arm repeats, when it is a
	// second run of one rather than a separate kernel.
	Candidate string  `json:"candidate,omitempty"`
	Ns        []int64 `json:"ns"`
}

// A Candidate is one arm of a decision.
type Candidate struct {
	Name     string   `json:"name"`
	Split    string   `json:"split"` // Fit or HeldOut, fixed in the corpus file
	Launches []Launch `json:"launches"`
	Work     Work     `json:"work"`

	// Outcome is [Ran] when empty. A candidate that did not run has no
	// samples, and no pair with it has a measured order.
	Outcome string `json:"outcome,omitempty"`

	// Kept records what the decision's owner did with the candidate. It
	// is a fact about the decision, not a label: the samples say which
	// candidate was faster.
	Kept *bool `json:"kept,omitempty"`

	// Staging, when set, says that some of the launches ran as a
	// pipeline on disjoint pools of SMs. Nil means each launch ran
	// after the one before, or beside another in its [Launch.Overlap]
	// group.
	Staging *Staging `json:"staging,omitempty"`

	Structure    *Structure `json:"structure,omitempty"`
	SourceSHA256 string     `json:"source_sha256,omitempty"`
	Profiles     []Profile  `json:"profiles,omitempty"`
	Samples      []Sample   `json:"samples,omitempty"`
}

// A Staging is a region of a candidate's launches run as a pipeline, as
// package cudalower stages a plan region: the region cut into Segments,
// each on a pool of SMs, and its rows split into Microbatches equal parts
// that pass through the segments. Launches outside every segment run
// alone, before or after the region.
//
// A staged region runs under these orderings and no others: for each
// microbatch, the segments run in order and each segment's launches in
// the order listed; on each pool, the microbatches run in order. Segment
// i of one microbatch may run while segment j of another runs on its own
// pool. The record states no edges between launches: these rules are
// what its fields mean.
//
// Each staged launch runs once per microbatch: its Count is Microbatches
// and its Work is over all of them. Its SMs are its pool's, and every
// launch of one pool states the same number. The first launch of a
// segment whose pool differs from the previous segment's waits on an
// event recorded on the other pool, and follows by [EventWait].
type Staging struct {
	Microbatches int       `json:"microbatches"`
	Segments     []Segment `json:"segments"`
}

// A Segment is one stage of a [Staging].
type Segment struct {
	// Pool identifies the segment's pool of SMs. Segments with one
	// Pool share it, as the first and last segments of a pipeline may.
	// Pools take the device's SMs in the order of their numbers, the
	// lowest the first SMs.
	Pool int `json:"pool"`

	// Launches are indices into the candidate's launches, in the order
	// they run.
	Launches []int `json:"launches"`
}

func (c Candidate) outcome() string {
	if c.Outcome == "" {
		return Ran
	}
	return c.Outcome
}

// Split values.
const (
	Fit     = "fit"
	HeldOut = "held_out"
)

// A Launch is one kernel launch configuration of a candidate and how often
// a sample contains it. Compiled resources are pointers: nil means the
// artifact did not record the value, which is not zero.
type Launch struct {
	Kernel        string    `json:"kernel"`
	Count         int       `json:"count"`
	Grid          [3]uint32 `json:"grid"`
	Block         [3]uint32 `json:"block"`
	DynamicShared int       `json:"dynamic_shared_bytes"`
	Registers     *int      `json:"registers_per_thread,omitempty"`
	StaticShared  *int      `json:"static_shared_bytes,omitempty"` // ELF .nv.shared size, reservation included
	FrameBytes    *int      `json:"frame_bytes,omitempty"`         // per-thread local frame; spills live here
	Barriers      *int      `json:"barriers_declared,omitempty"`

	// ResidentBlocks is the blocks per SM the device reported for this
	// launch, when it was asked.
	ResidentBlocks *int `json:"resident_blocks_measured,omitempty"`
	GraphReplay    bool `json:"graph_replay,omitempty"`

	// Work is the work of this launch alone, over all Count executions
	// in a sample. A candidate whose launches reach different shares of
	// the device can be priced only when every launch states its own;
	// the candidate's Work must then be their sum.
	Work *Work `json:"work,omitempty"`

	// CodeBytes is the size of the kernel's text: sh_size of the ELF
	// section .text.<kernel> in the cubin the launch used. Constant
	// sections are not counted.
	CodeBytes *int `json:"code_bytes,omitempty"`

	// ReuseBytes is the reuse distance of the kernel's text: the bytes
	// of other code and data that passed through the device since this
	// kernel last ran. Nil means the record does not say.
	ReuseBytes *int64 `json:"reuse_bytes,omitempty"`

	// Follows says how this launch reaches the device after the work
	// before it: one of [Follows]. Empty means the record does not say.
	Follows string `json:"follows,omitempty"`

	// Trigger says where the kernel before this one released it, for a
	// launch on a programmatic dependent launch edge: one of
	// [Triggers]. Empty means the record says no more than Follows
	// does.
	Trigger string `json:"trigger,omitempty"`

	// CachePolicy says how the kernel's global loads treat the caches,
	// one entry for each load the record tells apart. Empty means the
	// record does not say.
	CachePolicy []CachePolicy `json:"cache_policy,omitempty"`

	// SMs is the number of SMs the launch is confined to, as a green
	// context confines it. Zero means the whole device.
	SMs int `json:"sms,omitempty"`

	// Overlap names a group of launches that run at the same time, each
	// on its own SMs: a launch on one stage's pool beside a launch on
	// another's. Every launch of a group states its SMs, the groups'
	// SMs are disjoint, and all run the same Count. The group's launches
	// take the device's SMs in their order in the candidate, the first
	// launch the first SMs. Empty means the launch runs alone.
	Overlap string `json:"overlap,omitempty"`
}

// A CachePolicy is how one global load of a kernel treats the caches. It
// is an attribute of the load as emitted, and carries no rate: what a
// policy costs or saves depends on what else the kernel and its
// neighbours touch. Two candidates that differ in it are not the same
// kernel, whatever their work, and the model sets such a pair apart.
//
// A change of policy can change the code around the load. Registers,
// frame and code bytes are recorded for the kernel as built, so the
// legality checks see the kernel the policy produced.
type CachePolicy struct {
	Load     string `json:"load"`               // what is loaded, in the record's words; unique in the launch
	L1       string `json:"l1,omitempty"`       // one of L1Policies
	L2       string `json:"l2,omitempty"`       // one of L2Policies
	Coherent *bool  `json:"coherent,omitempty"` // false: the load may read a stale value
}

// Cache policies of a load.
const (
	L1Allocate = "allocate" // the line is kept in L1
	L1Bypass   = "bypass"   // the load does not allocate in L1

	L2Normal     = "normal"
	L2EvictFirst = "evict_first" // the line is the first to go
	L2EvictLast  = "evict_last"  // the line is the last to go
)

// L1Policies and L2Policies list the policies of each cache.
var (
	L1Policies = []string{L1Allocate, L1Bypass}
	L2Policies = []string{L2Normal, L2EvictFirst, L2EvictLast}
)

func (p CachePolicy) String() string {
	s := p.Load + ":"
	if p.L1 != "" {
		s += " l1=" + p.L1
	}
	if p.L2 != "" {
		s += " l2=" + p.L2
	}
	if p.Coherent != nil {
		s += fmt.Sprintf(" coherent=%t", *p.Coherent)
	}
	return s
}

// policy returns the cache policies of c's loads, each named by its
// kernel, in a fixed order.
func (c Candidate) policy() []string {
	var out []string
	for _, l := range c.Launches {
		for _, p := range l.CachePolicy {
			if s := l.Kernel + "/" + p.String(); !slices.Contains(out, s) {
				out = append(out, s)
			}
		}
	}
	slices.Sort(out)
	return out
}

// checkPolicy checks the cache policies of one launch.
func (l Launch) checkPolicy() error {
	seen := make(map[string]bool)
	for _, p := range l.CachePolicy {
		switch {
		case p.Load == "":
			return fmt.Errorf("launch %s: cache policy names no load", l.Kernel)
		case seen[p.Load]:
			return fmt.Errorf("launch %s: two cache policies for load %q", l.Kernel, p.Load)
		case p.L1 == "" && p.L2 == "" && p.Coherent == nil:
			return fmt.Errorf("launch %s: cache policy of load %q states nothing", l.Kernel, p.Load)
		case p.L1 != "" && !slices.Contains(L1Policies, p.L1):
			return fmt.Errorf("launch %s: load %q: unknown L1 policy %q", l.Kernel, p.Load, p.L1)
		case p.L2 != "" && !slices.Contains(L2Policies, p.L2):
			return fmt.Errorf("launch %s: load %q: unknown L2 policy %q", l.Kernel, p.Load, p.L2)
		}
		seen[p.Load] = true
	}
	return nil
}

// How a launch follows the work before it. The device idles for a
// different time at each kind of boundary, so the cost of a launch is
// keyed by it; see [FactLaunchNs].
const (
	StreamQueued      = "stream_queued"      // queued on the stream before the previous kernel ends
	GraphReplay       = "graph_replay"       // a node of a replayed graph
	GraphPDL          = "graph_pdl"          // a graph node on a programmatic dependent launch edge, triggered when the previous kernel ends
	GraphPDLEarly     = "graph_pdl_early"    // the same, triggered at the previous kernel's entry
	Persistent        = "persistent"         // the next stage of one kernel that never exits
	PersistentBarrier = "persistent_barrier" // the same, with every block waiting on a flag between stages
	HostWait          = "host_wait"          // launched after the host waits for the previous kernel
	EventWait         = "event_wait"         // released by an event recorded on another stream, on another pool of SMs
)

// Follows lists the launch boundary kinds.
var Follows = []string{StreamQueued, GraphReplay, GraphPDL, GraphPDLEarly, Persistent, PersistentBarrier, HostWait, EventWait}

// Where the kernel before a dependent launch releases it. The two ends
// are what [GraphPDLEarly] and [GraphPDL] already say. A trigger in the
// body is neither: the dependent kernel starts while the rest of the
// body runs, and how long the device idles depends on where in the body
// the trigger sits, which no device record here measures.
const (
	TriggerEntry = "entry" // before any of the kernel's work
	TriggerBody  = "body"  // part way through the kernel's work
	TriggerEnd   = "end"   // after all of it, or never, so the kernel's exit releases the launch
)

// Triggers lists the trigger sites.
var Triggers = []string{TriggerEntry, TriggerBody, TriggerEnd}

// trigger returns where the launch was released, as recorded or as its
// boundary kind implies, and "" for a launch on no dependent edge.
func (l Launch) trigger() string {
	switch {
	case l.Trigger != "":
		return l.Trigger
	case l.Follows == GraphPDLEarly:
		return TriggerEntry
	case l.Follows == GraphPDL:
		return TriggerEnd
	}
	return ""
}

// Work is the modelled work of one sample of a candidate, derived from the
// kernel source and launch parameters. It is arithmetic, not measurement.
type Work struct {
	ReadBytes       int64   `json:"read_bytes"`        // global loads, at 32-byte sector granularity
	WriteBytes      int64   `json:"write_bytes"`       // global stores
	WorkingSetBytes int64   `json:"working_set_bytes"` // distinct global bytes touched
	TensorFLOPs     float64 `json:"tensor_flops"`

	// TensorPrecision is the operand precision of the tensor-core FLOPs,
	// as cudaroofline names it ("fp16_tensor", "bf16_tensor"). A rate
	// measured at one precision says nothing about another.
	TensorPrecision cudaroofline.Precision `json:"tensor_precision,omitempty"`

	ScalarFLOPs float64 `json:"scalar_flops"` // an FMA counts as two

	// Access says how bytes are touched again once the working set has
	// been read: Sweep revisits an address only after the whole set,
	// Random revisits uniformly. It decides what L2 can serve when the
	// working set is larger than the cache.
	Access     string `json:"access,omitempty"`
	Derivation string `json:"derivation"`
}

// Access patterns.
const (
	Sweep  = "sweep"
	Random = "random"
)

// A Profile is a retained counter reading for a candidate. Profiles are
// evidence about a run, not model inputs: a model that reads one is
// describing the candidate after the fact.
type Profile struct {
	Metric string  `json:"metric"`
	Value  float64 `json:"value"`
	Source string  `json:"source"`
}

// A Sample is one timed run and the retained capture it came from.
type Sample struct {
	Ns            int64   `json:"ns"`
	Marking       Marking `json:"marking"`
	Capture       string  `json:"capture,omitempty"`
	CaptureSHA256 string  `json:"capture_sha256,omitempty"`
}

// Provenance says where a decision's numbers can be checked.
type Provenance struct {
	Custody string `json:"custody"` // Local, Relayed or SyntheticStand
	Source  string `json:"source"`  // retained artifact set as a repository path, or a description of the outside source

	// SourceSHA256 is the digest of the outside document a relayed
	// decision was transcribed from.
	SourceSHA256 string `json:"source_sha256,omitempty"`

	// Interleaved reports that the candidates alternated in one session.
	Interleaved bool `json:"interleaved,omitempty"`

	// Waived lists the requirements of a complete record this one does
	// not meet. It must name every item of [Decision.Missing].
	Waived []string `json:"waived,omitempty"`

	Commit     string `json:"commit,omitempty"`
	Date       string `json:"date"`
	Host       string `json:"host,omitempty"`
	Contention string `json:"contention"`
	Note       string `json:"note,omitempty"`
}

// An OwedExperiment is a place the corpus keeps for runs that do not exist
// yet. It holds no numbers.
type OwedExperiment struct {
	Experiment string // the Experiment its decisions will carry
	Needs      string // what a record of it must contain
}

// Owed lists the experiments the corpus has no record of. Matched
// real-weight serving runs are what the planted kernels cannot stand in
// for: a decision of either pairs the same model, prompts and decode
// length on the same device, with per-kernel launches from a capture.
var Owed = []OwedExperiment{
	{"matched-serving-baseline", "one decision per workload cell: this tree's engine and an independent serving engine on the same weights, prompts and device; boundary device_span per decode step; launches and compiled resources from a capture of each"},
	{"matched-engine-variants", "one decision per workload cell: variants of one engine (schedule, placement, kernel form) on the same weights and device; same boundary and capture requirements"},
}

// Read decodes a corpus: one JSON [Decision] per line. Unknown fields,
// trailing data and invalid records are errors.
func Read(r io.Reader) ([]Decision, error) {
	var out []Decision
	seen := make(map[string]bool)
	sc := bufio.NewScanner(r)
	sc.Buffer(nil, 16<<20)
	for line := 1; sc.Scan(); line++ {
		b := bytes.TrimSpace(sc.Bytes())
		if len(b) == 0 {
			continue
		}
		dec := json.NewDecoder(bytes.NewReader(b))
		dec.DisallowUnknownFields()
		var d Decision
		if err := dec.Decode(&d); err != nil {
			return nil, fmt.Errorf("read corpus: line %d: %w", line, err)
		}
		if dec.More() {
			return nil, fmt.Errorf("read corpus: line %d: trailing data", line)
		}
		if err := d.Validate(); err != nil {
			return nil, fmt.Errorf("read corpus: line %d: %w", line, err)
		}
		if seen[d.ID] {
			return nil, fmt.Errorf("read corpus: line %d: duplicate decision %q", line, d.ID)
		}
		seen[d.ID] = true
		out = append(out, d)
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("read corpus: %w", err)
	}
	return out, nil
}

// Validate reports whether d is a complete record: two or more distinct
// candidates, every one with a retained, digest-named sample.
func (d Decision) Validate() error {
	fail := func(format string, args ...any) error {
		return fmt.Errorf("decision %q: %s", d.ID, fmt.Sprintf(format, args...))
	}
	switch {
	case d.Schema != Schema:
		return fail("schema %d, want %d", d.Schema, Schema)
	case d.ID == "" || d.Experiment == "":
		return errors.New("decision without id or experiment")
	case d.Workload.Label == "":
		return fail("no workload label")
	case d.Device.Product == "" || d.Device.Arch == "":
		return fail("device needs a product name and an architecture")
	case d.Toolchain.Compiler == "":
		return fail("no compiler version")
	case d.Boundary.Method == "":
		return fail("boundary does not say how it was measured")
	case !d.Device.Marking.valid() || !d.Toolchain.Marking.valid() || !d.Boundary.Marking.valid():
		return fail("device, toolchain and boundary each need a marking")
	case d.Provenance.Source == "" || d.Provenance.Date == "" || d.Provenance.Contention == "":
		return fail("provenance needs source, date and contention")
	case len(d.Candidates) < 2:
		return fail("%d candidates, want at least 2", len(d.Candidates))
	}
	if !slices.Contains([]string{KernelSum, KernelSpan, DeviceSpan, Wall}, d.Boundary.Kind) {
		return fail("unknown boundary kind %q", d.Boundary.Kind)
	}
	for name, f := range d.Device.Facts {
		if !f.Basis.valid() || f.Note == "" {
			return fail("device fact %q needs a basis and a note", name)
		}
		if f.Basis == Measured && (f.Source == "" || len(f.SourceSHA256) != 64) {
			return fail("measured device fact %q needs its source and the source's sha256", name)
		}
		if local(f.Source) {
			return fail("device fact %q: source %q is a local path or a session name, not a producer", name, f.Source)
		}
		if name == FactSMCount && (f.Value < 1 || f.Value != math.Trunc(f.Value)) {
			return fail("device fact %q: %g is not a count", name, f.Value)
		}
		if kind, ok := strings.CutPrefix(name, FactLaunchNs); ok && !slices.Contains(Follows, kind) {
			return fail("device fact %q: unknown launch boundary %q", name, kind)
		}
		if split, ok := pairSplit(name); ok && (split[0] == 0 || f.Value <= 0) {
			return fail("device fact %q: %g bytes per ns; the name needs two positive SM counts, smaller first, and the value must be positive", name, f.Value)
		}
		for _, prefix := range []string{FactDRAMAlone, FactDRAMReadAlone, FactDRAMCopyOfStream} {
			if k, ok := aloneSMs(name, prefix); ok && (k == 0 || f.Value <= 0) {
				return fail("device fact %q: %g; the name needs a positive SM count, and the value must be positive", name, f.Value)
			}
		}
		for _, prefix := range []string{FactDRAMBesideFMA, FactFMABesideDRAM} {
			if key, ok := besideSplit(name, prefix); ok && (key == "" || f.Value <= 0) {
				return fail("device fact %q: %g of alone; the name needs two positive SM counts, an equal pair followed by :dram-first or :fma-first, and the value must be positive", name, f.Value)
			}
		}
	}
	switch d.Provenance.Custody {
	case Local:
	case Relayed:
		if len(d.Provenance.SourceSHA256) != 64 {
			return fail("a relayed decision needs the sha256 of the document it was transcribed from")
		}
	case SyntheticStand:
		if d.Device.Marking != Synthetic {
			return fail("a synthetic decision needs a synthetic device")
		}
	default:
		return fail("provenance custody %q", d.Provenance.Custody)
	}
	if d.Noise != nil && (d.Noise.Relative <= 0 || !d.Noise.Marking.valid() || d.Noise.Note == "") {
		return fail("stated noise needs a positive value, a marking and a note")
	}
	names := make(map[string]bool)
	for _, c := range d.Candidates {
		if c.Name == "" || names[c.Name] {
			return fail("candidate name %q empty or repeated", c.Name)
		}
		names[c.Name] = true
		if c.Split != Fit && c.Split != HeldOut {
			return fail("candidate %q: split %q", c.Name, c.Split)
		}
		switch c.outcome() {
		case Ran:
			if len(c.Launches) == 0 || len(c.Samples) == 0 {
				return fail("candidate %q needs a launch and a sample", c.Name)
			}
		case Failed, NotRun:
			if len(c.Samples) != 0 {
				return fail("candidate %q did not run and has samples", c.Name)
			}
		default:
			return fail("candidate %q: outcome %q", c.Name, c.Outcome)
		}
		if c.Work.Derivation == "" {
			return fail("candidate %q: work has no derivation", c.Name)
		}
		if c.Work.TensorFLOPs > 0 && c.Work.TensorPrecision == "" {
			return fail("candidate %q: tensor FLOPs without an operand precision", c.Name)
		}
		if err := c.launchWork(); err != nil {
			return fail("candidate %q: %v", c.Name, err)
		}
		if err := c.checkOverlap(); err != nil {
			return fail("candidate %q: %v", c.Name, err)
		}
		if err := c.checkStaging(); err != nil {
			return fail("candidate %q: %v", c.Name, err)
		}
		for _, l := range c.Launches {
			// A launch with neither grid nor block records no geometry;
			// one with only one of them is incomplete.
			if l.Kernel == "" || l.Count <= 0 || (l.blocks() == 0) != (l.threads() == 0) {
				return fail("candidate %q: incomplete launch %+v", c.Name, l)
			}
			if l.Follows != "" && !slices.Contains(Follows, l.Follows) {
				return fail("candidate %q: unknown launch boundary %q", c.Name, l.Follows)
			}
			if err := l.checkPolicy(); err != nil {
				return fail("candidate %q: %v", c.Name, err)
			}
			switch {
			case l.Trigger == "":
			case !slices.Contains(Triggers, l.Trigger):
				return fail("candidate %q: unknown trigger site %q", c.Name, l.Trigger)
			case l.Follows != GraphPDL && l.Follows != GraphPDLEarly:
				return fail("candidate %q: launch %s records a trigger but follows by %q, not a dependent launch edge", c.Name, l.Kernel, l.Follows)
			case (l.Trigger == TriggerEntry) != (l.Follows == GraphPDLEarly):
				return fail("candidate %q: launch %s is triggered at the %s but follows by %s", c.Name, l.Kernel, l.Trigger, l.Follows)
			}
		}
		for _, s := range c.Samples {
			switch {
			case s.Ns <= 0:
				return fail("candidate %q: sample without a time", c.Name)
			case !s.Marking.valid() || s.Marking == NotKnown:
				return fail("candidate %q: sample needs a marking that says how its value is known", c.Name)
			case (s.Marking == Synthetic) != (d.Provenance.Custody == SyntheticStand):
				return fail("candidate %q: synthetic samples and synthetic custody go together", c.Name)
			case d.Provenance.Custody == Local && len(s.CaptureSHA256) != 64:
				return fail("candidate %q: a locally held sample needs a capture sha256", c.Name)
			}
		}
	}
	if d.Control != nil && d.Control.Candidate != "" && !names[d.Control.Candidate] {
		return fail("control repeats %q, which is not a candidate", d.Control.Candidate)
	}
	if missing := d.Missing(); !slices.Equal(missing, d.Provenance.Waived) {
		return fail("record falls short on %v and waives %v; they must match", missing, d.Provenance.Waived)
	}
	return nil
}

// messageDir is the directory name working sessions exchange files
// under. It is spelled in two parts so that a search of the tree for the
// name finds only places that use it by mistake.
const messageDir = "agent" + "-collab"

// local reports whether a source names a place on one machine or one
// working session rather than something in the repository: a home or
// absolute path, a message directory, or a bare session identifier.
func local(source string) bool {
	if strings.HasPrefix(source, "~") || strings.HasPrefix(source, "/") || strings.Contains(source, messageDir) {
		return true
	}
	for _, tok := range strings.FieldsFunc(source, func(r rune) bool {
		return !(r >= '0' && r <= '9' || r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z')
	}) {
		if len(tok) == 8 && strings.Trim(tok, "0123456789ABCDEF") == "" && strings.Trim(tok, "0123456789") != "" {
			return true
		}
	}
	return false
}

// launchWork checks work recorded per launch: all launches or none, each
// derived, and summing to the candidate's totals.
func (c Candidate) launchWork() error {
	var sum Work
	n := 0
	for _, l := range c.Launches {
		w := l.Work
		if w == nil {
			continue
		}
		n++
		if w.Derivation == "" {
			return fmt.Errorf("launch %s: work has no derivation", l.Kernel)
		}
		if w.TensorFLOPs > 0 && w.TensorPrecision == "" {
			return fmt.Errorf("launch %s: tensor FLOPs without an operand precision", l.Kernel)
		}
		sum.ReadBytes += w.ReadBytes
		sum.WriteBytes += w.WriteBytes
		sum.TensorFLOPs += w.TensorFLOPs
		sum.ScalarFLOPs += w.ScalarFLOPs
	}
	near := func(a, b float64) bool { return math.Abs(a-b) <= 1e-9*max(math.Abs(a), math.Abs(b)) }
	switch {
	case n == 0:
		return nil
	case n != len(c.Launches):
		return fmt.Errorf("%d of %d launches record their own work; all or none must", n, len(c.Launches))
	case sum.ReadBytes != c.Work.ReadBytes || sum.WriteBytes != c.Work.WriteBytes ||
		!near(sum.TensorFLOPs, c.Work.TensorFLOPs) || !near(sum.ScalarFLOPs, c.Work.ScalarFLOPs):
		return fmt.Errorf("work of the launches does not sum to the candidate's work")
	}
	return nil
}

// An overlap is one group of a candidate's launches that run at once.
type overlap struct {
	name     string
	launches []int // indices into the candidate's launches
	sms      int   // SMs of all of them
}

// overlaps returns c's overlap groups in the order they first appear.
func (c Candidate) overlaps() []overlap {
	var gs []overlap
	for i, l := range c.Launches {
		if l.Overlap == "" {
			continue
		}
		j := slices.IndexFunc(gs, func(g overlap) bool { return g.name == l.Overlap })
		if j < 0 {
			gs = append(gs, overlap{name: l.Overlap})
			j = len(gs) - 1
		}
		gs[j].launches = append(gs[j].launches, i)
		gs[j].sms += l.SMs
	}
	return gs
}

// checkOverlap checks what a record can say of its own overlap groups:
// two or more launches each, each launch with its SMs, all with one
// count. Whether the SMs fit the device is a question for the device.
func (c Candidate) checkOverlap() error {
	for _, l := range c.Launches {
		if l.SMs < 0 {
			return fmt.Errorf("launch %s: %d SMs", l.Kernel, l.SMs)
		}
		if l.Overlap != "" && l.SMs == 0 {
			return fmt.Errorf("launch %s overlaps others in %q and does not say which SMs it is confined to", l.Kernel, l.Overlap)
		}
	}
	for _, g := range c.overlaps() {
		if len(g.launches) < 2 {
			return fmt.Errorf("overlap %q has one launch", g.name)
		}
		for _, i := range g.launches[1:] {
			if c.Launches[i].Count != c.Launches[g.launches[0]].Count {
				return fmt.Errorf("overlap %q: launches run %d and %d times", g.name, c.Launches[g.launches[0]].Count, c.Launches[i].Count)
			}
		}
	}
	return nil
}

// checkStaging checks what a record can say of its own staging; see
// [Staging]. Whether the pools fit the device is a question for the
// device.
func (c Candidate) checkStaging() error {
	s := c.Staging
	if s == nil {
		return nil
	}
	if len(s.Segments) < 2 || s.Microbatches < 1 {
		return fmt.Errorf("staging of %d segments and %d microbatches; it needs two segments and a microbatch", len(s.Segments), s.Microbatches)
	}
	staged := make(map[int]bool)
	pools := make(map[int]int) // SMs of each pool
	for i, seg := range s.Segments {
		if len(seg.Launches) == 0 {
			return fmt.Errorf("staging segment %d has no launches", i)
		}
		if seg.Pool < 0 {
			return fmt.Errorf("staging segment %d: pool %d", i, seg.Pool)
		}
		for j, li := range seg.Launches {
			if li < 0 || li >= len(c.Launches) {
				return fmt.Errorf("staging segment %d: launch %d of %d", i, li, len(c.Launches))
			}
			if staged[li] {
				return fmt.Errorf("staging: launch %s is staged twice", c.Launches[li].Kernel)
			}
			staged[li] = true
			l := c.Launches[li]
			switch {
			case l.Overlap != "":
				return fmt.Errorf("staging: launch %s is staged and overlaps others in %q", l.Kernel, l.Overlap)
			case l.SMs == 0:
				return fmt.Errorf("staging: launch %s does not say which SMs its pool holds", l.Kernel)
			case l.Count != s.Microbatches:
				return fmt.Errorf("staging: launch %s runs %d times, once for each of %d microbatches", l.Kernel, l.Count, s.Microbatches)
			}
			if sms, ok := pools[seg.Pool]; ok && sms != l.SMs {
				return fmt.Errorf("staging: pool %d holds %d SMs for one launch and %d for %s", seg.Pool, sms, l.SMs, l.Kernel)
			}
			pools[seg.Pool] = l.SMs
			if wait := i > 0 && j == 0 && seg.Pool != s.Segments[i-1].Pool; wait != (l.Follows == EventWait) {
				if wait {
					return fmt.Errorf("staging: launch %s starts segment %d on another pool and follows by %q, not %s", l.Kernel, i, l.Follows, EventWait)
				}
				return fmt.Errorf("staging: launch %s follows by %s and does not start a segment on another pool", l.Kernel, EventWait)
			}
		}
	}
	return nil
}

// pools returns the SMs of each pool of s, keyed by pool. c's staging
// must have passed checkStaging.
func (c Candidate) pools() map[int]int {
	pools := make(map[int]int)
	for _, seg := range c.Staging.Segments {
		pools[seg.Pool] = c.Launches[seg.Launches[0]].SMs
	}
	return pools
}

func (l Launch) blocks() int  { return int(l.Grid[0]) * int(l.Grid[1]) * int(l.Grid[2]) }
func (l Launch) threads() int { return int(l.Block[0]) * int(l.Block[1]) * int(l.Block[2]) }

// MedianNs returns the median of c's samples.
func (c Candidate) MedianNs() float64 { return median(c.sampleNs()) }

func (c Candidate) sampleNs() []int64 {
	ns := make([]int64, len(c.Samples))
	for i, s := range c.Samples {
		ns[i] = s.Ns
	}
	return ns
}

func median(ns []int64) float64 {
	s := slices.Clone(ns)
	sort.Slice(s, func(i, j int) bool { return s[i] < s[j] })
	if len(s) == 0 {
		return 0
	}
	if len(s)%2 == 1 {
		return float64(s[len(s)/2])
	}
	return float64(s[len(s)/2-1]+s[len(s)/2]) / 2
}

// spread returns (max-min)/median of ns, or 0 for fewer than two values.
func spread(ns []int64) float64 {
	if len(ns) < 2 {
		return 0
	}
	return float64(slices.Max(ns)-slices.Min(ns)) / median(ns)
}

// madScale turns a median absolute deviation into an estimate of the
// standard deviation of normal samples: 1.4826 for many samples, times
// the small-sample factor of Croux and Rousseeuw, "Time-efficient
// algorithms for two highly robust estimators of scale" (1992).
func madScale(n int) float64 {
	small := [...]float64{2: 1.196, 3: 1.495, 4: 1.363, 5: 1.206, 6: 1.200, 7: 1.140, 8: 1.129, 9: 1.107}
	if n < len(small) {
		return 1.4826 * small[n]
	}
	return 1.4826 * float64(n) / (float64(n) - 0.8)
}

// robustSpread returns the scaled median absolute deviation of ns over
// its median, or 0 for fewer than two values. Unlike [spread] it does not
// grow with the number of samples, and fewer than half of them being slow
// does not move it.
func robustSpread(ns []int64) float64 {
	if len(ns) < 2 {
		return 0
	}
	m := median(ns)
	dev := make([]float64, len(ns))
	for i, v := range ns {
		dev[i] = math.Abs(float64(v) - m)
	}
	return madScale(len(ns)) * medianOf(dev) / m
}

// Bimodal thresholds: the samples of one arm fall in two groups when the
// widest gap between neighbours is at least bimodalGap of the median and
// bimodalSeparation times the wider group, and each group holds a quarter
// of the samples and at least two of them.
const (
	bimodalMinSamples = 6
	bimodalGap        = 0.01
	bimodalSeparation = 3
)

// bimodal reports whether ns falls in two separated groups, so that its
// median describes neither.
func bimodal(ns []int64) bool {
	n := len(ns)
	if n < bimodalMinSamples {
		return false
	}
	s := slices.Clone(ns)
	slices.Sort(s)
	side := max(2, (n+3)/4)
	cut, gap := 0, int64(0)
	for i := side; i <= n-side; i++ {
		if g := s[i] - s[i-1]; g > gap {
			cut, gap = i, g
		}
	}
	if cut == 0 {
		return false
	}
	within := max(s[cut-1]-s[0], s[n-1]-s[cut])
	return float64(gap) >= bimodalGap*median(ns) && gap >= bimodalSeparation*within
}

// Floors is a decision's noise floor and what it was taken from.
type Floors struct {
	// Floor is the relative difference between two medians that the
	// decision cannot tell from no difference: the largest of the
	// robust spread of the control and of each candidate, the A/A gap,
	// and a floor the source stated. A bimodal arm adds nothing to it.
	Floor float64

	// Range is the widest (max-min)/median of any arm. It grows with the
	// number of samples and arms and one slow sample sets it; it is
	// reported for comparison and decides nothing.
	Range float64

	// AA is the relative gap between the median of the control and the
	// median of the candidate it repeats: a difference measured with no
	// change made. It is 0 when the control names no candidate.
	AA float64

	// Repeated reports whether any arm ran more than once or the source
	// stated a floor. Without it the decision has no floor at all, which
	// is not the same as a floor of 0.
	Repeated bool

	// Bimodal names the candidates whose samples fall in two separated
	// groups, and BimodalControl says the same of the control. A median
	// describes neither group, so [Decision.Truth] calls no order for
	// such a candidate, nor for any pair when the control is bimodal.
	Bimodal        []string
	BimodalControl bool
}

// Floors returns the decision's noise floor with its parts.
func (d Decision) Floors() Floors {
	var f Floors
	arm := func(ns []int64) bool {
		f.Range = max(f.Range, spread(ns))
		f.Repeated = f.Repeated || len(ns) > 1
		if bimodal(ns) {
			// Two groups of samples are a finding about the arm, not
			// noise every other pair of the decision must clear.
			return true
		}
		f.Floor = max(f.Floor, robustSpread(ns))
		return false
	}
	if d.Control != nil {
		f.BimodalControl = arm(d.Control.Ns)
	}
	for _, c := range d.Candidates {
		if arm(c.sampleNs()) {
			f.Bimodal = append(f.Bimodal, c.Name)
		}
		if d.Control != nil && c.Name == d.Control.Candidate && len(c.Samples) > 0 && len(d.Control.Ns) > 0 &&
			!f.BimodalControl && !slices.Contains(f.Bimodal, c.Name) {
			ma, mb := c.MedianNs(), median(d.Control.Ns)
			f.AA = (max(ma, mb) - min(ma, mb)) / min(ma, mb)
			f.Repeated = true
		}
	}
	f.Floor = max(f.Floor, f.AA)
	if d.Noise != nil {
		f.Floor = max(f.Floor, d.Noise.Relative)
		f.Repeated = true
	}
	return f
}

// Floor returns the decision's relative noise floor, [Floors.Floor]. A
// difference inside the floor is a tie. Floor is 0 when nothing in the
// decision was repeated, and then no pair of it can be called a tie or an
// order; [Decision.Truth] reports that.
func (d Decision) Floor() float64 { return d.Floors().Floor }

// An Order is the measured relation between two candidates.
type Order int

const (
	Unresolved Order = iota // nothing was repeated: no floor to judge against
	Tie                     // medians differ by no more than the floor
	FirstFaster
	SecondFaster
)

func (o Order) String() string {
	return [...]string{"unresolved", "tie", "first faster", "second faster"}[o]
}

// Truth returns the measured order of candidates a and b of d, and the
// relative size of the difference. The order is [Unresolved] when
// the decision has no floor or the samples of a, b or the control are
// bimodal.
func (d Decision) Truth(a, b Candidate) (Order, float64) {
	if len(a.Samples) == 0 || len(b.Samples) == 0 {
		return Unresolved, 0
	}
	ma, mb := a.MedianNs(), b.MedianNs()
	gap := (max(ma, mb) - min(ma, mb)) / min(ma, mb)
	f := d.Floors()
	switch {
	case !f.Repeated || f.BimodalControl || slices.Contains(f.Bimodal, a.Name) || slices.Contains(f.Bimodal, b.Name):
		return Unresolved, gap
	case gap <= f.Floor:
		return Tie, gap
	case ma < mb:
		return FirstFaster, gap
	}
	return SecondFaster, gap
}
