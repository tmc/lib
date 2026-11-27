package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

// Hardware counters in a capture.
//
// The agent samples: it enables CUPTI's range profiler on the target's
// context and starts it around a few launches of each kernel name. Enabled
// and not started the profiler costs nothing measurable; a sampled launch
// costs about 9 ms on a GB10, so the request bounds how many there are. No
// kernel runs twice and nothing is replayed.
//
// A set of counters that needs several passes takes them from consecutive
// sampled launches of one kernel, and no other kernel is sampled until that
// set is complete. A single-pass set has no such constraint, which is why
// the default set is one.

// metricsOff is the --metrics value that asks for no counters.
const metricsOff = "off"

// metricsOn is the --metrics value that asks for the default set whatever
// the run's length: a capture too short for the default budget names it.
const metricsOn = "on"

// metricsDefault is the set a capture collects when --metrics is not given.
const metricsDefault = "icache"

// The counters of the icache set, by role. They fit in one pass on a GB10.
const (
	metricNoInstruction = "smsp__warps_issue_stalled_no_instruction.sum"
	metricWarpsActive   = "smsp__warps_active.sum"
	metricIDCRequests   = "idc__requests.sum"
	metricIDCMisses     = "idc__requests_lookup_miss.sum"
	metricGCCRequests   = "gcc__cache_requests_type_instruction.sum"
	metricGCCMisses     = "gcc__cache_requests_type_instruction_lookup_miss.sum"
	metricInstructions  = "smsp__inst_executed.sum"
	metricL2Sectors     = "lts__t_sectors_srcunit_gcc.sum"
	metricL2Misses      = "lts__t_sectors_srcunit_gcc_lookup_miss.sum"
)

// metricSets are the named sets --metrics accepts. icache asks where
// instruction fetch stalls: warps with no instruction to issue, and requests
// and misses at the per-SM instruction cache and the shared code cache
// behind it. icache-l2 adds the code cache's own requests to L2, which
// costs a second pass.
var metricSets = map[string][]string{
	"icache":    {metricNoInstruction, metricWarpsActive, metricIDCRequests, metricIDCMisses, metricGCCRequests, metricGCCMisses, metricInstructions},
	"icache-l2": {metricNoInstruction, metricWarpsActive, metricIDCRequests, metricIDCMisses, metricGCCRequests, metricGCCMisses, metricInstructions, metricL2Sectors, metricL2Misses, advise.L2FabricRead, advise.L2FabricWrite, advise.L2TotalSectors},
}

// metricSetNames lists the named sets in a fixed order.
func metricSetNames() []string {
	names := make([]string, 0, len(metricSets))
	for n := range metricSets {
		names = append(names, n)
	}
	sort.Strings(names)
	return names
}

var metricName = regexp.MustCompile(`^[a-z0-9_]+(\.[a-z0-9_]+)*$`)

// parseMetricsSpec expands a --metrics value into counter names: named
// sets and counter names, comma-separated, in order and without repeats.
func parseMetricsSpec(spec string) ([]string, error) {
	var names []string
	seen := map[string]bool{}
	for _, f := range strings.Split(spec, ",") {
		f = strings.TrimSpace(f)
		if f == "" {
			return nil, fmt.Errorf("empty name in %q", spec)
		}
		set, ok := metricSets[f]
		if !ok {
			if !metricName.MatchString(f) || !strings.Contains(f, "__") {
				return nil, fmt.Errorf("%q is neither a named set (%s) nor a counter name", f, strings.Join(metricSetNames(), ", "))
			}
			set = []string{f}
		}
		for _, n := range set {
			if !seen[n] {
				seen[n] = true
				names = append(names, n)
			}
		}
	}
	return names, nil
}

// A metricsRequest is what the agent is asked to sample.
type metricsRequest struct {
	// Sets is how many complete sets of values to take per kernel.
	Sets uint32 `json:"sets"`
	// Skip is how many launches of a kernel pass before its first sample.
	Skip uint32 `json:"skip"`
	// BudgetPPM bounds the time spent sampling, as parts per million of
	// the time since the first launch. 1000000 is no bound.
	BudgetPPM uint64 `json:"budget_ppm"`
	// Gap is how many launches a half-collected multi-pass set waits for
	// its kernel before it is abandoned.
	Gap uint32 `json:"gap"`
	// Exclude is a POSIX extended regular expression; a kernel whose
	// symbol name it matches is never sampled.
	Exclude string `json:"exclude,omitempty"`
}

// defaultMetricsRequest is the request of a capture that was not asked for
// counters: at most 1% of the run. The agent samples only with 10 ms
// unspent, so nothing is sampled in the first second. The first sample
// also pays for the profiler's setup, about 0.4 s once, which the budget
// does not count. A kernel's first sample and a later one differ (the
// first finds its code cold), so two sets are taken.
var defaultMetricsRequest = metricsRequest{Sets: 2, Skip: 1, BudgetPPM: 10000, Gap: 4096}

// flagMetricsRequest is the request of a capture given --metrics: the
// caller asked for counters, so sampling starts at once and is bounded only
// by the sets taken per kernel.
var flagMetricsRequest = metricsRequest{Sets: 3, Skip: 1, BudgetPPM: 1000000, Gap: 4096}

// text is the request as the agent reads it. The pass count is not in it:
// it depends on the chip, and each chip's directory carries its own.
func (r metricsRequest) text() string {
	var b strings.Builder
	fmt.Fprintf(&b, "sets %d\nskip %d\nbudget_ppm %d\ngap %d\n", r.Sets, r.Skip, r.BudgetPPM, r.Gap)
	if r.Exclude != "" {
		fmt.Fprintf(&b, "exclude %s\n", r.Exclude)
	}
	return b.String()
}

// A metricsPlan is a counter configuration for one chip and the means to
// evaluate the counter images collected under it.
type metricsPlan interface {
	// Configuration returns the configuration image and its pass count.
	Configuration() ([]byte, uint)
	// Evaluate returns one value per configured counter, in order.
	Evaluate(image []byte, rangeIndex uint) ([]float64, error)
	Close() error
}

// A metricsBackend builds plans. The real one asks the loaded CUPTI; tests
// supply their own.
type metricsBackend interface {
	// Version is the CUPTI version plans are built and evaluated by.
	Version() (uint32, error)
	// Chips names every chip a plan can be built for.
	Chips() ([]string, error)
	// Plan configures names for chip.
	Plan(chip string, names []string) (metricsPlan, error)
}

// chipMetrics is the request as one chip can meet it, or reason says why
// it cannot and there is no plan.
type chipMetrics struct {
	names       []string
	unavailable []metricUnavailable
	passes      uint
	plan        metricsPlan
	reason      string
}

// metricUnavailable is a requested counter the chip does not offer.
type metricUnavailable struct {
	Name  string `json:"name"`
	Error string `json:"error"`
}

// captureMetrics is the counters part of a capture's status. Reason says
// why there are none when there are none; a capture is never failed for it.
type captureMetrics struct {
	// Requested is the --metrics value, or the default set's name.
	Requested string `json:"requested"`
	// Source is "flag" or "default".
	Source string `json:"source"`
	Reason string `json:"reason,omitempty"`
	// Chip is the chip the target's agent sampled on, and Names, Passes
	// and Unavailable are the request as that chip met it. They are
	// absent until an agent names its chip, which it does at its first
	// sample: the controller configures every chip it can before the
	// target starts and does not ask the device.
	Chip string `json:"chip,omitempty"`
	// Names are the counters collected, in the order of every Values.
	Names []string `json:"names,omitempty"`
	// Unavailable are requested counters left out. They have no values;
	// a reader must not take them as zero.
	Unavailable []metricUnavailable `json:"unavailable,omitempty"`
	Passes      uint                `json:"passes,omitempty"`
	Request     *metricsRequest     `json:"request,omitempty"`
	// LaunchesSeen is every kernel launch the sampler saw; Sampled is how
	// many it profiled. A sampled launch ran between two synchronizations
	// and its timing is not the unprofiled one: SampledCorrelationIDs of
	// each process names them.
	LaunchesSeen uint64 `json:"launches_seen"`
	Sampled      uint64 `json:"sampled"`
	Sets         uint64 `json:"sets"`
	// Resets counts half-collected sets abandoned by restarting the
	// profiler.
	Resets uint64 `json:"resets,omitempty"`
	// SpentNanos is the time the target was held for sampling: profiler
	// setup and every sampled launch, start to stop. FirstNanos is the
	// setup and the first sampled launch, the part the budget does not
	// count.
	SpentNanos uint64 `json:"spent_ns"`
	FirstNanos uint64 `json:"first_ns,omitempty"`
	// PrepareNanos is the time the controller took to configure the
	// counters before it started the target.
	PrepareNanos uint64 `json:"prepare_ns,omitempty"`
	// KernelNanos is the summed duration of every valid kernel record in
	// the capture, the denominator of each kernel's share.
	KernelNanos uint64 `json:"kernel_ns,omitempty"`
	// GraphRecords counts the capture's kernel records that came from a
	// CUDA graph replay. The sampler acts on driver launch calls, and a
	// graph replay is one call that launches no kernel by itself, so no
	// node of a replayed graph is sampled: GraphNote says so when there
	// are any.
	GraphRecords uint64 `json:"graph_records,omitempty"`
	GraphNote    string `json:"graph_note,omitempty"`
	// SetAside is what sampling removed from the capture's projection.
	SetAside  *metricsSetAside `json:"set_aside,omitempty"`
	Processes []metricsProcess `json:"processes,omitempty"`
	Kernels   []kernelMetrics  `json:"kernels,omitempty"`

	dir   string
	cupti uint32                  // the CUPTI version that evaluates
	plan  metricsPlan             // the plan of Chip
	chips map[string]*chipMetrics // every chip configured, by name
}

// metricsProcess is one agent generation's account of its sampling.
type metricsProcess struct {
	PID        uint64 `json:"pid"`
	Generation uint64 `json:"generation"`
	Reason     string `json:"reason,omitempty"`
	Launches   uint64 `json:"launches"`
	Sampled    uint64 `json:"sampled"`
	Sets       uint64 `json:"sets"`
	// BudgetSkips counts launches not sampled because the budget said
	// no; Contended counts launches that ran inside another
	// launch's sample, which discards it; OtherContext counts launches on
	// a context other than the profiled one; Captured counts launches
	// declined because a stream was capturing or beginning a capture,
	// which a sample would invalidate. CaptureWaits counts begin capture
	// calls that waited for a sample to end, CaptureWaitTimeouts those that
	// gave up waiting, and CaptureAbandons the samples dropped, without
	// their stop, because such a begin went on into the driver; after one
	// the sampler takes nothing more until no capture is open.
	// ProfilerPoisoned says which teardown of the profiler failed, after
	// which the sampler took nothing more for the rest of the process,
	// and RetainedImages how many counter images it then kept, since the
	// profiler may still reach them.
	BudgetSkips           uint64   `json:"budget_skips,omitempty"`
	Contended             uint64   `json:"contended,omitempty"`
	Captured              uint64   `json:"captured,omitempty"`
	CaptureWaits          uint64   `json:"capture_waits,omitempty"`
	CaptureWaitTimeouts   uint64   `json:"capture_wait_timeouts,omitempty"`
	CaptureAbandons       uint64   `json:"capture_abandons,omitempty"`
	ProfilerPoisoned      string   `json:"profiler_poisoned,omitempty"`
	RetainedImages        uint64   `json:"retained_images,omitempty"`
	OtherContext          uint64   `json:"other_context,omitempty"`
	Unnamed               uint64   `json:"unnamed,omitempty"`
	SampledCorrelationIDs []uint64 `json:"sampled_correlation_ids,omitempty"`
	SampledIDsTruncated   bool     `json:"sampled_ids_truncated,omitempty"`
}

// kernelMetrics is one kernel symbol's counters.
type kernelMetrics struct {
	Name string `json:"name"`
	// Launches is how many launches the sampler saw. Records and Nanos
	// are the kernel's valid activity records and their summed duration;
	// they are zero when the capture recorded none under this name.
	Launches uint64 `json:"launches"`
	Records  uint64 `json:"records,omitempty"`
	Nanos    uint64 `json:"ns,omitempty"`
	// ModuleSHA256 is the digest of the module image the kernel's records
	// name, when they name exactly one.
	ModuleSHA256 string `json:"module_sha256,omitempty"`
	// State is "ok", "excluded" (the request's pattern matched), or
	// "failed": the profiler refused this kernel, Error says how, and it
	// was not sampled again.
	State     string `json:"state"`
	Error     string `json:"error,omitempty"`
	Discarded uint64 `json:"discarded,omitempty"`
	Abandoned uint64 `json:"abandoned,omitempty"`
	// Sets are the completed sets in the order they were taken. The first
	// is the kernel's earliest sample.
	Sets []metricSet `json:"sets,omitempty"`
}

// metricSet is one complete set of counter values for one kernel.
// metricLaunch retains the native callback identity for a single-pass
// counter image. This is scoped to the set's PID and this generation.
// The same correlation can include a profiler-internal activity. Match
// the workload activity and its module independently.
type metricLaunch struct {
	Generation    uint64 `json:"generation"`
	ContextID     uint32 `json:"context_id"`
	CorrelationID uint32 `json:"correlation_id"`
}

type metricSet struct {
	// FabricRatio is absent unless all three sector counters were evaluated.
	FabricRatio *float64 `json:"l2_fabric_ratio,omitempty"`

	PID    uint64    `json:"pid"`
	Values []float64 `json:"values,omitempty"`
	Nanos  uint64    `json:"ns"`
	Launch *metricLaunch `json:"launch,omitempty"`
	// Error says why Values is absent: the image did not evaluate.
	Error string `json:"error,omitempty"`
}

// prepareMetrics resolves a capture's counter request and writes it to a
// directory under dir for the agent: request.txt, and for every chip the
// backend can configure a directory named for the chip holding config.bin,
// names.txt and its own request.txt with the pass count. The agent picks
// its chip's. It never fails the capture: a request that cannot be met is
// returned with its Reason and no directory. spec is the --metrics value,
// empty for the default.
func prepareMetrics(backend metricsBackend, dir, spec, exclude string) (*captureMetrics, string) {
	m := &captureMetrics{Requested: spec, Source: "flag"}
	request := flagMetricsRequest
	if spec == "" {
		// Opt-in by default: CUPTI Range Profiler initialization + first
		// icache probe triggers a ~0.4-1.6 s stall at t=1 s and installs
		// per-launch callbacks. Callers opt in with --metrics=icache or
		// --metrics=on.
		m.Requested, m.Source, m.Reason = metricsOff, "default", "off"
		return m, ""
	}
	if m.Requested == metricsOff {
		m.Reason = "off"
		return m, ""
	}
	if m.Requested == metricsOn {
		m.Requested = metricsDefault
	}
	names, err := parseMetricsSpec(m.Requested)
	if err != nil {
		m.Reason = err.Error()
		return m, ""
	}
	request.Exclude = exclude
	if backend == nil {
		m.Reason = "no counter backend"
		return m, ""
	}
	m.cupti, err = backend.Version()
	if err == nil && m.cupti == 0 {
		err = errors.New("it reports none")
	}
	if err != nil {
		m.Reason = "CUPTI version unknown: " + firstLine(err)
		return m, ""
	}
	chips, err := backend.Chips()
	if err == nil && len(chips) == 0 {
		err = errors.New("the backend configures no chip")
	}
	if err != nil {
		m.Reason = "no chip to configure counters for: " + firstLine(err)
		return m, ""
	}
	m.chips = map[string]*chipMetrics{}
	planned := 0
	for _, chip := range chips {
		if !chipDirName(chip) {
			continue
		}
		c := planChip(backend, chip, names)
		m.chips[chip] = c
		if c.plan != nil {
			planned++
		}
	}
	if planned == 0 {
		// No chip can be sampled, so say why of the first.
		if first := m.chips[chips[0]]; first != nil {
			m.Reason, m.Unavailable = first.reason, first.unavailable
			if len(chips) > 1 {
				m.Reason = fmt.Sprintf("none of the %d chips this CUPTI knows can be sampled as asked; for one: %s", len(chips), first.reason)
			}
		} else {
			m.Reason = fmt.Sprintf("no chip to configure counters for: chip name %q cannot name a directory", chips[0])
		}
		m.chips = nil
		return m, ""
	}
	m.Request = &request
	out := filepath.Join(dir, "metrics")
	err = os.Mkdir(out, 0o700)
	if err == nil {
		err = os.WriteFile(filepath.Join(out, "request.txt"), []byte(request.text()), 0o600)
	}
	for chip, c := range m.chips {
		if err != nil {
			break
		}
		if c.plan == nil {
			continue
		}
		sub := filepath.Join(out, chip)
		config, _ := c.plan.Configuration()
		if err = os.Mkdir(sub, 0o700); err != nil {
			break
		}
		if err = os.WriteFile(filepath.Join(sub, "config.bin"), config, 0o600); err != nil {
			break
		}
		if err = os.WriteFile(filepath.Join(sub, "names.txt"), []byte(strings.Join(c.names, "\n")+"\n"), 0o600); err != nil {
			break
		}
		err = os.WriteFile(filepath.Join(sub, "request.txt"), []byte(fmt.Sprintf("passes %d\n", c.passes)), 0o600)
	}
	if err != nil {
		m.Reason = "write counter request: " + err.Error()
		m.closePlans()
		_ = os.RemoveAll(out)
		return m, ""
	}
	m.dir = out
	return m, out
}

// chipDirName reports whether chip can name a directory the agent will
// open: the agent accepts letters, digits and underscores.
func chipDirName(chip string) bool {
	if chip == "" || len(chip) > 31 {
		return false
	}
	for _, r := range chip {
		if !(r >= 'A' && r <= 'Z' || r >= 'a' && r <= 'z' || r >= '0' && r <= '9' || r == '_') {
			return false
		}
	}
	return true
}

// planChip configures names for chip, leaving out the counters the chip
// does not offer. A chip that cannot be sampled comes back with its reason
// and no plan.
func planChip(backend metricsBackend, chip string, names []string) *chipMetrics {
	c := &chipMetrics{names: names}
	plan, err := backend.Plan(chip, names)
	if err != nil {
		// One counter the chip lacks refuses the whole configuration, so
		// find which and go on with the rest.
		var kept []string
		for _, n := range names {
			p, e := backend.Plan(chip, []string{n})
			if e != nil {
				c.unavailable = append(c.unavailable, metricUnavailable{Name: n, Error: firstLine(e)})
				continue
			}
			_ = p.Close()
			kept = append(kept, n)
		}
		c.names = nil
		if len(kept) == 0 {
			c.reason = fmt.Sprintf("%s offers none of the requested counters", chip)
			return c
		}
		if len(kept) == len(names) {
			c.reason = "counters do not configure together: " + firstLine(err)
			return c
		}
		if plan, err = backend.Plan(chip, kept); err != nil {
			c.reason = "available counters do not configure together: " + firstLine(err)
			return c
		}
		c.names = kept
	}
	c.plan = plan
	_, c.passes = plan.Configuration()
	return c
}

// use makes chip the capture's: the status reports the request as that
// chip met it, and counter images are evaluated with its plan. It returns
// why the chip has no plan, when it has none.
func (m *captureMetrics) use(chip string) string {
	m.Chip = chip
	c := m.chips[chip]
	if c == nil {
		return fmt.Sprintf("the loaded CUPTI did not list the target's chip, %s, so nothing was configured for it", chip)
	}
	m.Names, m.Unavailable, m.Passes, m.plan = c.names, c.unavailable, c.passes, c.plan
	return c.reason
}

// closePlans releases every plan the request holds.
func (m *captureMetrics) closePlans() {
	closed := false
	for _, c := range m.chips {
		if c.plan != nil {
			_ = c.plan.Close()
			closed = closed || c.plan == m.plan
		}
	}
	if m.plan != nil && !closed {
		_ = m.plan.Close()
	}
	m.plan, m.chips = nil, nil
}

// agentMetrics is the agent's metrics-PID-GENERATION.json.
type agentMetrics struct {
	Version      int    `json:"version"`
	Passes       uint32 `json:"passes"`
	CUPTI        uint32 `json:"cupti_version"`
	PID          uint64 `json:"pid"`
	Generation   uint64 `json:"generation"`
	Reason       string `json:"reason"`
	Chip         string `json:"chip"`
	Launches     uint64 `json:"launches"`
	Starts       uint64 `json:"starts"`
	Resets       uint64 `json:"resets"`
	SpentNanos   uint64 `json:"spent_ns"`
	FirstNanos   uint64 `json:"first_start_ns"`
	OtherContext uint64 `json:"other_context"`
	Unnamed      uint64 `json:"unnamed_or_table_full"`
	BudgetSkips  uint64 `json:"budget_skips"`
	Contended    uint64 `json:"contended"`
	Captured     uint64 `json:"captured"`
	CaptureWaits uint64 `json:"capture_waits"`
	WaitTimeouts uint64 `json:"capture_wait_timeouts"`
	Abandons     uint64 `json:"capture_abandons"`
	Poisoned     string `json:"profiler_poisoned"`
	Retained     uint64 `json:"retained_images"`
	Kernels      []struct {
		Index         uint32 `json:"index"`
		Name          string `json:"name"`
		Launches      uint64 `json:"launches"`
		Discarded     uint64 `json:"discarded"`
		Abandoned     uint64 `json:"abandoned"`
		State         string `json:"state"`
		FailedOp      string `json:"failed_op"`
		FailedMessage string `json:"failed_message"`
	} `json:"kernels"`
	Sets []struct {
		Image  uint32 `json:"image"`
		Kernel uint32 `json:"kernel"`
		Ranges uint64 `json:"ranges"`
		Nanos  uint64 `json:"ns"`
	} `json:"sets"`
	Sampled   []uint64 `json:"sampled_correlation_ids"`
	Truncated bool     `json:"sampled_ids_truncated"`
}

type agentSetEvidence struct {
	Passes uint32 `json:"passes"`
	Launch *struct {
		ContextID     uint32 `json:"context_id"`
		CorrelationID uint32 `json:"correlation_id"`
	} `json:"launch"`
}

// metricEvidenceKeys checks that the identity fields of an object are
// explicit, canonical, and unique. The legacy report decoder separately
// retains counters for display when identity cannot be established.
func metricEvidenceKeys(data []byte, required []string, optional ...string) map[string]json.RawMessage {
	d := json.NewDecoder(bytes.NewReader(data))
	if tok, err := d.Token(); err != nil || tok != json.Delim('{') {
		return nil
	}
	fields := make(map[string]json.RawMessage)
	for d.More() {
		tok, err := d.Token()
		key, ok := tok.(string)
		if err != nil || !ok {
			return nil
		}
		var value json.RawMessage
		if err := d.Decode(&value); err != nil {
			return nil
		}
		for _, keys := range [][]string{required, optional} {
			for _, name := range keys {
				if !strings.EqualFold(key, name) {
					continue
				}
				if key != name || fields[name] != nil || bytes.Equal(value, []byte("null")) {
					return nil
				}
				fields[name] = value
			}
		}
	}
	if _, err := d.Token(); err != nil {
		return nil
	}
	for _, name := range required {
		if fields[name] == nil {
			return nil
		}
	}
	return fields
}

// agentSetEvidenceFor verifies selectors before interpreting the optional
// launch details. An ambiguous selector can misidentify a sibling set, so
// the report cannot provide identity evidence when any selector is malformed.
func agentSetEvidenceFor(data []byte, a agentMetrics) []agentSetEvidence {
	run := metricEvidenceKeys(data, []string{
		"version", "passes", "pid", "generation", "chip", "cupti_version", "reason",
		"profiler_poisoned", "starts", "sampled_ids_truncated", "sampled_correlation_ids", "kernels", "sets",
	})
	if run == nil {
		return nil
	}
	var kernels, sets []json.RawMessage
	if err := json.Unmarshal(run["kernels"], &kernels); err != nil || len(kernels) != len(a.Kernels) {
		return nil
	}
	if err := json.Unmarshal(run["sets"], &sets); err != nil || len(sets) != len(a.Sets) {
		return nil
	}
	index := make(map[uint32]bool, len(kernels))
	for i, raw := range kernels {
		k := a.Kernels[i]
		if metricEvidenceKeys(raw, []string{"index", "name"}) == nil || k.Name == "" || index[k.Index] {
			return nil
		}
		index[k.Index] = true
	}
	evidence := make([]agentSetEvidence, len(sets))
	for i, raw := range sets {
		fields := metricEvidenceKeys(raw, []string{"image", "kernel", "ranges"}, "passes", "launch")
		if fields == nil || !index[a.Sets[i].Kernel] {
			return nil
		}
		if launch := fields["launch"]; launch != nil {
			if fields["passes"] == nil || metricEvidenceKeys(launch, []string{"context_id", "correlation_id"}) == nil {
				return nil
			}
			if err := json.Unmarshal(raw, &evidence[i]); err != nil {
				return nil
			}
		}
	}
	return evidence
}

// A metricsSetAside is what a capture left out of its projection because
// the sampler profiled it. A sampled launch runs between two
// synchronizations with the profiler armed, which on a GB10 costs about
// 8 ms of host time around a kernel of microseconds, and the profiler
// launches a kernel of its own, WaitNs, in the target's context under the
// same correlation id. The launches either side start or end against that,
// so none of these records is a timing of the workload.
//
// The journals attached to the capture still hold every record. A reader
// of the journals sets the same launches aside by Windows, or by each
// process's SampledCorrelationIDs.
type metricsSetAside struct {
	// Records and Nanos count the kernel records removed: every record
	// carrying a sampled launch's correlation id, and the kernel launch
	// before and after them in the process. Sampled is how many sampled
	// launches had a record, and ProfilerRecords how many further records
	// carried their ids: the profiler's own kernels.
	Records         uint64 `json:"records"`
	Nanos           uint64 `json:"nanos"`
	Sampled         uint64 `json:"sampled"`
	ProfilerRecords uint64 `json:"profiler_records,omitempty"`
	// Unmatched counts sampled launches with no kernel record to remove.
	Unmatched uint64 `json:"unmatched,omitempty"`
	// Incomplete reports that an agent's list of sampled launches was
	// cut short, so sampled launches remain in the projection.
	Incomplete bool `json:"incomplete,omitempty"`
	// Windows are the device intervals set aside, from the start of the
	// launch before a sampled one to the latest end among it, the
	// profiler's kernel and the launch after, merged where they overlap
	// and ordered by process and start.
	Windows []metricsWindow `json:"windows,omitempty"`
}

// A metricsWindow is an interval of one process's device timeline.
type metricsWindow struct {
	Process uint64 `json:"process"`
	Start   uint64 `json:"start"`
	End     uint64 `json:"end"`
}

// setAside removes the sampled launches of m.Processes and their
// neighbours from activities, records what it removed and returns the
// rest. It leaves activities itself as it was.
func (m *captureMetrics) setAside(activities []captureActivity) []captureActivity {
	// sampled holds each process's sampled correlation ids, true once a
	// record with the id has been found.
	sampled := map[uint64]map[uint32]bool{}
	var total int
	var incomplete bool
	for _, p := range m.Processes {
		incomplete = incomplete || p.SampledIDsTruncated
		for _, id := range p.SampledCorrelationIDs {
			if sampled[p.PID] == nil {
				sampled[p.PID] = map[uint32]bool{}
			}
			if _, ok := sampled[p.PID][uint32(id)]; !ok {
				sampled[p.PID][uint32(id)] = false
				total++
			}
		}
	}
	if total == 0 && !incomplete {
		return activities
	}
	aside := &metricsSetAside{Incomplete: incomplete}
	m.SetAside = aside
	kernels := map[uint64][]int{}
	for i, a := range activities {
		if a.Subtype == "kernel" && sampled[a.Process] != nil {
			kernels[a.Process] = append(kernels[a.Process], i)
		}
	}
	drop := map[int]bool{}
	for pid, index := range kernels {
		sort.SliceStable(index, func(i, j int) bool { return activities[index[i]].Start < activities[index[j]].Start })
		// seen reports whether the record at index[j] carries a sampled
		// id, and counts it.
		seen := func(j int) bool {
			id := activities[index[j]].Correlation
			found, ok := sampled[pid][id]
			if !ok {
				return false
			}
			if found {
				aside.ProfilerRecords++
			} else {
				aside.Sampled++
				sampled[pid][id] = true
			}
			return true
		}
		for j := 0; j < len(index); j++ {
			if !seen(j) {
				continue
			}
			lo, hi := max(j-1, 0), min(j+1, len(index)-1)
			w := metricsWindow{Process: pid, Start: activities[index[lo]].Start}
			for _, k := range index[lo : hi+1] {
				drop[k] = true
				w.End = max(w.End, activities[k].End)
			}
			aside.Windows = append(aside.Windows, w)
		}
	}
	aside.Unmatched = uint64(total) - aside.Sampled
	sort.Slice(aside.Windows, func(i, j int) bool {
		a, b := aside.Windows[i], aside.Windows[j]
		if a.Process != b.Process {
			return a.Process < b.Process
		}
		return a.Start < b.Start
	})
	merged := aside.Windows[:0]
	for _, w := range aside.Windows {
		if n := len(merged); n > 0 && merged[n-1].Process == w.Process && w.Start <= merged[n-1].End {
			merged[n-1].End = max(merged[n-1].End, w.End)
			continue
		}
		merged = append(merged, w)
	}
	aside.Windows = merged
	kept := make([]captureActivity, 0, len(activities)-len(drop))
	for i, a := range activities {
		if !drop[i] {
			kept = append(kept, a)
			continue
		}
		aside.Records++
		if a.Valid && a.End >= a.Start {
			aside.Nanos += a.End - a.Start
		}
	}
	return kept
}

// collect reads what the agents wrote, evaluates the counter images, sets
// the sampled launches aside and joins the kernels to the capture's
// remaining activity records, which it returns. It releases the plan. A
// request that was never sent to an agent is left as it is.
func (m *captureMetrics) collect(activities []captureActivity) []captureActivity {
	if m == nil || m.plan == nil && m.chips == nil {
		return activities
	}
	defer m.closePlans()
	files, _ := filepath.Glob(filepath.Join(m.dir, "metrics-*.json"))
	sort.Strings(files)
	byName := map[string]*kernelMetrics{}
	var order []string
	var reasons []string
	var skips uint64
	var poisoned string
	for _, path := range files {
		data, err := os.ReadFile(path)
		if err != nil {
			reasons = append(reasons, err.Error())
			continue
		}
		var a agentMetrics
		if err := json.Unmarshal(data, &a); err != nil {
			reasons = append(reasons, fmt.Sprintf("%s: %v", filepath.Base(path), err))
			continue
		}
		if a.Poisoned != "" && poisoned == "" {
			poisoned = a.Poisoned
		}
		p := metricsProcess{PID: a.PID, Generation: a.Generation, Reason: a.Reason, Launches: a.Launches, Sampled: a.Starts, BudgetSkips: a.BudgetSkips, Contended: a.Contended, Captured: a.Captured, CaptureWaits: a.CaptureWaits, CaptureWaitTimeouts: a.WaitTimeouts, CaptureAbandons: a.Abandons, ProfilerPoisoned: a.Poisoned, RetainedImages: a.Retained, OtherContext: a.OtherContext, Unnamed: a.Unnamed, SampledCorrelationIDs: a.Sampled, SampledIDsTruncated: a.Truncated}
		if a.Reason != "" {
			reasons = append(reasons, a.Reason)
		}
		// The first agent to name a chip names the capture's. One that
		// sampled on another chip has counters under another
		// configuration, which this report has no place for.
		var foreign string
		switch {
		case a.Chip == "" || a.Chip == m.Chip:
		case m.Chip == "" && m.chips != nil:
			if foreign = m.use(a.Chip); foreign != "" {
				reasons = append([]string{foreign}, reasons...)
			}
		default:
			foreign = fmt.Sprintf("sampled on chip %s; this capture reports the counters of %s", a.Chip, m.Chip)
		}
		index := map[uint32]*kernelMetrics{}
		for _, k := range a.Kernels {
			km := byName[k.Name]
			if km == nil {
				km = &kernelMetrics{Name: k.Name, State: k.State}
				byName[k.Name] = km
				order = append(order, k.Name)
			}
			index[k.Index] = km
			km.Launches += k.Launches
			km.Discarded += k.Discarded
			km.Abandoned += k.Abandoned
			if k.State != "ok" && km.Error == "" {
				km.State = k.State
				if k.State == "failed" {
					km.Error = strings.TrimSuffix(k.FailedOp+": "+k.FailedMessage, ": ")
				}
			}
		}
		var evidence []agentSetEvidence
		if a.Version == 1 && a.Passes == 1 && a.PID != 0 && a.Generation != 0 && a.Reason == "" && a.Poisoned == "" &&
			a.Chip != "" && a.Chip == m.Chip && a.CUPTI == m.cupti && !a.Truncated && a.Starts == uint64(len(a.Sampled)) &&
			filepath.Base(path) == fmt.Sprintf("metrics-%d-%d.json", a.PID, a.Generation) {
			evidence = agentSetEvidenceFor(data, a)
		}
		samples := make(map[uint64]int)
		images := make(map[uint32]int)
		claims := make(map[uint32]int)
		if evidence != nil {
			for _, id := range a.Sampled {
				samples[id]++
			}
			for i, e := range evidence {
				images[a.Sets[i].Image]++
				if e.Launch != nil {
					claims[e.Launch.CorrelationID]++
				}
			}
		}
		for i, s := range a.Sets {
			km := index[s.Kernel]
			if km == nil {
				continue
			}
			set := metricSet{PID: a.PID, Nanos: s.Nanos}
			if set.Error = foreign; foreign == "" {
				set.Values, set.Error = m.evaluate(fmt.Sprintf("%s-%d.cdi", strings.TrimSuffix(path, ".json"), s.Image), s.Ranges)
			}
			if v, ok := advise.L2FabricRatio(m.Names, set.Values); ok && set.Error == "" {
				set.FabricRatio = &v
			}
			if evidence != nil && set.Error == "" && s.Ranges == 1 && images[s.Image] == 1 {
				e := evidence[i]
				if launch := e.Launch; e.Passes == 1 && launch != nil && launch.ContextID != 0 && launch.CorrelationID != 0 &&
					samples[uint64(launch.CorrelationID)] == 1 && claims[launch.CorrelationID] == 1 {
					set.Launch = &metricLaunch{Generation: a.Generation, ContextID: launch.ContextID, CorrelationID: launch.CorrelationID}
				}
			}
			km.Sets = append(km.Sets, set)
			p.Sets++
		}
		m.LaunchesSeen += a.Launches
		m.Sampled += a.Starts
		m.Sets += p.Sets
		m.Resets += a.Resets
		m.SpentNanos += a.SpentNanos
		if m.FirstNanos == 0 {
			m.FirstNanos = a.FirstNanos
		}
		skips += a.BudgetSkips
		m.Processes = append(m.Processes, p)
	}
	activities = m.setAside(activities)
	modules := map[string]map[string]bool{}
	for _, a := range activities {
		if a.Subtype != "kernel" || !a.Valid || a.End < a.Start {
			continue
		}
		m.KernelNanos += a.End - a.Start
		if a.GraphID != 0 {
			m.GraphRecords++
		}
		km := byName[a.Name]
		if km == nil {
			continue
		}
		km.Records++
		km.Nanos += a.End - a.Start
		if a.ModuleSHA256 != "" {
			if modules[a.Name] == nil {
				modules[a.Name] = map[string]bool{}
			}
			modules[a.Name][a.ModuleSHA256] = true
		}
	}
	var failed string
	for _, name := range order {
		km := byName[name]
		if km.State == "failed" && failed == "" {
			failed = name + ": " + km.Error
		}
		if len(modules[name]) == 1 {
			for sha := range modules[name] {
				km.ModuleSHA256 = sha
			}
		}
		m.Kernels = append(m.Kernels, *km)
	}
	sort.SliceStable(m.Kernels, func(i, j int) bool { return m.Kernels[i].Nanos > m.Kernels[j].Nanos })
	if m.GraphRecords > 0 {
		m.GraphNote = fmt.Sprintf("no counters for the %d kernel launches of CUDA graph replays: the sampler samples kernels launched by a driver launch call, and a graph replay launches its nodes inside one call", m.GraphRecords)
	}
	switch {
	case len(files) == 0:
		m.Reason = "the agent wrote no counter report"
	case m.Sets == 0 && len(reasons) > 0:
		m.Reason = strings.Join(dedupe(reasons), "; ")
	case m.Sets == 0 && m.LaunchesSeen == 0 && m.GraphRecords > 0:
		m.Reason = "the target launched kernels only by CUDA graph replay, which the sampler does not sample"
	case m.Sets == 0 && m.LaunchesSeen == 0:
		m.Reason = "the target launched no kernel the sampler saw"
	case m.Sets == 0 && poisoned != "":
		m.Reason = "sampling stopped because the profiler could not be torn down, " + poisoned + "; the counter images it may still reach were kept"
	case m.Sets == 0 && failed != "":
		m.Reason = "the profiler refused every kernel it tried, first " + failed
	case m.Sets == 0 && skips > 0:
		m.Reason = "no kernel was sampled within the request's budget"
		if m.Source == "default" {
			m.Reason += "; --metrics=" + metricsOn + " samples without waiting for it"
		}
	case m.Sets == 0:
		m.Reason = "no kernel was launched often enough to sample"
	}
	return activities
}

// evaluate reads one counter image and returns its values, or why not.
func (m *captureMetrics) evaluate(path string, ranges uint64) ([]float64, string) {
	if ranges == 0 {
		return nil, "the agent did not write the counter image"
	}
	image, err := os.ReadFile(path)
	if err != nil {
		return nil, firstLine(err)
	}
	if m.plan == nil {
		return nil, "no agent named the chip the image was collected on"
	}
	chip, version, image, err := parseCounterImage(image)
	if err != nil {
		return nil, err.Error()
	}
	// CUPTI evaluates whatever bytes it is given and has crashed on an
	// image another CUPTI wrote, so only an image this plan's chip and
	// this CUPTI produced reaches it.
	if chip != m.Chip || version != m.cupti {
		return nil, fmt.Sprintf("counter image is from chip %s under CUPTI %d; this capture evaluates %s under CUPTI %d", chip, version, m.Chip, m.cupti)
	}
	v, err := m.plan.Evaluate(image, 0)
	if err != nil {
		return nil, firstLine(err)
	}
	if len(v) != len(m.Names) {
		return nil, fmt.Sprintf("image evaluates to %d values, want %d", len(v), len(m.Names))
	}
	for i, x := range v {
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return nil, m.Names[i] + " evaluates to " + strconv.FormatFloat(x, 'g', -1, 64)
		}
	}
	return v, ""
}

// counterImageMagic starts a counter image file, before the header's
// version (1), the CUPTI version, the chip name in 32 bytes and the image
// length; integers are little-endian. The agent writes it
// (metrics_image_header in cupti_metrics.h).
const counterImageMagic = "CUDAPCDI"

// parseCounterImage splits a counter image file into what produced the
// image and the image. It checks the file only against itself.
func parseCounterImage(data []byte) (chip string, cupti uint32, image []byte, err error) {
	const header = 8 + 4 + 4 + 32 + 8
	if len(data) < header || string(data[:8]) != counterImageMagic {
		return "", 0, nil, errors.New("not a counter image file: it does not start with the header that says what produced it")
	}
	if v := binary.LittleEndian.Uint32(data[8:]); v != 1 {
		return "", 0, nil, fmt.Errorf("counter image header version %d, want 1", v)
	}
	cupti = binary.LittleEndian.Uint32(data[12:])
	name := data[16:48]
	if i := bytes.IndexByte(name, 0); i >= 0 {
		name = name[:i]
	}
	chip = string(name)
	image = data[header:]
	if n := binary.LittleEndian.Uint64(data[48:]); n == 0 || n != uint64(len(image)) {
		return "", 0, nil, fmt.Errorf("counter image file holds %d image bytes, its header says %d", len(image), n)
	}
	if chip == "" || cupti == 0 {
		return "", 0, nil, errors.New("counter image header names no chip or no CUPTI version")
	}
	return chip, cupti, image, nil
}

// abandon releases the plans of a request no agent will answer.
func (m *captureMetrics) abandon(reason string) {
	if m == nil || m.plan == nil && m.chips == nil {
		return
	}
	m.closePlans()
	if m.Reason == "" {
		m.Reason = reason
	}
}

// validateMetricsExclude checks pattern the way the agent will read it.
func validateMetricsExclude(pattern string) error {
	if strings.ContainsAny(pattern, "\n\r") {
		return errors.New("pattern contains a line break")
	}
	if _, err := regexp.CompilePOSIX(pattern); err != nil {
		return err
	}
	return nil
}

func firstLine(err error) string {
	s := err.Error()
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		s = s[:i]
	}
	return s
}
