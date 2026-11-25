package advise

import (
	"cmp"
	"fmt"
	"math"
	"slices"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

type clcGeometry struct {
	kernel        string
	grid, cluster int
}

type clcScope struct {
	journal string
	device  uint32
}

type clcDurations struct {
	count            int
	minimum, maximum uint64
}

func clcDimensions(d [3]int) int {
	product := 1
	for _, n := range d {
		if n <= 0 || product > math.MaxInt/n {
			return 0
		}
		product *= n
	}
	return product
}

func auditCLC(cap *obsprofcore.Capture, report *Report, dis *sass.Disassembly, modules map[*sass.Function]string, launches []launchRecord, ptx parsedPTX) {
	if dis == nil {
		return
	}
	arch := archFromParsedPTX(cap, ptx)
	if arch == "" || (dis.Target != "" && devicetable.Normalize(arch) == devicetable.Normalize(dis.Target)) {
		arch = dis.Target
	}
	if !clcCapable(arch) {
		return
	}
	sm, ok := captureSMCountWithPTX(cap, ptx)
	if !ok {
		return
	}
	// Prefer events for the same geometry. Profile labels supply geometry
	// when older captures do not carry a device timeline.
	events, _, _ := timeline.JournalEvents(cap)
	durations := make(map[clcScope]map[clcGeometry]clcDurations)
	byScope := make(map[clcScope][]timeline.Event)
	eventGeometry := make(map[string]bool)
	times := make(map[string]float64)
	var total float64
	for _, e := range events {
		if e.Subtype != "kernel" || e.DurationNs == 0 {
			continue
		}
		scope := clcScope{e.Journal, e.Device}
		byScope[scope] = append(byScope[scope], e)
		times[e.Name] += float64(e.DurationNs)
		total += float64(e.DurationNs)
		grid := clcDimensions(e.Grid)
		if grid == 0 {
			continue
		}
		k := clcGeometry{e.Name, grid, clcDimensions(e.Cluster)}
		if durations[scope] == nil {
			durations[scope] = make(map[clcGeometry]clcDurations)
		}
		stats := durations[scope][k]
		stats.count++
		if stats.minimum == 0 || e.DurationNs < stats.minimum {
			stats.minimum = e.DurationNs
		}
		stats.maximum = max(stats.maximum, e.DurationNs)
		durations[scope][k] = stats
		eventGeometry[e.Name] = true
	}
	if total == 0 && cap.Profile != nil {
		for i, t := range cap.Profile.SampleType {
			if t == nil || (t.Type != "kernel_time" && t.Type != "gpu_time") || t.Unit != "nanoseconds" {
				continue
			}
			for _, s := range cap.Profile.Sample {
				if s != nil && i < len(s.Value) && s.Value[i] > 0 {
					times[extractKernelNameFromSample(s)] += float64(s.Value[i])
					total += float64(s.Value[i])
				}
			}
			break
		}
	}

	overlapping := make(map[clcGeometry]bool)
	variable := make(map[clcGeometry]bool)
	for scope, events := range byScope {
		markCLCOverlaps(events, overlapping)
		for k, stats := range durations[scope] {
			if stats.count >= 3 && stats.maximum-stats.minimum >= stats.minimum-stats.minimum/2 {
				variable[k] = true
			}
		}
	}

	functions := make(map[string]*sass.Function)
	for _, fn := range dis.Functions {
		if _, seen := functions[fn.Name]; seen {
			functions[fn.Name] = nil // name alone cannot disambiguate images
		} else if len(fn.Instructions) > 0 {
			functions[fn.Name] = fn
		}
	}
	seen := make(map[clcGeometry]bool)
	add := func(k clcGeometry) {
		fn := functions[k.kernel]
		if fn == nil || k.grid <= 0 || seen[k] {
			return
		}
		seen[k] = true
		count := fn.ClusterCancelCount()
		important := total > 0 && times[k.kernel] > 0 &&
			(times[k.kernel] >= negligibleDeviceNanos || 100*times[k.kernel]/total >= negligibleSharePct)
		item, ok := clcFinding(k, count, sm.n, important, variable[k], overlapping[k])
		if ok {
			item.Location = Location{Kernel: k.kernel, Module: modules[fn]}
			item.Category = CategoryArchitecture
			item.EvidenceLevel = EvidenceSuspected
			item.NoRuntimeAttribution = true
			item.NextMeasurement = "Compare matched full-grid and static-grid launches and check output parity, cancellation success and device time."
			report.Items = append(report.Items, item)
		}
	}
	for _, e := range events {
		if e.Subtype == "kernel" {
			add(clcGeometry{e.Name, clcDimensions(e.Grid), clcDimensions(e.Cluster)})
		}
	}
	for _, l := range launches {
		if !eventGeometry[l.Kernel] {
			add(clcGeometry{l.Kernel, l.GridBlocks, l.ClusterSize})
		}
	}
}

// markCLCOverlaps uses the two latest endpoints from distinct streams. One
// pass in each direction marks both sides of cross-stream overlap in O(n log n).
func markCLCOverlaps(events []timeline.Event, overlapping map[clcGeometry]bool) {
	for _, reverse := range []bool{false, true} {
		lead := func(e timeline.Event) uint64 {
			if reverse {
				return math.MaxUint64 - e.Start
			}
			return e.Start
		}
		trail := func(e timeline.Event) uint64 {
			if reverse {
				return math.MaxUint64 - e.Start
			}
			return e.End
		}
		slices.SortFunc(events, func(a, b timeline.Event) int {
			if order := cmp.Compare(lead(a), lead(b)); order != 0 {
				return order
			}
			if reverse {
				return cmp.Compare(b.Stream, a.Stream)
			}
			return cmp.Compare(a.Stream, b.Stream)
		})
		type endpoint struct {
			at     uint64
			stream uint32
		}
		var first, second endpoint
		for _, e := range events {
			if e.End <= e.Start {
				continue
			}
			other := first
			if other.stream == e.Stream {
				other = second
			}
			boundary := e.Start
			if reverse {
				boundary = math.MaxUint64 - e.End
			}
			if other.at > boundary {
				overlapping[clcGeometry{e.Name, clcDimensions(e.Grid), clcDimensions(e.Cluster)}] = true
			}
			end := endpoint{trail(e), e.Stream}
			if first.stream == e.Stream {
				first.at = max(first.at, end.at)
			} else if end.at > first.at {
				first, second = end, first
			} else if end.at > second.at {
				second = end
			}
		}
	}
}

func clcFinding(k clcGeometry, count, sms int, important, variable, overlapping bool) (Item, bool) {
	evidence := fmt.Sprintf("kernel %q, ugetnextworkid_count=%d, grid_ctas=%d, sm_count=%d, cluster_size=%d (0 means unreported or no cluster)", k.kernel, count, k.grid, sms, k.cluster)
	if count > 0 {
		if k.grid > sms && (k.cluster <= 1 || k.grid%k.cluster == 0) {
			return Item{}, false
		}
		return Item{
			Rule:                     "clc-misconfigured-grid",
			Severity:                 SeverityCost,
			Finding:                  "CLC launch has an SM-sized-or-smaller grid or a grid that does not divide into whole clusters: " + evidence,
			ActionableRecommendation: "Launch the full tile grid with complete clusters so resident workers can cancel pending clusters. Confirm that each logical tile is handled once.",
		}, true
	}
	waves := 1 + (k.grid-1)/sms
	waste := 1 - float64(k.grid)/(float64(waves)*float64(sms))
	tail := k.grid > sms && waves <= 8 && waste >= 0.15
	static := (variable || overlapping) && k.grid%sms == 0 && waves <= 2
	if !important || (!tail && !static) {
		return Item{}, false
	}
	finding := fmt.Sprintf("CLC candidate (%s, waves=%d, tail_waste_pct=%.1f). One CTA per SM is the wave model.", evidence, waves, 100*waste)
	if static && overlapping {
		finding += " This geometry overlaps kernel activity on another stream."
	}
	if static && variable {
		finding += " At least three same-geometry timings include a 50% duration spread."
	}
	return Item{
		Rule:                     "clc-wave-tail-candidate",
		Severity:                 SeverityContext,
		Finding:                  finding,
		ActionableRecommendation: "Evaluate clusterlaunchcontrol.try_cancel (UGETNEXTWORKID) with the full tile grid so resident clusters can steal pending tiles as SM availability changes.",
	}, true
}

// Capture system info reports the base compute capability. For an unprobed
// base spelling use only matching target probes that agree about basic CLC.
func clcCapable(arch string) bool {
	if t, ok := devicetable.LookupTarget(arch); ok {
		supported, err := t.Supports("clc")
		return err == nil && supported
	}
	base := devicetable.Normalize(arch)
	if arch != base {
		return false
	}
	found := false
	for _, name := range devicetable.Targets() {
		if devicetable.Normalize(name) != base {
			continue
		}
		t, _ := devicetable.LookupTarget(name)
		supported, err := t.Supports("clc")
		if err != nil || !supported {
			return false
		}
		found = true
	}
	return found
}
