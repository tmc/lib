package kernelrank

import "slices"

// A Marking says how a recorded value came to exist. It is the source's
// own statement about the value and travels with it unchanged.
type Marking string

const (
	Retained      Marking = "retained"      // written by a log, capture or ledger at the time
	Derived       Marking = "derived"       // arithmetic on retained values
	Quoted        Marking = "quoted"        // stated in a document with no retained raw source
	Reconstructed Marking = "reconstructed" // rebuilt later from indirect evidence
	NotKnown      Marking = "unknown"       // the source could not say
	Synthetic     Marking = "synthetic"     // invented to exercise the machinery: evidence of nothing
)

func (m Marking) valid() bool {
	return slices.Contains([]Marking{Retained, Derived, Quoted, Reconstructed, NotKnown, Synthetic}, m)
}

// Custody says who holds the raw material behind a decision.
const (
	Local          = "local"     // retained captures this tree can name by digest
	Relayed        = "relayed"   // transcribed from another party's account; cited by digest, not held
	SyntheticStand = "synthetic" // authored stand-in; every sample is marked [Synthetic]
)

// Outcomes of a candidate.
const (
	Ran    = "ran"     // it ran and has samples
	Failed = "failed"  // it was tried and could not run
	NotRun = "not_run" // nobody ran it; its place in the decision is a claim
)

// Noise is a noise floor stated by the source for a decision whose
// candidates were not repeated.
type Noise struct {
	Relative float64 `json:"relative"`
	Marking  Marking `json:"marking"`
	Note     string  `json:"note"`
}

// Structure describes how a candidate is built, in terms no time enters.
// A nil or empty field means the record does not say.
type Structure struct {
	BarrierRounds   *int   `json:"barrier_rounds,omitempty"`   // block-wide barriers a thread passes
	Prologue        string `json:"prologue,omitempty"`         // where work ahead of the main loop runs; see the Prologue constants
	SerialSteps     *int   `json:"serial_steps,omitempty"`     // longest per-thread sequential path, in the record's own unit
	StagingCopy     *bool  `json:"staging_copy,omitempty"`     // input copied to shared memory before use
	PreloadAhead    *int   `json:"preload_ahead,omitempty"`    // loads issued this many units before use
	RuntimeDivision *bool  `json:"runtime_division,omitempty"` // per-thread division by a runtime value
	ColdReadBytes   *int64 `json:"cold_read_bytes,omitempty"`  // bytes first touched by this candidate's launches

	// GroupCodeBytes is the most distinct kernel text the blocks resident
	// on one group of SMs that share instruction-cache capacity execute
	// in one step. It can be stated only where the placement of blocks on
	// SMs and the device's sharing groups were measured; block i does not
	// land on SM i.
	GroupCodeBytes *int `json:"group_code_bytes,omitempty"`
}

// Places a prologue can run.
const (
	PrologueEveryBlock    = "every_block"      // repeated by each block of the kernel that needs it
	PrologueOneBlock      = "one_block"        // once, in one block of that kernel; the others wait
	PrologueOwnLaunch     = "own_launch"       // once, in a launch of its own
	PrologueEarlierKernel = "earlier_kernel"   // once, in a block of an earlier kernel
	PrologueEarlierEpilog = "earlier_epilogue" // as the tail of the kernel that produces its input
	PrologueNone          = "none"
)

// Differences names what the records of a and b say differs between them,
// apart from their times. It is the list of features a model would need
// to tell the two apart. Residency compares each launch's grid with the
// blocks the device holds at once, so it needs dev; with a zero dev it is
// left out.
func Differences(dev DeviceFacts, a, b Candidate) []string {
	var out []string
	add := func(name string, differs bool) {
		if differs {
			out = append(out, name)
		}
	}
	na, nb := 0, 0
	for _, l := range a.Launches {
		na += l.Count
	}
	for _, l := range b.Launches {
		nb += l.Count
	}
	add("launch_count", na != nb)
	add("bytes", a.Work.ReadBytes+a.Work.WriteBytes != b.Work.ReadBytes+b.Work.WriteBytes)
	add("flops", a.Work.TensorFLOPs != b.Work.TensorFLOPs || a.Work.ScalarFLOPs != b.Work.ScalarFLOPs)
	geometry := func(c Candidate) [][2]int {
		var g [][2]int
		for _, l := range c.Launches {
			g = append(g, [2]int{l.blocks(), l.threads()})
		}
		slices.SortFunc(g, func(x, y [2]int) int {
			if x[0] != y[0] {
				return x[0] - y[0]
			}
			return x[1] - y[1]
		})
		return g
	}
	add("geometry", !slices.Equal(geometry(a), geometry(b)))
	// The sites at which a candidate's dependent launches are
	// released; how many launches use each is launch_count's business.
	triggers := func(c Candidate) []string {
		var ts []string
		for _, l := range c.Launches {
			if t := l.trigger(); t != "" && !slices.Contains(ts, t) {
				ts = append(ts, t)
			}
		}
		slices.Sort(ts)
		return ts
	}
	if pa, pb := a.policy(), b.policy(); len(pa) > 0 && len(pb) > 0 {
		add("cache_policy", !slices.Equal(pa, pb))
	}
	if ta, tb := triggers(a), triggers(b); len(ta) > 0 && len(tb) > 0 {
		add("pdl_trigger", !slices.Equal(ta, tb))
	}
	if fa, err := Extract(dev, a, true); err == nil {
		if fb, err := Extract(dev, b, true); err == nil {
			waves := func(f Features) []float64 {
				var w []float64
				for _, l := range f.Launches {
					w = append(w, min(1, l.Waves), max(1, l.Waves))
				}
				slices.Sort(w)
				return w
			}
			add("residency", !slices.Equal(waves(fa), waves(fb)))
		}
	}
	sa, sb := a.Structure, b.Structure
	if sa == nil || sb == nil {
		return out
	}
	add("barrier_rounds", differ(sa.BarrierRounds, sb.BarrierRounds))
	add("prologue_site", sa.Prologue != "" && sb.Prologue != "" && sa.Prologue != sb.Prologue)
	add("serial_path", differ(sa.SerialSteps, sb.SerialSteps))
	add("staging_copy", differ(sa.StagingCopy, sb.StagingCopy))
	add("preload", differ(sa.PreloadAhead, sb.PreloadAhead))
	add("runtime_division", differ(sa.RuntimeDivision, sb.RuntimeDivision))
	add("cold_reads", differ(sa.ColdReadBytes, sb.ColdReadBytes))
	return out
}

// differ reports whether both values are recorded and unequal.
func differ[T comparable](a, b *T) bool { return a != nil && b != nil && *a != *b }

// Requirements a complete record meets. A record that falls short must
// say so, item by item, in [Provenance.Waived]; [Decision.Missing] lists
// what a record falls short of.
const (
	NeedRepeats     = "repeats"       // three or more samples of every candidate that ran
	NeedInterleaved = "interleaved"   // candidates alternated within one session
	NeedCapture     = "capture"       // every sample names a retained capture by digest
	NeedDriver      = "driver"        // driver version
	NeedFlags       = "build_flags"   // compiler flags
	NeedSource      = "source_digest" // digest of each candidate's source
	NeedResources   = "resources"     // registers, shared memory and frame of every launch
	NeedResidency   = "residency"     // resident blocks per SM as the device reports them
	NeedStalls      = "stall_profile" // a PC-sampled stall profile of each candidate
	NeedLoser       = "loser_run"     // every candidate ran
)

// Missing lists the requirements d does not meet, in a fixed order.
func (d Decision) Missing() []string {
	var out []string
	add := func(name string, missing bool) {
		if missing {
			out = append(out, name)
		}
	}
	var repeats, capture, source, resources, residency, stalls, loser bool
	for _, c := range d.Candidates {
		if c.outcome() != Ran {
			loser = true
			continue
		}
		repeats = repeats || len(c.Samples) < 3
		source = source || len(c.SourceSHA256) != 64
		for _, s := range c.Samples {
			capture = capture || len(s.CaptureSHA256) != 64
		}
		for _, l := range c.Launches {
			resources = resources || l.Registers == nil || l.StaticShared == nil || l.FrameBytes == nil
			residency = residency || l.ResidentBlocks == nil
		}
		stalls = stalls || !slices.ContainsFunc(c.Profiles, func(p Profile) bool { return p.Metric == "stall_profile" })
	}
	add(NeedRepeats, repeats)
	add(NeedInterleaved, !d.Provenance.Interleaved)
	add(NeedCapture, capture)
	add(NeedDriver, d.Device.Driver == "")
	add(NeedFlags, d.Toolchain.Flags == "")
	add(NeedSource, source)
	add(NeedResources, resources)
	add(NeedResidency, residency)
	add(NeedStalls, stalls)
	add(NeedLoser, loser)
	return out
}
