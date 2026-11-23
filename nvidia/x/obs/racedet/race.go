package racedet

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// A Conflict is the kind of a race: the earlier access, then the later.
type Conflict uint8

const (
	RAW Conflict = iota + 1 // a read after an unordered write
	WAR                     // a write after an unordered read
	WAW                     // a write after an unordered write
)

func (c Conflict) String() string {
	switch c {
	case RAW:
		return "read-after-write"
	case WAR:
		return "write-after-read"
	case WAW:
		return "write-after-write"
	}
	return fmt.Sprintf("Conflict(%d)", uint8(c))
}

// An Engine names the detector that found a race.
type Engine string

const (
	EngineHazard   Engine = "hazard"   // hostemu.CheckHazards
	EngineDetSched Engine = "detsched" // hostemu's deterministic fiber scheduler
	EngineDevice   Engine = "device"   // a device trace, replayed
)

// A Site is the source location of an access. Its fields are zero when
// the engine does not know them.
type Site struct {
	File    string
	Line    int
	PTXLine int    // line in the PTX module
	SASSPC  uint64 // offset of the SASS instruction in its function
}

// IsZero reports whether s says nothing.
func (s Site) IsZero() bool { return s == Site{} }

func (s Site) String() string {
	var parts []string
	if s.File != "" || s.Line != 0 {
		parts = append(parts, fmt.Sprintf("%s:%d", s.File, s.Line))
	}
	if s.PTXLine != 0 {
		parts = append(parts, fmt.Sprintf("PTX line %d", s.PTXLine))
	}
	if s.SASSPC != 0 {
		parts = append(parts, fmt.Sprintf("SASS +%#x", s.SASSPC))
	}
	if len(parts) == 0 {
		return "unknown site"
	}
	return strings.Join(parts, ", ")
}

// A Race is a pair of accesses to the same shared memory bytes of one
// CTA, at least one a write, that no happens-before edge orders. Edges
// come from program order and barriers only, so a pair of conflicting
// .volatile accesses is a Race too; see the package documentation.
type Race struct {
	Conflict Conflict
	Space    string // "shared"
	CTA      int    // linear index of the CTA whose shared memory both touch
	Offset   int    // byte offset in that shared memory, or -1 if the engine does not report it
	Size     int    // bytes both accesses touch from Offset, or 0 if unknown
	Thread   int    // linear thread index in the CTA of the later access
	Peer     int    // linear thread index in the CTA of the earlier access
	Copy     bool   // either access is a cp.async or bulk copy's write
	SiteA    Site   // the earlier access
	SiteB    Site   // the later access
	Engine   Engine
	Detail   string // the engine's own account
}

// String formats r in the style of the Go race detector's reports.
func (r Race) String() string {
	var b strings.Builder
	b.WriteString("==================\n")
	fmt.Fprintf(&b, "WARNING: DATA RACE (%s, %s memory", r.Conflict, r.space())
	if r.Copy {
		b.WriteString(", async copy")
	}
	b.WriteString(")\n")
	later, earlier := "Write", "write"
	switch r.Conflict {
	case RAW:
		later = "Read"
	case WAR:
		earlier = "read"
	}
	fmt.Fprintf(&b, "%s", later)
	if r.Offset >= 0 {
		fmt.Fprintf(&b, " at offset %d", r.Offset)
		if r.Size > 0 {
			fmt.Fprintf(&b, " (%d bytes)", r.Size)
		}
	}
	fmt.Fprintf(&b, " by thread %d of CTA %d:\n  %s\n", r.Thread, r.CTA, r.SiteB)
	fmt.Fprintf(&b, "Previous %s by thread %d of CTA %d:\n  %s\n", earlier, r.Peer, r.CTA, r.SiteA)
	if r.Engine != "" {
		fmt.Fprintf(&b, "Engine: %s\n", r.Engine)
	}
	if r.Detail != "" {
		fmt.Fprintf(&b, "Detail: %s\n", r.Detail)
	}
	b.WriteString("==================\n")
	return b.String()
}

func (r Race) space() string {
	if r.Space == "" {
		return "shared"
	}
	return r.Space
}

// FromHazard converts a race CheckHazards reported. CheckHazards reports
// the first racing byte of an access, so Size is 1, and it records no
// source sites.
func FromHazard(h hostemu.Race) (Race, error) {
	c, err := parseConflict(h.Conflict)
	if err != nil {
		return Race{}, err
	}
	return Race{
		Conflict: c,
		Space:    "shared",
		CTA:      h.CTA,
		Offset:   h.Offset,
		Size:     1,
		Thread:   h.Thread,
		Peer:     h.Peer,
		Copy:     h.Copy,
		Engine:   EngineHazard,
		Detail:   h.Detail,
	}, nil
}

// FromDet converts a shared memory race detsched reported in a launch
// whose blocks have blockThreads threads. detsched numbers fibers across
// the grid and reports no offset, so Offset is -1. Its site ids hash a
// file and line; they are not inverted here.
func FromDet(h hostemu.DetHazard, blockThreads int) (Race, error) {
	if h.Kind != hostemu.HazardSharedRace {
		return Race{}, fmt.Errorf("detsched hazard %s is not a shared memory race", h.Kind)
	}
	if blockThreads <= 0 {
		return Race{}, fmt.Errorf("block of %d threads", blockThreads)
	}
	if h.BlockA != h.BlockB {
		return Race{}, fmt.Errorf("shared memory race between blocks %d and %d", h.BlockA, h.BlockB)
	}
	var c Conflict
	switch h.ConflictKind {
	case hostemu.DetConflictRAW:
		c = RAW
	case hostemu.DetConflictWAR:
		c = WAR
	case hostemu.DetConflictWAW:
		c = WAW
	default:
		return Race{}, fmt.Errorf("unknown detsched conflict %v", h.ConflictKind)
	}
	n := uint64(blockThreads)
	base := uint64(h.BlockB) * n
	a, b := uint64(h.FiberA), uint64(h.FiberB)
	if a < base || a >= base+n || b < base || b >= base+n {
		return Race{}, fmt.Errorf("fibers %d and %d are not both in block %d of %d threads", a, b, h.BlockB, n)
	}
	return Race{
		Conflict: c,
		Space:    "shared",
		CTA:      int(h.BlockB),
		Offset:   -1,
		Thread:   int(b - base),
		Peer:     int(a - base),
		Engine:   EngineDetSched,
		Detail:   h.Detail,
	}, nil
}

func parseConflict(s string) (Conflict, error) {
	for _, c := range []Conflict{RAW, WAR, WAW} {
		if s == c.String() {
			return c, nil
		}
	}
	return 0, fmt.Errorf("unknown conflict %q", s)
}
