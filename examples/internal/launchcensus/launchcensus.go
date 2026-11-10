package launchcensus

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sort"
)

// An Origin says where a module's code came from.
type Origin int

const (
	Unknown Origin = iota
	Generated
	Handwritten
	Library
)

func (o Origin) String() string {
	switch o {
	case Generated:
		return "generated"
	case Handwritten:
		return "handwritten"
	case Library:
		return "library"
	}
	return "unknown"
}

// A ModuleID identifies a loaded module by the SHA-256 of its image.
type ModuleID [32]byte

// ModuleIDOf returns the identity of a module loaded from image.
func ModuleIDOf(image []byte) ModuleID { return sha256.Sum256(image) }

func (id ModuleID) String() string { return hex.EncodeToString(id[:]) }

// A Registry maps module identities to their origins. The zero Registry is
// empty and ready to use.
type Registry struct {
	modules map[ModuleID]module
}

type module struct {
	origin Origin
	name   string
}

// Register records that the module with identity id, named name, has
// origin o. Registering the same module again with another origin is an
// error: one image cannot be both generated and hand-written.
func (r *Registry) Register(id ModuleID, o Origin, name string) error {
	if o == Unknown {
		return fmt.Errorf("register module %s: origin unknown", name)
	}
	if m, ok := r.modules[id]; ok {
		if m.origin != o {
			return fmt.Errorf("register module %s: %s already registered as %s %s", name, id, m.origin, m.name)
		}
		return nil
	}
	if r.modules == nil {
		r.modules = make(map[ModuleID]module)
	}
	r.modules[id] = module{origin: o, name: name}
	return nil
}

// Origin returns the origin of the module with identity id, and Unknown if
// it was never registered.
func (r *Registry) Origin(id ModuleID) Origin { return r.modules[id].origin }

// A Launch is one kernel's launches from one module in a run.
type Launch struct {
	Kernel string
	Module ModuleID
	Count  int
}

// An Entry is one kernel's launches in a Report.
type Entry struct {
	Kernel string
	Module string // registered module name, empty if unknown
	Origin Origin
	Count  int
}

// A Report is the census of a run's launches.
type Report struct {
	// Total is the number of launches, the denominator of every share.
	Total int
	// ByOrigin counts launches by origin, Unknown included; its values
	// sum to Total.
	ByOrigin map[Origin]int
	// Entries lists each kernel and module launched, by origin, then by
	// descending count, then by kernel name.
	Entries []Entry
}

// Census classifies launches by the origin of each launch's module.
// It returns an error for a negative launch count.
func (r *Registry) Census(launches []Launch) (Report, error) {
	rep := Report{ByOrigin: make(map[Origin]int)}
	type key struct {
		kernel string
		module ModuleID
	}
	counts := make(map[key]int)
	for _, l := range launches {
		if l.Count < 0 {
			return Report{}, fmt.Errorf("census: kernel %s: %d launches", l.Kernel, l.Count)
		}
		if l.Count == 0 {
			continue
		}
		counts[key{l.Kernel, l.Module}] += l.Count
		rep.ByOrigin[r.Origin(l.Module)] += l.Count
		rep.Total += l.Count
	}
	for k, n := range counts {
		m := r.modules[k.module]
		rep.Entries = append(rep.Entries, Entry{Kernel: k.kernel, Module: m.name, Origin: m.origin, Count: n})
	}
	sort.Slice(rep.Entries, func(i, j int) bool {
		a, b := rep.Entries[i], rep.Entries[j]
		if a.Origin != b.Origin {
			return a.Origin < b.Origin
		}
		if a.Count != b.Count {
			return a.Count > b.Count
		}
		if a.Kernel != b.Kernel {
			return a.Kernel < b.Kernel
		}
		return a.Module < b.Module
	})
	return rep, nil
}

// Share returns the fraction of rep's launches with origin o, and 0 for a
// report with no launches.
func (rep Report) Share(o Origin) float64 {
	if rep.Total == 0 {
		return 0
	}
	return float64(rep.ByOrigin[o]) / float64(rep.Total)
}

// Of returns rep's entries with origin o.
func (rep Report) Of(o Origin) []Entry {
	var out []Entry
	for _, e := range rep.Entries {
		if e.Origin == o {
			out = append(out, e)
		}
	}
	return out
}
