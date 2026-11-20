package stallmap

import (
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"maps"
	"path/filepath"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
)

// Schema is the version of the JSON form of a Map.
const Schema = "cudaprof-stallmap/v1"

// A Map attributes one kernel's PC sampling stalls to its SASS instructions
// and the source lines they were compiled from.
type Map struct {
	Schema string `json:"schema"`
	Kernel string `json:"kernel"`

	// Device, Arch (such as "sm_121a"), Launches and GPUTimeNs describe
	// the capture when the caller knows them; Build leaves them zero.
	Device    string  `json:"device,omitempty"`
	Arch      string  `json:"arch,omitempty"`
	Launches  int     `json:"launches,omitempty"`
	GPUTimeNs float64 `json:"gpu_time_ns,omitempty"`

	// CubinSHA256 identifies the code the offsets index, when Build was
	// given the cubin.
	CubinSHA256 string `json:"cubin_sha256,omitempty"`

	TotalSamples uint64 `json:"total_samples"`

	// UnlocatedSamples fell on PCs with no source line. UnknownSamples,
	// a part of them, fell on offsets the disassembly does not hold, which
	// means the samples and the code are not from the same build.
	UnlocatedSamples uint64 `json:"unlocated_samples"`
	UnknownSamples   uint64 `json:"unknown_samples"`

	// Reasons totals each stall reason over the kernel, most samples first.
	Reasons []Reason `json:"reasons"`

	// PCs is every instruction of the kernel, in address order.
	PCs []PC `json:"pcs"`

	// Lines totals the instructions of each source line, most samples
	// first. A PC with no source line is in no Line.
	Lines []Line `json:"lines"`
}

// A Reason is a stall reason's sample count.
type Reason struct {
	Reason  string `json:"reason"`
	Samples uint64 `json:"samples"`
}

// A PC is one SASS instruction and the samples at it. Stalls are keyed by
// the short names of limiter.ReasonName, issued samples under "selected",
// so Samples is the sum of Stalls. A PC sampled at an offset the
// disassembly lacks has no Opcode.
type PC struct {
	Offset    uint64            `json:"offset"`
	Predicate string            `json:"predicate,omitempty"`
	Opcode    string            `json:"opcode"`
	Operands  string            `json:"operands,omitempty"`
	File      string            `json:"file,omitempty"`
	Line      int               `json:"line,omitempty"`
	Samples   uint64            `json:"samples,omitempty"`
	Stalls    map[string]uint64 `json:"stalls,omitempty"`
	Top       string            `json:"top,omitempty"`
}

// A Line is the samples of every instruction compiled from one source line.
// File is a base name: the map never carries a directory. Text is the
// line's source, trimmed, once [Map.AddSource] has been given the file.
type Line struct {
	File    string            `json:"file"`
	Line    int               `json:"line"`
	Text    string            `json:"text,omitempty"`
	Samples uint64            `json:"samples"`
	Stalls  map[string]uint64 `json:"stalls"`
	Top     string            `json:"top"`
	PCs     []uint64          `json:"pcs"`
}

// Build joins samples of kernel onto fn, the kernel's disassembly. Line
// information comes from fn's instructions: disassemble with source lines
// (nvdisasm -g, [sass.Options.SourceLines]) from a cubin built with
// -lineinfo. Samples of other functions are ignored. cubin may be nil; it
// only identifies the code in the map.
func Build(kernel string, samples []limiter.PCSample, fn *sass.Function, cubin []byte) (*Map, error) {
	if kernel == "" {
		return nil, errors.New("build stall map: empty kernel name")
	}
	if fn == nil || len(fn.Instructions) == 0 {
		return nil, fmt.Errorf("build stall map %s: no instructions", kernel)
	}
	m := &Map{Schema: Schema, Kernel: kernel, Reasons: []Reason{}, PCs: []PC{}, Lines: []Line{}}
	if cubin != nil {
		sum := sha256.Sum256(cubin)
		m.CubinSHA256 = hex.EncodeToString(sum[:])
	}
	index := make(map[uint64]int, len(fn.Instructions))
	for _, in := range fn.Instructions {
		off := in.Address - fn.BaseAddress
		if _, dup := index[off]; dup {
			continue
		}
		index[off] = len(m.PCs)
		pc := PC{Offset: off, Predicate: in.Predicate, Opcode: in.Opcode, Operands: in.Operands, Line: in.SourceLine}
		if in.SourceFile != "" {
			pc.File = filepath.Base(in.SourceFile)
		}
		m.PCs = append(m.PCs, pc)
	}
	slices.SortFunc(m.PCs, func(a, b PC) int { return cmp.Compare(a.Offset, b.Offset) })
	for i, pc := range m.PCs {
		index[pc.Offset] = i
	}

	reasons := map[string]uint64{}
	for _, s := range samples {
		if s.Function != kernel {
			continue
		}
		var n uint64
		stalls := map[string]uint64{}
		for native, c := range s.Stalls {
			name, ok := limiter.ReasonName(native)
			if !ok || c == 0 {
				continue
			}
			stalls[name] += c
			n += c
		}
		if n == 0 {
			continue
		}
		m.TotalSamples += n
		i, ok := index[s.Offset]
		if !ok {
			m.UnknownSamples += n
			m.UnlocatedSamples += n
			i = len(m.PCs)
			index[s.Offset] = i
			m.PCs = append(m.PCs, PC{Offset: s.Offset})
		}
		pc := &m.PCs[i]
		if pc.Stalls == nil {
			pc.Stalls = map[string]uint64{}
		}
		for r, c := range stalls {
			pc.Stalls[r] += c
			reasons[r] += c
		}
		pc.Samples += n
		pc.Top = top(pc.Stalls)
		if ok && (pc.File == "" || pc.Line <= 0) {
			m.UnlocatedSamples += n
		}
	}
	slices.SortFunc(m.PCs, func(a, b PC) int { return cmp.Compare(a.Offset, b.Offset) })
	m.Reasons = sorted(reasons)

	type key struct {
		file string
		line int
	}
	lines := map[key]*Line{}
	for _, pc := range m.PCs {
		if pc.File == "" || pc.Line <= 0 {
			continue
		}
		k := key{pc.File, pc.Line}
		l := lines[k]
		if l == nil {
			l = &Line{File: pc.File, Line: pc.Line, Stalls: map[string]uint64{}, PCs: []uint64{}}
			lines[k] = l
		}
		l.PCs = append(l.PCs, pc.Offset)
		l.Samples += pc.Samples
		for r, c := range pc.Stalls {
			l.Stalls[r] += c
		}
	}
	for _, l := range lines {
		l.Top = top(l.Stalls)
		m.Lines = append(m.Lines, *l)
	}
	slices.SortFunc(m.Lines, func(a, b Line) int {
		return cmp.Or(cmp.Compare(b.Samples, a.Samples), strings.Compare(a.File, b.File), cmp.Compare(a.Line, b.Line))
	})
	return m, nil
}

// AddSource sets the Text of every line of file, matched by base name, from
// src, the file's contents.
func (m *Map) AddSource(file string, src []byte) {
	name := filepath.Base(file)
	text := strings.Split(string(src), "\n")
	for i := range m.Lines {
		l := &m.Lines[i]
		if l.File == name && l.Line >= 1 && l.Line <= len(text) {
			l.Text = strings.TrimSpace(text[l.Line-1])
		}
	}
}

// Hot returns the n lines with the most samples.
func (m *Map) Hot(n int) []Line {
	var out []Line
	for _, l := range m.Lines {
		if l.Samples == 0 || len(out) == n {
			break
		}
		out = append(out, l)
	}
	return out
}

// top returns the stall reason with the most samples, not counting issued
// ones; ties go to the name that sorts first.
func top(stalls map[string]uint64) string {
	best, n := "", uint64(0)
	for _, r := range slices.Sorted(maps.Keys(stalls)) {
		if r != "selected" && stalls[r] > n {
			best, n = r, stalls[r]
		}
	}
	return best
}

func sorted(m map[string]uint64) []Reason {
	out := make([]Reason, 0, len(m))
	for r, n := range m {
		out = append(out, Reason{r, n})
	}
	slices.SortFunc(out, func(a, b Reason) int {
		return cmp.Or(cmp.Compare(b.Samples, a.Samples), strings.Compare(a.Reason, b.Reason))
	})
	return out
}
