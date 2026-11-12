package main

import (
	"bytes"
	"cmp"
	"encoding/hex"
	"fmt"
	"io"
	"slices"
	"strconv"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/cudaprof/kernelstat"
	"github.com/tmc/lib/nvidia/x/cudaprof/quantile"
	"github.com/tmc/lib/nvidia/x/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/cudaprof/window"
	"github.com/tmc/lib/nvidia/x/elfinspect"
)

// KernelCode is the size of a kernel's code in the module image it ran from.
//
// TextBytes is the size of the image's section ".text.<kernel>", which is
// the one definition of a kernel's code bytes here. The section holds
// whatever the compiler emitted into it, including a callee it did not
// inline, and holds no constants: ConstantBytes adds up the kernel's
// ".nv.constant*" sections and is never part of TextBytes. Both are nil
// when the capture does not hold an image with that section, and Unknown
// then says why.
type KernelCode struct {
	TextBytes     *uint64 `json:"text_bytes"`
	ConstantBytes *uint64 `json:"constant_bytes"`
	Unknown       string  `json:"unknown,omitempty"`

	// Reuse is how much other code was launched between two launches of
	// this kernel, or nil for a kernel launched once or made of several
	// images.
	Reuse *kernelstat.Reuse `json:"reuse,omitempty"`
}

// bytesCell renders a byte count that may be unknown.
func bytesCell(n *uint64) string {
	if n == nil {
		return "unknown"
	}
	return strconv.FormatUint(*n, 10)
}

// reuseCells renders the median and maximum reuse distance.
func (c KernelCode) reuseCells() (median, max string) {
	r := c.Reuse
	if r == nil || r.Reuses == 0 {
		return "-", "-"
	}
	cell := func(n uint64) string {
		switch {
		case !r.LowerBound:
			return strconv.FormatUint(n, 10)
		case n == 0:
			return "unknown" // a lower bound of zero bounds nothing
		}
		return ">=" + strconv.FormatUint(n, 10)
	}
	return cell(r.MedianBytes), cell(r.MaxBytes)
}

// sectionSizes is the text and constant bytes of each kernel of one image.
type sectionSizes struct {
	text, constant map[string]uint64
}

// sections returns the per-kernel section sizes of the named capture file,
// or nil when it is absent or not an ELF image.
func (r *resourceResolver) sections(file string) *sectionSizes {
	if s, ok := r.sizes[file]; ok {
		return s
	}
	var s *sectionSizes
	if data := r.cap.Files[file]; file != "" && len(data) > 0 {
		if !strings.HasPrefix(string(data[:min(4, len(data))]), "\x7fELF") {
			if b, err := hex.DecodeString(strings.TrimSpace(string(data))); err == nil {
				data = b
			}
		}
		if f, err := elfinspect.OpenCubin(bytes.NewReader(data)); err == nil {
			s = &sectionSizes{text: make(map[string]uint64), constant: make(map[string]uint64)}
			for _, sec := range f.Sections {
				if name, ok := strings.CutPrefix(sec.Name, ".text."); ok {
					s.text[name] = sec.Size
					continue
				}
				// .nv.constant0.<kernel>, .nv.constant2.<kernel>, ...
				if rest, ok := strings.CutPrefix(sec.Name, ".nv.constant"); ok {
					if _, name, ok := strings.Cut(rest, "."); ok {
						s.constant[name] += sec.Size
					}
				}
			}
			f.Close()
		}
	}
	if r.sizes == nil {
		r.sizes = make(map[string]*sectionSizes)
	}
	r.sizes[file] = s
	return s
}

// code returns the code size of the kernel id names.
func (r *resourceResolver) code(id *kernelIdentity) KernelCode {
	name, oneName := only(id.names)
	if !oneName {
		return KernelCode{Unknown: "the row joins several kernels; -templates lists each instantiation on its own row"}
	}
	files, _, ok := r.module(id)
	if !ok {
		return KernelCode{Unknown: "the capture holds no one module image for the kernel"}
	}
	s := r.sections(files.CUBIN)
	if s == nil {
		return KernelCode{Unknown: "the capture does not hold the module image"}
	}
	text, ok := s.text[name]
	if !ok {
		return KernelCode{Unknown: "the module image has no section .text." + name}
	}
	constant := s.constant[name]
	return KernelCode{TextBytes: &text, ConstantBytes: &constant}
}

// codeSizes returns a function giving the code each kernel record ran. A
// record's code is named by its kernel and the module it ran from.
func (r *resourceResolver) codeSizes() kernelstat.CodeFunc {
	type key struct {
		name   string
		module uint32
	}
	cache := make(map[key]kernelstat.CodeSize)
	return func(a timeline.Activity) kernelstat.CodeSize {
		k := key{a.Name, a.Module}
		if c, ok := cache[k]; ok {
			return c
		}
		c := kernelstat.CodeSize{ID: fmt.Sprintf("%d\x00%s", a.Module, a.Name)}
		code := r.code(&kernelIdentity{names: map[string]bool{a.Name: true}, modules: map[uint32]bool{a.Module: true}})
		if code.TextBytes != nil {
			c.TextBytes, c.Known = *code.TextBytes, true
		}
		cache[k] = c
		return c
	}
}

// A StepFootprint is the distinct code the steps of a window ran: the
// replays of one graph, or the NVTX ranges -per-step names. The median and
// maximum are over steps. Unknown counts the steps that ran a kernel of
// unknown size; when it is not zero the byte figures are lower bounds.
type StepFootprint struct {
	// Steps is "graph N" or "nvtx:NAME".
	Steps           string `json:"steps"`
	Count           int    `json:"count"`
	MedianKernels   int    `json:"median_kernels"`
	MedianTextBytes uint64 `json:"median_text_bytes"`
	MaxTextBytes    uint64 `json:"max_text_bytes"`
	Unknown         int    `json:"steps_with_unknown_kernels"`
}

func stepFootprint(name string, steps []kernelstat.Footprint) StepFootprint {
	out := StepFootprint{Steps: name, Count: len(steps)}
	var kernels []int
	var sizes []uint64
	for _, f := range steps {
		kernels = append(kernels, f.Kernels)
		sizes = append(sizes, f.TextBytes)
		if f.Unknown > 0 {
			out.Unknown++
		}
	}
	slices.Sort(kernels)
	slices.Sort(sizes)
	out.MedianKernels = quantile.NearestRank(kernels, 50)
	out.MedianTextBytes = quantile.NearestRank(sizes, 50)
	if len(sizes) > 0 {
		out.MaxTextBytes = sizes[len(sizes)-1]
	}
	return out
}

// KernelCodeReport is the code section of "cudaprof kernels".
type KernelCodeReport struct {
	// Window is the distinct code every launch of the window ran.
	Window kernelstat.Footprint `json:"window"`
	// Steps is the distinct code one step ran, per graph and, with
	// -per-step nvtx:NAME, per range.
	Steps []StepFootprint `json:"steps,omitempty"`
}

// codeReport measures the code the launches inside sel ran.
func codeReport(inside []timeline.Activity, replays []kernelstat.ReplayNodes, sel window.Selection, records timeline.Records, perStep string, code kernelstat.CodeFunc) *KernelCodeReport {
	r := &KernelCodeReport{Window: kernelstat.CodeFootprint(inside, code)}
	type graph struct {
		journal string
		id      uint32
	}
	byGraph := make(map[graph][]kernelstat.Footprint)
	var order []graph
	for _, rp := range replays {
		g := graph{rp.Journal, rp.GraphID}
		if _, ok := byGraph[g]; !ok {
			order = append(order, g)
		}
		byGraph[g] = append(byGraph[g], kernelstat.CodeFootprint(rp.Nodes, code))
	}
	slices.SortFunc(order, func(a, b graph) int {
		return cmp.Or(cmp.Compare(a.journal, b.journal), cmp.Compare(a.id, b.id))
	})
	for _, g := range order {
		r.Steps = append(r.Steps, stepFootprint(fmt.Sprintf("graph %d", g.id), byGraph[g]))
	}
	if name, ok := strings.CutPrefix(perStep, "nvtx:"); ok {
		var steps []kernelstat.Footprint
		for _, rg := range records.Ranges {
			if rg.Name != name || rg.End <= rg.Start || sel.Place(rg.Start, rg.End) != window.Inside {
				continue
			}
			var in []timeline.Activity
			for _, a := range inside {
				if a.Start >= rg.Start && a.End <= rg.End {
					in = append(in, a)
				}
			}
			steps = append(steps, kernelstat.CodeFootprint(in, code))
		}
		if len(steps) > 0 {
			r.Steps = append(r.Steps, stepFootprint(perStep, steps))
		}
	}
	return r
}

// known reports whether the size of any kernel of the window is known.
func (c *KernelCodeReport) known() bool {
	return c != nil && c.Window.Unknown < c.Window.Kernels
}

func (c *KernelCodeReport) write(w io.Writer) error {
	if !c.known() {
		return nil
	}
	bound := func(unknown int) string {
		if unknown > 0 {
			return ">="
		}
		return ""
	}
	fmt.Fprintln(w, "\ncode. code: bytes of the kernel's .text section in its module image; const: its .nv.constant sections, not part of code.")
	fmt.Fprintln(w, "reuse: text bytes of the distinct other kernels launched between two launches of this one, median and max.")
	fmt.Fprintln(w, "footprint: text bytes of the distinct kernels one step ran, each counted once. >= marks a figure that leaves out kernels of unknown size.")
	fmt.Fprintf(w, "window: %d distinct kernels, %s%d bytes of text, %d of unknown size\n", c.Window.Kernels, bound(c.Window.Unknown), c.Window.TextBytes, c.Window.Unknown)
	if len(c.Steps) == 0 {
		return nil
	}
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "steps\tkernels median\tfootprint median\tfootprint max\tsteps with unknown\t  step")
	for _, s := range c.Steps {
		fmt.Fprintf(tw, "%d\t%d\t%s%d\t%s%d\t%d\t  %s\n", s.Count, s.MedianKernels, bound(s.Unknown), s.MedianTextBytes, bound(s.Unknown), s.MaxTextBytes, s.Unknown, s.Steps)
	}
	return tw.Flush()
}

// maxEdgeRows bounds the edges the text report lists.
const maxEdgeRows = 20

// writeEdges prints the overlap between consecutive graph nodes.
func (r *KernelReport) writeEdges(w io.Writer) error {
	if len(r.Edges) == 0 {
		return nil
	}
	overlapping := slices.DeleteFunc(slices.Clone(r.Edges), func(e kernelstat.Edge) bool { return e.Overlapped == 0 })
	fmt.Fprintln(w, "\ngraph node overlap by edge. An edge is two nodes that started one after the other in a replay; it is adjacency")
	fmt.Fprintln(w, "in time, not a dependency edge of the graph. overlap: the earlier node's end less the later node's start, when positive.")
	fmt.Fprintf(w, "%d of %d edges overlap in some replay", len(overlapping), len(r.Edges))
	if len(overlapping) == 0 {
		fmt.Fprintln(w, ".")
		return nil
	}
	slices.SortStableFunc(overlapping, func(a, b kernelstat.Edge) int {
		return cmp.Or(cmp.Compare(b.OverlapMedianNanos, a.OverlapMedianNanos), cmp.Compare(b.OverlapMaxNanos, a.OverlapMaxNanos))
	})
	shown := overlapping[:min(len(overlapping), maxEdgeRows)]
	fmt.Fprintf(w, "; the %d of largest median overlap:\n", len(shown))
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "graph\tposition\treplays\toverlapped\toverlap median\toverlap max\tgap median\t  from -> to")
	for _, e := range shown {
		fmt.Fprintf(tw, "%d\t%d\t%d\t%d\t%d\t%d\t%d\t  %s [%d] -> %s [%d]\n", e.GraphID, e.Position, e.Replays, e.Overlapped,
			e.OverlapMedianNanos, e.OverlapMaxNanos, e.GapMedianNanos, e.FromKernel, e.From, e.ToKernel, e.To)
	}
	return tw.Flush()
}
