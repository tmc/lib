package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/elfinspect"
)

const icacheUsage = "usage: cudaprof icache [-grep RE] [-json] [--capture-file-bytes=N] [--capture-total-bytes=N] capture.pprof"

// IcacheReport is the output of "cudaprof icache": for each kernel a
// capture sampled hardware counters for, where instruction fetch stalled.
type IcacheReport struct {
	Capture string `json:"capture"`
	// Reason says why Kernels is empty when the capture has no counters.
	Reason string `json:"reason,omitempty"`
	Chip   string `json:"chip,omitempty"`
	// Names are the counters the capture collected and Unavailable the
	// requested ones the chip does not offer. A ratio whose counters are
	// not all in Names is absent from every row, never zero.
	Names       []string            `json:"names,omitempty"`
	Unavailable []metricUnavailable `json:"unavailable,omitempty"`
	// GraphNote says that the capture's graph-replayed kernels have no
	// counters, when it has any.
	GraphNote string `json:"graph_note,omitempty"`
	// LaunchesSeen and Sampled say how much of the run the counters are
	// drawn from; SampledNanos is what sampling cost.
	LaunchesSeen uint64       `json:"launches_seen"`
	Sampled      uint64       `json:"sampled"`
	SampledNanos uint64       `json:"sampled_ns"`
	Kernels      []IcacheStat `json:"kernels"`
}

// IcacheStat is one kernel's row. Cold is the kernel's earliest sample and
// Warm the median of the rest: the earliest finds the kernel's code cold,
// so the two are not averaged. Cold also carries whatever the profiler's
// own start disturbs, when the sample is the capture's first.
type IcacheStat struct {
	Kernel   string `json:"kernel"`
	Launches uint64 `json:"launches"`
	Sets     int    `json:"sets"`
	State    string `json:"state"`
	Error    string `json:"error,omitempty"`
	// TimeShare is the kernel's share of the capture's summed kernel
	// time, absent when the capture recorded no time for it.
	TimeShare *float64 `json:"time_share,omitempty"`
	// CodeBytes is the size of the kernel's text section in the module
	// image it ran from, and ConstantBytes the size of its constant
	// sections. They are absent when the image is not in the capture.
	CodeBytes     *uint64       `json:"code_bytes,omitempty"`
	ConstantBytes *uint64       `json:"constant_bytes,omitempty"`
	Cold          *IcacheRatios `json:"cold,omitempty"`
	Warm          *IcacheRatios `json:"warm,omitempty"`
	// Values are the raw counters of every set, in the order of Names.
	Values [][]float64 `json:"values,omitempty"`
}

// IcacheRatios are the ratios one set of counters gives. A ratio is absent
// when its counters were not collected or its denominator is zero.
type IcacheRatios struct {
	// NoInstruction is the share of active warp cycles stalled with no
	// instruction to issue.
	NoInstruction *float64 `json:"no_instruction,omitempty"`
	// IDCMiss is the miss rate of the per-SM instruction cache and
	// GCCMiss that of the code cache behind it; the requests say how many
	// lookups each rate is drawn from. A rate alone misleads: a small
	// loop asks its instruction cache a few hundred times in a million
	// instructions and misses nearly every time, which costs nothing.
	// IDCMPKI and GCCMPKI are the misses per thousand instructions
	// executed, which is what the table prints.
	IDCMiss     *float64 `json:"idc_miss,omitempty"`
	IDCRequests *float64 `json:"idc_requests,omitempty"`
	IDCMPKI     *float64 `json:"idc_mpki,omitempty"`
	GCCMiss     *float64 `json:"gcc_miss,omitempty"`
	GCCRequests *float64 `json:"gcc_requests,omitempty"`
	GCCMPKI     *float64 `json:"gcc_mpki,omitempty"`
}

// runIcacheCommand implements "cudaprof icache".
func runIcacheCommand(rawArgs []string, stdout io.Writer) error {
	args, limits, err := parseReadLimits(rawArgs)
	if err != nil {
		return fmt.Errorf("icache: %w", err)
	}
	var grep string
	var asJSON bool
	fs := flag.NewFlagSet("icache", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.StringVar(&grep, "grep", "", "list only kernels whose symbol name matches `RE`")
	fs.BoolVar(&asJSON, "json", false, "write the report as JSON")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(stdout, icacheUsage)
			fs.SetOutput(stdout)
			fs.PrintDefaults()
			return nil
		}
		return fmt.Errorf("icache: %w\n%s", err, icacheUsage)
	}
	if fs.NArg() != 1 {
		return errors.New(icacheUsage)
	}
	re, err := regexp.Compile(grep)
	if err != nil {
		return fmt.Errorf("icache: -grep: %w", err)
	}
	path, err := filepath.Abs(fs.Arg(0))
	if err != nil {
		return err
	}
	cap, err := readCapturePathLimits(path, limits)
	if err != nil {
		return fmt.Errorf("icache: read capture %s: %w", path, err)
	}
	r, err := icacheReport(cap, re)
	if err != nil {
		return fmt.Errorf("icache: %w", err)
	}
	r.Capture = path
	if asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(r)
	}
	return r.write(stdout)
}

// icacheReport builds the report from the counters in cap's status.
func icacheReport(cap *cudacapture.Capture, re *regexp.Regexp) (*IcacheReport, error) {
	var status struct {
		Status struct {
			Metrics *captureMetrics `json:"metrics"`
		} `json:"status"`
	}
	raw, ok := cap.Files["capture-status.json"]
	if !ok {
		return nil, errors.New("the capture has no status; it was not written by cudaprof capture")
	}
	if err := json.Unmarshal(raw, &status); err != nil {
		return nil, fmt.Errorf("capture status: %w", err)
	}
	r := &IcacheReport{Kernels: []IcacheStat{}}
	m := status.Status.Metrics
	if m == nil {
		r.Reason = "the capture records no counter request; it predates counters or ran without an agent"
		return r, nil
	}
	r.Reason, r.Chip, r.Names, r.Unavailable = m.Reason, m.Chip, m.Names, m.Unavailable
	r.GraphNote = m.GraphNote
	r.LaunchesSeen, r.Sampled, r.SampledNanos = m.LaunchesSeen, m.Sampled, m.SpentNanos
	images := map[string][]byte{}
	for _, mod := range cap.Modules {
		if mod.ImageSHA256 != "" && mod.Code.CUBIN != "" {
			if data, ok := cap.Files[mod.Code.CUBIN]; ok {
				images[mod.ImageSHA256] = data
			}
		}
	}
	sizes := map[string]map[string][2]uint64{}
	for _, k := range m.Kernels {
		if !re.MatchString(k.Name) {
			continue
		}
		row := IcacheStat{Kernel: k.Name, Launches: k.Launches, State: k.State, Error: k.Error}
		if k.Nanos > 0 && m.KernelNanos > 0 {
			share := float64(k.Nanos) / float64(m.KernelNanos)
			row.TimeShare = &share
		}
		if image, ok := images[k.ModuleSHA256]; ok {
			if sizes[k.ModuleSHA256] == nil {
				sizes[k.ModuleSHA256] = kernelSectionBytes(image)
			}
			if s, ok := sizes[k.ModuleSHA256][k.Name]; ok {
				row.CodeBytes, row.ConstantBytes = &s[0], &s[1]
			}
		}
		var later []IcacheRatios
		for _, s := range k.Sets {
			if s.Error != "" {
				if row.Error == "" {
					row.Error = s.Error
				}
				continue
			}
			row.Values = append(row.Values, s.Values)
			ratios := icacheRatios(m.Names, s.Values)
			if row.Sets++; row.Sets == 1 {
				row.Cold = &ratios
			} else {
				later = append(later, ratios)
			}
		}
		if len(later) > 0 {
			row.Warm = medianRatios(later)
		}
		r.Kernels = append(r.Kernels, row)
	}
	return r, nil
}

// icacheRatios derives the ratios the collected counters allow.
func icacheRatios(names []string, values []float64) IcacheRatios {
	get := func(name string) (float64, bool) {
		i := slices.Index(names, name)
		if i < 0 || i >= len(values) {
			return 0, false
		}
		return values[i], true
	}
	ratio := func(num, den string) (rate, requests *float64) {
		n, ok1 := get(num)
		d, ok2 := get(den)
		if !ok1 || !ok2 {
			return nil, nil
		}
		if d == 0 {
			return nil, &d
		}
		q := n / d
		return &q, &d
	}
	var r IcacheRatios
	r.NoInstruction, _ = ratio(metricNoInstruction, metricWarpsActive)
	r.IDCMiss, r.IDCRequests = ratio(metricIDCMisses, metricIDCRequests)
	r.GCCMiss, r.GCCRequests = ratio(metricGCCMisses, metricGCCRequests)
	mpki := func(misses string) *float64 {
		q, _ := ratio(misses, metricInstructions)
		if q != nil {
			*q *= 1000
		}
		return q
	}
	r.IDCMPKI, r.GCCMPKI = mpki(metricIDCMisses), mpki(metricGCCMisses)
	return r
}

// medianRatios is the field-wise median of sets, each field over the sets
// that have it.
func medianRatios(sets []IcacheRatios) *IcacheRatios {
	median := func(field func(IcacheRatios) *float64) *float64 {
		var v []float64
		for _, s := range sets {
			if p := field(s); p != nil {
				v = append(v, *p)
			}
		}
		if len(v) == 0 {
			return nil
		}
		slices.Sort(v)
		m := v[len(v)/2]
		if len(v)%2 == 0 {
			m = (v[len(v)/2-1] + m) / 2
		}
		return &m
	}
	return &IcacheRatios{
		NoInstruction: median(func(s IcacheRatios) *float64 { return s.NoInstruction }),
		IDCMiss:       median(func(s IcacheRatios) *float64 { return s.IDCMiss }),
		IDCRequests:   median(func(s IcacheRatios) *float64 { return s.IDCRequests }),
		GCCMiss:       median(func(s IcacheRatios) *float64 { return s.GCCMiss }),
		GCCRequests:   median(func(s IcacheRatios) *float64 { return s.GCCRequests }),
		IDCMPKI:       median(func(s IcacheRatios) *float64 { return s.IDCMPKI }),
		GCCMPKI:       median(func(s IcacheRatios) *float64 { return s.GCCMPKI }),
	}
}

// kernelSectionBytes returns, for each kernel in a module image, the size
// of its text section and the summed size of its constant sections. Code
// bytes are the section's size and nothing else: a callee the compiler did
// not inline lies inside its caller's section and is counted there.
func kernelSectionBytes(image []byte) map[string][2]uint64 {
	f, err := elfinspect.OpenCubin(bytes.NewReader(image))
	if err != nil {
		return nil
	}
	defer f.Close()
	sizes := map[string][2]uint64{}
	for _, s := range f.Sections {
		if name, ok := strings.CutPrefix(s.Name, ".text."); ok {
			v := sizes[name]
			v[0] = s.Size
			sizes[name] = v
		}
	}
	for _, s := range f.Sections {
		rest, ok := strings.CutPrefix(s.Name, ".nv.constant")
		if !ok {
			continue
		}
		if _, name, ok := strings.Cut(rest, "."); ok {
			if v, known := sizes[name]; known {
				v[1] += s.Size
				sizes[name] = v
			}
		}
	}
	return sizes
}

func (r *IcacheReport) write(w io.Writer) error {
	if r.Reason != "" && len(r.Kernels) == 0 {
		_, err := fmt.Fprintf(w, "no counters: %s\n", r.Reason)
		return err
	}
	if r.Sampled == 0 {
		// Nothing was sampled, so no agent named a chip; the rows below
		// still say which kernels launched and how often.
		why := r.Reason
		if why == "" {
			why = "no launch was sampled"
		}
		fmt.Fprintf(w, "no counters from %d launches: %s\n", r.LaunchesSeen, why)
	} else {
		fmt.Fprintf(w, "counters on %s from %d of %d launches (%.1f ms sampling)\n", r.Chip, r.Sampled, r.LaunchesSeen, float64(r.SampledNanos)/1e6)
	}
	fmt.Fprintln(w, "cold = a kernel's earliest sample, warm = median of the rest; MPKI = misses per 1000 instructions executed")
	for _, u := range r.Unavailable {
		fmt.Fprintf(w, "unavailable on %s: %s (%s)\n", r.Chip, u.Name, u.Error)
	}
	if r.GraphNote != "" {
		fmt.Fprintln(w, r.GraphNote)
	}
	var table bytes.Buffer
	tw := tabwriter.NewWriter(&table, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "KERNEL\tLAUNCHES\tSETS\tTIME%\tCODE KB\tCONST KB\tNO-INST% cold\twarm\tIDC MPKI cold\twarm\tGCC MPKI cold\twarm\tNOTE")
	pct := func(p *float64) string {
		if p == nil {
			return "-"
		}
		return fmt.Sprintf("%.2f", *p*100)
	}
	num := func(p *float64) string {
		if p == nil {
			return "-"
		}
		return fmt.Sprintf("%.3f", *p)
	}
	kb := func(p *uint64) string {
		if p == nil {
			return "-"
		}
		return fmt.Sprintf("%.1f", float64(*p)/1024)
	}
	for _, k := range r.Kernels {
		first, later := k.Cold, k.Warm
		if first == nil {
			first = &IcacheRatios{}
		}
		if later == nil {
			later = &IcacheRatios{}
		}
		note := k.Error
		if k.State != "ok" && note == "" {
			note = k.State
		}
		fmt.Fprintf(tw, "%s\t%d\t%d\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n", k.Kernel, k.Launches, k.Sets, pct(k.TimeShare), kb(k.CodeBytes), kb(k.ConstantBytes),
			pct(first.NoInstruction), pct(later.NoInstruction), num(first.IDCMPKI), num(later.IDCMPKI), num(first.GCCMPKI), num(later.GCCMPKI), note)
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	// A row with no note ends in the padding of its last column.
	for _, line := range strings.SplitAfter(table.String(), "\n") {
		if line == "" {
			continue
		}
		if _, err := fmt.Fprintln(w, strings.TrimRight(line, " \n")); err != nil {
			return err
		}
	}
	return nil
}
