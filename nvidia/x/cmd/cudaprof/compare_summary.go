package main

import (
	"bytes"
	"cmp"
	_ "embed"
	"encoding/json"
	"fmt"
	"html/template"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"unicode"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// The manifest groups captures. Timing comes from the captures themselves.
// The last two columns are the target and base, in that order.
type summaryManifest struct {
	History  []summaryHistoryInput `json:"history,omitempty"`
	Title    string                `json:"title"`
	Note     string                `json:"note,omitempty"`
	Commit   string                `json:"commit,omitempty"`
	Columns  []string              `json:"columns"`
	Sections []summarySectionInput `json:"sections"`
	PeakGBps float64               `json:"peak_gbps,omitempty"`
	PeakNote string                `json:"peak_note,omitempty"`
}

type summarySectionInput struct {
	Name      string                 `json:"name"`
	Ops       string                 `json:"ops,omitempty"`
	Captures  [][]string             `json:"captures"`
	Links     []string               `json:"links,omitempty"`
	Bandwidth *summaryBandwidthInput `json:"bandwidth,omitempty"`
}

type summaryKernelAttr struct {
	Name     string  `json:"name"`
	MS       float64 `json:"ms"`
	Launches float64 `json:"launches"`
	SharePct float64 `json:"share_pct"`
}

type summaryColumn struct {
	Column            string   `json:"column"`
	Captures          int      `json:"captures"`
	WindowMS          float64  `json:"window_ms"`
	KernelMS          float64  `json:"kernel_ms"`
	MemcpyMS          float64  `json:"memcpy_ms"`
	MemsetMS          *float64 `json:"memset_ms"`
	IdleMS            float64  `json:"idle_ms"`
	UnresolvedMS      float64  `json:"unresolved_ms"`
	KernelCoveragePct float64  `json:"kernel_coverage_pct"`
	UnmatchedMS       float64  `json:"unmatched_ms"`
	UnusedRules       int      `json:"unused_rules"`
	UnrecordedConfigs int      `json:"unrecorded_configs"`
	Devices           []string `json:"devices,omitempty"`
	ComputeCaps       []string `json:"compute_caps,omitempty"`
	IsolationStates   []string `json:"isolation_states,omitempty"`
	CotenantStates    []string `json:"cotenant_states,omitempty"`
	ClocksRecorded    bool     `json:"clocks_recorded"`
	MemsetsRecorded   bool     `json:"memsets_recorded"`
}

type summaryTable struct {
	Name          string           `json:"name"`
	Runs          int              `json:"runs"`
	Links         []string         `json:"links,omitempty"`
	TotalKernelMS []float64        `json:"total_kernel_ms"`
	TotalDeltaMS  float64          `json:"total_delta_ms"`
	TotalLaunches []float64        `json:"total_launches"`
	Rows          []summaryRow     `json:"rows"`
	Completeness  []summaryColumn  `json:"completeness"`
	Unknowns      []string         `json:"unknowns,omitempty"`
	Bandwidth     summaryBandwidth `json:"bandwidth,omitempty"`
}

type summaryRow struct {
	Name           string              `json:"name"`
	MS             []float64           `json:"ms"`
	Delta          float64             `json:"delta"`
	Width          int                 `json:"width"`
	Launches       []float64           `json:"launches"`
	TargetLaunches float64             `json:"target_launches"`
	DeltaLaunches  float64             `json:"delta_launches"`
	TargetSharePct float64             `json:"target_share_pct"`
	DeltaSharePct  float64             `json:"delta_share_pct"`
	TopKernels     []summaryKernelAttr `json:"top_kernels,omitempty"`
	Bandwidth      *summaryBandwidth   `json:"bandwidth,omitempty"`
}

type summaryReport struct {
	History  []summaryCheckpoint `json:"history,omitempty"`
	Title    string              `json:"title"`
	Note     string              `json:"note,omitempty"`
	Commit   string              `json:"commit,omitempty"`
	Columns  []string            `json:"columns"`
	Tables   []summaryTable      `json:"tables"`
	Unknowns []string            `json:"unknowns,omitempty"`
	PeakGBps float64             `json:"peak_gbps,omitempty"`
	PeakNote string              `json:"peak_note,omitempty"`
}

// summaryReader checks input identities before writing any output.
type summaryReader struct {
	manifests []os.FileInfo
	devices   map[string]*CompareSide
	opts      compareOptions
	output    os.FileInfo
	parents   []os.FileInfo
}

func runComparisonSummary(opts compareOptions, w io.Writer) error {
	r := summaryReader{devices: make(map[string]*CompareSide)}
	if opts.htmlPath != "" {
		if _, name := filepath.Split(opts.htmlPath); name == "" || name == "." || name == ".." {
			return fmt.Errorf("compare: %s: expected a regular output file", opts.htmlPath)
		}
		var err error
		opts.htmlPath, err = filepath.Abs(opts.htmlPath)
		if err != nil {
			return err
		}
		fi, err := os.Stat(opts.htmlPath)
		if err != nil && !os.IsNotExist(err) {
			return err
		}
		if fi != nil && !fi.Mode().IsRegular() {
			return fmt.Errorf("compare: %s: expected a regular output file", opts.htmlPath)
		}
		r.output = fi
		r.parents, err = summaryOutputParents(filepath.Dir(opts.htmlPath))
		if err != nil {
			return err
		}
	}
	r.opts = opts
	report, err := r.read(opts.summary)
	if err != nil {
		return fmt.Errorf("compare: %w", err)
	}
	if opts.htmlPath != "" {
		var b bytes.Buffer
		if err := summaryTemplate.Execute(&b, report); err != nil {
			return err
		}
		if err := writeAtomic(opts.htmlPath, b.Bytes()); err != nil {
			return err
		}
	}
	if opts.json {
		enc := json.NewEncoder(w)
		enc.SetIndent("", "  ")
		return enc.Encode(report)
	}
	return report.write(w)
}

// summaryOutputParents returns the existing directories that will contain
// the report. writeAtomic creates missing directories. Resolve symlinks at
// the nearest existing parent before walking up to the root.
func summaryOutputParents(dir string) ([]os.FileInfo, error) {
	for {
		real, err := filepath.EvalSymlinks(dir)
		if err == nil {
			dir = real
			break
		}
		parent := filepath.Dir(dir)
		if !os.IsNotExist(err) || parent == dir {
			return nil, err
		}
		dir = parent
	}
	var parents []os.FileInfo
	for {
		fi, err := os.Stat(dir)
		if err != nil {
			return nil, err
		}
		parents = append(parents, fi)
		parent := filepath.Dir(dir)
		if parent == dir {
			return parents, nil
		}
		dir = parent
	}
}

func (r *summaryReader) input(path string) (os.FileInfo, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if !fi.Mode().IsRegular() && !fi.IsDir() {
		return nil, fmt.Errorf("%s: expected a regular file or capture directory", path)
	}
	if fi.IsDir() {
		for _, parent := range r.parents {
			if os.SameFile(fi, parent) {
				return nil, fmt.Errorf("-html would write inside capture %s", path)
			}
		}
	}
	if r.output != nil && os.SameFile(fi, r.output) {
		return nil, fmt.Errorf("-html would overwrite input %s", path)
	}
	return fi, nil
}

func validSummaryName(name string) bool {
	return name != "" && strings.TrimSpace(name) == name && strings.IndexFunc(name, unicode.IsControl) < 0
}

func (r *summaryReader) read(path string) (*summaryReport, error) {
	path, err := filepath.Abs(path)
	if err != nil {
		return nil, err
	}
	fi, err := r.input(path)
	if err != nil {
		return nil, err
	}
	for _, prev := range r.manifests {
		if os.SameFile(prev, fi) {
			return nil, fmt.Errorf("repeated history manifest %s", path)
		}
	}
	r.manifests = append(r.manifests, fi)
	var m summaryManifest
	if err := readStrictFile(path, &m); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if len(r.manifests) > 1 && len(m.History) > 0 {
		return nil, fmt.Errorf("%s: list all history manifests in the top-level report", path)
	}
	if m.PeakGBps < 0 || (m.PeakNote != "" && m.PeakGBps == 0) {
		return nil, fmt.Errorf("peak_gbps must be positive when a peak is supplied")
	}
	if len(m.Columns) < 2 || len(m.Sections) == 0 {
		return nil, fmt.Errorf("need two or more columns and at least one section")
	}
	names := make(map[string]bool)
	for _, name := range m.Columns {
		if !validSummaryName(name) || names[name] {
			return nil, fmt.Errorf("invalid or duplicate column %q", name)
		}
		names[name] = true
	}
	report := &summaryReport{
		Title: cmp.Or(m.Title, "Capture comparison"), Note: m.Note, Commit: m.Commit, Columns: m.Columns,
		PeakGBps: m.PeakGBps, PeakNote: m.PeakNote,
	}
	clear(names)
	for _, s := range m.Sections {
		if !validSummaryName(s.Name) || names[s.Name] {
			return nil, fmt.Errorf("invalid or duplicate section %q", s.Name)
		}
		names[s.Name] = true
		table, err := r.section(filepath.Dir(path), m.Columns, s)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", s.Name, err)
		}
		table.Bandwidth.MeasuredStatus = "unmeasured"
		if err := table.addBandwidth(s.Bandwidth, m.PeakGBps); err != nil {
			return nil, fmt.Errorf("%s: %w", s.Name, err)
		}
		report.Tables = append(report.Tables, *table)
		for _, note := range table.Unknowns {
			report.Unknowns = append(report.Unknowns, s.Name+": "+note)
		}
	}
	if len(r.manifests) == 1 && (len(m.History) > 0 || len(m.Columns) > 2) {
		if err := r.history(filepath.Dir(path), m.History, report); err != nil {
			return nil, err
		}
	}
	return report, nil
}

// Each section is a separate experiment. Within one experiment a capture
// cannot count twice, even in different columns or under different names.
func (r *summaryReader) section(dir string, columns []string, s summarySectionInput) (*summaryTable, error) {
	n := len(columns)
	if len(s.Captures) != n || len(s.Captures[0]) == 0 {
		return nil, fmt.Errorf("need captures for every column")
	}
	for _, link := range s.Links {
		if !validSummaryName(link) || filepath.Base(link) != link || strings.ContainsAny(link, ":?#%\\") || filepath.Ext(link) != ".html" {
			return nil, fmt.Errorf("expected a sibling HTML file, got %q", link)
		}
	}
	resolve := func(path string) string {
		if filepath.IsAbs(path) {
			return path
		}
		return filepath.Join(dir, path)
	}
	var rules opRules
	if s.Ops != "" {
		path := resolve(s.Ops)
		if _, err := r.input(path); err != nil {
			return nil, err
		}
		var err error
		rules, err = readUncombinedOpRules(path)
		if err != nil {
			return nil, err
		}
	}
	t := &summaryTable{
		Name: s.Name, Runs: len(s.Captures[0]), Links: s.Links,
		TotalKernelMS: make([]float64, n), TotalLaunches: make([]float64, n),
	}
	device := r.devices[s.Name]
	if device == nil {
		device = new(CompareSide)
		r.devices[s.Name] = device
	}
	var seen []os.FileInfo
	totals := make(map[string]*summaryRow)
	kernels := make(map[string]map[string]*summaryKernelAttr)
	for i, paths := range s.Captures {
		if len(paths) != t.Runs {
			return nil, fmt.Errorf("unequal repetition counts")
		}
		col := summaryColumn{Column: columns[i], Captures: t.Runs, ClocksRecorded: true, MemsetMS: new(float64)}
		for _, name := range paths {
			if strings.TrimSpace(name) == "" {
				return nil, fmt.Errorf("%s: empty capture path", columns[i])
			}
			path := resolve(name)
			fi, err := r.input(path)
			if err != nil {
				return nil, err
			}
			for _, prev := range seen {
				if os.SameFile(fi, prev) {
					return nil, fmt.Errorf("repeated capture %s", path)
				}
			}
			seen = append(seen, fi)
			cap, err := readCapturePathLimits(path, r.opts.limits)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", path, err)
			}
			side, err := measureCompareSide(cap, rules, nil, r.opts)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", path, err)
			}
			if side.KernelNanos <= 0 || side.EdgeStraddlers != 0 || side.SetAside != nil {
				return nil, fmt.Errorf("%s: need a complete kernel window without sampled passes or edge straddlers", path)
			}
			if err := side.checkWindow(); err != nil {
				return nil, fmt.Errorf("%s: %w", path, err)
			}
			if err := checkCompareDevices(device, side); err != nil {
				return nil, fmt.Errorf("%s: %w", path, err)
			}
			device.Device = cmp.Or(device.Device, side.Device)
			device.ComputeCapability = cmp.Or(device.ComputeCapability, side.ComputeCapability)
			if side.TargetEnd != "" {
				t.Unknowns = append(t.Unknowns, fmt.Sprintf("%s (%s): %s", col.Column, name, side.TargetEnd))
			}
			col.add(side, captureIsolation(cap))
			t.TotalLaunches[i] += float64(side.KernelCount)
			for op, v := range side.ops {
				row := totals[op]
				if row == nil {
					row = &summaryRow{Name: op, MS: make([]float64, n), Launches: make([]float64, n)}
					totals[op] = row
				}
				row.MS[i] += float64(v.exclusive)
				row.Launches[i] += float64(v.launches)
			}
			if i == n-2 {
				addTargetKernels(kernels, side)
			}
		}
		col.finish()
		t.Completeness = append(t.Completeness, col)
		t.TotalKernelMS[i] = col.KernelMS
		t.TotalLaunches[i] /= float64(t.Runs)
	}
	t.TotalDeltaMS = t.TotalKernelMS[n-2] - t.TotalKernelMS[n-1]
	t.buildRows(totals, kernels)
	t.Unknowns = append(t.Unknowns, t.warnings()...)
	return t, nil
}

// A column keeps totals in nanoseconds until all its repetitions are in.
// A missing operation in a complete capture contributes zero. A missing
// measurement (for instance, disabled memset collection) stays unknown.
func (c *summaryColumn) add(s *CompareSide, iso cudaprof.Result) {
	c.WindowMS += float64(s.WindowNanos)
	c.KernelMS += float64(s.KernelNanos)
	c.MemcpyMS += float64(s.MemcpyNanos)
	if s.Memsets == nil || !*s.Memsets {
		c.MemsetMS = nil
	} else if c.MemsetMS != nil {
		*c.MemsetMS += float64(s.MemsetNanos)
	}
	c.IdleMS += float64(s.IdleNanos)
	c.UnresolvedMS += float64(s.UnresolvedNanos)
	if op := s.ops[unmatchedOp]; op != nil {
		c.UnmatchedMS += float64(op.exclusive)
	}
	c.UnrecordedConfigs += s.UnrecordedConfigs
	c.UnusedRules = max(c.UnusedRules, len(s.UnusedRules))
	c.Devices = append(c.Devices, cmp.Or(s.Device, "unknown"))
	c.ComputeCaps = append(c.ComputeCaps, cmp.Or(s.ComputeCapability, "unknown"))
	c.IsolationStates = append(c.IsolationStates, cmp.Or(iso.State, "unknown"))
	c.CotenantStates = append(c.CotenantStates, cmp.Or(iso.Cotenants.State, cudaprof.CotenantsUnknown))
	if !summaryClocksRecorded(s.Clocks) {
		c.ClocksRecorded = false
	}
}

func summaryClocksRecorded(c *compareClocks) bool {
	if c == nil || c.NotRecorded != "" {
		return false
	}
	for _, edge := range []*gpuEdgeSample{c.Start, c.Stop} {
		if _, ok := edge.smClock(); !ok || edge.Unavailable != "" {
			return false
		}
	}
	return true
}

func (c *summaryColumn) finish() {
	n := float64(c.Captures) * 1e6
	c.WindowMS /= n
	c.KernelMS /= n
	c.MemcpyMS /= n
	c.MemsetsRecorded = c.MemsetMS != nil
	if c.MemsetsRecorded {
		*c.MemsetMS /= n
	}
	c.IdleMS /= n
	c.UnresolvedMS /= n
	c.UnmatchedMS /= n
	if c.WindowMS > 0 {
		c.KernelCoveragePct = 100 * c.KernelMS / c.WindowMS
	}
	c.Devices = dedupe(c.Devices)
	c.ComputeCaps = dedupe(c.ComputeCaps)
	c.IsolationStates = dedupe(c.IsolationStates)
	c.CotenantStates = dedupe(c.CotenantStates)
}

func addTargetKernels(totals map[string]map[string]*summaryKernelAttr, side *CompareSide) {
	for op, kernels := range side.kernels {
		if totals[op] == nil {
			totals[op] = make(map[string]*summaryKernelAttr)
		}
		for name, v := range kernels {
			k := totals[op][name]
			if k == nil {
				k = &summaryKernelAttr{Name: name}
				totals[op][name] = k
			}
			k.MS += float64(v.exclusive)
			k.Launches += float64(v.launches)
		}
	}
}

func (t *summaryTable) buildRows(totals map[string]*summaryRow, kernels map[string]map[string]*summaryKernelAttr) {
	target, base := len(t.TotalKernelMS)-2, len(t.TotalKernelMS)-1
	runs := float64(t.Runs)
	for name, r := range totals {
		for i := range r.MS {
			r.MS[i] /= runs * 1e6
			r.Launches[i] /= runs
		}
		r.Delta = r.MS[target] - r.MS[base]
		r.TargetLaunches = r.Launches[target]
		r.DeltaLaunches = r.Launches[target] - r.Launches[base]
		if t.TotalKernelMS[target] > 0 {
			r.TargetSharePct = 100 * r.MS[target] / t.TotalKernelMS[target]
		}
		for _, k := range kernels[name] {
			k.MS /= runs * 1e6
			k.Launches /= runs
			if r.MS[target] > 0 {
				k.SharePct = 100 * k.MS / r.MS[target]
			}
			r.TopKernels = append(r.TopKernels, *k)
		}
		slices.SortFunc(r.TopKernels, func(a, b summaryKernelAttr) int {
			return cmp.Or(cmp.Compare(b.MS, a.MS), strings.Compare(a.Name, b.Name))
		})
		if len(r.TopKernels) > 3 {
			r.TopKernels = r.TopKernels[:3]
		}
		t.Rows = append(t.Rows, *r)
	}
	slices.SortFunc(t.Rows, func(a, b summaryRow) int {
		return cmp.Or(cmp.Compare(b.Delta, a.Delta), strings.Compare(a.Name, b.Name))
	})
	var scale, total float64
	for _, r := range t.Rows {
		scale = max(scale, math.Abs(r.Delta))
		total += math.Abs(r.Delta)
	}
	if scale > 0 {
		for i, r := range t.Rows {
			t.Rows[i].Width = int(math.Round(100 * math.Abs(r.Delta) / scale))
			t.Rows[i].DeltaSharePct = 100 * math.Abs(r.Delta) / total
		}
	}
}

func (t *summaryTable) warnings() []string {
	var out []string
	for _, c := range t.Completeness {
		var missing []string
		if slices.Contains(c.Devices, "unknown") || slices.Contains(c.ComputeCaps, "unknown") {
			missing = append(missing, "device or compute capability")
		}
		if !c.ClocksRecorded {
			missing = append(missing, "SM clocks at both edges")
		}
		if !slices.Equal(c.CotenantStates, []string{cudaprof.CotenantsNone}) {
			if slices.Contains(c.CotenantStates, cudaprof.CotenantsPresent) {
				out = append(out, c.Column+" shared the GPU with another process.")
			}
			if slices.Contains(c.CotenantStates, cudaprof.CotenantsUnknown) {
				missing = append(missing, "GPU co-tenancy")
			}
		}
		if len(missing) > 0 {
			out = append(out, c.Column+" lacks complete evidence for "+strings.Join(missing, ", ")+".")
		}
		if !slices.Equal(c.IsolationStates, []string{"clear"}) {
			out = append(out, c.Column+" GPU isolation is "+strings.Join(c.IsolationStates, ", ")+".")
		}
		if !c.MemsetsRecorded {
			out = append(out, c.Column+" may include unrecorded memsets in idle time.")
		}
		if c.UnrecordedConfigs > 0 {
			out = append(out, fmt.Sprintf("%s has %d launches without configuration data.", c.Column, c.UnrecordedConfigs))
		}
		if c.UnusedRules > 0 {
			out = append(out, fmt.Sprintf("%s has up to %d unused operation rules per capture.", c.Column, c.UnusedRules))
		}
		if c.UnmatchedMS > 0 {
			out = append(out, fmt.Sprintf("%s has %s ms of unmatched kernels per capture.", c.Column, summaryMS(c.UnmatchedMS)))
		}
	}
	return out
}

func (r *summaryReport) Target() string { return r.Columns[len(r.Columns)-2] }
func (r *summaryReport) Base() string   { return r.Columns[len(r.Columns)-1] }

func (r *summaryReport) write(w io.Writer) error {
	var b strings.Builder
	fmt.Fprintln(&b, r.Title)
	if r.Commit != "" {
		fmt.Fprintln(&b, "Commit", r.Commit)
	}
	if r.PeakGBps > 0 {
		fmt.Fprintf(&b, "Reference peak %.4g GB/s %s\n", r.PeakGBps, r.PeakNote)
	}
	if r.Note != "" {
		fmt.Fprintln(&b, r.Note)
	}
	fmt.Fprintf(&b, "Delta = %s - %s   |   mean exclusive kernel ms\n", r.Target(), r.Base())
	for _, t := range r.Tables {
		fmt.Fprintf(&b, "\n%s   (%d per column)\n%-25s", t.Name, t.Runs, "Operation")
		for _, name := range r.Columns {
			fmt.Fprintf(&b, " %11s", name)
		}
		fmt.Fprintln(&b, "       Delta    Share  Launches (target)")
		for _, row := range t.Rows {
			fmt.Fprintf(&b, "%-25s", row.Name)
			for _, v := range row.MS {
				fmt.Fprintf(&b, " %11s", summaryMS(v))
			}
			fmt.Fprintf(&b, " %11s %7.2f%% %9s  %s\n", summaryDelta(row.Delta), row.TargetSharePct, summaryCount(row.TargetLaunches), strings.Repeat("━", (row.Width+3)/6))
		}
		fmt.Fprintf(&b, "%-25s", "All kernels")
		for _, v := range t.TotalKernelMS {
			fmt.Fprintf(&b, " %11s", summaryMS(v))
		}
		fmt.Fprintf(&b, " %11s\n", summaryDelta(t.TotalDeltaMS))
		fmt.Fprintln(&b, "\nCapture completeness")
		for _, c := range t.Completeness {
			fmt.Fprintf(&b, "%s   window %s ms   kernels %.2f%%   copies %s ms   memsets %s   idle %s ms   unmatched %s ms\n",
				c.Column, summaryMS(c.WindowMS), c.KernelCoveragePct, summaryMS(c.MemcpyMS), summaryMemset(c.MemsetMS), summaryMS(c.IdleMS), summaryMS(c.UnmatchedMS))
		}
		fmt.Fprintln(&b, "\nBandwidth")
		t.Bandwidth.write(&b, "All kernels")
		for _, row := range t.Rows {
			if row.Bandwidth != nil {
				row.Bandwidth.write(&b, row.Name)
			}
		}
		if len(t.Unknowns) > 0 {
			fmt.Fprintln(&b, "\nUnknowns and warnings")
			for _, note := range t.Unknowns {
				fmt.Fprintln(&b, " -", note)
			}
		}
	}
	if len(r.History) > 0 {
		fmt.Fprintln(&b, "\nKernel time history (ms)")
		for _, h := range r.History {
			fmt.Fprintln(&b, strings.TrimSpace(h.Label+" "+h.Commit))
			for _, s := range h.Sections {
				fmt.Fprintf(&b, "  %s   target %s   base %s   delta %s", s.Name, summaryMS(s.TargetMS), summaryMS(s.BaseMS), summaryDelta(s.DeltaMS))
				if s.StepDeltaMS != nil {
					fmt.Fprintf(&b, "   vs previous %s", summaryDelta(*s.StepDeltaMS))
				}
				fmt.Fprintln(&b)
			}
			for _, note := range h.Unknowns {
				fmt.Fprintln(&b, " -", note)
			}
		}
	}
	fmt.Fprintln(&b, "\nCheck workload equivalence and output parity separately.")
	_, err := io.WriteString(w, strings.Map(func(c rune) rune {
		if c != '\n' && unicode.IsControl(c) {
			return ' '
		}
		return c
	}, b.String()))
	return err
}

func summaryMS(ms float64) string {
	if ms > 0 && ms < 1 {
		return fmt.Sprintf("%.3g", ms)
	}
	return fmt.Sprintf("%.2f", ms)
}

func summaryDelta(ms float64) string {
	switch {
	case ms < 0:
		return "-" + summaryMS(-ms)
	case ms > 0:
		return "+" + summaryMS(ms)
	}
	return "0.00"
}

func summarySign(v float64) string {
	if v > 0 {
		return "more"
	}
	if v < 0 {
		return "less"
	}
	return ""
}

func summaryCount(n float64) string {
	if n == math.Trunc(n) {
		return fmt.Sprintf("%.0f", n)
	}
	if n < .005 {
		return fmt.Sprintf("%.3g", n)
	}
	return fmt.Sprintf("%.2f", n)
}

func summaryMemset(ms *float64) string {
	if ms == nil {
		return "unknown"
	}
	return summaryMS(*ms) + " ms"
}

//go:embed compare_summary.html
var summaryHTML string

var summaryTemplate = template.Must(template.New("summary").Funcs(template.FuncMap{
	"sign":        summarySign,
	"ms":          summaryMS,
	"half":        func(width int) float64 { return float64(width) / 2 },
	"targetValue": func(a []float64) float64 { return a[len(a)-2] },
	"delta":       summaryDelta,
	"count":       summaryCount,
	"memset":      summaryMemset,
	"join":        func(xs []string) string { return strings.Join(xs, ", ") },
}).Parse(summaryHTML))
