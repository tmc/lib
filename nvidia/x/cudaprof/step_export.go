package cudaprof

import (
	"bufio"
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"strconv"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/cuptiactivity"
	"github.com/tmc/lib/nvidia/x/perfetto"
)

// WriteTable writes a tabular per-op and per-kernel summary of the step report to w.
func (r *StepSummary) WriteTable(w io.Writer) error {
	if r == nil {
		return fmt.Errorf("cudaprof: nil step report")
	}
	if w == nil {
		return fmt.Errorf("cudaprof: nil step report writer")
	}
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	if _, err := fmt.Fprintln(tw, "STEP\tOP\tLAUNCHES\tKERNELS\tMEM\tKERNEL_NS\tTOTAL_NS\tMIN_NS\tP50_NS\tMAX_NS\tSHARE_%"); err != nil {
		return err
	}
	for _, op := range r.Ops {
		step := op.Step
		if step == "" {
			step = "-"
		}
		if _, err := fmt.Fprintf(
			tw,
			"%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%.2f%%\n",
			step,
			op.Op,
			op.Launches,
			op.KernelCount,
			op.MemoryCount,
			op.KernelDurationNs,
			op.TotalDurationNs,
			op.MinNs,
			op.P50Ns,
			op.MaxNs,
			op.Share*100,
		); err != nil {
			return err
		}
	}
	if _, err := fmt.Fprintln(tw); err != nil {
		return err
	}
	if _, err := fmt.Fprintln(tw, "KERNEL\tINSTANCES\tTOTAL_NS\tAVG_NS\tMIN_NS\tP50_NS\tMAX_NS\tSHARE_%\tOPS"); err != nil {
		return err
	}
	for _, k := range r.Kernels {
		ops := strings.Join(k.Ops, ",")
		if ops == "" {
			ops = "-"
		}
		if _, err := fmt.Fprintf(
			tw,
			"%s\t%d\t%d\t%d\t%d\t%d\t%d\t%.2f%%\t%s\n",
			k.Name,
			k.Instances,
			k.TotalDurationNs,
			k.AvgNs,
			k.MinNs,
			k.P50Ns,
			k.MaxNs,
			k.Share*100,
			ops,
		); err != nil {
			return err
		}
	}
	var attrPct float64
	if r.StepSpanNs > 0 {
		attrPct = float64(r.AttributedDurationNs) * 100 / float64(r.StepSpanNs)
	}
	if _, err := fmt.Fprintf(
		tw,
		"\nTOTAL\tstep_span_ns=%d\tkernel_span_ns=%d\tattributed_ns=%d\tunattributed_ns=%d\tattributed_pct=%.2f%%\texternal_correlation_coverage=%.2f%%\tlaunches=%d\n",
		r.StepSpanNs,
		r.KernelSpanNs,
		r.AttributedDurationNs,
		r.UnattributedDurationNs,
		attrPct,
		r.ExternalCorrelationCoverage*100,
		len(r.Records),
	); err != nil {
		return err
	}
	if len(r.UnmatchedKernels) > 0 {
		if _, err := fmt.Fprintf(tw, "UNMATCHED_KERNELS\t%s\n", strings.Join(r.UnmatchedKernels, ",")); err != nil {
			return err
		}
	}
	return tw.Flush()
}

// Profile converts the step report into a pprof profile with sample types
// gpu_nanoseconds/nanoseconds and launches/count. Each sample carries the
// device kernel/memory activity as its leaf frame, the captured Go call stack
// as caller frames, and the [Do] label map (including op and step) as pprof
// sample labels.
func (r *StepSummary) Profile() (*profile.Profile, error) {
	if r == nil {
		return nil, fmt.Errorf("cudaprof: nil step report")
	}
	if len(r.Records) == 0 {
		return nil, ErrEmptyStepCapture
	}
	prof := &profile.Profile{
		TimeNanos:     time.Now().UnixNano(),
		DurationNanos: int64(r.StepSpanNs),
		SampleType: []*profile.ValueType{
			{Type: "gpu_nanoseconds", Unit: "nanoseconds"},
			{Type: "launches", Unit: "count"},
		},
		DefaultSampleType: "gpu_nanoseconds",
	}

	funcByName := make(map[string]*profile.Function)
	locByName := make(map[string]*profile.Location)
	getLocation := func(name string) *profile.Location {
		if loc, ok := locByName[name]; ok {
			return loc
		}
		fn := funcByName[name]
		if fn == nil {
			fn = &profile.Function{
				ID:         uint64(len(prof.Function) + 1),
				Name:       name,
				SystemName: name,
			}
			prof.Function = append(prof.Function, fn)
			funcByName[name] = fn
		}
		loc := &profile.Location{
			ID:   uint64(len(prof.Location) + 1),
			Line: []profile.Line{{Function: fn}},
		}
		prof.Location = append(prof.Location, loc)
		locByName[name] = loc
		return loc
	}

	for _, rec := range r.Records {
		leafName := stepActivityName(rec.Record)
		locs := []*profile.Location{getLocation(leafName)}
		// rec.Stack is root-first (ancestor;...;leaf), whereas pprof Sample.Location
		// is leaf-first (innermost caller first, root last).
		for i := len(rec.Stack) - 1; i >= 0; i-- {
			if rec.Stack[i] == "" {
				continue
			}
			locs = append(locs, getLocation(rec.Stack[i]))
		}
		if rec.Op != "" && len(rec.Stack) == 0 {
			locs = append(locs, getLocation("op:"+rec.Op))
		}

		lbls := make(map[string][]string)
		for k, v := range rec.Labels {
			lbls[k] = []string{v}
		}
		if rec.Op != "" {
			lbls["op"] = []string{rec.Op}
		}
		if rec.Step != "" {
			lbls["step"] = []string{rec.Step}
		}

		sample := &profile.Sample{
			Location: locs,
			Value:    []int64{int64(rec.DurationNs), 1},
		}
		if len(lbls) > 0 {
			sample.Label = lbls
		}
		prof.Sample = append(prof.Sample, sample)
	}

	if err := prof.CheckValid(); err != nil {
		return nil, fmt.Errorf("cudaprof: invalid step pprof profile: %w", err)
	}
	return prof, nil
}

// WritePprof writes the step summary as a gzip-compressed pprof protobuf profile to w.
func (r *StepSummary) WritePprof(w io.Writer) error {
	return r.WritePProf(w)
}

// WritePProf writes the step summary as a gzip-compressed pprof protobuf profile to w.
func (r *StepSummary) WritePProf(w io.Writer) error {
	if w == nil {
		return fmt.Errorf("cudaprof: nil pprof writer")
	}
	prof, err := r.Profile()
	if err != nil {
		return err
	}
	return prof.Write(w)
}

// WritePerfetto writes the step summary's activity records as a Perfetto
// trace (.pftrace) to w, enriching attributed device records with their op and
// step names in DisplayName and debug annotations.
func (r *StepSummary) WritePerfetto(w io.Writer) error {
	if r == nil {
		return fmt.Errorf("cudaprof: nil step report")
	}
	if w == nil {
		return fmt.Errorf("cudaprof: nil perfetto writer")
	}
	if len(r.Records) == 0 {
		return ErrEmptyStepCapture
	}
	pw := perfetto.NewWriter(w)
	var origin uint64
	for _, dev := range r.Records {
		if dev.Record.Start > 0 && (origin == 0 || dev.Record.Start < origin) {
			origin = dev.Record.Start
		}
	}
	if origin == 0 {
		origin = 1
	}

	tracks := make(map[uint32]uint64)
	var nextTrack uint64 = 1
	for _, dev := range r.Records {
		rec := dev.Record
		rec.Complete = true
		if rec.Start == 0 {
			rec.Start = origin
			rec.End = origin + dev.DurationNs
		}
		if rec.End < rec.Start {
			rec.End = rec.Start
		}
		trackID, ok := tracks[rec.StreamID]
		if !ok {
			trackID = nextTrack
			nextTrack++
			tracks[rec.StreamID] = trackID
			if err := pw.WriteTrackDescriptor(trackID, fmt.Sprintf("stream-%d", rec.StreamID), 0); err != nil {
				return fmt.Errorf("cudaprof: write perfetto track: %w", err)
			}
		}
		var extra []perfetto.DebugAnnotation
		if dev.Op != "" {
			base := rec.DisplayName
			if base == "" {
				base = stepActivityName(rec)
			}
			if dev.Step != "" {
				rec.DisplayName = fmt.Sprintf("%s [step=%s op=%s]", base, dev.Step, dev.Op)
				extra = append(extra, perfetto.NewStringAnnotation("step", dev.Step))
			} else {
				rec.DisplayName = fmt.Sprintf("%s [op=%s]", base, dev.Op)
			}
			extra = append(extra, perfetto.NewStringAnnotation("op", dev.Op))
		}
		var callstackID uint64
		if len(dev.Stack) > 0 {
			frames := make([]perfetto.StackFrame, 0, len(dev.Stack))
			for i := len(dev.Stack) - 1; i >= 0; i-- {
				if dev.Stack[i] != "" {
					frames = append(frames, perfetto.StackFrame{Function: dev.Stack[i]})
				}
			}
			if len(frames) > 0 {
				var err error
				callstackID, err = pw.InternCallstack(frames)
				if err != nil {
					return fmt.Errorf("cudaprof: intern perfetto callstack: %w", err)
				}
			}
		}
		if err := cuptiactivity.WriteRecordWithCallstack(pw, trackID, origin, rec, callstackID, extra...); err != nil {
			return fmt.Errorf("cudaprof: write perfetto record: %w", err)
		}
	}
	return nil
}

var (
	// ErrEmptyNsysReport reports that an nsys kernel summary CSV contained no
	// kernel rows.
	ErrEmptyNsysReport = errors.New("cudaprof: empty nsys kernel summary report")

	// ErrNsysOracleMismatch reports that a StepSummary disagreed with the nsys
	// kernel summary oracle beyond the configured tolerance.
	ErrNsysOracleMismatch = errors.New("cudaprof: step report disagrees with nsys oracle")
)

// NsysKernelRow is one parsed row from `nsys stats --report cuda_gpu_kern_sum --format csv`.
type NsysKernelRow struct {
	TimePct     float64 `json:"time_pct"`
	TotalTimeNs uint64  `json:"total_time_ns"`
	Instances   int     `json:"instances"`
	AvgNs       float64 `json:"avg_ns"`
	MedNs       float64 `json:"med_ns"`
	MinNs       uint64  `json:"min_ns"`
	MaxNs       uint64  `json:"max_ns"`
	StdDevNs    float64 `json:"stddev_ns"`
	Name        string  `json:"name"`
}

// NsysKernelComparison compares one kernel between a [StepSummary] and an
// [NsysKernelRow].
type NsysKernelComparison struct {
	Name          string  `json:"name"`
	StepInstances int     `json:"step_instances"`
	NsysInstances int     `json:"nsys_instances"`
	StepTotalNs   uint64  `json:"step_total_ns"`
	NsysTotalNs   uint64  `json:"nsys_total_ns"`
	StepAvgNs     uint64  `json:"step_avg_ns"`
	NsysAvgNs     uint64  `json:"nsys_avg_ns"`
	RelDiff       float64 `json:"rel_diff"`
}

// NsysOpComparison compares one [OpSummary] against the corresponding nsys
// kernel durations for that op.
type NsysOpComparison struct {
	Op          string  `json:"op"`
	StepTotalNs uint64  `json:"step_total_ns"`
	NsysTotalNs uint64  `json:"nsys_total_ns"`
	RelDiff     float64 `json:"rel_diff"`
}

// NsysOracleComparison summarizes the comparison between a [StepSummary] and
// `nsys stats --report cuda_gpu_kern_sum`.
type NsysOracleComparison struct {
	Kernels      []NsysKernelComparison `json:"kernels"`
	Ops          []NsysOpComparison     `json:"ops,omitempty"`
	MaxRelDiff   float64                `json:"max_rel_diff"`
	MaxOpRelDiff float64                `json:"max_op_rel_diff"`
	Tolerance    float64                `json:"tolerance"`
	StepTotalNs  uint64                 `json:"step_total_ns"`
	NsysTotalNs  uint64                 `json:"nsys_total_ns"`
	TotalRelDiff float64                `json:"total_rel_diff"`
}

// ParseNsysKernelSummaryCSV parses the CSV output of
// `nsys stats --report cuda_gpu_kern_sum --format csv` (including any leading
// progress or notice lines emitted by `nsys profile --stats=true` or `nsys stats`).
func ParseNsysKernelSummaryCSV(r io.Reader) ([]NsysKernelRow, error) {
	if r == nil {
		return nil, ErrEmptyNsysReport
	}
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 4096), 1<<20)

	var csvLines []string
	inTable := false
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if !inTable {
			if isNsysKernelHeaderLine(line) {
				inTable = true
				csvLines = append(csvLines, line)
			}
			continue
		}
		if line == "" || strings.HasPrefix(line, "Processing [") || strings.HasPrefix(line, "Generating ") {
			if len(csvLines) > 1 {
				break
			}
			continue
		}
		csvLines = append(csvLines, line)
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("cudaprof: scan nsys csv: %w", err)
	}
	if len(csvLines) <= 1 {
		return nil, ErrEmptyNsysReport
	}

	cr := csv.NewReader(strings.NewReader(strings.Join(csvLines, "\n")))
	cr.FieldsPerRecord = -1
	cr.TrimLeadingSpace = true

	header, err := cr.Read()
	if err != nil {
		return nil, fmt.Errorf("cudaprof: read nsys csv header: %w", err)
	}
	colIdx := make(map[string]int, len(header))
	for i, col := range header {
		colIdx[normalizeNsysColumn(col)] = i
	}
	totalCol, hasTotal := findNsysColumn(colIdx, "total time (ns)", "total time")
	instCol, hasInst := findNsysColumn(colIdx, "instances")
	nameCol, hasName := findNsysColumn(colIdx, "name")
	if !hasTotal || !hasInst || !hasName {
		return nil, fmt.Errorf("cudaprof: nsys csv header missing required columns: %v", header)
	}
	pctCol, _ := findNsysColumn(colIdx, "time (%)", "time(%)")
	avgCol, _ := findNsysColumn(colIdx, "avg (ns)", "avg")
	medCol, _ := findNsysColumn(colIdx, "med (ns)", "med")
	minCol, _ := findNsysColumn(colIdx, "min (ns)", "min")
	maxCol, _ := findNsysColumn(colIdx, "max (ns)", "max")
	stdCol, _ := findNsysColumn(colIdx, "stddev (ns)", "stddev")

	var rows []NsysKernelRow
	for {
		rec, err := cr.Read()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("cudaprof: read nsys csv row: %w", err)
		}
		if len(rec) <= nameCol || len(rec) <= totalCol || len(rec) <= instCol {
			continue
		}
		name := strings.TrimSpace(rec[nameCol])
		if name == "" {
			continue
		}
		totalNs, err := parseNsysUint(rec[totalCol])
		if err != nil {
			return nil, fmt.Errorf("cudaprof: parse nsys total time %q for %q: %w", rec[totalCol], name, err)
		}
		inst, err := parseNsysUint(rec[instCol])
		if err != nil {
			return nil, fmt.Errorf("cudaprof: parse nsys instances %q for %q: %w", rec[instCol], name, err)
		}
		row := NsysKernelRow{
			TotalTimeNs: totalNs,
			Instances:   int(inst),
			Name:        name,
		}
		if pctCol >= 0 && pctCol < len(rec) {
			row.TimePct, _ = parseNsysFloat(rec[pctCol])
		}
		if avgCol >= 0 && avgCol < len(rec) {
			row.AvgNs, _ = parseNsysFloat(rec[avgCol])
		}
		if medCol >= 0 && medCol < len(rec) {
			row.MedNs, _ = parseNsysFloat(rec[medCol])
		}
		if minCol >= 0 && minCol < len(rec) {
			row.MinNs, _ = parseNsysUint(rec[minCol])
		}
		if maxCol >= 0 && maxCol < len(rec) {
			row.MaxNs, _ = parseNsysUint(rec[maxCol])
		}
		if stdCol >= 0 && stdCol < len(rec) {
			row.StdDevNs, _ = parseNsysFloat(rec[stdCol])
		}
		rows = append(rows, row)
	}
	if len(rows) == 0 {
		return nil, ErrEmptyNsysReport
	}
	return rows, nil
}

func isNsysKernelHeaderLine(line string) bool {
	lower := strings.ToLower(line)
	return strings.Contains(lower, "total time") &&
		strings.Contains(lower, "instances") &&
		strings.Contains(lower, "name") &&
		strings.Contains(lower, ",")
}

func normalizeNsysColumn(s string) string {
	return strings.ToLower(strings.TrimSpace(s))
}

func findNsysColumn(colIdx map[string]int, candidates ...string) (int, bool) {
	for _, c := range candidates {
		if idx, ok := colIdx[c]; ok {
			return idx, true
		}
	}
	return -1, false
}

func parseNsysUint(s string) (uint64, error) {
	clean := strings.ReplaceAll(strings.TrimSpace(s), ",", "")
	if clean == "" {
		return 0, fmt.Errorf("empty uint")
	}
	if u, err := strconv.ParseUint(clean, 10, 64); err == nil {
		return u, nil
	}
	f, err := strconv.ParseFloat(clean, 64)
	if err != nil || f < 0 {
		return 0, fmt.Errorf("invalid uint %q", s)
	}
	return uint64(math.Round(f)), nil
}

func parseNsysFloat(s string) (float64, error) {
	clean := strings.ReplaceAll(strings.TrimSpace(s), ",", "")
	return strconv.ParseFloat(clean, 64)
}

func canonicalKernelSymbol(name string) string {
	name = strings.TrimSpace(name)
	if idx := strings.IndexByte(name, '('); idx > 0 {
		name = strings.TrimSpace(name[:idx])
	}
	if idx := strings.LastIndex(name, "::"); idx >= 0 {
		name = name[idx+2:]
	}
	return name
}

// CompareStepReportToNsys compares every kernel and op in report against rows
// parsed from `nsys stats --report cuda_gpu_kern_sum`, verifying that every
// kernel is present with identical launch count and that both per-kernel and
// per-op durations agree with nsys within maxRelDiff (defaults to 0.02 = 2% when <= 0).
func CompareStepReportToNsys(report *StepSummary, rows []NsysKernelRow, maxRelDiff float64) (*NsysOracleComparison, error) {
	if report == nil || len(report.Kernels) == 0 {
		return nil, ErrEmptyStepCapture
	}
	if len(rows) == 0 {
		return nil, ErrEmptyNsysReport
	}
	if maxRelDiff <= 0 {
		maxRelDiff = 0.02
	}

	nsysByExact := make(map[string]NsysKernelRow, len(rows))
	nsysByCanon := make(map[string]NsysKernelRow, len(rows))
	for _, row := range rows {
		nsysByExact[row.Name] = row
		nsysByCanon[canonicalKernelSymbol(row.Name)] = row
	}

	var stepKernels []KernelSummary
	for _, k := range report.Kernels {
		if k.Kind == cupti.ActivityKindConcurrentKernel || k.Kind == cupti.ActivityKindKernel || k.Kind == 0 {
			stepKernels = append(stepKernels, k)
		}
	}
	if len(stepKernels) == 0 {
		return nil, ErrEmptyStepCapture
	}

	comp := &NsysOracleComparison{
		Tolerance: maxRelDiff,
	}
	var mismatches []string
	matchedNsys := make(map[string]bool, len(rows))

	for _, sk := range stepKernels {
		nr, ok := nsysByExact[sk.Name]
		if !ok {
			nr, ok = nsysByCanon[canonicalKernelSymbol(sk.Name)]
		}
		if !ok {
			mismatches = append(mismatches, fmt.Sprintf("kernel %q missing from nsys report", sk.Name))
			continue
		}
		matchedNsys[canonicalKernelSymbol(nr.Name)] = true

		var relDiff float64
		if nr.TotalTimeNs > 0 {
			relDiff = math.Abs(float64(sk.TotalDurationNs)-float64(nr.TotalTimeNs)) / float64(nr.TotalTimeNs)
		} else if sk.TotalDurationNs > 0 {
			relDiff = 1.0
		}
		if relDiff > comp.MaxRelDiff {
			comp.MaxRelDiff = relDiff
		}
		comp.StepTotalNs += sk.TotalDurationNs
		comp.NsysTotalNs += nr.TotalTimeNs

		kc := NsysKernelComparison{
			Name:          sk.Name,
			StepInstances: sk.Instances,
			NsysInstances: nr.Instances,
			StepTotalNs:   sk.TotalDurationNs,
			NsysTotalNs:   nr.TotalTimeNs,
			StepAvgNs:     sk.AvgNs,
			NsysAvgNs:     uint64(math.Round(nr.AvgNs)),
			RelDiff:       relDiff,
		}
		comp.Kernels = append(comp.Kernels, kc)

		if sk.Instances != nr.Instances {
			mismatches = append(mismatches, fmt.Sprintf("kernel %q instances: step=%d nsys=%d", sk.Name, sk.Instances, nr.Instances))
		}
		if relDiff > maxRelDiff {
			mismatches = append(mismatches, fmt.Sprintf("kernel %q duration diff %.2f%% > %.2f%% (step=%d ns, nsys=%d ns)", sk.Name, relDiff*100, maxRelDiff*100, sk.TotalDurationNs, nr.TotalTimeNs))
		}
	}

	for _, nr := range rows {
		if !matchedNsys[canonicalKernelSymbol(nr.Name)] {
			mismatches = append(mismatches, fmt.Sprintf("nsys kernel %q (%d instances, %d ns) missing from step report", nr.Name, nr.Instances, nr.TotalTimeNs))
		}
	}

	// Also verify per-op kernel durations against nsys when Ops carry Kernels.
	for _, op := range report.Ops {
		if len(op.Kernels) == 0 {
			continue
		}
		var nsysOpNs uint64
		allMapped := true
		for _, kName := range op.Kernels {
			nr, ok := nsysByExact[kName]
			if !ok {
				nr, ok = nsysByCanon[canonicalKernelSymbol(kName)]
			}
			if !ok {
				allMapped = false
				break
			}
			nsysOpNs += nr.TotalTimeNs
		}
		if !allMapped || nsysOpNs == 0 {
			continue
		}
		opDur := op.KernelDurationNs
		if opDur == 0 {
			opDur = op.TotalDurationNs
		}
		opDiff := math.Abs(float64(opDur)-float64(nsysOpNs)) / float64(nsysOpNs)
		if opDiff > comp.MaxOpRelDiff {
			comp.MaxOpRelDiff = opDiff
		}
		comp.Ops = append(comp.Ops, NsysOpComparison{
			Op:          op.Op,
			StepTotalNs: opDur,
			NsysTotalNs: nsysOpNs,
			RelDiff:     opDiff,
		})
		if opDiff > maxRelDiff {
			mismatches = append(mismatches, fmt.Sprintf("op %q duration diff %.2f%% > %.2f%% (step=%d ns, nsys=%d ns)", op.Op, opDiff*100, maxRelDiff*100, opDur, nsysOpNs))
		}
	}

	slices.SortFunc(comp.Kernels, func(a, b NsysKernelComparison) int {
		if a.StepTotalNs != b.StepTotalNs {
			if a.StepTotalNs > b.StepTotalNs {
				return -1
			}
			return 1
		}
		return strings.Compare(a.Name, b.Name)
	})

	if comp.NsysTotalNs > 0 {
		comp.TotalRelDiff = math.Abs(float64(comp.StepTotalNs)-float64(comp.NsysTotalNs)) / float64(comp.NsysTotalNs)
	}
	if len(mismatches) > 0 {
		return comp, fmt.Errorf("%w: %s", ErrNsysOracleMismatch, strings.Join(mismatches, "; "))
	}
	return comp, nil
}
