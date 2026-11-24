package main

import (
	"bytes"
	"cmp"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"text/tabwriter"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

const (
	extractShapesUsage  = "usage: cudaprof extract-shapes [-top 10] [-batch-hist] [-window NAME|START:END [-name-windows a,b] [-window-file FILE]] [-process PID | -rank NAME] [-rank-pattern RE] [-o shapes.json] [-format json|table] capture.pprof"
	extractShapesSchema = "cudaprof-shapes/v1"
)

// ExtractShapesReport is the deterministic JSON output of "cudaprof extract-shapes".
type ExtractShapesReport struct {
	Schema           string                  `json:"schema"`
	Capture          string                  `json:"capture,omitempty"`
	Rank             string                  `json:"rank,omitempty"`
	Process          uint64                  `json:"process,omitempty"`
	Window           string                  `json:"window,omitempty"`
	WindowNanos      int64                   `json:"window_nanos,omitempty"`
	WindowCount      int                     `json:"window_count,omitempty"`
	TotalKernels     int                     `json:"total_kernels"`
	TotalShapes      int                     `json:"total_shapes"`
	TotalExclusiveNS int64                   `json:"total_exclusive_ns"`
	Shapes           []ExtractedShape        `json:"shapes"`
	BatchMHistogram  *advise.BatchMHistogram `json:"batch_m_histogram,omitempty"`
}

// ExtractedShape describes one distinct kernel launch shape aggregated across a capture,
// joined with CUDA Graph attribution, top host/Python caller, and ELF/SASS metadata.
//
// Only measured CUPTI launch geometry (grid, block, dynamic_smem) and ELF/CUPTI
// resource metadata (regs, static_smem_bytes, text_bytes, frame_bytes) are
// reported. Kernel-argument scalar dimensions (such as MoE M, E, N, K, top_k)
// are absent from CUPTI activity records and are never inferred or fabricated.
type ExtractedShape struct {
	Kernel          string  `json:"kernel"`
	Family          string  `json:"family"`
	Grid            [3]int  `json:"grid"`
	Block           [3]int  `json:"block"`
	DynamicSmem     uint32  `json:"dynamic_smem"`
	Launches        int     `json:"launches"`
	ExclusiveNS     int64   `json:"exclusive_ns"`
	MeanNS          int64   `json:"mean_ns"`
	SharePct        float64 `json:"share_pct"`
	GraphCaptured   bool    `json:"graph_captured"`
	PythonCaller    string  `json:"python_caller,omitempty"`
	HostCaller      string  `json:"host_caller,omitempty"`
	Regs            *int    `json:"regs,omitempty"`
	StaticSmemBytes *int    `json:"static_smem_bytes,omitempty"`
	TextBytes       *uint64 `json:"text_bytes,omitempty"`
	FrameBytes      *int    `json:"frame_bytes,omitempty"`
}

type extractShapesOptions struct {
	top          int
	batchHist    bool
	outPath      string
	format       string
	maxRecords   int64
	journalBytes int64
	limits       cudaprof.Limits
	window       windowFlags
	rank         rankSelector
}

// runExtractShapesCommand implements "cudaprof extract-shapes".
func runExtractShapesCommand(rawArgs []string, stdout io.Writer) error {
	args, limits, err := parseReadLimits(rawArgs)
	if err != nil {
		return fmt.Errorf("extract-shapes: %w", err)
	}
	opts := extractShapesOptions{
		top:    10,
		format: "json",
		limits: limits,
	}
	fs := flag.NewFlagSet("extract-shapes", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.IntVar(&opts.top, "top", 10, "maximum number of hot shapes to emit (0 for all)")
	fs.BoolVar(&opts.batchHist, "batch-hist", false, "include per-window per-step token count (batch M) histogram")
	fs.StringVar(&opts.outPath, "o", "", "write output to `file` instead of stdout")
	fs.StringVar(&opts.format, "format", "json", "output format: json or table")
	fs.Int64Var(&opts.maxRecords, "max-records", 0, "maximum journal records to decode (0 uses recorded bounds)")
	fs.Int64Var(&opts.journalBytes, "journal-bytes", 0, "maximum decompressed bytes per journal (0 uses recorded bounds)")
	opts.window.register(fs)
	opts.rank.register(fs)
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(stdout, extractShapesUsage)
			fs.SetOutput(stdout)
			fs.PrintDefaults()
			return nil
		}
		return fmt.Errorf("extract-shapes: %w\n%s", err, extractShapesUsage)
	}
	if fs.NArg() != 1 {
		return errors.New(extractShapesUsage)
	}
	if opts.top < 0 {
		return fmt.Errorf("extract-shapes: invalid -top %d", opts.top)
	}
	if opts.format != "json" && opts.format != "table" {
		return fmt.Errorf("extract-shapes: -format must be json or table, not %q", opts.format)
	}
	if opts.maxRecords < 0 || opts.journalBytes < 0 {
		return errors.New("extract-shapes: negative decode limit")
	}
	set := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
	opts.rank.noteSet(set, "")
	if err := opts.rank.validate(""); err != nil {
		return fmt.Errorf("extract-shapes: %w", err)
	}

	path, err := filepath.Abs(fs.Arg(0))
	if err != nil {
		return fmt.Errorf("extract-shapes: %w", err)
	}
	cap, err := readCapturePathLimits(path, opts.limits)
	if err != nil {
		return fmt.Errorf("extract-shapes: read capture %s: %w", path, err)
	}
	report, err := extractShapesFromCapture(cap, opts)
	if err != nil {
		return fmt.Errorf("extract-shapes: %w", err)
	}
	report.Capture = path

	var buf bytes.Buffer
	switch opts.format {
	case "json":
		enc := json.NewEncoder(&buf)
		enc.SetIndent("", "  ")
		if err := enc.Encode(report); err != nil {
			return fmt.Errorf("extract-shapes: encode json: %w", err)
		}
	case "table":
		if err := report.writeTable(&buf); err != nil {
			return fmt.Errorf("extract-shapes: write table: %w", err)
		}
	}

	if opts.outPath != "" {
		if err := os.WriteFile(opts.outPath, buf.Bytes(), 0o644); err != nil {
			return fmt.Errorf("extract-shapes: write %s: %w", opts.outPath, err)
		}
		return nil
	}
	_, err = stdout.Write(buf.Bytes())
	return err
}

type shapeKey struct {
	kernel      string
	family      string
	grid        [3]int
	block       [3]int
	dynamicSmem uint32
}

type shapeAccum struct {
	key          shapeKey
	launches     int
	exclusiveNS  int64
	graphCapture bool
	pyCallers    map[string]int
	hostCallers  map[string]int
	modules      map[uint32]bool
	actRegs      *int
	actStaticMem *int
}

type activityRef struct {
	journal  string
	sequence uint64
}

type elfKernelFacts struct {
	regs            *int
	staticSmemBytes *int
	textBytes       *uint64
	frameBytes      *int
}

func extractShapesFromCapture(cap *cudaprof.Capture, opts extractShapesOptions) (*ExtractShapesReport, error) {
	maxRecords, maxBytes := decodeLimits(cap, opts.maxRecords, opts.journalBytes)

	// Resolve -window against the full capture before rank filtering so
	// cross-process NVTX, profiler, or -window-file windows select the same
	// interval regardless of which rank pushed the markers.
	var (
		keep        func(start, end int64) bool
		windowLabel string
		windowNanos int64
		windowCount int
	)
	if opts.window.spec != "" || opts.window.names != "" || opts.window.file != "" {
		var err error
		keep, windowLabel, windowNanos, windowCount, err = resolveLaunchWindow(cap, opts.window, maxRecords, maxBytes)
		if err != nil {
			return nil, err
		}
	}

	var chosen selectedRank
	if opts.rank.active() {
		var err error
		cap, chosen, err = filterCaptureByRank(cap, opts.rank)
		if err != nil {
			return nil, err
		}
	}

	journals, err := requireJournals(cap)
	if err != nil {
		return nil, err
	}
	records, err := timeline.Decode(journals, maxRecords, maxBytes)
	if err != nil {
		return nil, err
	}

	rules, err := parseOpRules(strings.NewReader(defaultOpsText))
	if err != nil {
		return nil, fmt.Errorf("parse default op rules: %w", err)
	}

	// Optional Python/Go host stack join when stacks-*.jsonl is attached.
	stacksByRef := make(map[activityRef]*cudaprof.StackRecord)
	if haveLanguageStacks(cap) {
		traceRecs, _, _, err := decodeTraceJournals(journals, maxRecords, maxBytes, true)
		if err != nil {
			return nil, fmt.Errorf("decode stack correlations: %w", err)
		}
		if err := attachLanguageStacks(cap, traceRecs); err != nil {
			return nil, fmt.Errorf("attach language stacks: %w", err)
		}
		for i := range traceRecs {
			if traceRecs[i].stack != nil {
				stacksByRef[activityRef{journal: traceRecs[i].journal, sequence: traceRecs[i].sequence}] = traceRecs[i].stack
			}
		}
	}

	// Partition device time across all activities so exclusive_ns matches cudaprof kernels/compare.
	type indexedActivity struct {
		act timeline.Activity
		rec compareRecord
	}
	indexed := make([]indexedActivity, 0, len(records.Activities))
	for _, a := range records.Activities {
		if a.End <= a.Start {
			continue
		}
		if keep != nil && !keep(a.Start, a.End) {
			continue
		}
		class := 2
		switch a.Subtype {
		case "kernel":
			class = 0
		case "memcpy":
			class = 1
		case "memset":
			class = 2
		default:
			continue
		}
		indexed = append(indexed, indexedActivity{
			act: a,
			rec: compareRecord{start: a.Start, end: a.End, class: class},
		})
	}
	slices.SortFunc(indexed, func(a, b indexedActivity) int {
		if c := cmp.Compare(a.rec.start, b.rec.start); c != 0 {
			return c
		}
		if c := cmp.Compare(a.act.Journal, b.act.Journal); c != 0 {
			return c
		}
		if c := cmp.Compare(a.act.Sequence, b.act.Sequence); c != 0 {
			return c
		}
		return cmp.Compare(a.rec.end, b.rec.end)
	})
	compareRecs := make([]compareRecord, len(indexed))
	for i := range indexed {
		compareRecs[i] = indexed[i].rec
	}
	owned := partitionBusy(compareRecs)

	byKey := make(map[shapeKey]*shapeAccum)
	var totalKernels int
	var totalExclusiveNS int64
	for i, item := range indexed {
		a := item.act
		if a.Subtype != "kernel" {
			continue
		}
		totalKernels++
		excl := owned[i]
		totalExclusiveNS += excl

		family, _ := rules.kernelOp(opKey(a.Name, false))
		var dsmem uint32
		if a.SharedMemory != nil {
			dsmem = *a.SharedMemory
		}
		k := shapeKey{
			kernel:      a.Name,
			family:      family,
			grid:        a.Grid,
			block:       a.Block,
			dynamicSmem: dsmem,
		}
		acc := byKey[k]
		if acc == nil {
			acc = &shapeAccum{
				key:     k,
				modules: make(map[uint32]bool),
			}
			byKey[k] = acc
		}
		acc.launches++
		acc.exclusiveNS += excl
		if a.GraphID != 0 || a.GraphNodeID != 0 {
			acc.graphCapture = true
		}
		if a.Module != 0 {
			acc.modules[a.Module] = true
		}
		if acc.actRegs == nil && a.Registers != nil && *a.Registers > 0 {
			v := int(*a.Registers)
			acc.actRegs = &v
		}
		if acc.actStaticMem == nil && a.StaticSharedMemory != nil {
			v := int(*a.StaticSharedMemory)
			acc.actStaticMem = &v
		}
		if st := stacksByRef[activityRef{journal: a.Journal, sequence: a.Sequence}]; st != nil {
			if caller := formatTopCaller(st); caller != "" {
				if acc.hostCallers == nil {
					acc.hostCallers = make(map[string]int)
				}
				acc.hostCallers[caller]++
				if st.Language == "python" {
					if acc.pyCallers == nil {
						acc.pyCallers = make(map[string]int)
					}
					acc.pyCallers[caller]++
				}
			}
		}
	}

	elfIndex := indexCaptureCubinFacts(cap)

	shapes := make([]ExtractedShape, 0, len(byKey))
	for _, acc := range byKey {
		var meanNS int64
		if acc.launches > 0 {
			meanNS = acc.exclusiveNS / int64(acc.launches)
		}
		var sharePct float64
		if totalExclusiveNS > 0 {
			sharePct = math.Round(float64(acc.exclusiveNS)*1000000.0/float64(totalExclusiveNS)) / 10000.0
		}
		shape := ExtractedShape{
			Kernel:        acc.key.kernel,
			Family:        acc.key.family,
			Grid:          acc.key.grid,
			Block:         acc.key.block,
			DynamicSmem:   acc.key.dynamicSmem,
			Launches:      acc.launches,
			ExclusiveNS:   acc.exclusiveNS,
			MeanNS:        meanNS,
			SharePct:      sharePct,
			GraphCaptured: acc.graphCapture,
			PythonCaller:  topCaller(acc.pyCallers),
			HostCaller:    topCaller(acc.hostCallers),
		}
		if facts, ok := elfIndex.lookup(acc.key.kernel, acc.modules); ok {
			shape.Regs = facts.regs
			shape.StaticSmemBytes = facts.staticSmemBytes
			shape.TextBytes = facts.textBytes
			shape.FrameBytes = facts.frameBytes
		}
		if shape.Regs == nil && acc.actRegs != nil {
			shape.Regs = acc.actRegs
		}
		if shape.StaticSmemBytes == nil && acc.actStaticMem != nil {
			shape.StaticSmemBytes = acc.actStaticMem
		}
		shapes = append(shapes, shape)
	}

	slices.SortFunc(shapes, compareExtractedShapes)
	totalShapes := len(shapes)
	if opts.top > 0 && len(shapes) > opts.top {
		shapes = shapes[:opts.top]
	}

	report := &ExtractShapesReport{
		Schema:           extractShapesSchema,
		Rank:             chosen.Label,
		Process:          chosen.Process,
		Window:           windowLabel,
		WindowNanos:      windowNanos,
		WindowCount:      windowCount,
		TotalKernels:     totalKernels,
		TotalShapes:      totalShapes,
		TotalExclusiveNS: totalExclusiveNS,
		Shapes:           shapes,
	}
	if opts.batchHist {
		report.BatchMHistogram = advise.BuildBatchMHistogram(records, advise.BatchMOptions{
			Window: windowLabel,
			Keep:   keep,
		})
	}
	return report, nil
}

func compareExtractedShapes(a, b ExtractedShape) int {
	if c := cmp.Compare(b.ExclusiveNS, a.ExclusiveNS); c != 0 {
		return c
	}
	if c := cmp.Compare(b.Launches, a.Launches); c != 0 {
		return c
	}
	if c := cmp.Compare(a.Kernel, b.Kernel); c != 0 {
		return c
	}
	if c := cmp.Compare(a.Family, b.Family); c != 0 {
		return c
	}
	for i := 0; i < 3; i++ {
		if c := cmp.Compare(a.Grid[i], b.Grid[i]); c != 0 {
			return c
		}
	}
	for i := 0; i < 3; i++ {
		if c := cmp.Compare(a.Block[i], b.Block[i]); c != 0 {
			return c
		}
	}
	return cmp.Compare(a.DynamicSmem, b.DynamicSmem)
}

func formatTopCaller(st *cudaprof.StackRecord) string {
	if st == nil || len(st.Frames) == 0 {
		return ""
	}
	chosen := st.Frames[0]
	for _, f := range st.Frames {
		if f.File != "" {
			chosen = f
			break
		}
	}
	if chosen.File != "" {
		if chosen.Line > 0 {
			return fmt.Sprintf("%s:%d", chosen.File, chosen.Line)
		}
		return chosen.File
	}
	return chosen.Function
}

func topCaller(counts map[string]int) string {
	var best string
	bestCount := 0
	for caller, count := range counts {
		if count > bestCount || (count == bestCount && (best == "" || caller < best)) {
			best = caller
			bestCount = count
		}
	}
	return best
}

type captureCubinIndex struct {
	byModule map[uint32]map[string]elfKernelFacts
	byKernel map[string]elfKernelFacts
}

func indexCaptureCubinFacts(cap *cudaprof.Capture) *captureCubinIndex {
	idx := &captureCubinIndex{
		byModule: make(map[uint32]map[string]elfKernelFacts),
		byKernel: make(map[string]elfKernelFacts),
	}
	if cap == nil || len(cap.Files) == 0 {
		return idx
	}
	parsedByFile := make(map[string]map[string]elfKernelFacts)
	parseFile := func(file string) map[string]elfKernelFacts {
		if file == "" {
			return nil
		}
		if m, ok := parsedByFile[file]; ok {
			return m
		}
		data := cap.Files[file]
		if len(data) == 0 {
			parsedByFile[file] = nil
			return nil
		}
		m := parseCubinKernelFacts(data)
		parsedByFile[file] = m
		return m
	}

	mergeKernel := func(dst map[string]elfKernelFacts, src map[string]elfKernelFacts) {
		for name, facts := range src {
			if _, exists := dst[name]; !exists {
				dst[name] = facts
			}
		}
	}

	for _, mod := range cap.Modules {
		if mod.Code.CUBIN == "" {
			continue
		}
		facts := parseFile(mod.Code.CUBIN)
		if len(facts) == 0 {
			continue
		}
		if mod.DriverID != 0 {
			if idx.byModule[mod.DriverID] == nil {
				idx.byModule[mod.DriverID] = make(map[string]elfKernelFacts)
			}
			mergeKernel(idx.byModule[mod.DriverID], facts)
		}
		mergeKernel(idx.byKernel, facts)
	}
	if cap.Code.CUBIN != "" {
		if facts := parseFile(cap.Code.CUBIN); len(facts) > 0 {
			mergeKernel(idx.byKernel, facts)
		}
	}

	var extraFiles []string
	for name := range cap.Files {
		if strings.HasSuffix(name, ".cubin") {
			extraFiles = append(extraFiles, name)
		}
	}
	sort.Strings(extraFiles)
	for _, name := range extraFiles {
		if facts := parseFile(name); len(facts) > 0 {
			mergeKernel(idx.byKernel, facts)
		}
	}
	return idx
}

func (idx *captureCubinIndex) lookup(kernel string, modules map[uint32]bool) (elfKernelFacts, bool) {
	if idx == nil {
		return elfKernelFacts{}, false
	}
	if modID, ok := only(modules); ok && modID != 0 {
		if m := idx.byModule[modID]; m != nil {
			if facts, ok := m[kernel]; ok {
				return facts, true
			}
		}
	}
	facts, ok := idx.byKernel[kernel]
	return facts, ok
}

func parseCubinKernelFacts(data []byte) map[string]elfKernelFacts {
	if !bytes.HasPrefix(data, []byte("\x7fELF")) {
		clean := strings.Join(strings.Fields(string(data)), "")
		decoded, err := hex.DecodeString(clean)
		if err != nil || !bytes.HasPrefix(decoded, []byte("\x7fELF")) {
			return nil
		}
		data = decoded
	}
	ef, err := elfinspect.OpenCubin(bytes.NewReader(data))
	if err != nil {
		return nil
	}
	defer ef.Close()

	textSizes := make(map[string]uint64)
	for _, sec := range ef.Sections {
		if name, ok := strings.CutPrefix(sec.Name, ".text."); ok && name != "" {
			textSizes[name] = sec.Size
		}
	}
	kernels, err := elfinspect.Kernels(ef)
	if err != nil {
		// Fall back to text section sizes if .nv.info is malformed.
		if len(textSizes) == 0 {
			return nil
		}
		out := make(map[string]elfKernelFacts, len(textSizes))
		for name, sz := range textSizes {
			v := sz
			out[name] = elfKernelFacts{textBytes: &v}
		}
		return out
	}

	out := make(map[string]elfKernelFacts, len(kernels))
	for _, k := range kernels {
		var f elfKernelFacts
		if k.Registers > 0 {
			v := k.Registers
			f.regs = &v
		}
		smem := k.SharedBytes
		f.staticSmemBytes = &smem
		if sz, ok := textSizes[k.Name]; ok {
			v := sz
			f.textBytes = &v
		}
		if k.FrameBytes >= 0 {
			v := k.FrameBytes
			f.frameBytes = &v
		}
		out[k.Name] = f
	}
	return out
}

func (r *ExtractShapesReport) writeTable(w io.Writer) error {
	if r.BatchMHistogram != nil {
		if r.BatchMHistogram.KnownSteps == 0 {
			if r.BatchMHistogram.Window != "" {
				fmt.Fprintf(w, "Batch M Histogram [window: %s]: 0 steps with token-count metadata (unknown_steps=%d)\n",
					r.BatchMHistogram.Window, r.BatchMHistogram.UnknownSteps)
			} else {
				fmt.Fprintf(w, "Batch M Histogram: 0 steps with token-count metadata (unknown_steps=%d)\n",
					r.BatchMHistogram.UnknownSteps)
			}
		}
		if err := r.BatchMHistogram.WriteTable(w); err != nil {
			return err
		}
		if _, err := fmt.Fprintln(w); err != nil {
			return err
		}
	}
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "KERNEL\tFAMILY\tGRID\tBLOCK\tDSMEM\tLAUNCHES\tEXCL_NS\tMEAN_NS\tSHARE%\tGRAPH\tREGS\tSSMEM\tTEXT\tFRAME\tCALLER")
	for _, s := range r.Shapes {
		graph := "no"
		if s.GraphCaptured {
			graph = "yes"
		}
		caller := s.PythonCaller
		if caller == "" {
			caller = s.HostCaller
		}
		if caller == "" {
			caller = "-"
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%d\t%d\t%d\t%d\t%.2f%%\t%s\t%s\t%s\t%s\t%s\t%s\n",
			s.Kernel,
			s.Family,
			formatDim3(s.Grid),
			formatDim3(s.Block),
			s.DynamicSmem,
			s.Launches,
			s.ExclusiveNS,
			s.MeanNS,
			s.SharePct,
			graph,
			formatOptInt(s.Regs),
			formatOptInt(s.StaticSmemBytes),
			formatOptUint64(s.TextBytes),
			formatOptInt(s.FrameBytes),
			caller,
		)
	}
	return tw.Flush()
}

func formatDim3(d [3]int) string {
	return fmt.Sprintf("%dx%dx%d", d[0], d[1], d[2])
}

func formatOptInt(v *int) string {
	if v == nil {
		return "-"
	}
	return strconv.Itoa(*v)
}

func formatOptUint64(v *uint64) string {
	if v == nil {
		return "-"
	}
	return strconv.FormatUint(*v, 10)
}
