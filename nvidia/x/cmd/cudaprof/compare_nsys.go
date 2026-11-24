package main

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

const compareNsysUsage = "usage: cudaprof compare-nsys [-window NAME|START:END [-name-windows a,b] [-window-file FILE]] [-rank-pattern RE] [-max-records=N] [-journal-bytes=N] [--capture-file-bytes=N] [--capture-total-bytes=N] [-json] capture.pprof report.sqlite"

// nsysQueryFunc executes a read-only SQLite query against dbPath and returns
// JSON-encoded rows (matching "sqlite3 -readonly -batch -init /dev/null -json").
type nsysQueryFunc func(ctx context.Context, dbPath, sql string) ([]byte, error)

type sqliteLookPathFunc func(file string) (string, error)

// CompareNsysReport is the output of "cudaprof compare-nsys".
type CompareNsysReport struct {
	Capture           string                   `json:"capture"`
	NsysSQLite        string                   `json:"nsys_sqlite"`
	Window            string                   `json:"window,omitempty"`
	WindowNanos       int64                    `json:"window_nanos,omitempty"`
	WindowCount       int                      `json:"window_count,omitempty"`
	NsysWindowApplied bool                     `json:"nsys_window_applied,omitempty"`
	NsysWindowNote    string                   `json:"nsys_window_note,omitempty"`
	NsysDevices       []NsysDeviceInfo         `json:"nsys_devices,omitempty"`
	Ranks             []CompareNsysRankRow     `json:"ranks"`
	Straggler         CompareNsysStragglerDiff `json:"straggler"`
}

// NsysDeviceInfo describes a CUDA device reported by TARGET_INFO_CUDA_DEVICE.
type NsysDeviceInfo struct {
	DeviceID int    `json:"device_id"`
	Name     string `json:"name,omitempty"`
	UUID     string `json:"uuid,omitempty"`
}

// CompareNsysMetrics holds per-rank cross-check metrics from one profiler side.
type CompareNsysMetrics struct {
	Rank              string   `json:"rank,omitempty"`
	Process           uint64   `json:"process,omitempty"`
	Devices           []uint32 `json:"devices,omitempty"`
	Command           string   `json:"command,omitempty"`
	GraphReplays      int      `json:"graph_replays"`
	GraphedKernels    int      `json:"graphed_kernels"`
	EagerKernels      int      `json:"eager_kernels"`
	GPUBusyUnionMS    float64  `json:"gpu_busy_union_ms"`
	GPUBusySumMS      float64  `json:"gpu_busy_sum_ms"`
	AllReduceCount    int      `json:"all_reduce_count"`
	AllReduceTotalMS  float64  `json:"all_reduce_total_ms"`
	LastArrivingCount int      `json:"last_arriving_count"`
	BarrierCount      int      `json:"barrier_count"`
}

// CompareNsysMetricDelta holds percentage deltas of cudaprof relative to nsys:
// (cudaprof - nsys) / nsys * 100. Nil means nsys was zero and cudaprof was nonzero.
type CompareNsysMetricDelta struct {
	GraphReplaysPct     *float64 `json:"graph_replays_pct,omitempty"`
	GraphedKernelsPct   *float64 `json:"graphed_kernels_pct,omitempty"`
	EagerKernelsPct     *float64 `json:"eager_kernels_pct,omitempty"`
	GPUBusyUnionMSPct   *float64 `json:"gpu_busy_union_ms_pct,omitempty"`
	GPUBusySumMSPct     *float64 `json:"gpu_busy_sum_ms_pct,omitempty"`
	AllReduceCountPct   *float64 `json:"all_reduce_count_pct,omitempty"`
	AllReduceTotalMSPct *float64 `json:"all_reduce_total_ms_pct,omitempty"`
}

// CompareNsysRankRow pairs one rank's cudaprof and nsys metrics with deltas.
type CompareNsysRankRow struct {
	Rank     string                 `json:"rank"`
	Matched  bool                   `json:"matched"`
	Cudaprof *CompareNsysMetrics    `json:"cudaprof,omitempty"`
	Nsys     *CompareNsysMetrics    `json:"nsys,omitempty"`
	Delta    CompareNsysMetricDelta `json:"delta"`
}

// CompareNsysStragglerSide summarizes the dominant last-arriving rank at
// cross-rank all-reduce barriers on one profiler side.
type CompareNsysStragglerSide struct {
	Rank       string  `json:"rank,omitempty"`
	Count      int     `json:"count"`
	Barriers   int     `json:"barriers"`
	SharePct   float64 `json:"share_pct"`
	MeanSkewMS float64 `json:"mean_skew_ms,omitempty"`
}

// CompareNsysStragglerDiff compares dominant straggler identity across profilers.
type CompareNsysStragglerDiff struct {
	Cudaprof CompareNsysStragglerSide `json:"cudaprof"`
	Nsys     CompareNsysStragglerSide `json:"nsys"`
	Agree    bool                     `json:"agree"`
}

func runCompareNsysCommand(rawArgs []string, stdout io.Writer) error {
	return runCompareNsysCommandWithQuery(context.Background(), rawArgs, stdout, nil)
}

func runCompareNsysCommandWithQuery(ctx context.Context, rawArgs []string, stdout io.Writer, queryFn nsysQueryFunc) error {
	args, limits, err := parseReadLimits(rawArgs)
	if err != nil {
		return fmt.Errorf("compare-nsys: %w", err)
	}
	var (
		wf              windowFlags
		rankPatternSpec string
		jsonOut         bool
		maxRecords      int64
		journalBytes    int64
	)
	fs := flag.NewFlagSet("compare-nsys", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	wf.register(fs)
	fs.StringVar(&rankPatternSpec, "rank-pattern", "", "regexp naming each worker rank from its command line (first submatch or whole match)")
	fs.BoolVar(&jsonOut, "json", false, "write the report as JSON")
	fs.Int64Var(&maxRecords, "max-records", 0, fmt.Sprintf("maximum journal records to decode (default: the larger of %d and what the capture records)", controllerMaxJournalRecords))
	fs.Int64Var(&journalBytes, "journal-bytes", 0, fmt.Sprintf("maximum decompressed bytes per journal (default: the larger of %d and what the capture records)", cudaprof.MaxCaptureInputBytes))

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(stdout, compareNsysUsage)
			fs.SetOutput(stdout)
			fs.PrintDefaults()
			return nil
		}
		return fmt.Errorf("compare-nsys: %w\n%s", err, compareNsysUsage)
	}
	if fs.NArg() != 2 {
		return errors.New(compareNsysUsage)
	}

	var rankPattern *regexp.Regexp
	if rankPatternSpec != "" {
		re, err := regexp.Compile(rankPatternSpec)
		if err != nil {
			return fmt.Errorf("compare-nsys: -rank-pattern: %w", err)
		}
		rankPattern = re
	}

	capPath, err := filepath.Abs(fs.Arg(0))
	if err != nil {
		return err
	}
	sqlitePath, err := filepath.Abs(fs.Arg(1))
	if err != nil {
		return err
	}

	if queryFn == nil {
		queryFn, err = resolveSQLiteQuery(ctx, exec.LookPath)
		if err != nil {
			return fmt.Errorf("compare-nsys: %w", err)
		}
	}

	cap, err := readCapturePathLimits(capPath, limits)
	if err != nil {
		return fmt.Errorf("compare-nsys: read capture: %w", err)
	}
	decMaxRecords, decJournalBytes := decodeLimits(cap, maxRecords, journalBytes)

	var (
		keep        func(start, end int64) bool
		windowLabel string
		windowNanos int64
		windowCount int
		nsysRange   *[2]int64
	)
	if wf.spec != "" || wf.names != "" || wf.file != "" {
		if wf.spec != "" {
			if s, e, isRange, rerr := parseStartEndWindow(wf.spec); isRange {
				if rerr != nil {
					return fmt.Errorf("compare-nsys: %w", rerr)
				}
				nsysRange = &[2]int64{s, e}
			}
		}
		keep, windowLabel, windowNanos, windowCount, err = resolveLaunchWindow(cap, wf, decMaxRecords, decJournalBytes)
		if err != nil {
			return fmt.Errorf("compare-nsys: %w", err)
		}
	}

	cpRanks, cpStraggler, err := extractCudaprofCompareMetrics(cap, rankPattern, keep, windowNanos, decMaxRecords, decJournalBytes)
	if err != nil {
		return fmt.Errorf("compare-nsys: cudaprof: %w", err)
	}

	nsysRes, err := extractNsysCompareMetrics(ctx, queryFn, sqlitePath, rankPattern, windowLabel, nsysRange)
	if err != nil {
		return fmt.Errorf("compare-nsys: nsys: %w", err)
	}

	rows := matchCompareNsysRanks(cpRanks, nsysRes.ranks)
	stragglerDiff := CompareNsysStragglerDiff{
		Cudaprof: cpStraggler,
		Nsys:     nsysRes.straggler,
		Agree:    stragglerRanksAgree(cpStraggler, nsysRes.straggler, rows),
	}

	report := CompareNsysReport{
		Capture:           fs.Arg(0),
		NsysSQLite:        fs.Arg(1),
		Window:            windowLabel,
		WindowNanos:       windowNanos,
		WindowCount:       windowCount,
		NsysWindowApplied: nsysRes.windowApplied,
		NsysWindowNote:    nsysRes.windowNote,
		NsysDevices:       nsysRes.devices,
		Ranks:             rows,
		Straggler:         stragglerDiff,
	}

	if jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(report)
	}
	return writeCompareNsysReport(stdout, report)
}

const python3SQLiteQueryScript = `import json, os, pathlib, sqlite3, sys
uri = pathlib.Path(os.path.abspath(sys.argv[1])).as_uri() + "?mode=ro"
conn = sqlite3.connect(uri, uri=True)
try:
    conn.text_factory = lambda b: b.decode("utf-8", "replace")
    cur = conn.execute(sys.argv[2])
    cols = [d[0] for d in cur.description] if cur.description else []
    rows = [dict(zip(cols, row)) for row in cur.fetchall()]
    json.dump(rows, sys.stdout, default=lambda v: v.decode("utf-8", "replace") if isinstance(v, (bytes, bytearray)) else str(v))
finally:
    conn.close()
`

func resolveSQLiteQuery(ctx context.Context, lookPath sqliteLookPathFunc) (nsysQueryFunc, error) {
	if lookPath == nil {
		lookPath = exec.LookPath
	}
	tool, sqliteErr := lookPath("sqlite3")
	if sqliteErr == nil {
		return sqlite3CLIQuery(tool), nil
	}
	pyTool, pyErr := lookPath("python3")
	if pyErr != nil {
		return nil, fmt.Errorf("neither sqlite3 CLI nor python3 is available in PATH (sqlite3: %v; python3: %v): install sqlite3 or python3 with stdlib sqlite3 support", sqliteErr, pyErr)
	}
	probe := exec.CommandContext(ctx, pyTool, "-I", "-c", "import json, pathlib, sqlite3")
	probe.WaitDelay = 500 * time.Millisecond
	if out, err := probe.CombinedOutput(); err != nil {
		detail := strings.TrimSpace(string(out))
		if detail != "" {
			return nil, fmt.Errorf("sqlite3 CLI not found (%v) and python3 (%s) lacks a working sqlite3 module (%s): install sqlite3 or python3 with stdlib sqlite3 support", sqliteErr, pyTool, detail)
		}
		return nil, fmt.Errorf("sqlite3 CLI not found (%v) and python3 (%s) sqlite3 check failed (%w): install sqlite3 or python3 with stdlib sqlite3 support", sqliteErr, pyTool, err)
	}
	return python3SQLiteQuery(pyTool), nil
}

func defaultSQLiteQuery(ctx context.Context, dbPath, sql string) ([]byte, error) {
	fn, err := resolveSQLiteQuery(ctx, exec.LookPath)
	if err != nil {
		return nil, err
	}
	return fn(ctx, dbPath, sql)
}

func sqlite3CLIQuery(tool string) nsysQueryFunc {
	return func(ctx context.Context, dbPath, sql string) ([]byte, error) {
		cmd := exec.CommandContext(ctx, tool, "-readonly", "-batch", "-init", "/dev/null", "-json", dbPath, sql)
		cmd.WaitDelay = 500 * time.Millisecond
		out, err := cmd.Output()
		if err != nil {
			var ee *exec.ExitError
			if errors.As(err, &ee) && len(ee.Stderr) > 0 {
				return nil, fmt.Errorf("sqlite3 query failed: %s", strings.TrimSpace(string(ee.Stderr)))
			}
			return nil, fmt.Errorf("sqlite3 query failed: %w", err)
		}
		return out, nil
	}
}

func python3SQLiteQuery(pyTool string) nsysQueryFunc {
	return func(ctx context.Context, dbPath, sql string) ([]byte, error) {
		cmd := exec.CommandContext(ctx, pyTool, "-I", "-c", python3SQLiteQueryScript, dbPath, sql)
		cmd.WaitDelay = 500 * time.Millisecond
		out, err := cmd.Output()
		if err != nil {
			var ee *exec.ExitError
			if errors.As(err, &ee) && len(ee.Stderr) > 0 {
				return nil, fmt.Errorf("python3 sqlite3 query failed: %s", strings.TrimSpace(string(ee.Stderr)))
			}
			return nil, fmt.Errorf("python3 sqlite3 query failed: %w", err)
		}
		return out, nil
	}
}

// isAllReduceKernel reports whether a CUDA kernel name represents an all-reduce
// collective kernel (NCCL, custom NVLink/NVLS/multimem, SGLang/vLLM allreduce).
func isAllReduceKernel(name string) bool {
	low := strings.ToLower(name)
	if strings.Contains(low, "allreduce") ||
		strings.Contains(low, "all_reduce") ||
		strings.Contains(low, "cross_device_reduce") ||
		strings.Contains(low, "custom_all_reduce") {
		return true
	}
	if strings.Contains(low, "nccl") && strings.Contains(low, "reduce") &&
		!strings.Contains(low, "reducescatter") && !strings.Contains(low, "reduce_scatter") {
		return true
	}
	return false
}

type compareAllReduceArrival struct {
	rank  string
	start int64
	end   int64
}

func computeDominantStraggler(arrivals []compareAllReduceArrival) (CompareNsysStragglerSide, map[string]int, int) {
	if len(arrivals) < 2 {
		return CompareNsysStragglerSide{}, nil, 0
	}
	distinct := make(map[string]bool)
	for _, a := range arrivals {
		distinct[a.rank] = true
	}
	if len(distinct) < 2 {
		return CompareNsysStragglerSide{}, nil, 0
	}

	sorted := make([]compareAllReduceArrival, len(arrivals))
	copy(sorted, arrivals)
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].start != sorted[j].start {
			return sorted[i].start < sorted[j].start
		}
		if sorted[i].rank != sorted[j].rank {
			return sorted[i].rank < sorted[j].rank
		}
		return sorted[i].end < sorted[j].end
	})

	type barrier struct {
		minStart int64
		maxStart int64
		maxEnd   int64
		byRank   map[string]compareAllReduceArrival
	}
	var barriers []*barrier
	for _, a := range sorted {
		var target *barrier
		for bi := len(barriers) - 1; bi >= 0; bi-- {
			b := barriers[bi]
			if _, ok := b.byRank[a.rank]; ok {
				continue
			}
			if a.start <= b.maxEnd+skewBarrierWindowNanos {
				target = b
				break
			}
			if a.start-b.maxEnd > skewNVTXWindowNanos {
				break
			}
		}
		if target == nil {
			barriers = append(barriers, &barrier{
				minStart: a.start,
				maxStart: a.start,
				maxEnd:   a.end,
				byRank:   map[string]compareAllReduceArrival{a.rank: a},
			})
			continue
		}
		target.byRank[a.rank] = a
		if a.start < target.minStart {
			target.minStart = a.start
		}
		if a.start > target.maxStart {
			target.maxStart = a.start
		}
		if a.end > target.maxEnd {
			target.maxEnd = a.end
		}
	}

	lastCounts := make(map[string]int)
	var totalBarriers int
	var totalSkewNS int64
	for _, b := range barriers {
		if len(b.byRank) < 2 {
			continue
		}
		totalBarriers++
		stragglerRank := ""
		var maxStart int64
		for r, arr := range b.byRank {
			if stragglerRank == "" || arr.start > maxStart || (arr.start == maxStart && r < stragglerRank) {
				stragglerRank = r
				maxStart = arr.start
			}
		}
		lastCounts[stragglerRank]++
		totalSkewNS += maxStart - b.minStart
	}
	if totalBarriers == 0 {
		return CompareNsysStragglerSide{}, lastCounts, 0
	}

	bestRank := ""
	bestCount := -1
	for r, c := range lastCounts {
		if c > bestCount || (c == bestCount && r < bestRank) {
			bestRank = r
			bestCount = c
		}
	}
	side := CompareNsysStragglerSide{
		Rank:       bestRank,
		Count:      bestCount,
		Barriers:   totalBarriers,
		SharePct:   float64(bestCount) * 100 / float64(totalBarriers),
		MeanSkewMS: float64(totalSkewNS) / float64(totalBarriers) / 1e6,
	}
	return side, lastCounts, totalBarriers
}

// ---------------------------------------------------------------------------
// cudaprof side extraction

func extractCudaprofCompareMetrics(
	cap *cudaprof.Capture,
	rankPattern *regexp.Regexp,
	keep func(start, end int64) bool,
	windowNanos int64,
	maxRecords, journalBytes int64,
) ([]CompareNsysMetrics, CompareNsysStragglerSide, error) {
	launchOpts := timeline.LaunchOptions{
		Keep:         keep,
		WindowNanos:  windowNanos,
		Top:          0,
		MaxRecords:   maxRecords,
		JournalBytes: journalBytes,
	}

	procs, err := timeline.SplitProcesses(cap)
	if err != nil {
		// Fall back to single-rank capture when journals cannot be split by process.
		journals, jerr := timeline.Journals(cap)
		if jerr != nil {
			return nil, CompareNsysStragglerSide{}, jerr
		}
		records, derr := timeline.Decode(journals, maxRecords, journalBytes)
		if derr != nil {
			return nil, CompareNsysStragglerSide{}, decodeRemedy(cap, derr, maxRecords, journalBytes)
		}
		m, arrivals := computeCudaprofRankMetrics("rank0", 0, nil, "", records, launchOpts)
		straggler, lastCounts, totalBarriers := computeDominantStraggler(arrivals)
		m.LastArrivingCount = lastCounts[m.Rank]
		m.BarrierCount = totalBarriers
		return []CompareNsysMetrics{m}, straggler, nil
	}
	if len(procs) == 0 {
		return nil, CompareNsysStragglerSide{}, errors.New("capture has no process generation with device activity")
	}

	commands := captureGenerationCommands(cap)
	names, err := nameProcessRanks(procs, commands, rankPattern)
	if err != nil {
		return nil, CompareNsysStragglerSide{}, err
	}

	out := make([]CompareNsysMetrics, 0, len(procs))
	var allArrivals []compareAllReduceArrival
	for i, p := range procs {
		journals, err := timeline.Journals(p.Capture)
		if err != nil {
			return nil, CompareNsysStragglerSide{}, err
		}
		records, err := timeline.Decode(journals, maxRecords, journalBytes)
		if err != nil {
			return nil, CompareNsysStragglerSide{}, decodeRemedy(p.Capture, err, maxRecords, journalBytes)
		}
		cmd := commands[[2]uint64{p.Process, p.Generation}]
		m, arrivals := computeCudaprofRankMetrics(names[i], p.Process, p.Devices, cmd, records, launchOpts)
		out = append(out, m)
		allArrivals = append(allArrivals, arrivals...)
	}

	straggler, lastCounts, totalBarriers := computeDominantStraggler(allArrivals)
	for i := range out {
		out[i].LastArrivingCount = lastCounts[out[i].Rank]
		out[i].BarrierCount = totalBarriers
	}
	return out, straggler, nil
}

func computeCudaprofRankMetrics(
	rank string,
	process uint64,
	devices []uint32,
	command string,
	records timeline.Records,
	opts timeline.LaunchOptions,
) (CompareNsysMetrics, []compareAllReduceArrival) {
	lb := timeline.AnalyzeLaunches(records, opts)

	var intervals []timeline.Interval
	var busySumNS int64
	var allReduceCount int
	var allReduceTotalNS int64
	var arrivals []compareAllReduceArrival

	for _, a := range records.Activities {
		if a.End <= a.Start || a.Start < 0 {
			continue
		}
		if a.Subtype != "" && !strings.EqualFold(a.Subtype, "kernel") {
			continue
		}
		if opts.Keep != nil && !opts.Keep(a.Start, a.End) {
			continue
		}
		dur := a.End - a.Start
		busySumNS += dur
		intervals = append(intervals, timeline.Interval{Start: uint64(a.Start), End: uint64(a.End)})
		if isAllReduceKernel(a.Name) {
			allReduceCount++
			allReduceTotalNS += dur
			arrivals = append(arrivals, compareAllReduceArrival{
				rank:  rank,
				start: a.Start,
				end:   a.End,
			})
		}
	}

	busyUnionNS := timeline.Union(intervals)
	return CompareNsysMetrics{
		Rank:             rank,
		Process:          process,
		Devices:          devices,
		Command:          command,
		GraphReplays:     lb.GraphReplays,
		GraphedKernels:   lb.GraphKernels.Count,
		EagerKernels:     lb.EagerKernels.Count,
		GPUBusyUnionMS:   float64(busyUnionNS) / 1e6,
		GPUBusySumMS:     float64(busySumNS) / 1e6,
		AllReduceCount:   allReduceCount,
		AllReduceTotalMS: float64(allReduceTotalNS) / 1e6,
	}, arrivals
}

// ---------------------------------------------------------------------------
// nsys SQLite extraction

type nsysExtractResult struct {
	devices       []NsysDeviceInfo
	ranks         []CompareNsysMetrics
	straggler     CompareNsysStragglerSide
	windowApplied bool
	windowNote    string
}

func decodeSQLiteJSON[T any](raw []byte) ([]T, error) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" {
		return nil, nil
	}
	var out []T
	if err := json.Unmarshal([]byte(trimmed), &out); err != nil {
		return nil, err
	}
	return out, nil
}

func nsysListTables(ctx context.Context, queryFn nsysQueryFunc, dbPath string) (map[string]string, error) {
	raw, err := queryFn(ctx, dbPath, `SELECT name FROM sqlite_master WHERE type='table';`)
	if err != nil {
		return nil, err
	}
	rows, err := decodeSQLiteJSON[struct {
		Name string `json:"name"`
	}](raw)
	if err != nil {
		return nil, fmt.Errorf("decode sqlite_master: %w", err)
	}
	tables := make(map[string]string, len(rows))
	for _, r := range rows {
		tables[strings.ToLower(r.Name)] = r.Name
	}
	return tables, nil
}

func nsysTableColumns(ctx context.Context, queryFn nsysQueryFunc, dbPath, table string) (map[string]string, error) {
	raw, err := queryFn(ctx, dbPath, fmt.Sprintf(`PRAGMA table_info("%s");`, table))
	if err != nil {
		return nil, err
	}
	rows, err := decodeSQLiteJSON[struct {
		Name string `json:"name"`
	}](raw)
	if err != nil {
		return nil, fmt.Errorf("decode table_info(%s): %w", table, err)
	}
	cols := make(map[string]string, len(rows))
	for _, r := range rows {
		cols[strings.ToLower(r.Name)] = r.Name
	}
	return cols, nil
}

// nsysOSPID extracts the OS PID from an nsys globalPid or globalTid value.
// Standard nsys encodes globalTid = (serial<<48) | (pid<<24) | tid and
// globalPid = (serial<<48) | (pid<<24). Synthetic or older exports that store a
// raw PID (< 1<<24) are returned directly.
func nsysOSPID(globalID int64) uint64 {
	if globalID <= 0 {
		return 0
	}
	u := uint64(globalID)
	if u >= (1 << 24) {
		pid := (u >> 24) & 0xffffff
		if pid != 0 {
			return pid
		}
	}
	return u
}

func nsysFlexibleString(raw json.RawMessage, stringIDs map[int64]string) string {
	s := strings.TrimSpace(string(raw))
	if s == "" || s == "null" {
		return ""
	}
	var str string
	if err := json.Unmarshal(raw, &str); err == nil {
		return str
	}
	var id int64
	if err := json.Unmarshal(raw, &id); err == nil {
		return stringIDs[id]
	}
	return ""
}

func extractNsysCompareMetrics(
	ctx context.Context,
	queryFn nsysQueryFunc,
	dbPath string,
	rankPattern *regexp.Regexp,
	windowLabel string,
	explicitRange *[2]int64,
) (nsysExtractResult, error) {
	tables, err := nsysListTables(ctx, queryFn, dbPath)
	if err != nil {
		return nsysExtractResult{}, err
	}
	kernelTable, ok := tables["cupti_activity_kind_kernel"]
	if !ok {
		return nsysExtractResult{}, errors.New("missing CUPTI_ACTIVITY_KIND_KERNEL table")
	}

	// 1. Load StringIds if present.
	stringIDs := make(map[int64]string)
	if strTable, ok := tables["stringids"]; ok {
		raw, err := queryFn(ctx, dbPath, fmt.Sprintf(`SELECT id, value FROM "%s";`, strTable))
		if err != nil {
			return nsysExtractResult{}, fmt.Errorf("read %s: %w", strTable, err)
		}
		rows, err := decodeSQLiteJSON[struct {
			ID    int64  `json:"id"`
			Value string `json:"value"`
		}](raw)
		if err != nil {
			return nsysExtractResult{}, fmt.Errorf("decode %s: %w", strTable, err)
		}
		for _, r := range rows {
			stringIDs[r.ID] = r.Value
		}
	}

	// 2. Load TARGET_INFO_CUDA_DEVICE if present.
	var devices []NsysDeviceInfo
	if devTable, ok := tables["target_info_cuda_device"]; ok {
		cols, err := nsysTableColumns(ctx, queryFn, dbPath, devTable)
		if err != nil {
			return nsysExtractResult{}, err
		}
		idCol := firstColumn(cols, "id", "deviceid", "cudadeviceid")
		nameCol := firstColumn(cols, "name", "devicename")
		uuidCol := firstColumn(cols, "uuid", "gpuuuid")
		if idCol != "" {
			selCols := []string{fmt.Sprintf(`"%s" AS device_id`, idCol)}
			if nameCol != "" {
				selCols = append(selCols, fmt.Sprintf(`"%s" AS name`, nameCol))
			}
			if uuidCol != "" {
				selCols = append(selCols, fmt.Sprintf(`"%s" AS uuid`, uuidCol))
			}
			raw, err := queryFn(ctx, dbPath, fmt.Sprintf(`SELECT %s FROM "%s";`, strings.Join(selCols, ", "), devTable))
			if err != nil {
				return nsysExtractResult{}, fmt.Errorf("read %s: %w", devTable, err)
			}
			rows, err := decodeSQLiteJSON[struct {
				DeviceID int             `json:"device_id"`
				Name     json.RawMessage `json:"name"`
				UUID     json.RawMessage `json:"uuid"`
			}](raw)
			if err != nil {
				return nsysExtractResult{}, fmt.Errorf("decode %s: %w", devTable, err)
			}
			for _, r := range rows {
				devices = append(devices, NsysDeviceInfo{
					DeviceID: r.DeviceID,
					Name:     nsysFlexibleString(r.Name, stringIDs),
					UUID:     nsysFlexibleString(r.UUID, stringIDs),
				})
			}
			slices.SortFunc(devices, func(a, b NsysDeviceInfo) int {
				return cmp.Compare(a.DeviceID, b.DeviceID)
			})
		}
	}

	// 3. Load PROCESSES (or TARGET_INFO_PROCESS) if present.
	procCommand := make(map[uint64]string)
	for _, candidate := range []string{"processes", "target_info_process"} {
		procTable, ok := tables[candidate]
		if !ok {
			continue
		}
		cols, err := nsysTableColumns(ctx, queryFn, dbPath, procTable)
		if err != nil {
			return nsysExtractResult{}, err
		}
		pidCol := firstColumn(cols, "pid", "globalpid")
		globalPidCol := firstColumn(cols, "globalpid")
		cmdCol := firstColumn(cols, "commandline", "command", "name")
		nameCol := firstColumn(cols, "name")
		if pidCol == "" {
			continue
		}
		selCols := []string{fmt.Sprintf(`"%s" AS pid`, pidCol)}
		if globalPidCol != "" && globalPidCol != pidCol {
			selCols = append(selCols, fmt.Sprintf(`"%s" AS global_pid`, globalPidCol))
		}
		if cmdCol != "" {
			selCols = append(selCols, fmt.Sprintf(`"%s" AS cmd`, cmdCol))
		}
		if nameCol != "" && nameCol != cmdCol {
			selCols = append(selCols, fmt.Sprintf(`"%s" AS name`, nameCol))
		}
		raw, err := queryFn(ctx, dbPath, fmt.Sprintf(`SELECT %s FROM "%s";`, strings.Join(selCols, ", "), procTable))
		if err != nil {
			return nsysExtractResult{}, fmt.Errorf("read %s: %w", procTable, err)
		}
		rows, err := decodeSQLiteJSON[struct {
			PID       *int64          `json:"pid"`
			GlobalPID *int64          `json:"global_pid"`
			Cmd       json.RawMessage `json:"cmd"`
			Name      json.RawMessage `json:"name"`
		}](raw)
		if err != nil {
			return nsysExtractResult{}, fmt.Errorf("decode %s: %w", procTable, err)
		}
		for _, r := range rows {
			cmd := strings.TrimSpace(nsysFlexibleString(r.Cmd, stringIDs))
			if cmd == "" {
				cmd = strings.TrimSpace(nsysFlexibleString(r.Name, stringIDs))
			}
			if cmd == "" {
				continue
			}
			if r.PID != nil && *r.PID > 0 {
				osPID := nsysOSPID(*r.PID)
				if procCommand[osPID] == "" {
					procCommand[osPID] = cmd
				}
			}
			if r.GlobalPID != nil && *r.GlobalPID > 0 {
				osPID := nsysOSPID(*r.GlobalPID)
				if procCommand[osPID] == "" {
					procCommand[osPID] = cmd
				}
			}
		}
		break
	}

	// 4. Resolve optional window on nsys side.
	var (
		nsysKeep      func(start, end int64) bool
		windowApplied bool
		windowNote    string
	)
	if explicitRange != nil {
		s, e := explicitRange[0], explicitRange[1]
		nsysKeep = func(start, end int64) bool { return start >= s && end <= e }
		windowApplied = true
	} else if windowLabel != "" {
		wins, err := loadNsysNVTXWindows(ctx, queryFn, dbPath, tables, stringIDs, windowLabel)
		if err != nil {
			return nsysExtractResult{}, err
		}
		if len(wins) > 0 {
			nsysKeep = func(start, end int64) bool {
				for _, w := range wins {
					if start >= w[0] && end <= w[1] {
						return true
					}
				}
				return false
			}
			windowApplied = true
		} else {
			windowNote = "full report (no matching NVTX window in nsys)"
		}
	}

	// 5. Load graph launches from CUPTI_ACTIVITY_KIND_RUNTIME and CUPTI_ACTIVITY_KIND_DRIVER.
	type procCorr struct {
		pid  uint64
		corr int64
	}
	graphLaunchCorrs := make(map[procCorr]bool)
	graphReplaysByPID := make(map[uint64]int)
	seenGraphLaunchCorr := make(map[procCorr]bool)

	for _, apiKey := range []string{"cupti_activity_kind_runtime", "cupti_activity_kind_driver"} {
		apiTable, ok := tables[apiKey]
		if !ok {
			continue
		}
		cols, err := nsysTableColumns(ctx, queryFn, dbPath, apiTable)
		if err != nil {
			return nsysExtractResult{}, err
		}
		startCol := firstColumn(cols, "start")
		endCol := firstColumn(cols, "end")
		nameIDCol := firstColumn(cols, "nameid")
		nameCol := firstColumn(cols, "name")
		pidCol := firstColumn(cols, "globaltid", "globalpid", "pid")
		corrCol := firstColumn(cols, "correlationid")
		if startCol == "" || endCol == "" || (nameIDCol == "" && nameCol == "") {
			continue
		}
		selCols := []string{
			fmt.Sprintf(`a."%s" AS start`, startCol),
			fmt.Sprintf(`a."%s" AS end`, endCol),
		}
		if pidCol != "" {
			selCols = append(selCols, fmt.Sprintf(`a."%s" AS global_pid`, pidCol))
		}
		if corrCol != "" {
			selCols = append(selCols, fmt.Sprintf(`a."%s" AS correlation_id`, corrCol))
		}
		var q string
		if nameIDCol != "" {
			if strTable, hasStr := tables["stringids"]; hasStr {
				selCols = append(selCols, `s.value AS api_name`)
				q = fmt.Sprintf(
					`SELECT %s FROM "%s" a JOIN "%s" s ON a."%s" = s.id WHERE s.value LIKE 'cuGraphLaunch%%' OR s.value LIKE 'cudaGraphLaunch%%';`,
					strings.Join(selCols, ", "), apiTable, strTable, nameIDCol,
				)
			} else {
				continue
			}
		} else {
			selCols = append(selCols, fmt.Sprintf(`a."%s" AS api_name`, nameCol))
			q = fmt.Sprintf(
				`SELECT %s FROM "%s" a WHERE a."%s" LIKE 'cuGraphLaunch%%' OR a."%s" LIKE 'cudaGraphLaunch%%';`,
				strings.Join(selCols, ", "), apiTable, nameCol, nameCol,
			)
		}
		raw, err := queryFn(ctx, dbPath, q)
		if err != nil {
			return nsysExtractResult{}, fmt.Errorf("read %s: %w", apiTable, err)
		}
		rows, err := decodeSQLiteJSON[struct {
			Start         int64  `json:"start"`
			End           int64  `json:"end"`
			GlobalPID     *int64 `json:"global_pid"`
			CorrelationID *int64 `json:"correlation_id"`
			APIName       string `json:"api_name"`
		}](raw)
		if err != nil {
			return nsysExtractResult{}, fmt.Errorf("decode %s: %w", apiTable, err)
		}
		for _, r := range rows {
			if r.End < r.Start {
				continue
			}
			var pid uint64
			if r.GlobalPID != nil {
				pid = nsysOSPID(*r.GlobalPID)
			}
			var corr int64
			if r.CorrelationID != nil {
				corr = *r.CorrelationID
			}
			if corr != 0 {
				graphLaunchCorrs[procCorr{pid, corr}] = true
			}
			if nsysKeep != nil && !nsysKeep(r.Start, r.End) {
				continue
			}
			if corr != 0 {
				if seenGraphLaunchCorr[procCorr{pid, corr}] {
					continue
				}
				seenGraphLaunchCorr[procCorr{pid, corr}] = true
			}
			graphReplaysByPID[pid]++
		}
	}

	// 6. Load CUPTI_ACTIVITY_KIND_KERNEL adapting to nsys 2025/2026 schema columns.
	kCols, err := nsysTableColumns(ctx, queryFn, dbPath, kernelTable)
	if err != nil {
		return nsysExtractResult{}, err
	}
	kStart := firstColumn(kCols, "start")
	kEnd := firstColumn(kCols, "end")
	kDev := firstColumn(kCols, "deviceid")
	if kStart == "" || kEnd == "" || kDev == "" {
		return nsysExtractResult{}, fmt.Errorf("%s missing required start/end/deviceId columns", kernelTable)
	}
	kGlobalPID := firstColumn(kCols, "globalpid", "globaltid", "pid")
	kCorr := firstColumn(kCols, "correlationid")
	kGraphID := firstColumn(kCols, "graphid")
	kGraphNodeID := firstColumn(kCols, "graphnodeid")
	kShortName := firstColumn(kCols, "shortname")
	kDemangled := firstColumn(kCols, "demangledname")

	selCols := []string{
		fmt.Sprintf(`"%s" AS start`, kStart),
		fmt.Sprintf(`"%s" AS end`, kEnd),
		fmt.Sprintf(`"%s" AS device_id`, kDev),
	}
	if kGlobalPID != "" {
		selCols = append(selCols, fmt.Sprintf(`"%s" AS global_pid`, kGlobalPID))
	}
	if kCorr != "" {
		selCols = append(selCols, fmt.Sprintf(`"%s" AS correlation_id`, kCorr))
	}
	if kGraphID != "" {
		selCols = append(selCols, fmt.Sprintf(`"%s" AS graph_id`, kGraphID))
	}
	if kGraphNodeID != "" {
		selCols = append(selCols, fmt.Sprintf(`"%s" AS graph_node_id`, kGraphNodeID))
	}
	if kShortName != "" {
		selCols = append(selCols, fmt.Sprintf(`"%s" AS short_name`, kShortName))
	}
	if kDemangled != "" {
		selCols = append(selCols, fmt.Sprintf(`"%s" AS demangled_name`, kDemangled))
	}

	rawKernels, err := queryFn(ctx, dbPath, fmt.Sprintf(`SELECT %s FROM "%s";`, strings.Join(selCols, ", "), kernelTable))
	if err != nil {
		return nsysExtractResult{}, fmt.Errorf("read %s: %w", kernelTable, err)
	}
	kRows, err := decodeSQLiteJSON[struct {
		Start         int64           `json:"start"`
		End           int64           `json:"end"`
		DeviceID      uint32          `json:"device_id"`
		GlobalPID     *int64          `json:"global_pid"`
		CorrelationID *int64          `json:"correlation_id"`
		GraphID       *int64          `json:"graph_id"`
		GraphNodeID   *int64          `json:"graph_node_id"`
		ShortName     json.RawMessage `json:"short_name"`
		DemangledName json.RawMessage `json:"demangled_name"`
	}](rawKernels)
	if err != nil {
		return nsysExtractResult{}, fmt.Errorf("decode %s: %w", kernelTable, err)
	}

	// Decide whether to group by OS PID (when globalPid is populated) or by deviceId.
	hasPID := false
	for _, kr := range kRows {
		if kr.GlobalPID != nil && nsysOSPID(*kr.GlobalPID) != 0 {
			hasPID = true
			break
		}
	}

	type groupKey struct {
		pid uint64
		dev uint32
	}
	type rankAcc struct {
		pid              uint64
		devices          map[uint32]bool
		graphedKernels   int
		eagerKernels     int
		busyIntervals    []timeline.Interval
		busySumNS        int64
		allReduceCount   int
		allReduceTotalNS int64
		arrivals         []compareAllReduceArrival
	}
	accByKey := make(map[groupKey]*rankAcc)
	getAcc := func(pid uint64, dev uint32) *rankAcc {
		var k groupKey
		if hasPID {
			k = groupKey{pid: pid}
		} else {
			k = groupKey{dev: dev}
		}
		acc := accByKey[k]
		if acc == nil {
			acc = &rankAcc{pid: pid, devices: make(map[uint32]bool)}
			accByKey[k] = acc
		}
		acc.devices[dev] = true
		return acc
	}

	for _, kr := range kRows {
		if kr.End <= kr.Start || kr.Start < 0 {
			continue
		}
		if nsysKeep != nil && !nsysKeep(kr.Start, kr.End) {
			continue
		}
		var pid uint64
		if kr.GlobalPID != nil {
			pid = nsysOSPID(*kr.GlobalPID)
		}
		acc := getAcc(pid, kr.DeviceID)

		var graphID, graphNodeID, corr int64
		if kr.GraphID != nil {
			graphID = *kr.GraphID
		}
		if kr.GraphNodeID != nil {
			graphNodeID = *kr.GraphNodeID
		}
		if kr.CorrelationID != nil {
			corr = *kr.CorrelationID
		}
		inGraph := graphID != 0 || graphNodeID != 0 || (corr != 0 && graphLaunchCorrs[procCorr{pid, corr}])
		if inGraph {
			acc.graphedKernels++
		} else {
			acc.eagerKernels++
		}

		dur := kr.End - kr.Start
		acc.busySumNS += dur
		acc.busyIntervals = append(acc.busyIntervals, timeline.Interval{
			Start: uint64(kr.Start),
			End:   uint64(kr.End),
		})

		kName := nsysFlexibleString(kr.DemangledName, stringIDs)
		if kName == "" {
			kName = nsysFlexibleString(kr.ShortName, stringIDs)
		}
		if isAllReduceKernel(kName) {
			acc.allReduceCount++
			acc.allReduceTotalNS += dur
			acc.arrivals = append(acc.arrivals, compareAllReduceArrival{
				start: kr.Start,
				end:   kr.End,
			})
		}
	}

	keys := make([]groupKey, 0, len(accByKey))
	for k := range accByKey {
		keys = append(keys, k)
	}
	slices.SortFunc(keys, func(a, b groupKey) int {
		return cmp.Or(cmp.Compare(a.pid, b.pid), cmp.Compare(a.dev, b.dev))
	})

	// Name nsys ranks using -rank-pattern, setproctitle command, pid, or gpuN.
	titleCounts := make(map[string]int, len(keys))
	for _, k := range keys {
		cmd := procCommand[k.pid]
		if isSetproctitleRankName(cmd) {
			titleCounts[cmd]++
		}
	}

	ranks := make([]CompareNsysMetrics, 0, len(keys))
	var allArrivals []compareAllReduceArrival
	for _, k := range keys {
		acc := accByKey[k]
		devs := make([]uint32, 0, len(acc.devices))
		for d := range acc.devices {
			devs = append(devs, d)
		}
		slices.Sort(devs)

		cmd := procCommand[acc.pid]
		rankName := nameNsysRank(acc.pid, devs, cmd, titleCounts, rankPattern)
		replays := graphReplaysByPID[acc.pid]
		if !hasPID && len(keys) == 1 && replays == 0 {
			for _, c := range graphReplaysByPID {
				replays += c
			}
		}

		busyUnionNS := timeline.Union(acc.busyIntervals)
		m := CompareNsysMetrics{
			Rank:             rankName,
			Process:          acc.pid,
			Devices:          devs,
			Command:          cmd,
			GraphReplays:     replays,
			GraphedKernels:   acc.graphedKernels,
			EagerKernels:     acc.eagerKernels,
			GPUBusyUnionMS:   float64(busyUnionNS) / 1e6,
			GPUBusySumMS:     float64(acc.busySumNS) / 1e6,
			AllReduceCount:   acc.allReduceCount,
			AllReduceTotalMS: float64(acc.allReduceTotalNS) / 1e6,
		}
		ranks = append(ranks, m)
		for _, arr := range acc.arrivals {
			arr.rank = rankName
			allArrivals = append(allArrivals, arr)
		}
	}

	straggler, lastCounts, totalBarriers := computeDominantStraggler(allArrivals)
	for i := range ranks {
		ranks[i].LastArrivingCount = lastCounts[ranks[i].Rank]
		ranks[i].BarrierCount = totalBarriers
	}

	return nsysExtractResult{
		devices:       devices,
		ranks:         ranks,
		straggler:     straggler,
		windowApplied: windowApplied,
		windowNote:    windowNote,
	}, nil
}

func firstColumn(cols map[string]string, candidates ...string) string {
	for _, c := range candidates {
		if actual, ok := cols[strings.ToLower(c)]; ok {
			return actual
		}
	}
	return ""
}

func nameNsysRank(pid uint64, devs []uint32, cmd string, titleCounts map[string]int, pattern *regexp.Regexp) string {
	if pattern != nil && cmd != "" {
		if m := pattern.FindStringSubmatch(cmd); m != nil {
			if len(m) > 1 {
				return m[1]
			}
			return m[0]
		}
	}
	if isSetproctitleRankName(cmd) && titleCounts[cmd] == 1 {
		return cmd
	}
	if pid != 0 {
		return fmt.Sprintf("pid%d", pid)
	}
	if len(devs) == 1 {
		return fmt.Sprintf("gpu%d", devs[0])
	}
	return "rank0"
}

func loadNsysNVTXWindows(
	ctx context.Context,
	queryFn nsysQueryFunc,
	dbPath string,
	tables map[string]string,
	stringIDs map[int64]string,
	windowLabel string,
) ([][2]int64, error) {
	nvtxTable, ok := tables["nvtx_events"]
	if !ok {
		return nil, nil
	}
	cols, err := nsysTableColumns(ctx, queryFn, dbPath, nvtxTable)
	if err != nil {
		return nil, err
	}
	startCol := firstColumn(cols, "start")
	endCol := firstColumn(cols, "end")
	if startCol == "" || endCol == "" {
		return nil, nil
	}
	textCol := firstColumn(cols, "text")
	textIDCol := firstColumn(cols, "textid")
	if textCol == "" && textIDCol == "" {
		return nil, nil
	}
	selCols := []string{
		fmt.Sprintf(`"%s" AS start`, startCol),
		fmt.Sprintf(`"%s" AS end`, endCol),
	}
	if textCol != "" {
		selCols = append(selCols, fmt.Sprintf(`"%s" AS text`, textCol))
	}
	if textIDCol != "" {
		selCols = append(selCols, fmt.Sprintf(`"%s" AS text_id`, textIDCol))
	}
	raw, err := queryFn(ctx, dbPath, fmt.Sprintf(`SELECT %s FROM "%s" WHERE "%s" IS NOT NULL AND "%s" > "%s";`,
		strings.Join(selCols, ", "), nvtxTable, endCol, endCol, startCol))
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", nvtxTable, err)
	}
	rows, err := decodeSQLiteJSON[struct {
		Start  int64           `json:"start"`
		End    int64           `json:"end"`
		Text   json.RawMessage `json:"text"`
		TextID json.RawMessage `json:"text_id"`
	}](raw)
	if err != nil {
		return nil, fmt.Errorf("decode %s: %w", nvtxTable, err)
	}
	target := strings.TrimPrefix(windowLabel, "nvtx:")
	var wins [][2]int64
	for _, r := range rows {
		label := nsysFlexibleString(r.Text, stringIDs)
		if label == "" {
			label = nsysFlexibleString(r.TextID, stringIDs)
		}
		if label == target {
			wins = append(wins, [2]int64{r.Start, r.End})
		}
	}
	return wins, nil
}

// ---------------------------------------------------------------------------
// Cross-profiler rank matching & delta computation

func matchCompareNsysRanks(cpRanks, nsysRanks []CompareNsysMetrics) []CompareNsysRankRow {
	usedNsys := make([]bool, len(nsysRanks))
	nsysByName := make(map[string]int, len(nsysRanks))
	nsysByPID := make(map[uint64]int, len(nsysRanks))
	nsysByDev := make(map[uint32][]int, len(nsysRanks))
	for j, nr := range nsysRanks {
		if nr.Rank != "" {
			if _, exists := nsysByName[nr.Rank]; !exists {
				nsysByName[nr.Rank] = j
			}
		}
		if nr.Process != 0 {
			if _, exists := nsysByPID[nr.Process]; !exists {
				nsysByPID[nr.Process] = j
			}
		}
		if len(nr.Devices) == 1 {
			nsysByDev[nr.Devices[0]] = append(nsysByDev[nr.Devices[0]], j)
		}
	}

	var rows []CompareNsysRankRow
	for i := range cpRanks {
		cp := cpRanks[i]
		matchIdx := -1
		if j, ok := nsysByName[cp.Rank]; ok && !usedNsys[j] {
			matchIdx = j
		} else if cp.Process != 0 {
			if j, ok := nsysByPID[cp.Process]; ok && !usedNsys[j] {
				matchIdx = j
			}
		}
		if matchIdx < 0 && len(cp.Devices) == 1 {
			if candidates := nsysByDev[cp.Devices[0]]; len(candidates) == 1 && !usedNsys[candidates[0]] {
				matchIdx = candidates[0]
			}
		}

		cpCopy := cp
		if matchIdx >= 0 {
			usedNsys[matchIdx] = true
			nsCopy := nsysRanks[matchIdx]
			rows = append(rows, CompareNsysRankRow{
				Rank:     cp.Rank,
				Matched:  true,
				Cudaprof: &cpCopy,
				Nsys:     &nsCopy,
				Delta:    computeCompareNsysDelta(cpCopy, nsCopy),
			})
		} else {
			rows = append(rows, CompareNsysRankRow{
				Rank:     cp.Rank,
				Matched:  false,
				Cudaprof: &cpCopy,
			})
		}
	}

	for j := range nsysRanks {
		if usedNsys[j] {
			continue
		}
		nsCopy := nsysRanks[j]
		rows = append(rows, CompareNsysRankRow{
			Rank:    nsCopy.Rank,
			Matched: false,
			Nsys:    &nsCopy,
		})
	}
	return rows
}

func pctDeltaPtr(cpVal, nsysVal float64) *float64 {
	if nsysVal == 0 {
		if cpVal == 0 {
			z := 0.0
			return &z
		}
		return nil
	}
	d := (cpVal - nsysVal) / nsysVal * 100
	return &d
}

func computeCompareNsysDelta(cp, ns CompareNsysMetrics) CompareNsysMetricDelta {
	return CompareNsysMetricDelta{
		GraphReplaysPct:     pctDeltaPtr(float64(cp.GraphReplays), float64(ns.GraphReplays)),
		GraphedKernelsPct:   pctDeltaPtr(float64(cp.GraphedKernels), float64(ns.GraphedKernels)),
		EagerKernelsPct:     pctDeltaPtr(float64(cp.EagerKernels), float64(ns.EagerKernels)),
		GPUBusyUnionMSPct:   pctDeltaPtr(cp.GPUBusyUnionMS, ns.GPUBusyUnionMS),
		GPUBusySumMSPct:     pctDeltaPtr(cp.GPUBusySumMS, ns.GPUBusySumMS),
		AllReduceCountPct:   pctDeltaPtr(float64(cp.AllReduceCount), float64(ns.AllReduceCount)),
		AllReduceTotalMSPct: pctDeltaPtr(cp.AllReduceTotalMS, ns.AllReduceTotalMS),
	}
}

func stragglerRanksAgree(cp, ns CompareNsysStragglerSide, rows []CompareNsysRankRow) bool {
	if cp.Rank == "" && ns.Rank == "" {
		return true
	}
	if cp.Rank == "" || ns.Rank == "" {
		return false
	}
	if cp.Rank == ns.Rank {
		return true
	}
	for _, r := range rows {
		if r.Matched && r.Cudaprof != nil && r.Nsys != nil {
			if r.Cudaprof.Rank == cp.Rank && r.Nsys.Rank == ns.Rank {
				return true
			}
		}
	}
	return false
}

// ---------------------------------------------------------------------------
// Table rendering

func formatPctDelta(d *float64) string {
	if d == nil {
		return "n/a"
	}
	v := *d
	if v == 0 {
		return "+0.0%"
	}
	return fmt.Sprintf("%+.1f%%", v)
}

func formatIntOpt(m *CompareNsysMetrics, fn func(*CompareNsysMetrics) int) string {
	if m == nil {
		return "-"
	}
	return strconv.Itoa(fn(m))
}

func formatFloatOpt(m *CompareNsysMetrics, fn func(*CompareNsysMetrics) float64) string {
	if m == nil {
		return "-"
	}
	return fmt.Sprintf("%.3f", fn(m))
}

func formatBarrierOpt(m *CompareNsysMetrics) string {
	if m == nil {
		return "-"
	}
	if m.BarrierCount == 0 {
		return "0/0"
	}
	return fmt.Sprintf("%d/%d", m.LastArrivingCount, m.BarrierCount)
}

func writeCompareNsysReport(w io.Writer, r CompareNsysReport) error {
	fmt.Fprintf(w, "capture: %s\n", r.Capture)
	fmt.Fprintf(w, "nsys:    %s\n", r.NsysSQLite)
	if r.Window != "" {
		note := ""
		if r.NsysWindowApplied {
			note = " [nsys: window applied]"
		} else if r.NsysWindowNote != "" {
			note = fmt.Sprintf(" [nsys: %s]", r.NsysWindowNote)
		}
		fmt.Fprintf(w, "window:  %s (%d occurrence(s), %s)%s\n", r.Window, r.WindowCount, formatNanosDuration(r.WindowNanos), note)
	}
	fmt.Fprintln(w)

	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "RANK\tMETRIC\tCUDAPROF\tNSYS\tDELTA\t")
	for _, row := range r.Ranks {
		cp, ns := row.Cudaprof, row.Nsys
		writeDelta := func(d *float64) string {
			if !row.Matched {
				return "n/a"
			}
			return formatPctDelta(d)
		}
		fmt.Fprintf(tw, "%s\tgraph_replays\t%s\t%s\t%s\t\n",
			row.Rank,
			formatIntOpt(cp, func(m *CompareNsysMetrics) int { return m.GraphReplays }),
			formatIntOpt(ns, func(m *CompareNsysMetrics) int { return m.GraphReplays }),
			writeDelta(row.Delta.GraphReplaysPct),
		)
		fmt.Fprintf(tw, "%s\tgraphed_kernels\t%s\t%s\t%s\t\n",
			row.Rank,
			formatIntOpt(cp, func(m *CompareNsysMetrics) int { return m.GraphedKernels }),
			formatIntOpt(ns, func(m *CompareNsysMetrics) int { return m.GraphedKernels }),
			writeDelta(row.Delta.GraphedKernelsPct),
		)
		fmt.Fprintf(tw, "%s\teager_kernels\t%s\t%s\t%s\t\n",
			row.Rank,
			formatIntOpt(cp, func(m *CompareNsysMetrics) int { return m.EagerKernels }),
			formatIntOpt(ns, func(m *CompareNsysMetrics) int { return m.EagerKernels }),
			writeDelta(row.Delta.EagerKernelsPct),
		)
		fmt.Fprintf(tw, "%s\tgpu_busy_union_ms\t%s\t%s\t%s\t\n",
			row.Rank,
			formatFloatOpt(cp, func(m *CompareNsysMetrics) float64 { return m.GPUBusyUnionMS }),
			formatFloatOpt(ns, func(m *CompareNsysMetrics) float64 { return m.GPUBusyUnionMS }),
			writeDelta(row.Delta.GPUBusyUnionMSPct),
		)
		fmt.Fprintf(tw, "%s\tgpu_busy_sum_ms\t%s\t%s\t%s\t\n",
			row.Rank,
			formatFloatOpt(cp, func(m *CompareNsysMetrics) float64 { return m.GPUBusySumMS }),
			formatFloatOpt(ns, func(m *CompareNsysMetrics) float64 { return m.GPUBusySumMS }),
			writeDelta(row.Delta.GPUBusySumMSPct),
		)
		fmt.Fprintf(tw, "%s\tall_reduce_count\t%s\t%s\t%s\t\n",
			row.Rank,
			formatIntOpt(cp, func(m *CompareNsysMetrics) int { return m.AllReduceCount }),
			formatIntOpt(ns, func(m *CompareNsysMetrics) int { return m.AllReduceCount }),
			writeDelta(row.Delta.AllReduceCountPct),
		)
		fmt.Fprintf(tw, "%s\tall_reduce_total_ms\t%s\t%s\t%s\t\n",
			row.Rank,
			formatFloatOpt(cp, func(m *CompareNsysMetrics) float64 { return m.AllReduceTotalMS }),
			formatFloatOpt(ns, func(m *CompareNsysMetrics) float64 { return m.AllReduceTotalMS }),
			writeDelta(row.Delta.AllReduceTotalMSPct),
		)
		lastDelta := "n/a"
		if row.Matched && cp != nil && ns != nil {
			if cp.LastArrivingCount == ns.LastArrivingCount && cp.BarrierCount == ns.BarrierCount {
				lastDelta = "match"
			} else {
				lastDelta = fmt.Sprintf("%+d", cp.LastArrivingCount-ns.LastArrivingCount)
			}
		}
		fmt.Fprintf(tw, "%s\tlast_arriving\t%s\t%s\t%s\t\n",
			row.Rank,
			formatBarrierOpt(cp),
			formatBarrierOpt(ns),
			lastDelta,
		)
	}
	if err := tw.Flush(); err != nil {
		return err
	}

	fmt.Fprintln(w)
	fmt.Fprintln(w, "last-arriving rank (dominant straggler):")
	fmt.Fprintf(w, "  cudaprof: %s\n", formatStragglerSide(r.Straggler.Cudaprof))
	fmt.Fprintf(w, "  nsys:     %s\n", formatStragglerSide(r.Straggler.Nsys))
	verdict := "differ"
	if r.Straggler.Agree {
		verdict = "agree"
	}
	fmt.Fprintf(w, "  verdict:  %s\n", verdict)
	return nil
}

func formatStragglerSide(s CompareNsysStragglerSide) string {
	if s.Rank == "" || s.Barriers == 0 {
		return "none (no multi-rank all-reduce barriers)"
	}
	return fmt.Sprintf("%s (%d/%d, %.1f%%, mean skew %.3f ms)", s.Rank, s.Count, s.Barriers, s.SharePct, s.MeanSkewMS)
}
