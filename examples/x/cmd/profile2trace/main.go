// profile2trace converts Nsight SQLite, PyTorch CPU annotations, host spans, and Metal regions
// to native Perfetto protobuf. See README.md for clock alignment.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"os/signal"
	"sort"
	"time"

	"github.com/tmc/lib/nvidia/x/host/perfetto"
)

type slice struct {
	name, category, process, thread string
	start, duration                 int64
	args                            map[string]any
}

func main() {
	if err := run(os.Args[1:], os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "profile2trace:", err)
		os.Exit(1)
	}
}

func run(args []string, out, log io.Writer) error {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	return runContext(ctx, args, out, log, sqliteCommand)
}

func runContext(ctx context.Context, args []string, out, log io.Writer, process sqliteProcess) error {
	fs := flag.NewFlagSet("profile2trace", flag.ContinueOnError)
	fs.SetOutput(log)
	nsys := fs.String("nsys", "", "Nsight Systems SQLite export (requires sqlite3)")
	release := fs.String("nsys-release", "", "declared exporter release: 2024.2 or 2025.3")
	build := fs.String("nsys-build", "", "declared exporter build (not inferred from schema)")
	clock := fs.String("nsys-clock", "", "declared report-relative, unix-epoch, or unestablished clock")
	shift := fs.Int64("nsys-ts-shift-ns", 0, "exporter --ts-shift provenance; not applied again")
	expected := fs.String("nsys-sha256", "", "optional expected SHA256 of the original SQLite export")
	timeout := fs.Duration("nsys-timeout", 30*time.Second, "bound snapshot and SQLite import duration (maximum 5m)")
	inputBytes := fs.Int64("nsys-input-bytes", 1<<30, "maximum original SQLite bytes (maximum 64 GiB)")
	bytesLimit := fs.Int("nsys-bytes", 16<<20, "maximum cumulative SQLite stdout and imported row bytes (maximum 64 MiB)")
	rowsLimit := fs.Int("nsys-rows", 65536, "maximum cumulative imported rows including diagnostics (maximum 262144)")
	pytorch := fs.String("pytorch", "", "PyTorch 2.10.0 CPU Chrome export (complete user annotations only)")
	pytorchVersion := fs.String("pytorch-version", "", "declared PyTorch CPU profile version: 2.10.0")
	pytorchSHA := fs.String("pytorch-sha256", "", "required SHA256 of the original PyTorch export")
	spans := fs.String("spans", "", "gputrace.host-event/v1 JSONL")
	metal := fs.String("metal", "", "Metal region receipt JSON")
	hostOffset := fs.Int64("spans-offset-ns", 0, "add to host timestamps to align with the reference clock")
	metalOffset := fs.Int64("metal-offset-ns", 0, "add to Metal timestamps to align with the reference clock")
	nsysWindow := wholeCapture()
	fs.Var(&nsysWindow, "nsys-window", "keep only Nsight intervals starting in START:END, in source-clock nanoseconds")
	maxSlices := fs.Int("max-slices", 500000, "refuse an Nsight window selecting more kernel rows than this")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() != 0 {
		return errors.New("unexpected arguments")
	}
	count := 0
	for _, path := range []string{*nsys, *spans, *metal, *pytorch} {
		if path != "" {
			count++
		}
	}
	if count == 0 {
		return errors.New("specify -nsys, -spans, -metal, or -pytorch")
	}
	if *pytorch != "" && count != 1 {
		return errors.New("PyTorch CPU input cannot be merged without an admitted clock transform")
	}
	if *pytorch == "" && (*pytorchVersion != "" || *pytorchSHA != "") {
		return errors.New("PyTorch profile flags require -pytorch")
	}
	if *maxSlices < 1 {
		return errors.New("-max-slices must be positive")
	}
	seen := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) { seen[f.Name] = true })
	if count > 1 {
		if *nsys != "" && *spans != "" && !seen["spans-offset-ns"] {
			return errors.New("merging Nsight and host spans requires explicit -spans-offset-ns")
		}
		if *metal != "" && !seen["metal-offset-ns"] {
			return errors.New("merging Metal regions requires explicit -metal-offset-ns")
		}
	}
	var all []slice
	if *pytorch != "" {
		rows, err := readFile(*pytorch, func(r io.Reader) ([]slice, error) {
			return readPyTorch(ctx, r, *pytorchVersion, *pytorchSHA, *maxSlices)
		})
		if err != nil {
			return err
		}
		fmt.Fprintf(log, "PyTorch CPU user annotations: %d; other source events not transformed\n", len(rows))
		all = append(all, rows...)
	}
	if *nsys != "" {
		if count > 1 && *clock == "unestablished" {
			return errors.New("merging Nsight requires an established declared reference clock")
		}
		options := nsysOptions{release: *release, build: *build, clock: *clock, shift: *shift, expectedSHA: *expected, timeout: *timeout, inputBytes: *inputBytes, bytes: *bytesLimit, rows: *rowsLimit}
		rows, err := readNSYS(ctx, *nsys, nsysWindow, *maxSlices, options, process, log)
		if err != nil {
			return err
		}
		all = append(all, rows...)
	}
	if *spans != "" {
		rows, err := readFile(*spans, readHost)
		if err != nil {
			return err
		}
		if err := offset(rows, *hostOffset); err != nil {
			return err
		}
		fmt.Fprintf(log, "host slices: %d\n", len(rows))
		all = append(all, rows...)
	}
	if *metal != "" {
		rows, err := readFile(*metal, readMetal)
		if err != nil {
			return err
		}
		if err := offset(rows, *metalOffset); err != nil {
			return err
		}
		fmt.Fprintf(log, "Metal device slices: %d\n", len(rows))
		all = append(all, rows...)
	}
	return writeTrace(out, all)
}

func readFile(path string, read func(io.Reader) ([]slice, error)) ([]slice, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	rows, err := read(f)
	return rows, errors.Join(err, f.Close())
}

func offset(rows []slice, delta int64) error {
	for i := range rows {
		n := rows[i].start
		if delta > 0 && n > math.MaxInt64-delta || delta < 0 && n < math.MinInt64-delta {
			return errors.New("clock offset overflows timestamp")
		}
		if rows[i].args == nil {
			rows[i].args = make(map[string]any)
		}
		rows[i].args["source_start_ns"] = n
		rows[i].args["clock_offset_ns"] = delta
		rows[i].start += delta
	}
	return nil
}

// writeTrace assigns overlapping intervals to separate tracks because the host
// receipt does not record thread IDs, and arbitrary ranges need not be nested.
func writeTrace(out io.Writer, rows []slice) error {
	if len(rows) == 0 {
		return errors.New("input contains no intervals")
	}
	sort.SliceStable(rows, func(i, j int) bool { return rows[i].start < rows[j].start })
	origin := rows[0].start
	for _, s := range rows {
		if s.duration < 0 || origin < 0 && s.start > math.MaxInt64+origin || s.start-origin > math.MaxInt64-s.duration || s.start > math.MaxInt64-s.duration {
			return errors.New("invalid interval or timestamp range")
		}
	}
	pw := perfetto.NewWriter(out)
	processes := make(map[string]uint64)
	type lane struct {
		id  uint64
		end int64
	}
	tracks := make(map[string][]lane)
	type edge struct {
		time  uint64
		track uint64
		row   int
		begin bool
	}
	var edges []edge
	var next uint64
	for i, s := range rows {
		parent := processes[s.process]
		if parent == 0 {
			next++
			parent = next
			processes[s.process] = parent
			if err := pw.WriteTrackDescriptor(parent, s.process, 0); err != nil {
				return err
			}
		}
		key := s.process + "/" + s.thread
		lanes := tracks[key]
		j := 0
		for j < len(lanes) && lanes[j].end > s.start {
			j++
		}
		if j == len(lanes) {
			next++
			lanes = append(lanes, lane{id: next})
			name := s.thread
			if j > 0 {
				name = fmt.Sprintf("%s (overlap %d)", name, j)
			}
			if err := pw.WriteTrackDescriptor(next, name, parent); err != nil {
				return err
			}
		}
		start := uint64(s.start - origin)
		edges = append(edges, edge{start, lanes[j].id, i, true}, edge{start + uint64(s.duration), lanes[j].id, i, false})
		lanes[j].end = s.start + s.duration
		tracks[key] = lanes
	}
	sort.SliceStable(edges, func(i, j int) bool { return edges[i].time < edges[j].time })
	for _, e := range edges {
		if !e.begin {
			if err := pw.WriteSliceEnd(e.track, e.time); err != nil {
				return err
			}
			continue
		}
		s := rows[e.row]
		annotations := []perfetto.DebugAnnotation{perfetto.NewIntAnnotation("trace_origin_ns", origin), perfetto.NewIntAnnotation("aligned_start_ns", s.start)}
		keys := make([]string, 0, len(s.args))
		for key := range s.args {
			keys = append(keys, key)
		}
		sort.Strings(keys)
		for _, key := range keys {
			annotations = append(annotations, perfetto.NewStringAnnotation(key, fmt.Sprint(s.args[key])))
		}
		if err := pw.WriteSliceBeginWithAnnotations(e.track, e.time, s.name, s.category, annotations, nil); err != nil {
			return err
		}
	}
	return nil
}
