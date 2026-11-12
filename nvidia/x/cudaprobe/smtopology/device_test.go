package smtopology_test

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudagreen"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprobe/smtopology"
	"github.com/tmc/lib/nvidia/x/cudatest"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// Environment of the device test. TestDevice reads all but childEnv,
// which names the job file of a TestChild process it starts.
const (
	outEnv       = "SMTOPOLOGY_OUT"       // new directory for facts.json, samples.jsonl, record.json
	processesEnv = "SMTOPOLOGY_PROCESSES" // fresh processes per pair, default 10
	stepsEnv     = "SMTOPOLOGY_STEPS"     // of icache,limit,split,l2; default all
	kbEnv        = "SMTOPOLOGY_ICACHE_KB" // code KB of each instruction cache block, default 100
	limitEnv     = "SMTOPOLOGY_LIMIT_KB"  // block sizes of the limit step, in KB
	victimsEnv   = "SMTOPOLOGY_VICTIMS"   // victims per round of rows, default 8
	commitEnv    = "SMTOPOLOGY_COMMIT"    // revision of this code, for the record
	childEnv     = "SMTOPOLOGY_CHILD"
)

const (
	threads    = 128 // per block: four warps
	icWarm     = 2
	icPasses   = 64
	icBound    = 1 << 16
	l2Nodes    = 4096 // the victim's chain: 512 KiB
	l2Bound    = 1 << 24
	l2Streams  = 3 // the interferer streams this many times the L2 size
	maxLaunch  = 4 << 20
	sampleSeed = 1
)

// Facts is what the probe read from the device before measuring.
type Facts struct {
	Index        int      `json:"index"` // the driver's ordinal of the device
	Device       string   `json:"device"`
	Compute      string   `json:"compute"`
	SMs          int      `json:"sms"`
	L2Bytes      int      `json:"l2_bytes"`
	CUDADriver   int      `json:"cuda_driver"`
	KernelDriver string   `json:"kernel_driver"`
	NVRTC        string   `json:"nvrtc"`
	Skeleton     int      `json:"icache_kernel_bytes_empty"` // code bytes of smt_icache with empty blocks
	PerStmt      float64  `json:"code_bytes_per_statement"`
	GreenMin     int      `json:"min_sm_partition_size"`    // cuDeviceGetDevResource; 0 if the driver has none
	GreenAlign   int      `json:"sm_coscheduled_alignment"` // likewise
	Census       []uint32 `json:"census"`                   // SM of each block of a cudagreen.SMProbe launch of one block per SM
}

// An item is one level and the pairs to measure at it.
type item struct {
	Level    string
	Resource string
	Stmts    int // statements per instruction cache block
	Pairs    []smtopology.Pair
}

// A placement is what one child saw of where blocks ran: the SM of each
// block in its first launch, and how many of its launches agreed.
type placement struct {
	Process  int    `json:"process"`
	Stage    string `json:"stage"`
	Level    string `json:"level"`
	Launches int    `json:"launches"`
	Same     int    `json:"launches_same"`
	Order    []int  `json:"block_order"`
}

// A job is the work of one child process.
type job struct {
	Mode    string // "facts" or "run"
	Dir     string
	Out     string
	Process int
	Stage   string
	Facts   Facts
	Items   []item
}

func envInt(t *testing.T, name string, def int) int {
	s := os.Getenv(name)
	if s == "" {
		return def
	}
	n, err := strconv.Atoi(s)
	if err != nil || n <= 0 {
		t.Fatalf("%s=%q: want a positive count", name, s)
	}
	return n
}

// TestDevice runs the probe on a CUDA device. Every sample comes from a
// child process; the test plans the pairs, reduces what the children
// wrote and decides what to measure next.
func TestDevice(t *testing.T) {
	dir := os.Getenv(outEnv)
	if dir == "" || os.Getenv(childEnv) != "" {
		t.Skipf("set %s to a new directory to run the probe on a CUDA device", outEnv)
	}
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	s := &sweeper{t: t, dir: dir, processes: envInt(t, processesEnv, 10), victims: envInt(t, victimsEnv, 8), date: time.Now().UTC().Truncate(time.Second)}
	factsPath := filepath.Join(dir, "facts.json")
	if log, err := child(t, dir, job{Mode: "facts", Dir: dir, Out: factsPath}); err != nil {
		t.Fatalf("facts: %v\n%s", err, log)
	} else if strings.Contains(log, "--- SKIP") {
		os.RemoveAll(dir)
		t.Skipf("no device:\n%s", log)
	}
	data, err := os.ReadFile(factsPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &s.facts); err != nil {
		t.Fatal(err)
	}
	f := s.facts
	s.commit, s.platform = os.Getenv(commitEnv), runtime.GOOS+"/"+runtime.GOARCH
	t.Logf("%s, compute %s, %d SMs, L2 %d bytes, CUDA driver %d, kernel driver %s, NVRTC %s; %.2f code bytes per statement; SM probe census %v",
		f.Device, f.Compute, f.SMs, f.L2Bytes, f.CUDADriver, f.KernelDriver, f.NVRTC, f.PerStmt, f.Census)
	if s.log, err = smtopology.Create(filepath.Join(dir, "samples.jsonl")); err != nil {
		t.Fatal(err)
	}
	defer s.log.Close()
	if s.placeLog, err = os.OpenFile(filepath.Join(dir, "placement.jsonl"), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644); err != nil {
		t.Fatal(err)
	}
	defer s.placeLog.Close()
	s.codeBytes = make(map[string]int)

	s.build(filepath.Join(dir, "record.json"))
}

// build runs the steps and writes the record to path. A replaying
// sweeper launches nothing: every step then finds its samples already
// there, and build derives the record again from a finished run's files.
func (s *sweeper) build(path string) {
	t, f := s.t, s.facts
	steps := "icache,limit,split,l2"
	if v := os.Getenv(stepsEnv); v != "" {
		steps = v
	}
	has := func(step string) bool { return slices.Contains(strings.Split(steps, ","), step) }
	rec := smtopology.Record{
		Version: smtopology.RecordVersion, Scope: smtopology.MachineScope,
		Conditions: smtopology.Conditions{CUDADriver: f.CUDADriver, KernelDriver: f.KernelDriver, NVRTC: f.NVRTC, Platform: s.platform, Processes: s.processes},
	}
	dr := smtopology.DeviceRecord{
		Index: f.Index, Scope: smtopology.Scope,
		Device: smtopology.Device{
			Name: f.Device, ComputeCapability: f.Compute, Architecture: "sm_" + strings.ReplaceAll(f.Compute, ".", ""), SMs: f.SMs, L2Bytes: f.L2Bytes,
			Provenance: smtopology.Provenance{Source: "driver", Instrument: "cuDeviceGetName, cuDeviceComputeCapability, cuDeviceGetAttribute", Date: s.date},
		},
		NotMeasured: []string{"launch landing gap per SM"},
	}

	ic := smtopology.Resource{
		Name: smtopology.ICache, Unit: "sm",
		Method: fmt.Sprintf("kernel %s, %d threads per block: the victim SM runs one straight-line block of code for %d timed passes while the interferer SM runs another of the same size; footprint is the code bytes of the two blocks; time is %%globaltimer inside the victim's block", smtopology.ICacheKernel, threads, icPasses),
	}
	var wide smtopology.Matrix
	kb := envInt(t, kbEnv, 100)
	if has("icache") {
		wide = s.sweep(s.icache(kb))
		ic.Levels = append(ic.Levels, s.level(wide, s.icache(kb)))
	}
	if has("limit") && len(wide.Cells) > 0 {
		sizes := []int{8, 16, 24, 32, 40, 48, 56, 60, 62, 63, 64, 66, 68, 72, 80}
		if v := os.Getenv(limitEnv); v != "" {
			sizes = nil
			for _, x := range strings.Split(v, ",") {
				n, err := strconv.Atoi(x)
				if err != nil || n <= 0 {
					t.Fatalf("%s=%q: want block sizes in KB", limitEnv, v)
				}
				sizes = append(sizes, n)
			}
		}
		limits, split := s.limits(wide, kb, sizes)
		ic.Limits = limits
		if has("split") && split != 0 {
			t.Logf("at %d KB per block the strongest pair is coupled and the weakest is not: sweeping there", split)
			ic.Levels = append(ic.Levels, s.level(s.sweep(s.icache(split)), s.icache(split)))
		}
	}
	if len(ic.Levels) > 0 {
		dr.Resources = append(dr.Resources, ic)
	}
	switch {
	case !has("l2"):
	case f.L2Bytes <= 0:
		dr.NotMeasured = append(dr.NotMeasured, "l2: the driver reports no L2 size")
	default:
		it := item{Level: "l2", Resource: smtopology.L2}
		dr.Resources = append(dr.Resources, smtopology.Resource{
			Name: smtopology.L2, Unit: "sm",
			Method: fmt.Sprintf("kernel %s, %d threads per block: one thread of the victim SM follows a chain of %d nodes of %d bytes once, the interferer SM then reads one word in every %d bytes of %d times the L2 size, and the victim times following the chain again; footprint is the bytes streamed; time is %%globaltimer per load", smtopology.L2Kernel, threads, l2Nodes, smtopology.NodeBytes, smtopology.LineBytes, l2Streams),
			Levels: []smtopology.Level{s.level(s.sweep(it), it)},
		})
	}
	if !has("icache") {
		dr.NotMeasured = append(dr.NotMeasured, smtopology.ICache)
	}
	if !has("l2") {
		dr.NotMeasured = append(dr.NotMeasured, smtopology.L2)
	}
	if s.place.Launches > 0 {
		s.place.Provenance = smtopology.Provenance{Source: "measured", Instrument: "%smid at the start of each block, in every launch of the probe's kernels on one block per SM", Date: s.date, Commit: s.commit, Raw: "placement.jsonl"}
		dr.Placement = &s.place
		t.Logf("placement: %d of %d launches put block b on SM %v", s.place.Same, s.place.Launches, s.place.Order)
	}
	if f.GreenMin > 0 && f.GreenAlign > 0 {
		dr.Green = &smtopology.Green{MinPartition: f.GreenMin, Alignment: f.GreenAlign, Provenance: smtopology.Provenance{Source: "driver", Instrument: "cuDeviceGetDevResource(CU_DEV_RESOURCE_TYPE_SM)", Date: s.date}}
	} else {
		dr.NotMeasured = append(dr.NotMeasured, "green context split facts")
	}
	for _, v := range []struct{ name, arm, what string }{
		{"l2 hit load", smtopology.ArmNull, "after the interferer SM idled"},
		{"l2 load after a stream", smtopology.ArmInterfered, "after the interferer SM streamed"},
	} {
		if vals := smtopology.PerUnit(s.all, "l2", v.arm); len(vals) > 0 {
			dr.Values = append(dr.Values, smtopology.UnitValues{
				Name: v.name, Unit: "sm", ValueUnit: "device ns per load",
				Method:     fmt.Sprintf("kernel %s: one thread of the SM follows a chain of %d nodes of %d bytes it has just read, %s; every launch of every pair with the SM as victim", smtopology.L2Kernel, l2Nodes, smtopology.NodeBytes, v.what),
				Values:     vals,
				Provenance: s.provenance(smtopology.L2Kernel),
			})
		}
	}
	rec.Devices = []smtopology.DeviceRecord{dr}
	out, err := rec.Encode()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, out, 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("%d launches in all\n%s", len(s.all), out)
}

// rebuildEnv names the directory of a finished run. TestRebuild derives
// the record again from its facts.json, samples.jsonl and placement.jsonl
// and writes it to record.rebuilt.json there, launching nothing. It takes
// the date, commit, platform and process count from the run's own record.
const rebuildEnv = "SMTOPOLOGY_REBUILD"

func TestRebuild(t *testing.T) {
	dir := os.Getenv(rebuildEnv)
	if dir == "" {
		t.Skipf("set %s to the directory of a finished run", rebuildEnv)
	}
	s := &sweeper{t: t, dir: dir, replay: true, victims: envInt(t, victimsEnv, 8), codeBytes: make(map[string]int)}
	read := func(name string) []byte {
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	if err := json.Unmarshal(read("facts.json"), &s.facts); err != nil {
		t.Fatal(err)
	}
	var old struct {
		Conditions struct {
			Processes int
			Platform  string
		}
		Devices []struct {
			Device    struct{ Provenance smtopology.Provenance }
			Placement struct{ Provenance smtopology.Provenance }
		}
	}
	if err := json.Unmarshal(read("record.json"), &old); err != nil || len(old.Devices) != 1 {
		t.Fatalf("the run's record: %v", err)
	}
	s.platform = old.Conditions.Platform
	s.processes, s.date, s.commit = old.Conditions.Processes, old.Devices[0].Device.Provenance.Date, old.Devices[0].Placement.Provenance.Commit
	var err error
	if s.all, err = smtopology.ReadSamples(bytes.NewReader(read("samples.jsonl"))); err != nil {
		t.Fatal(err)
	}
	for _, x := range s.all {
		s.codeBytes[x.Level] = x.CodeBytes
	}
	for _, line := range bytes.Split(bytes.TrimSpace(read("placement.jsonl")), []byte("\n")) {
		var pl placement
		if err := json.Unmarshal(line, &pl); err != nil {
			t.Fatal(err)
		}
		s.addPlacement(pl)
	}
	s.build(filepath.Join(dir, "record.rebuilt.json"))
}

func (s *sweeper) addPlacement(pl placement) {
	if s.place.Order == nil {
		s.place.Order = pl.Order
	}
	s.place.Launches += pl.Launches
	if slices.Equal(pl.Order, s.place.Order) {
		s.place.Same += pl.Same
	}
}

// A sweeper runs children and keeps what they measured.
type sweeper struct {
	t         *testing.T
	dir       string
	facts     Facts
	processes int
	victims   int
	date      time.Time
	log       *smtopology.Log
	all       []smtopology.Sample
	codeBytes map[string]int // by level
	place     smtopology.Placement
	commit    string
	platform  string // of the processes that measured
	replay    bool
	placeLog  *os.File
}

func (s *sweeper) icache(kb int) item {
	return item{Level: fmt.Sprintf("icache-%d+%d", kb, kb), Resource: smtopology.ICache, Stmts: int(float64(kb) * 1024 / s.facts.PerStmt)}
}

// run measures the items in each of the sweeper's processes.
func (s *sweeper) run(stage string, items []item) {
	s.t.Helper()
	if s.replay {
		return
	}
	pairs := 0
	for _, it := range items {
		pairs += len(it.Pairs)
	}
	planned, bound := smtopology.Launches(pairs, s.processes)
	if len(s.all)+bound > maxLaunch {
		s.t.Fatalf("%s: %d launches made and up to %d more would pass the bound of %d", stage, len(s.all), bound, maxLaunch)
	}
	start := time.Now()
	s.t.Logf("%s %s: %d pairs in %d processes: %d launches, at most %d", stage, items[0].Level, pairs, s.processes, planned+(len(items)-1)*smtopology.Warmups*s.processes, bound+(len(items)-1)*smtopology.Warmups*s.processes)
	out := filepath.Join(s.dir, "child.jsonl")
	for p := range s.processes {
		if log, err := child(s.t, s.dir, job{Mode: "run", Dir: s.dir, Out: out, Process: p, Stage: stage, Facts: s.facts, Items: items}); err != nil {
			s.t.Fatalf("%s process %d: %v\n%s", stage, p, err, log)
		}
		f, err := os.Open(out)
		if err != nil {
			s.t.Fatalf("%s process %d wrote no samples: %v", stage, p, err)
		}
		got, err := smtopology.ReadSamples(f)
		f.Close()
		os.Remove(out)
		if err != nil {
			s.t.Fatal(err)
		}
		for _, x := range got {
			if err := s.log.Write(x); err != nil {
				s.t.Fatal(err)
			}
			s.codeBytes[x.Level] = x.CodeBytes
		}
		// What the child saw of block placement: a line of the raw
		// file, and a count toward the record.
		data, err := os.ReadFile(out + ".placement")
		if err != nil {
			s.t.Fatal(err)
		}
		os.Remove(out + ".placement")
		var pl placement
		if err := json.Unmarshal(data, &pl); err != nil {
			s.t.Fatal(err)
		}
		if _, err := s.placeLog.Write(data); err != nil {
			s.t.Fatal(err)
		}
		s.addPlacement(pl)
		s.all = append(s.all, got...)
	}
	s.t.Logf("%s %s: done in %v", stage, items[0].Level, time.Since(start).Round(time.Millisecond))
}

// sweep finds the sets of one level: rows for a few victims at a time
// until every SM has been a victim or is in a set, then the pairs that
// confirm the sets.
func (s *sweeper) sweep(it item) smtopology.Matrix {
	sms := s.facts.SMs
	var covered []int
	var done []smtopology.Pair
	var sets [][]int
	for range sms {
		victims := smtopology.NextVictims(sms, covered, s.victims)
		if len(victims) == 0 {
			break
		}
		pairs, err := smtopology.Rows(sms, victims)
		if err != nil {
			s.t.Fatal(err)
		}
		it.Pairs = pairs
		s.run("rows", []item{it})
		done = append(done, pairs...)
		m := smtopology.Reduce(s.all, it.Level)
		spread, thr := m.Threshold()
		sets = smtopology.Sets(sms, m.Coupled(thr))
		covered = append(covered, victims...)
		for _, set := range sets {
			covered = append(covered, set...)
		}
		s.t.Logf("%s after victims %v: null spread %.4f, threshold %.4f, sets %v", it.Level, victims, spread, thr, sets)
	}
	if it.Pairs = smtopology.Confirm(sms, sets, done, 3*sms, 2*sms, sampleSeed); len(it.Pairs) > 0 {
		s.run("confirm", []item{it})
	}
	return smtopology.Reduce(s.all, it.Level)
}

func (s *sweeper) provenance(kernel string) smtopology.Provenance {
	return smtopology.Provenance{Source: "measured", Instrument: kernel + ", null, interfered and null arms per pair in fresh processes", Date: s.date, Commit: s.commit, Raw: "samples.jsonl"}
}

func (s *sweeper) footprint(level string) int {
	for _, x := range s.all {
		if x.Level == level {
			return x.Footprint
		}
	}
	return 0
}

// level describes what m found.
func (s *sweeper) level(m smtopology.Matrix, it item) smtopology.Level {
	l := smtopology.Summarize(m)
	l.Level, l.Footprint = it.Level, s.footprint(it.Level)
	l.Unit, l.Provenance = "device ns per pass of the victim's block", s.provenance(smtopology.ICacheKernel)
	if it.Resource == smtopology.L2 {
		l.Unit, l.Provenance = "device ns per load of the victim's chain", s.provenance(smtopology.L2Kernel)
	}
	s.t.Logf("%s: %d of %d pairs measured, %d coupled, sets %v, nested %v, threshold %.4f (null spread %.4f), controls %d of %d, %d launches, %d discarded %v",
		l.Level, l.Pairs, l.PairsTotal, l.Coupled, l.Sets, l.Nested, l.Threshold, l.NullSpread, l.ControlsHit, l.Controls, l.Launches, l.Discards, l.DiscardReasons)
	return l
}

// limits measures, at each block size, one victim of the wide matrix
// against its strongest and weakest coupled interferers and one uncoupled
// interferer, and brackets where each becomes coupled. It also returns a
// block size at which the strongest is coupled and the weakest is not, or
// 0 if there is none.
func (s *sweeper) limits(wide smtopology.Matrix, wideKB int, sizes []int) ([]smtopology.Limit, int) {
	_, thr := wide.Threshold()
	coupled := wide.Coupled(thr)
	if len(coupled) == 0 {
		s.t.Logf("limit: nothing is coupled at %d KB per block", wideKB)
		return nil, 0
	}
	v := coupled[0].Victim
	var row []smtopology.Pair
	for _, p := range coupled {
		if p.Victim == v {
			row = append(row, p)
		}
	}
	slices.SortFunc(row, func(a, b smtopology.Pair) int {
		if wide.Cells[a].Ratio.Median > wide.Cells[b].Ratio.Median {
			return -1
		}
		return 1
	})
	pairs := []smtopology.Pair{{Victim: v, Interferer: v}, row[0]}
	what := []string{"control: one SM runs both blocks", "the victim's strongest coupled interferer at the widest level"}
	if len(row) > 1 {
		pairs = append(pairs, row[len(row)-1])
		what = append(what, "the victim's weakest coupled interferer at the widest level")
	}
	for _, p := range wide.Pairs() {
		if p.Victim == v && !p.Control() && !slices.Contains(row, p) {
			pairs = append(pairs, p)
			what = append(what, "an interferer uncoupled at the widest level")
			break
		}
	}
	var items []item
	for _, kb := range sizes {
		it := s.icache(kb)
		it.Pairs = pairs
		items = append(items, it)
	}
	s.run("limit", items)
	footprints := []int{s.footprint(s.icache(wideKB).Level)}
	ms := []smtopology.Matrix{wide}
	for _, it := range items {
		footprints = append(footprints, s.footprint(it.Level))
		ms = append(ms, smtopology.Reduce(s.all, it.Level))
	}
	kernel := map[int]int{footprints[0]: s.codeBytes[s.icache(wideKB).Level]}
	for i, it := range items {
		kernel[footprints[i+1]] = s.codeBytes[it.Level]
	}
	var out []smtopology.Limit
	for i, p := range pairs {
		l := smtopology.FindLimit(p, footprints, ms)
		for k := range l.Ratios {
			l.Ratios[k].Kernel = kernel[l.Ratios[k].Footprint]
		}
		l.What, l.Provenance = what[i], s.provenance(smtopology.ICacheKernel)
		out = append(out, l)
		s.t.Logf("limit %v (%s): uncoupled at %d bytes, coupled at %d; %v", p, l.What, l.Below, l.Above, l.Ratios)
	}
	split, best := 0, 0.0
	if len(row) > 1 {
		for i, m := range ms[1:] {
			_, thr := m.Threshold()
			strong, weak := m.Cells[row[0]].Ratio.Median, m.Cells[row[len(row)-1]].Ratio.Median
			if strong > thr && weak <= thr && strong > best {
				split, best = sizes[i], strong
			}
		}
	}
	return out, split
}

// child runs TestChild on j in a new process and returns its output.
func child(t *testing.T, dir string, j job) (string, error) {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(j)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "job.json")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	defer os.Remove(path)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, exe, "-test.run=^TestChild$", "-test.v")
	cmd.Env = append(os.Environ(), childEnv+"="+path)
	b, err := cmd.CombinedOutput()
	if err == nil && !bytes.Contains(b, []byte("--- PASS")) && !bytes.Contains(b, []byte("--- SKIP")) {
		err = fmt.Errorf("child did not pass")
	}
	return string(b), err
}

// TestChild is one process of TestDevice.
func TestChild(t *testing.T) {
	path := os.Getenv(childEnv)
	if path == "" {
		t.Skip("runs only as a child of TestDevice")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var j job
	if err := json.Unmarshal(data, &j); err != nil {
		t.Fatal(err)
	}
	dev := cudatest.Require(t)
	defer dev.Close()
	switch j.Mode {
	case "facts":
		data, err := json.MarshalIndent(readFacts(t, dev), "", "\t")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(j.Out, append(data, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
	case "run":
		runJob(t, dev, j)
	default:
		t.Fatalf("unknown mode %q", j.Mode)
	}
}

var moduleVersion = regexp.MustCompile(`\b\d+\.\d+(\.\d+)+\b`)

func readFacts(t *testing.T, dev *cuda.Device) Facts {
	f := Facts{Index: dev.Ordinal()}
	var err error
	if f.Device, err = dev.Name(); err != nil {
		t.Fatal(err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	f.Compute = fmt.Sprintf("%d.%d", major, minor)
	if f.SMs, err = dev.MultiprocessorCount(); err != nil {
		t.Fatal(err)
	}
	if f.L2Bytes, err = dev.Attribute(driver.DevAttrL2CacheSize); err != nil {
		t.Fatal(err)
	}
	if f.CUDADriver, err = driver.DriverGetVersion(); err != nil {
		t.Fatal(err)
	}
	if b, err := os.ReadFile("/proc/driver/nvidia/version"); err == nil {
		line, _, _ := strings.Cut(string(b), "\n")
		f.KernelDriver = moduleVersion.FindString(line)
	}
	a, b, err := nvrtc.Version()
	if err != nil {
		t.Fatal(err)
	}
	f.NVRTC = fmt.Sprintf("%d.%d", a, b)
	if cudagreen.Supported() == nil {
		dev.WithContext(func() error {
			if _, g, err := cudagreen.DeviceGranularity(dev.Raw()); err == nil {
				f.GreenMin, f.GreenAlign = g.Min, g.Alignment
			}
			return nil
		})
	}
	size := func(n int) int {
		c, err := nvrtcx.Compile(smtopology.Source(n, n), nvrtcx.WithDeviceArch(dev), nvrtcx.WithNoCache(), nvrtcx.WithNoLineInfo())
		if err != nil {
			t.Fatal(err)
		}
		bytes, err := smtopology.CodeBytes(c.CUBIN(), smtopology.ICacheKernel)
		if err != nil {
			t.Fatal(err)
		}
		return bytes
	}
	f.Skeleton = size(0)
	f.PerStmt = float64(size(1000)-f.Skeleton) / 2000

	// One block per SM is what every launch of the probe assumes; the
	// partition probe of package cudagreen says whether a launch of that
	// shape lands so. The kernels check each launch themselves.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	ctx, err := dev.PrimaryContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Release()
	probe, err := cudagreen.NewSMProbe(ctx.Raw(), f.SMs)
	if err != nil {
		t.Fatal(err)
	}
	defer probe.Close()
	if err := probe.Launch(0); err != nil {
		t.Fatal(err)
	}
	if f.Census, err = probe.Read(); err != nil {
		t.Fatal(err)
	}
	if spread, err := cudagreen.CheckSMSpread(f.Census, f.SMs); err != nil || len(spread.SMs) != f.SMs {
		t.Logf("a launch of %d blocks ran on %d SMs (%v): expect discards", f.SMs, len(spread.SMs), err)
	}
	return f
}

// A rig holds what every launch of a child needs.
type rig struct {
	t      *testing.T
	dev    *cuda.Device
	job    job
	stream *cuda.Stream
	out    cudamem.Slice[uint64]
	ctl    cudamem.Slice[uint32]
	chain  cudamem.Slice[uint32]
	flood  cudamem.Slice[uint32]
	zero   []uint64
	log    *smtopology.Log
	place  placement
}

func alloc[T any](r *rig, n int) cudamem.Slice[T] {
	s, err := cudamem.Alloc[T](r.dev, n)
	if err != nil {
		r.t.Fatal(err)
	}
	r.t.Cleanup(func() { r.dev.WithContext(s.Free) })
	return s
}

func runJob(t *testing.T, dev *cuda.Device, j job) {
	r := &rig{t: t, dev: dev, job: j, zero: make([]uint64, j.Facts.SMs*smtopology.OutWords)}
	var err error
	if r.stream, err = dev.NewStream(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.WithContext(r.stream.Close) })
	r.out = alloc[uint64](r, len(r.zero))
	r.ctl = alloc[uint32](r, 2)
	if r.log, err = smtopology.Create(j.Out); err != nil {
		t.Fatal(err)
	}
	defer r.log.Close()
	for _, it := range j.Items {
		r.item(it)
	}
	r.place.Process, r.place.Stage, r.place.Level = j.Process, j.Stage, j.Items[0].Level
	data, err := json.Marshal(r.place)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(j.Out+".placement", append(data, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
}

// module returns the kernel of an item, compiling its CUBIN if no earlier
// process left it in the job's directory, so every process of a sweep
// runs the same machine code.
func (r *rig) module(it item) (fn driver.Function, code int, sha string) {
	r.t.Helper()
	kernel := smtopology.ICacheKernel
	if it.Resource == smtopology.L2 {
		kernel = smtopology.L2Kernel
	}
	path := filepath.Join(r.job.Dir, it.Level+".cubin")
	cubin, err := os.ReadFile(path)
	if err != nil {
		c, err := nvrtcx.Compile(smtopology.Source(it.Stmts, it.Stmts), nvrtcx.WithDeviceArch(r.dev), nvrtcx.WithNoCache(), nvrtcx.WithNoLineInfo())
		if err != nil {
			r.t.Fatal(err)
		}
		cubin = c.CUBIN()
		if err := os.WriteFile(path+".tmp", cubin, 0o644); err != nil {
			r.t.Fatal(err)
		}
		if err := os.Rename(path+".tmp", path); err != nil {
			r.t.Fatal(err)
		}
	}
	if code, err = smtopology.CodeBytes(cubin, kernel); err != nil {
		r.t.Fatal(err)
	}
	var mod driver.Module
	err = r.dev.WithContext(func() error {
		var err error
		if mod, err = driver.ModuleLoadData(cubin); err != nil {
			return err
		}
		fn, err = mod.Function(kernel)
		return err
	})
	if err != nil {
		r.t.Fatal(err)
	}
	r.t.Cleanup(func() { r.dev.WithContext(mod.Close) })
	return fn, code, fmt.Sprintf("%x", sha256.Sum256(cubin))
}

// launch clears the control words and the output, launches fn on one
// block per SM, and returns what the blocks wrote.
func (r *rig) launch(fn driver.Function, args ...any) []uint64 {
	r.t.Helper()
	if err := r.ctl.CopyFromHost([]uint32{0, 0}); err != nil {
		r.t.Fatal(err)
	}
	if err := r.out.CopyFromHost(r.zero); err != nil {
		r.t.Fatal(err)
	}
	err := cudalaunch.Kernel(fn).Grid(uint32(r.job.Facts.SMs), 1, 1).Block(threads, 1, 1).On(r.stream).
		Launch(append([]any{r.out, r.ctl}, args...)...)
	if err != nil {
		r.t.Fatal(err)
	}
	if err := r.stream.Synchronize(nil); err != nil {
		r.t.Fatal(err)
	}
	got := make([]uint64, len(r.zero))
	if err := r.out.CopyToHost(got); err != nil {
		r.t.Fatal(err)
	}
	order := make([]int, r.job.Facts.SMs)
	for b := range order {
		order[b] = int(got[b*smtopology.OutWords]) - 1
	}
	if r.place.Order == nil {
		r.place.Order = order
	}
	r.place.Launches++
	if slices.Equal(order, r.place.Order) {
		r.place.Same++
	}
	return got
}

// item measures the pairs of one item: in order with the arms null,
// interfered, null in even processes, and all of it reversed in odd ones.
func (r *rig) item(it item) {
	f := r.job.Facts
	fn, code, sha := r.module(it)
	s := smtopology.Sample{
		Probe: "T1", Units: f.SMs, CodeBytes: code, CubinSHA256: sha,
		Driver: fmt.Sprintf("cuda %d; kernel module %s", f.CUDADriver, f.KernelDriver), Toolkit: "nvrtc " + f.NVRTC,
		Level: it.Level, Stage: r.job.Stage, Process: r.job.Process, Sample: r.job.Process,
	}
	var run func(p smtopology.Pair, kind int) []uint64
	nullNS := uint64(0)
	switch it.Resource {
	case smtopology.ICache:
		s.Unit, s.Footprint = "device ns per pass of the victim's block", code-f.Skeleton
		run = func(p smtopology.Pair, kind int) []uint64 {
			return r.launch(fn, uint32(0x1234567), int32(p.Victim), int32(p.Interferer), int32(kind), int32(icWarm), int32(icPasses), int32(icBound))
		}
	case smtopology.L2:
		lines := l2Streams * f.L2Bytes / smtopology.LineBytes
		s.Unit, s.Footprint = "device ns per load of the victim's chain", lines*smtopology.LineBytes
		if r.chain.Len() == 0 {
			r.chain = alloc[uint32](r, l2Nodes*smtopology.NodeBytes/4)
			if err := r.chain.CopyFromHost(smtopology.Chain(l2Nodes, sampleSeed)); err != nil {
				r.t.Fatal(err)
			}
			// Written, so that the memory is there to be read.
			r.flood = alloc[uint32](r, lines*smtopology.LineBytes/4)
			if err := r.flood.CopyFromHost(make([]uint32, r.flood.Len())); err != nil {
				r.t.Fatal(err)
			}
		}
		run = func(p smtopology.Pair, kind int) []uint64 {
			return r.launch(fn, r.chain, r.flood, int32(p.Victim), int32(p.Interferer), int32(kind), uint32(l2Nodes), uint32(lines), nullNS, int32(l2Bound))
		}
	default:
		r.t.Fatalf("unknown resource %q", it.Resource)
	}

	// The warmups run the interferer; the L2 null arm then idles for as
	// long as the interferer took.
	first := it.Pairs[0]
	if first.Control() && len(it.Pairs) > 1 {
		first = it.Pairs[1]
	}
	for range smtopology.Warmups {
		if l, why := smtopology.Decode(run(first, smtopology.KindResource), first, it.Resource); why == "" {
			nullNS = max(nullNS, uint64(l.InterfererNS))
		}
	}
	if it.Resource == smtopology.L2 && nullNS == 0 && !first.Control() {
		r.t.Fatalf("%s: no warmup of pair %v counted, so the null arm has no duration", it.Level, first)
	}

	pairs := slices.Clone(it.Pairs)
	arms := []string{smtopology.ArmNull, smtopology.ArmInterfered, smtopology.ArmNull2}
	if r.job.Process%2 == 1 {
		slices.Reverse(pairs)
		slices.Reverse(arms)
	}
	for _, p := range pairs {
		for _, arm := range arms {
			kind := smtopology.KindNull
			if arm == smtopology.ArmInterfered {
				kind = smtopology.KindResource
			}
			x := s
			x.Arm, x.Null, x.Kind = it.Level+"/"+arm, arm == smtopology.ArmNull2, arm
			x.Victim, x.Interferer = p.Victim, p.Interferer
			for try := range smtopology.MaxTries {
				l, why := smtopology.Decode(run(p, kind), p, it.Resource)
				x.NS, x.Discard = l.VictimNS, why
				x.Note = fmt.Sprintf("try=%d interferer_ns=%.0f interferer_units=%d", try, l.InterfererNS, l.InterfererUnits)
				if err := r.log.Write(x); err != nil {
					r.t.Fatal(err)
				}
				if why == "" {
					break
				}
			}
		}
	}
}
