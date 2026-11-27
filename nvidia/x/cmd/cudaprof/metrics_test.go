package main

import (
	"bytes"
	"cmp"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"io"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// stubMetrics is the counter backend of the stub agent's emulated range
// profiler (internal/cudainject/native/testcupti/cupti_range_profiler.h).
type stubMetrics struct {
	chips   []string // the chips known; STUB alone when empty
	version uint32   // the CUPTI version; the stub agent's, 27, when zero
	verErr  error    // Version fails
	noVer   bool     // Version reports zero
	chipErr error
	lacks   map[string]bool // counters the chip lacksOn, or every chip, does not offer
	lacksOn string
	passes  uint32
	clash   bool // every counter configures alone, no two together
}

func (b stubMetrics) Version() (uint32, error) {
	if b.noVer || b.verErr != nil {
		return 0, b.verErr
	}
	return cmp.Or(b.version, stubCUPTI), nil
}

// stubCUPTI is the version the emulated CUPTI reports
// (testcupti/cupti_version.h).
const stubCUPTI = 27

func (b stubMetrics) Chips() ([]string, error) {
	if b.chips != nil {
		return b.chips, b.chipErr
	}
	return []string{"STUB"}, b.chipErr
}

func (b stubMetrics) Plan(chip string, names []string) (metricsPlan, error) {
	for _, n := range names {
		if b.lacks[n] && (b.lacksOn == "" || b.lacksOn == chip) {
			return nil, errors.New("add metrics: CUPTI_ERROR_INVALID_PARAMETER\nsecond line")
		}
	}
	if b.clash && len(names) > 1 {
		return nil, errors.New("too many passes")
	}
	passes := b.passes
	if passes == 0 {
		passes = 1
	}
	return &stubPlan{names: names, passes: passes}, nil
}

type stubPlan struct {
	names     []string
	passes    uint32
	closed    int
	evaluated int
}

func (p *stubPlan) Configuration() ([]byte, uint) {
	config := append([]byte("STUBCFG\x00"), 0, 0, 0, 0)
	binary.LittleEndian.PutUint32(config[8:], p.passes)
	return config, uint(p.passes)
}

func (p *stubPlan) Evaluate(image []byte, rangeIndex uint) ([]float64, error) {
	p.evaluated++
	if len(image) < 24 || binary.LittleEndian.Uint32(image) != 0x49544d43 {
		return nil, errors.New("not a stub counter image")
	}
	n := int(binary.LittleEndian.Uint32(image[4:]))
	if len(image) < 24+8*n {
		return nil, errors.New("short stub counter image")
	}
	v := make([]float64, n)
	for i := range v {
		v[i] = math.Float64frombits(binary.LittleEndian.Uint64(image[24+8*i:]))
	}
	return v, nil
}

func (p *stubPlan) Close() error { p.closed++; return nil }

// stubValues is what the emulated profiler reports for a clean sample of
// symbol with n counters.
func stubValues(symbol string, n int) []float64 {
	h := fnv.New32a()
	h.Write([]byte(symbol))
	v := make([]float64, n)
	for i := range v {
		v[i] = float64(h.Sum32()%1000) + float64(i)/16
	}
	return v
}

func TestParseMetricsSpec(t *testing.T) {
	for _, tt := range []struct {
		spec string
		want []string
		err  string
	}{
		{"icache", metricSets["icache"], ""},
		{"icache,icache-l2", metricSets["icache-l2"], ""},
		{"smsp__inst_executed.sum", []string{metricInstructions}, ""},
		{"smsp__inst_executed.sum, icache", append([]string{metricInstructions}, metricSets["icache"][:6]...), ""},
		{"", nil, "empty name"},
		{"icache,", nil, "empty name"},
		{"icashe", nil, "neither a named set (icache, icache-l2) nor a counter name"},
		{"smsp__inst executed", nil, "neither a named set"},
	} {
		got, err := parseMetricsSpec(tt.spec)
		if tt.err != "" {
			if err == nil || !strings.Contains(err.Error(), tt.err) {
				t.Errorf("parseMetricsSpec(%q) = %q, %v; want error containing %q", tt.spec, got, err, tt.err)
			}
			continue
		}
		if err != nil || !reflect.DeepEqual(got, tt.want) {
			t.Errorf("parseMetricsSpec(%q) = %q, %v; want %q", tt.spec, got, err, tt.want)
		}
	}
}

func TestPrepareMetrics(t *testing.T) {
	icache := metricSets["icache"]
	for _, tt := range []struct {
		name        string
		backend     metricsBackend
		spec        string
		exclude     string
		source      string
		reason      string
		chip        string // the chip the agent turns out to have; STUB when empty
		names       []string
		unavailable []string
		request     string
		passes      string
		dirs        []string // the chip directories written; STUB alone when nil
	}{
		{name: "default", backend: stubMetrics{}, source: "default", reason: "off"},
		{name: "flag", backend: stubMetrics{passes: 2}, spec: "icache-l2", exclude: "^k[0-9]+$", source: "flag", names: metricSets["icache-l2"],
			request: "sets 3\nskip 1\nbudget_ppm 1000000\ngap 4096\nexclude ^k[0-9]+$\n", passes: "passes 2\n"},
		// Every chip gets its own directory, and a chip that lacks a
		// counter gets the rest of them; a chip whose name could not be a
		// directory gets none.
		{name: "two chips", backend: stubMetrics{chips: []string{"A1", "B_2", "../C"}, lacks: map[string]bool{metricIDCMisses: true}, lacksOn: "B_2"}, spec: "icache", source: "flag",
			chip: "B_2", names: append(append([]string{}, icache[:3]...), icache[4:]...), unavailable: []string{metricIDCMisses},
			request: "sets 3\nskip 1\nbudget_ppm 1000000\ngap 4096\n", dirs: []string{"A1", "B_2"}},
		{name: "one chip of two", backend: stubMetrics{chips: []string{"A1", "B_2"}, lacks: map[string]bool{metricInstructions: true}, lacksOn: "A1"}, spec: metricInstructions, source: "flag",
			chip: "B_2", names: []string{metricInstructions},
			request: "sets 3\nskip 1\nbudget_ppm 1000000\ngap 4096\n", dirs: []string{"B_2"}},
		{name: "no chip of two", backend: stubMetrics{chips: []string{"A1", "B_2"}, lacks: map[string]bool{metricInstructions: true}}, spec: metricInstructions, source: "flag",
			reason: "none of the 2 chips this CUPTI knows can be sampled as asked; for one: A1 offers none of the requested counters", unavailable: []string{metricInstructions}},
		{name: "version unknown", backend: stubMetrics{verErr: errors.New("cupti: cannot open libcupti\ndetail")}, spec: "icache", source: "flag", reason: "CUPTI version unknown: cupti: cannot open libcupti"},
		{name: "version zero", backend: stubMetrics{noVer: true}, spec: "icache", source: "flag", reason: "CUPTI version unknown: it reports none"},
		{name: "no chips", backend: stubMetrics{chips: []string{}}, spec: "icache", source: "flag", reason: "no chip to configure counters for: the backend configures no chip"},
		{name: "off", backend: stubMetrics{}, spec: "off", source: "flag", reason: "off"},
		{name: "on", backend: stubMetrics{}, spec: "on", source: "flag", names: icache,
			request: "sets 3\nskip 1\nbudget_ppm 1000000\ngap 4096\n"},
		{name: "bad spec", backend: stubMetrics{}, spec: "nonesuch", source: "flag", reason: `"nonesuch" is neither a named set (icache, icache-l2) nor a counter name`},
		{name: "no backend", spec: "icache", source: "flag", reason: "no counter backend"},
		{name: "no chip", backend: stubMetrics{chipErr: errors.New("cuda: no device\ndetail")}, spec: "icache", source: "flag", reason: "no chip to configure counters for: cuda: no device"},
		{name: "one unavailable", backend: stubMetrics{lacks: map[string]bool{metricIDCMisses: true}}, spec: "icache", source: "flag",
			names: append(append([]string{}, icache[:3]...), icache[4:]...), unavailable: []string{metricIDCMisses},
			request: "sets 3\nskip 1\nbudget_ppm 1000000\ngap 4096\n"},
		{name: "none available", backend: stubMetrics{lacks: map[string]bool{metricInstructions: true}}, spec: metricInstructions, source: "flag",
			reason: "STUB offers none of the requested counters", unavailable: []string{metricInstructions}},
		{name: "clash", backend: stubMetrics{clash: true}, spec: "icache", source: "flag", reason: "counters do not configure together: too many passes"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			m, out := prepareMetrics(tt.backend, dir, tt.spec, tt.exclude)
			defer m.abandon("")
			// Until an agent names its chip the request reports none.
			if m.Chip != "" || m.Names != nil || m.plan != nil {
				t.Errorf("chip %q, names %q before any agent reported", m.Chip, m.Names)
			}
			chip := cmp.Or(tt.chip, "STUB")
			if out != "" {
				if why := m.use(chip); why != "" {
					t.Fatalf("chip %s has no plan: %s", chip, why)
				}
			}
			if m.Source != tt.source || m.Reason != tt.reason || !reflect.DeepEqual(m.Names, tt.names) {
				t.Fatalf("source %q reason %q names %q; want %q, %q, %q", m.Source, m.Reason, m.Names, tt.source, tt.reason, tt.names)
			}
			var unavailable []string
			for _, u := range m.Unavailable {
				unavailable = append(unavailable, u.Name)
				if u.Error != "add metrics: CUPTI_ERROR_INVALID_PARAMETER" {
					t.Errorf("unavailable %s says %q, want the first line of the backend's error", u.Name, u.Error)
				}
			}
			if !reflect.DeepEqual(unavailable, tt.unavailable) {
				t.Errorf("unavailable = %q, want %q", unavailable, tt.unavailable)
			}
			if (out != "") != (tt.reason == "") {
				t.Fatalf("directory %q with reason %q: a request has a directory exactly when it has no reason", out, tt.reason)
			}
			if out == "" {
				if entries, _ := os.ReadDir(dir); len(entries) != 0 {
					t.Errorf("a request that was not made left %d entries", len(entries))
				}
				return
			}
			for name, want := range map[string]string{"request.txt": tt.request, chip + "/names.txt": strings.Join(tt.names, "\n") + "\n", chip + "/request.txt": cmp.Or(tt.passes, "passes 1\n")} {
				got, err := os.ReadFile(filepath.Join(out, name))
				if err != nil || string(got) != want {
					t.Errorf("%s = %q, %v; want %q", name, got, err, want)
				}
			}
			if entries, _ := os.ReadDir(dir); len(entries) != 1 {
				t.Errorf("the request wrote %d entries beside its own directory", len(entries)-1)
			}
			var dirs []string
			entries, _ := os.ReadDir(out)
			for _, e := range entries {
				if e.IsDir() {
					dirs = append(dirs, e.Name())
				}
			}
			want := tt.dirs
			if want == nil {
				want = []string{"STUB"}
			}
			if !reflect.DeepEqual(dirs, want) {
				t.Errorf("chip directories %q, want %q", dirs, want)
			}
			config, err := os.ReadFile(filepath.Join(out, chip, "config.bin"))
			if want, _ := m.plan.Configuration(); err != nil || !bytes.Equal(config, want) {
				t.Errorf("config.bin = %x, %v; want %x", config, err, want)
			}
		})
	}
}

// TestCaptureMetricsStubAgent runs the agent against the emulated range
// profiler, through runCapture, and checks what the capture reports.
func TestCaptureMetricsStubAgent(t *testing.T) {
	target := stubAgentTarget(t)
	const spec = "t__a.sum,t__b.sum,t__c.sum"
	type kernel struct {
		launches uint64
		sets     int
		state    string
		err      string
	}
	for _, tt := range []struct {
		name    string
		steps   []string
		passes  uint32
		spec    string
		exclude string
		gate    string
		env     []string
		chips   []string
		version uint32 // the controller's CUPTI version; the agent's when zero
		setErr  string // what every set says in place of values
		chip    string // the chip reported; STUB when a launch was sampled
		reason  string
		// poisoned is the teardown that failed, after which nothing
		// more is sampled, and retained the images then kept.
		poisoned string
		retained uint64
		sampled  uint64
		resets   uint64
		kernels  map[string]kernel
		check    func(t *testing.T, m *captureMetrics)
	}{
		{name: "one pass", steps: []string{"k0*5", "gemv*5", "attention*2"}, spec: spec, sampled: 7,
			kernels: map[string]kernel{"k0": {5, 3, "ok", ""}, "gemv": {5, 3, "ok", ""}, "attention": {2, 1, "ok", ""}}},
		{name: "capture range", steps: []string{"warmup*5", "+", "first*3", "-", "gap*5", "+", "second*3", "-", "tail*5"},
			spec: spec, gate: captureRangeProfilerAPI, sampled: 4,
			kernels: map[string]kernel{"first": {3, 2, "ok", ""}, "second": {3, 2, "ok", ""}}},
		// The profiler keeps one pass position: a second kernel sampled
		// between the two passes of the first would complete the first
		// kernel's cycle and both images would evaluate to NaN.
		{name: "two passes interleaved", steps: []string{"k0", "gemv", "k0", "gemv", "k0", "gemv", "k0", "gemv", "k0", "gemv", "k0", "gemv", "k0", "gemv", "k0", "gemv"}, passes: 2, spec: spec, sampled: 9,
			kernels: map[string]kernel{"k0": {8, 2, "ok", ""}, "gemv": {8, 2, "ok", ""}}},
		// A stop that fails may leave the range started and reaching
		// its image. The profiler is given up, with its image kept, and
		// gemv is not sampled.
		{name: "stop fails", steps: []string{"k0*3", "gemv*3"}, spec: spec, env: []string{"CUDAPROF_TEST_METRICS_FAIL=stop"}, sampled: 1,
			poisoned: "cuptiRangeProfilerStop: stub", retained: 1,
			reason:  "sampling stopped because the profiler could not be torn down, cuptiRangeProfilerStop: stub; the counter images it may still reach were kept",
			kernels: map[string]kernel{"k0": {2, 0, "failed", "cuptiRangeProfilerStop: stub"}}},
		// A SetConfig that fails leaves either image reachable. The
		// restart lets go of both, and gemv's SetConfig fails the same
		// way.
		{name: "setconfig fails", steps: []string{"k0*3", "gemv*3"}, spec: spec, env: []string{"CUDAPROF_TEST_METRICS_FAIL=setconfig"},
			chip:    "STUB",
			reason:  "the profiler refused every kernel it tried, first gemv: cuptiRangeProfilerSetConfig: stub",
			kernels: map[string]kernel{"k0": {3, 0, "failed", "cuptiRangeProfilerSetConfig: stub"}, "gemv": {3, 0, "failed", "cuptiRangeProfilerSetConfig: stub"}}},
		// ... and the restart's disable fails too: both images are
		// kept, the profiler is given up, and nothing more is called on
		// it.
		{name: "setconfig then disable fail", steps: []string{"k0*3", "gemv*3"}, spec: spec, env: []string{"CUDAPROF_TEST_METRICS_FAIL=setconfig,disable"},
			poisoned: "cuptiRangeProfilerDisable: stub", retained: 1, chip: "STUB",
			reason:  "sampling stopped because the profiler could not be torn down, cuptiRangeProfilerDisable: stub; the counter images it may still reach were kept",
			kernels: map[string]kernel{"k0": {2, 0, "failed", "cuptiRangeProfilerSetConfig: stub"}}},
		// The restart a discarded first pass makes cannot disable.
		{name: "failed launch in a first pass, disable fails", steps: []string{"k0", "!k0", "k0*4"}, passes: 2, spec: spec, env: []string{"CUDAPROF_TEST_METRICS_FAIL=disable"}, sampled: 1, resets: 1,
			poisoned: "cuptiRangeProfilerDisable: stub", retained: 1,
			reason:  "sampling stopped because the profiler could not be torn down, cuptiRangeProfilerDisable: stub; the counter images it may still reach were kept",
			kernels: map[string]kernel{"k0": {2, 0, "ok", ""}}},
		// The restart after an abandoned set cannot disable.
		{name: "abandoned set, disable fails", steps: []string{"k0*2", "gemv*4110"}, passes: 2, spec: spec, env: []string{"CUDAPROF_TEST_METRICS_FAIL=disable"}, sampled: 1, resets: 1,
			poisoned: "cuptiRangeProfilerDisable: stub", retained: 1,
			reason:  "sampling stopped because the profiler could not be torn down, cuptiRangeProfilerDisable: stub; the counter images it may still reach were kept",
			kernels: map[string]kernel{"k0": {2, 0, "ok", ""}, "gemv": {4097, 0, "ok", ""}}},
		// The restart after the profiler's pass position disagrees
		// cannot disable.
		{name: "pass position disagrees, disable fails", steps: []string{"k0*6"}, passes: 2, spec: spec, env: []string{"CUDAPROF_TEST_METRICS_FAIL=position,disable"}, sampled: 1, resets: 1,
			poisoned: "cuptiRangeProfilerDisable: stub", retained: 1,
			reason:  "sampling stopped because the profiler could not be torn down, cuptiRangeProfilerDisable: stub; the counter images it may still reach were kept",
			kernels: map[string]kernel{"k0": {2, 0, "failed", "passes complete before the configured count"}}},
		// A decode that fails keeps its image for the object; the
		// finalize's disable then fails, which keeps it to the end.
		{name: "decode then disable fail", steps: []string{"k0*3"}, spec: spec, env: []string{"CUDAPROF_TEST_METRICS_FAIL=decode,disable"}, sampled: 1,
			poisoned: "cuptiRangeProfilerDisable: stub", retained: 1,
			reason:  "sampling stopped because the profiler could not be torn down, cuptiRangeProfilerDisable: stub; the counter images it may still reach were kept",
			kernels: map[string]kernel{"k0": {3, 0, "failed", "cuptiRangeProfilerDecodeData: stub"}}},
		{name: "kernel the profiler refuses", steps: []string{"k0*5", "gemv*5", "attention*5"}, spec: spec, env: []string{"CUDAPROF_TEST_METRICS_REFUSE=gemv"}, sampled: 6,
			kernels: map[string]kernel{"k0": {5, 3, "ok", ""}, "gemv": {5, 0, "failed", "cuptiRangeProfilerStart: stub"}, "attention": {5, 3, "ok", ""}}},
		{name: "exclude", steps: []string{"k0*5", "gemv*5", "attention*5"}, spec: spec, exclude: "^(k[0-9]+|gemv)$", sampled: 3,
			kernels: map[string]kernel{"k0": {5, 0, "excluded", ""}, "gemv": {5, 0, "excluded", ""}, "attention": {5, 3, "ok", ""}}},
		{name: "failed launch", steps: []string{"k0", "!k0", "k0*4"}, spec: spec, sampled: 4,
			kernels: map[string]kernel{"k0": {6, 3, "ok", ""}},
			check: func(t *testing.T, m *captureMetrics) {
				if m.Kernels[0].Discarded != 1 {
					t.Errorf("discarded %d samples, want the one around the failed launch", m.Kernels[0].Discarded)
				}
			}},
		// k0's set is half collected when k0 stops launching. After the
		// request's gap the profiler is restarted and gemv is sampled.
		{name: "abandoned set", steps: []string{"k0*2", "gemv*4110"}, passes: 2, spec: spec, sampled: 7, resets: 1,
			kernels: map[string]kernel{"k0": {2, 0, "ok", ""}, "gemv": {4110, 3, "ok", ""}},
			check: func(t *testing.T, m *captureMetrics) {
				for _, k := range m.Kernels {
					if k.Name == "k0" && k.Abandoned != 1 {
						t.Errorf("k0 abandoned %d sets, want 1", k.Abandoned)
					}
				}
			}},
		// A launch the driver fails inside the first of two passes leaves
		// that pass empty; the set starts over rather than keep it.
		{name: "failed launch in a first pass", steps: []string{"k0", "!k0", "k0*4"}, passes: 2, spec: spec, sampled: 5, resets: 1,
			kernels: map[string]kernel{"k0": {6, 2, "ok", ""}},
			check: func(t *testing.T, m *captureMetrics) {
				if m.Kernels[0].Discarded != 1 {
					t.Errorf("discarded %d samples, want the one around the failed launch", m.Kernels[0].Discarded)
				}
			}},
		// A profiler whose pass position is not the one the agent counted
		// reports the last pass early. The kernel is given up, not decoded.
		{name: "pass position disagrees", steps: []string{"k0*6"}, passes: 2, spec: spec, env: []string{"CUDAPROF_TEST_METRICS_FAIL=position"}, sampled: 1, resets: 1,
			reason:  "the profiler refused every kernel it tried, first k0: passes complete before the configured count",
			kernels: map[string]kernel{"k0": {6, 0, "failed", "passes complete before the configured count"}}},
		{name: "other context", steps: []string{"k0*3", "@2", "gemv*3", "@1", "attention*3"}, spec: spec, sampled: 4,
			kernels: map[string]kernel{"k0": {3, 2, "ok", ""}, "gemv": {3, 0, "ok", ""}, "attention": {3, 2, "ok", ""}},
			check: func(t *testing.T, m *captureMetrics) {
				if got := m.Processes[0].OtherContext; got != 2 {
					t.Errorf("%d launches counted on another context, want gemv's 2 past its first", got)
				}
			}},
		// The sampler stops counting when it gives up: k0's second launch
		// is the first it tried to sample.
		{name: "profiler will not initialize", steps: []string{"k0*5"}, spec: spec, env: []string{"CUDAPROF_TEST_METRICS_FAIL=initialize"},
			reason: "cuptiProfilerInitialize: stub", kernels: map[string]kernel{"k0": {2, 0, "ok", ""}}},
		// The agent cannot learn its chip, so it has no configuration to
		// take.
		{name: "chip name refused", steps: []string{"k0*5"}, spec: spec, env: []string{"CUDAPROF_TEST_METRICS_FAIL=chip"},
			reason: "cuptiDeviceGetChipName: stub", kernels: map[string]kernel{"k0": {2, 0, "ok", ""}}},
		// The target's chip is one the controller's CUPTI did not list.
		{name: "chip not listed", steps: []string{"k0*5"}, spec: spec, env: []string{"CUDAPROF_TEST_METRICS_CHIP=OTHER"}, chip: "OTHER",
			reason:  "the loaded CUPTI did not list the target's chip, OTHER, so nothing was configured for it; the controller wrote no configuration for this chip",
			kernels: map[string]kernel{"k0": {2, 0, "ok", ""}}},
		// A chip name that would leave the request directory is not used
		// as one.
		{name: "chip name is a path", steps: []string{"k0*5"}, spec: spec, env: []string{"CUDAPROF_TEST_METRICS_CHIP=../STUB"},
			reason: "chip name is not letters, digits and underscores", kernels: map[string]kernel{"k0": {2, 0, "ok", ""}}},
		// The agent takes the directory of the chip it finds, not the
		// first one written.
		{name: "second of two chips", steps: []string{"k0*5"}, spec: spec, chips: []string{"STUB", "OTHER"}, env: []string{"CUDAPROF_TEST_METRICS_CHIP=OTHER"}, chip: "OTHER", sampled: 3,
			kernels: map[string]kernel{"k0": {5, 3, "ok", ""}}},
		// The controller's CUPTI is not the one the target sampled under,
		// so the images are kept from its evaluator.
		{name: "controller on another CUPTI", steps: []string{"k0*5"}, spec: spec, version: 130500, sampled: 3,
			setErr:  "counter image is from chip STUB under CUPTI 27; this capture evaluates STUB under CUPTI 130500",
			kernels: map[string]kernel{"k0": {5, 3, "ok", ""}}},
		// What the profiler's setup costs is counted with the first
		// sample, not with the later ones the budget is charged.
		{name: "setup is the first sample's", steps: []string{"k0*5"}, spec: spec, env: []string{"CUDAPROF_TEST_METRICS_INIT_MS=40"}, sampled: 3,
			kernels: map[string]kernel{"k0": {5, 3, "ok", ""}},
			check: func(t *testing.T, m *captureMetrics) {
				if m.FirstNanos < 40e6 || m.SpentNanos < m.FirstNanos || m.SpentNanos-m.FirstNanos >= 40e6 {
					t.Errorf("first %v of %v spent; want the 40 ms of setup in the first and not in the rest", time.Duration(m.FirstNanos), time.Duration(m.SpentNanos))
				}
			}},
		// --metrics=on opts in to the default icache set without budget delay.
		{name: "on does not wait", steps: []string{"k0*50"}, spec: "on", sampled: 3,
			kernels: map[string]kernel{"k0": {50, 3, "ok", ""}},
			check: func(t *testing.T, m *captureMetrics) {
				if m.Source != "flag" || m.Requested != metricsDefault || m.Processes[0].BudgetSkips != 0 {
					t.Errorf("source %q, requested %q, %d launches declined by the budget; want flag, %s and 0", m.Source, m.Requested, m.Processes[0].BudgetSkips, metricsDefault)
				}
			}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			backend := stubMetrics{passes: tt.passes, chips: tt.chips, version: tt.version}
			var stdout bytes.Buffer
			result, err := runCapture(t.Context(), captureOptions{
				command:        append([]string{target, "metrics"}, tt.steps...),
				Env:            append([]string{"PATH=" + os.Getenv("PATH")}, tt.env...),
				NoInject:       true,
				CaptureRange:   tt.gate,
				Metrics:        tt.spec,
				MetricsExclude: tt.exclude,
				metricsBackend: backend,
				Stdout:         &stdout,
				DrainTimeout:   time.Second,
			})
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(stdout.String(), `"range_violations":0,`) {
				t.Errorf("harness output %q, want no range violations", stdout.String())
			}
			if m := result.Metrics; m != nil && len(m.Processes) == 1 {
				if p := m.Processes[0]; p.ProfilerPoisoned != tt.poisoned || p.RetainedImages != tt.retained {
					t.Errorf("profiler poisoned by %q with %d images kept, want %q and %d", p.ProfilerPoisoned, p.RetainedImages, tt.poisoned, tt.retained)
				}
			}
			// Counters never decide the capture.
			if result.TargetExitCode != 0 || result.CaptureError != "" {
				t.Fatalf("target exit %d, capture error %q", result.TargetExitCode, result.CaptureError)
			}
			m := result.Metrics
			if m == nil {
				t.Fatal("no metrics in the result")
			}
			if m.plan != nil || m.chips != nil {
				t.Error("the plans were not released")
			}
			wantChip := tt.chip
			if wantChip == "" && tt.sampled > 0 {
				wantChip = "STUB"
			}
			if wantNames := wantChip == "STUB" || wantChip != "" && tt.sampled > 0; m.Chip != wantChip || wantNames != (len(m.Names) > 0) {
				t.Errorf("chip %q with names %q, want chip %q and names exactly when it is one the backend configured", m.Chip, m.Names, wantChip)
			}
			if m.Reason != tt.reason || m.Sampled != tt.sampled || m.Resets != tt.resets {
				t.Errorf("reason %q, sampled %d, resets %d; want %q, %d, %d", m.Reason, m.Sampled, m.Resets, tt.reason, tt.sampled, tt.resets)
			}
			// No sampled launch is left in what the capture projects.
			kernelRecords := 0
			for _, a := range result.Activities {
				if a.Subtype != "kernel" {
					continue
				}
				kernelRecords++
				for _, p := range m.Processes {
					for _, id := range p.SampledCorrelationIDs {
						if a.Process == p.PID && uint64(a.Correlation) == id {
							t.Errorf("sampled launch %d of process %d is still in the capture's records", id, p.PID)
						}
					}
				}
			}
			t.Logf("%d kernel records kept, set aside %+v", kernelRecords, m.SetAside)
			var seen uint64
			for _, k := range tt.kernels {
				seen += k.launches
			}
			if m.LaunchesSeen != seen {
				t.Errorf("launches seen %d, want %d", m.LaunchesSeen, seen)
			}
			if len(m.Kernels) != len(tt.kernels) {
				t.Fatalf("%d kernels, want %d: %+v", len(m.Kernels), len(tt.kernels), m.Kernels)
			}
			var sets uint64
			for _, k := range m.Kernels {
				want, ok := tt.kernels[k.Name]
				if !ok {
					t.Errorf("unexpected kernel %q", k.Name)
					continue
				}
				if k.Launches != want.launches || len(k.Sets) != want.sets || k.State != want.state || k.Error != want.err {
					t.Errorf("%s: launches %d, sets %d, state %q, error %q; want %+v", k.Name, k.Launches, len(k.Sets), k.State, k.Error, want)
				}
				for i, s := range k.Sets {
					sets++
					if tt.setErr != "" {
						if s.Error != tt.setErr || s.Values != nil {
							t.Errorf("%s set %d = %v (%q), want no values and %q", k.Name, i, s.Values, s.Error, tt.setErr)
						}
						continue
					}
					if s.Error != "" || !reflect.DeepEqual(s.Values, stubValues(k.Name, len(m.Names))) {
						t.Errorf("%s set %d = %v (%q), want %v", k.Name, i, s.Values, s.Error, stubValues(k.Name, len(m.Names)))
					}
				}
			}
			if m.Sets != sets {
				t.Errorf("sets %d, want the %d listed", m.Sets, sets)
			}
			if len(m.Processes) != 1 || uint64(len(m.Processes[0].SampledCorrelationIDs)) != tt.sampled {
				t.Errorf("processes %+v: want one, naming %d sampled launches", m.Processes, tt.sampled)
			}
			if got := result.NativeKnobs["CUDAPROF_METRICS"]; got.Value != m.dir || got.Source != "launcher" {
				t.Errorf("CUDAPROF_METRICS receipt %+v, want the request directory %q", got, m.dir)
			}
			if tt.check != nil {
				tt.check(t, m)
			}
		})
	}
}

// TestCaptureMetricsStreamCapture launches kernels into a stream that is
// capturing a CUDA graph, as a serve step built by stream capture does. The
// sampler must leave those launches alone: they run nothing, and sampling
// one synchronizes the context, which the driver refuses inside a capture
// and answers by invalidating it.
func TestCaptureMetricsStreamCapture(t *testing.T) {
	target := stubAgentTarget(t)
	for _, tt := range []struct {
		name     string
		steps    []string
		sampled  uint64
		captured uint64
	}{
		// k0's first launch is skipped as every kernel's is; the four
		// captured launches would otherwise be the three sampled.
		{name: "captured launches", steps: []string{"k0", "^k0*4", "$", "k0*4"}, sampled: 3, captured: 4},
		// A run whose every launch is captured samples nothing and never
		// sets the profiler up.
		{name: "only captured", steps: []string{"^k0*5", "$"}, sampled: 0, captured: 4},
		// The launches go to a stream that is not capturing while another
		// stream is. Sampling one would still synchronize the context,
		// which invalidates the other stream's capture.
		{name: "capture on another stream", steps: []string{"k0", "[", "k0*4", "]", "k0*4"}, sampled: 3, captured: 4},
	} {
		t.Run(tt.name, func(t *testing.T) {
			h, p := runMetricsSteps(t, target, tt.steps)
			if h.Violations != 0 {
				t.Errorf("%d calls a capture refuses were made while the stream captured, want 0", h.Violations)
			}
			if p.Sampled != tt.sampled || p.Captured != tt.captured {
				t.Errorf("sampled %d, captured %d; want %d, %d", p.Sampled, p.Captured, tt.sampled, tt.captured)
			}
		})
	}
}

// TestCaptureMetricsCaptureRace begins a capture on a second thread while
// the sampler takes a launch on the first, at the points where the two
// used to overlap: a begin inside the driver, whose capture is open before
// its exit callback says so, and a begin after the sampler has decided to
// take a launch, before its synchronize or while its sample is open. The
// harness runs the begin at that point, so each case is the one schedule,
// not a chance of it. The begin must either keep the sampler out or wait
// for its sample to end.
func TestCaptureMetricsCaptureRace(t *testing.T) {
	target := stubAgentTarget(t)
	for _, tt := range []struct {
		name     string
		steps    []string
		sampled  uint64
		captured uint64
		waits    uint64
		timeouts uint64
		abandons uint64
		env      []string
		poisoned string // the teardown that failed
		retained uint64
	}{
		// The raced launch is declined, as is the one after it while
		// the capture is open.
		{name: "begin in flight", steps: []string{"k0", "{k0", "k0", "]", "k0*4"}, sampled: 3, captured: 2},
		// The raced launch is sampled and the begin waits for its
		// sample; the launch after it finds the capture open.
		{name: "begin before the sample starts", steps: []string{"k0", "}k0", "k0", "]", "k0*4"}, sampled: 3, captured: 1, waits: 1},
		{name: "begin while the sample is open", steps: []string{"k0", "|k0", "k0", "]", "k0*4"}, sampled: 3, captured: 1, waits: 1},
		// The begin gives up waiting while the sample is open and opens
		// its capture. The sample is abandoned without its stop's
		// synchronize. Nothing is sampled while the capture is open;
		// after it ends a restart ends the dropped range and k0 is
		// sampled again.
		{name: "begin times out while the sample is open", steps: []string{"k0", "?k0", "k0", "]", "k0*4"}, sampled: 4, captured: 0, waits: 1, timeouts: 1, abandons: 1},
		// The agent finalizes while the begin waits, which releases it.
		// The open sample is abandoned, not stopped.
		{name: "shutdown while a begin waits", steps: []string{"k0", "#k0"}, sampled: 1, captured: 0, waits: 1, abandons: 1},
		// The dropped sample's image is kept while its range is started.
		// gemv's first launch, with no capture open, restarts the
		// profiler, and both kernels are sampled after it.
		{name: "a sample after a drop", steps: []string{"k0", "?k0", "]", "gemv*4", "k0*4"}, sampled: 7, captured: 0, waits: 1, timeouts: 1, abandons: 1},
		// The finalize releases the begin while the sampler is inside
		// its synchronize. The begin waits for the sampler's lock before
		// its capture opens.
		{name: "shutdown while the sampler synchronizes", steps: []string{"k0", "&k0"}, sampled: 1, captured: 0, waits: 1, abandons: 1},
		// The restart that ends the dropped range cannot disable: the
		// dropped image stays kept, and nothing more is sampled or
		// called on the profiler.
		{name: "a sample after a drop, disable fails", steps: []string{"k0", "?k0", "]", "gemv*4", "k0*4"}, sampled: 1, captured: 0, waits: 1, timeouts: 1, abandons: 1,
			env: []string{"CUDAPROF_TEST_METRICS_FAIL=disable"}, poisoned: "cuptiRangeProfilerDisable: stub", retained: 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			h, p := runMetricsSteps(t, target, tt.steps, tt.env...)
			if h.RaceHooks != 1 || h.RaceUnresolved != 0 {
				t.Fatalf("race ran %d times with %d waits timed out, want once and none", h.RaceHooks, h.RaceUnresolved)
			}
			if h.Violations != 0 {
				t.Errorf("%d calls a capture refuses were made while a stream captured, want 0", h.Violations)
			}
			if p.Sampled != tt.sampled || p.Captured != tt.captured {
				t.Errorf("sampled %d, captured %d; want %d, %d", p.Sampled, p.Captured, tt.sampled, tt.captured)
			}
			if p.CaptureWaits != tt.waits || p.CaptureWaitTimeouts != tt.timeouts {
				t.Errorf("%d begins waited for the sampler and %d gave up, want %d and %d", p.CaptureWaits, p.CaptureWaitTimeouts, tt.waits, tt.timeouts)
			}
			if p.CaptureAbandons != tt.abandons {
				t.Errorf("%d samples abandoned, want %d", p.CaptureAbandons, tt.abandons)
			}
			if p.ProfilerPoisoned != tt.poisoned || p.RetainedImages != tt.retained {
				t.Errorf("profiler poisoned by %q with %d images kept, want %q and %d", p.ProfilerPoisoned, p.RetainedImages, tt.poisoned, tt.retained)
			}
		})
	}
}

// metricsHarness is the metrics scenario's result line.
type metricsHarness struct {
	Fired           int `json:"fired"`
	Violations      int `json:"capture_violations"`
	RangeViolations int `json:"range_violations"`
	RaceHooks       int `json:"race_hooks"`
	RaceUnresolved  int `json:"race_unresolved"`
}

// runMetricsSteps runs the stub agent's metrics scenario with steps under
// the counter sampler and returns its result line and its one process.
func runMetricsSteps(t *testing.T, target string, steps []string, env ...string) (metricsHarness, metricsProcess) {
	t.Helper()
	var stdout, stderr bytes.Buffer
	result, err := runCapture(t.Context(), captureOptions{
		command:        append([]string{target, "metrics"}, steps...),
		Env:            append([]string{"PATH=" + os.Getenv("PATH")}, env...),
		NoInject:       true,
		Metrics:        "on",
		metricsBackend: stubMetrics{},
		Stdout:         &stdout,
		Stderr:         &stderr,
		DrainTimeout:   time.Second,
	})
	if err != nil || result.TargetExitCode != 0 || result.CaptureError != "" {
		t.Fatalf("err %v, exit %d, capture error %q, stdout %q, stderr %q", err, result.TargetExitCode, result.CaptureError, stdout.String(), stderr.String())
	}
	var h metricsHarness
	lines := strings.Split(strings.TrimSpace(stdout.String()), "\n")
	if err := json.Unmarshal([]byte(lines[len(lines)-1]), &h); err != nil || !strings.Contains(lines[len(lines)-1], `"range_violations"`) {
		t.Fatalf("harness output %q: %v", stdout.String(), err)
	}
	// The emulated profiler saw a started range configured or started
	// again, or its image freed.
	if h.RangeViolations != 0 {
		t.Errorf("%d range violations, want 0", h.RangeViolations)
	}
	m := result.Metrics
	if m == nil || len(m.Processes) != 1 {
		t.Fatalf("metrics %+v, want one process", m)
	}
	return h, m.Processes[0]
}

// TestCaptureMetricsOffExportsZero checks the two ways a capture hands the
// agent no request: --metrics=off and a request that could not be met.
func TestCaptureMetricsOffExportsZero(t *testing.T) {
	target := stubAgentTarget(t)
	for _, tt := range []struct {
		name, spec, reason string
		backend            metricsBackend
	}{
		{"default", "", "off", stubMetrics{}},
		{"off", "off", "off", stubMetrics{}},
		{"no chip", "icache", "no chip to configure counters for: no device", stubMetrics{chipErr: errors.New("no device")}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			result, err := runCapture(t.Context(), captureOptions{
				command: []string{target, "metrics", "k0*5"}, Env: []string{"PATH=" + os.Getenv("PATH")},
				NoInject: true, Metrics: tt.spec, metricsBackend: tt.backend, Stdout: io.Discard, DrainTimeout: time.Second,
			})
			if err != nil || result.TargetExitCode != 0 || result.CaptureError != "" {
				t.Fatalf("err %v, exit %d, capture error %q", err, result.TargetExitCode, result.CaptureError)
			}
			m := result.Metrics
			if m == nil || m.Reason != tt.reason || m.LaunchesSeen != 0 || len(m.Kernels) != 0 {
				t.Errorf("metrics %+v, want only reason %q", m, tt.reason)
			}
			if got := result.NativeKnobs["CUDAPROF_METRICS"]; got.Value != "0" {
				t.Errorf("CUDAPROF_METRICS = %q, want 0", got.Value)
			}
		})
	}
}

// writeAgentMetrics writes one agent report and its counter images.
func writeAgentMetrics(t *testing.T, dir string, pid int, report map[string]any, images map[int][]byte) {
	t.Helper()
	report["pid"], report["generation"], report["version"] = pid, 7, 1
	data, err := json.Marshal(report)
	if err != nil {
		t.Fatal(err)
	}
	base := filepath.Join(dir, fmt.Sprintf("metrics-%d-7", pid))
	if err := os.WriteFile(base+".json", data, 0o600); err != nil {
		t.Fatal(err)
	}
	for i, image := range images {
		if err := os.WriteFile(fmt.Sprintf("%s-%d.cdi", base, i), image, 0o600); err != nil {
			t.Fatal(err)
		}
	}
}

// stubImage is a counter image file as the agent writes it under the
// emulated CUPTI on chip STUB, holding values.
func stubImage(values ...float64) []byte {
	return counterImageFile("STUB", stubCUPTI, rawStubImage(values...))
}

// counterImageFile heads image with what produced it.
func counterImageFile(chip string, cupti uint32, image []byte) []byte {
	file := make([]byte, 56, 56+len(image))
	copy(file, "CUDAPCDI")
	binary.LittleEndian.PutUint32(file[8:], 1)
	binary.LittleEndian.PutUint32(file[12:], cupti)
	copy(file[16:48], chip)
	binary.LittleEndian.PutUint64(file[48:], uint64(len(image)))
	return append(file, image...)
}

// rawStubImage is an emulated counter image holding values.
func rawStubImage(values ...float64) []byte {
	image := make([]byte, 24+8*len(values))
	binary.LittleEndian.PutUint32(image, 0x49544d43)
	binary.LittleEndian.PutUint32(image[4:], uint32(len(values)))
	for i, v := range values {
		binary.LittleEndian.PutUint64(image[24+8*i:], math.Float64bits(v))
	}
	return image
}

// TestParseCounterImage checks that a counter image file is taken only
// with a whole header that agrees with the file.
func TestParseCounterImage(t *testing.T) {
	good := counterImageFile("GB20B", 130500, []byte{1, 2, 3})
	edit := func(f func(b []byte) []byte) []byte { return f(bytes.Clone(good)) }
	for _, tt := range []struct {
		name string
		data []byte
		err  string
	}{
		{name: "good", data: good},
		{name: "empty", err: "not a counter image file"},
		{name: "bare image", data: rawStubImage(1, 2), err: "not a counter image file"},
		{name: "header alone", data: good[:56], err: "holds 0 image bytes, its header says 3"},
		{name: "cut short", data: good[:57], err: "holds 1 image bytes, its header says 3"},
		{name: "trailing bytes", data: append(bytes.Clone(good), 0), err: "holds 4 image bytes, its header says 3"},
		{name: "header version", data: edit(func(b []byte) []byte { b[8] = 2; return b }), err: "header version 2, want 1"},
		{name: "no chip", data: edit(func(b []byte) []byte { clear(b[16:48]); return b }), err: "names no chip or no CUPTI version"},
		{name: "no version", data: edit(func(b []byte) []byte { clear(b[12:16]); return b }), err: "names no chip or no CUPTI version"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			chip, version, image, err := cudaprof.ParseNativeCounterImage(tt.data)
			if tt.err != "" {
				if err == nil || !strings.Contains(err.Error(), tt.err) || image != nil {
					t.Fatalf("image %x, err %v; want no image and an error containing %q", image, err, tt.err)
				}
				return
			}
			if err != nil || chip != "GB20B" || version != 130500 || !bytes.Equal(image, []byte{1, 2, 3}) {
				t.Errorf("chip %q, version %d, image %x, err %v", chip, version, image, err)
			}
		})
	}
}

// TestEvaluateRefusesForeignImage checks that an image another chip or
// another CUPTI produced, or a file with no header, never reaches the
// evaluator: CUPTI does not check what it is given.
func TestEvaluateRefusesForeignImage(t *testing.T) {
	dir := t.TempDir()
	plan := &stubPlan{names: []string{"a"}}
	m := &captureMetrics{Names: plan.names, dir: dir, plan: plan, Chip: "STUB", cupti: stubCUPTI}
	raw := rawStubImage(4)
	for _, tt := range []struct {
		name string
		data []byte
		err  string
	}{
		{name: "other chip", data: counterImageFile("OTHER", stubCUPTI, raw), err: "counter image is from chip OTHER under CUPTI 27; this capture evaluates STUB under CUPTI 27"},
		{name: "other CUPTI", data: counterImageFile("STUB", 130500, raw), err: "counter image is from chip STUB under CUPTI 130500; this capture evaluates STUB under CUPTI 27"},
		{name: "no header", data: raw, err: "not a counter image file: it does not start with the header that says what produced it"},
		{name: "cut short", data: counterImageFile("STUB", stubCUPTI, raw)[:60], err: "counter image file holds 4 image bytes, its header says 32"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			path := filepath.Join(dir, "image.cdi")
			if err := os.WriteFile(path, tt.data, 0o600); err != nil {
				t.Fatal(err)
			}
			before := plan.evaluated
			v, why := m.evaluate(path, 1)
			if v != nil || why != tt.err {
				t.Errorf("values %v, error %q; want none and %q", v, why, tt.err)
			}
			if plan.evaluated != before {
				t.Error("the image reached the evaluator")
			}
		})
	}
	path := filepath.Join(dir, "own.cdi")
	if err := os.WriteFile(path, stubImage(4), 0o600); err != nil {
		t.Fatal(err)
	}
	if v, why := m.evaluate(path, 1); why != "" || !reflect.DeepEqual(v, []float64{4}) {
		t.Errorf("the capture's own image: values %v, error %q", v, why)
	}
}

// TestCollectMetricsChips checks that the capture reports the chip its
// first agent names, with that chip's counters, and gives no values to a
// process that sampled on another chip or on one the controller could not
// configure.
func TestCollectMetricsChips(t *testing.T) {
	// An agent has a set only if it found its chip's configuration.
	report := func(chip string, sampled bool) map[string]any {
		r := map[string]any{"chip": chip, "launches": 4, "kernels": []map[string]any{{"index": 1, "name": "k0", "launches": 4, "state": "ok"}}}
		switch {
		case sampled:
			r["starts"], r["sets"] = 1, []map[string]any{{"image": 0, "kernel": 1, "ranges": 1, "ns": 100}}
		case chip != "":
			r["reason"] = "the controller wrote no configuration for this chip"
		}
		return r
	}
	backend := stubMetrics{chips: []string{"A1", "B_2", "C3"}, lacks: map[string]bool{metricInstructions: true}, lacksOn: "C3"}
	for _, tt := range []struct {
		name        string
		chips       []string // one process each, in pid order
		chip        string
		names       int
		unavailable int
		errors      []string // one for each process that has a set
		reason      string
	}{
		{name: "one chip", chips: []string{"B_2"}, chip: "B_2", names: 1, errors: []string{""}},
		{name: "process without a sample first", chips: []string{"", "B_2"}, chip: "B_2", names: 1, errors: []string{""}},
		{name: "two chips", chips: []string{"A1", "B_2", "A1"}, chip: "A1", names: 1,
			errors: []string{"", "sampled on chip B_2; this capture reports the counters of A1", ""}},
		{name: "chip the request does not configure", chips: []string{"C3"}, chip: "C3", unavailable: 1,
			reason: "C3 offers none of the requested counters; the controller wrote no configuration for this chip"},
		{name: "chip not listed", chips: []string{"Z9"}, chip: "Z9",
			reason: "the loaded CUPTI did not list the target's chip, Z9, so nothing was configured for it; the controller wrote no configuration for this chip"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			m, out := prepareMetrics(backend, t.TempDir(), metricInstructions, "")
			if out == "" {
				t.Fatalf("no request: %s", m.Reason)
			}
			for i, chip := range tt.chips {
				writeAgentMetrics(t, out, 100+i, report(chip, m.chips[chip] != nil && m.chips[chip].plan != nil), map[int][]byte{0: counterImageFile(chip, stubCUPTI, rawStubImage(float64(100+i)))})
			}
			m.collect(nil)
			if m.Chip != tt.chip || len(m.Names) != tt.names || len(m.Unavailable) != tt.unavailable || m.Reason != tt.reason {
				t.Errorf("chip %q, names %q, unavailable %v, reason %q; want %q, %d names, %d unavailable, %q", m.Chip, m.Names, m.Unavailable, m.Reason, tt.chip, tt.names, tt.unavailable, tt.reason)
			}
			if len(m.Kernels) != 1 || len(m.Kernels[0].Sets) != len(tt.errors) {
				t.Fatalf("kernels %+v, want k0 with %d sets", m.Kernels, len(tt.errors))
			}
			for i, set := range m.Kernels[0].Sets {
				if set.Error != tt.errors[i] || (set.Error == "") != reflect.DeepEqual(set.Values, []float64{float64(set.PID)}) {
					t.Errorf("set %d = %v, error %q; want error %q and the process's value exactly without one", i, set.Values, set.Error, tt.errors[i])
				}
			}
			if m.plan != nil || m.chips != nil {
				t.Error("the plans were not released")
			}
		})
	}
}

// TestCollectMetrics reads two processes' reports and joins them to the
// capture's activity records.
func TestCollectMetrics(t *testing.T) {
	dir := t.TempDir()
	plan := &stubPlan{names: []string{"a", "b"}}
	m := &captureMetrics{Names: plan.names, dir: dir, plan: plan, Chip: "STUB", cupti: stubCUPTI}
	kernels := []map[string]any{
		{"index": 3, "name": "k0", "launches": 10, "state": "ok", "discarded": 1},
		{"index": 9, "name": "gemv", "launches": 4, "state": "failed", "failed_op": "cuptiRangeProfilerStart", "failed_message": "CUPTI_ERROR_UNKNOWN"},
		{"index": 11, "name": "attention", "launches": 6, "state": "ok"},
	}
	writeAgentMetrics(t, dir, 100, map[string]any{
		"launches": 20, "starts": 5, "resets": 1, "spent_ns": 900, "first_start_ns": 400, "budget_skips": 2, "kernels": kernels,
		"sets": []map[string]any{
			{"image": 0, "kernel": 3, "ranges": 1, "ns": 100},
			{"image": 1, "kernel": 11, "ranges": 1, "ns": 110},
			{"image": 2, "kernel": 3, "ranges": 1, "ns": 120},  // NaN
			{"image": 3, "kernel": 11, "ranges": 1, "ns": 130}, // file missing
			{"image": 4, "kernel": 11, "ranges": 0, "ns": 140}, // the agent could not write it
			{"image": 5, "kernel": 77, "ranges": 1, "ns": 150}, // names no kernel
		},
		"sampled_correlation_ids": []uint64{5, 9},
	}, map[int][]byte{0: stubImage(1, 2), 1: stubImage(3, 4), 2: stubImage(5, math.NaN()), 5: stubImage(9, 9)})
	writeAgentMetrics(t, dir, 200, map[string]any{
		"launches": 3, "starts": 1, "spent_ns": 50, "first_start_ns": 50,
		"kernels": []map[string]any{{"index": 0, "name": "k0", "launches": 3, "state": "ok"}},
		"sets":    []map[string]any{{"image": 0, "kernel": 0, "ranges": 1, "ns": 50}},
	}, map[int][]byte{0: stubImage(7, 8)})
	activities := []captureActivity{
		{Subtype: "kernel", Name: "k0", Valid: true, Start: 100, End: 150, ModuleSHA256: "aa"},
		{Subtype: "kernel", Name: "k0", Valid: true, Start: 200, End: 260, ModuleSHA256: "aa"},
		{Subtype: "kernel", Name: "k0", Valid: false, Start: 300, End: 900, ModuleSHA256: "aa"},
		{Subtype: "kernel", Name: "attention", Valid: true, Start: 300, End: 600, ModuleSHA256: "aa"},
		{Subtype: "kernel", Name: "attention", Valid: true, Start: 700, End: 800, ModuleSHA256: "bb"},
		{Subtype: "kernel", Name: "unsampled", Valid: true, Start: 900, End: 1000},
		{Subtype: "memcpy", Name: "k0", Valid: true, Start: 0, End: 5000},
	}
	m.collect(activities)
	if plan.closed != 1 || m.plan != nil {
		t.Errorf("plan closed %d times and still held: %v", plan.closed, m.plan != nil)
	}
	want := &captureMetrics{
		Chip: "STUB", cupti: stubCUPTI,
		Names: plan.names, LaunchesSeen: 23, Sampled: 6, Sets: 6, Resets: 1, SpentNanos: 950, FirstNanos: 400, KernelNanos: 610,
		// The records below carry no process or correlation id, so
		// neither sampled launch has a record to set aside.
		SetAside: &metricsSetAside{Unmatched: 2},
		Processes: []metricsProcess{
			{PID: 100, Generation: 7, Launches: 20, Sampled: 5, Sets: 5, BudgetSkips: 2, SampledCorrelationIDs: []uint64{5, 9}},
			{PID: 200, Generation: 7, Launches: 3, Sampled: 1, Sets: 1},
		},
		Kernels: []kernelMetrics{
			// Two module digests: none is named.
			{Name: "attention", Launches: 6, Records: 2, Nanos: 400, State: "ok", Sets: []metricSet{
				{PID: 100, Values: []float64{3, 4}, Nanos: 110},
				{PID: 100, Nanos: 130, Error: "open " + filepath.Join(dir, "metrics-100-7-3.cdi") + ": no such file or directory"},
				{PID: 100, Nanos: 140, Error: "the agent did not write the counter image"},
			}},
			{Name: "k0", Launches: 13, Records: 2, Nanos: 110, ModuleSHA256: "aa", State: "ok", Discarded: 1, Sets: []metricSet{
				{PID: 100, Values: []float64{1, 2}, Nanos: 100},
				{PID: 100, Nanos: 120, Error: "b evaluates to NaN"},
				{PID: 200, Values: []float64{7, 8}, Nanos: 50},
			}},
			{Name: "gemv", Launches: 4, State: "failed", Error: "cuptiRangeProfilerStart: CUPTI_ERROR_UNKNOWN"},
		},
	}
	m.dir = ""
	if !reflect.DeepEqual(m, want) {
		got, _ := json.MarshalIndent(m, "", " ")
		wantJSON, _ := json.MarshalIndent(want, "", " ")
		t.Errorf("collected\n%s\nwant\n%s", got, wantJSON)
	}
}

func TestCollectMetricsReasons(t *testing.T) {
	for _, tt := range []struct {
		name   string
		write  func(t *testing.T, dir string)
		reason string
	}{
		{"no report", func(t *testing.T, dir string) {}, "the agent wrote no counter report"},
		{"agent reason", func(t *testing.T, dir string) {
			writeAgentMetrics(t, dir, 1, map[string]any{"reason": "the loaded CUPTI has no range profiler"}, nil)
			writeAgentMetrics(t, dir, 2, map[string]any{"reason": "the loaded CUPTI has no range profiler"}, nil)
		}, "the loaded CUPTI has no range profiler"},
		{"no launches", func(t *testing.T, dir string) { writeAgentMetrics(t, dir, 1, map[string]any{}, nil) }, "the target launched no kernel the sampler saw"},
		{"budget", func(t *testing.T, dir string) {
			writeAgentMetrics(t, dir, 1, map[string]any{"launches": 9, "budget_skips": 8}, nil)
		}, "no kernel was sampled within the request's budget"},
		{"too few launches", func(t *testing.T, dir string) { writeAgentMetrics(t, dir, 1, map[string]any{"launches": 9}, nil) }, "no kernel was launched often enough to sample"},
		{"every kernel refused", func(t *testing.T, dir string) {
			writeAgentMetrics(t, dir, 1, map[string]any{"launches": 9, "budget_skips": 3, "kernels": []map[string]any{
				{"index": 1, "name": "k0", "launches": 5, "state": "ok"},
				{"index": 2, "name": "gemv", "launches": 4, "state": "failed", "failed_op": "cuptiRangeProfilerStart", "failed_message": "CUPTI_ERROR_UNKNOWN"},
			}}, nil)
		}, "the profiler refused every kernel it tried, first gemv: cuptiRangeProfilerStart: CUPTI_ERROR_UNKNOWN"},
		{"damaged report", func(t *testing.T, dir string) {
			if err := os.WriteFile(filepath.Join(dir, "metrics-1-7.json"), []byte("{"), 0o600); err != nil {
				t.Fatal(err)
			}
		}, "metrics-1-7.json: unexpected end of JSON input"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			tt.write(t, dir)
			m := &captureMetrics{dir: dir, plan: &stubPlan{}, Chip: "STUB", cupti: stubCUPTI}
			m.collect(nil)
			if m.Reason != tt.reason {
				t.Errorf("reason %q, want %q", m.Reason, tt.reason)
			}
		})
	}
}

// testCubin is a 64-bit ELF image with the named sections and sizes and
// nothing else.
func testCubin(sections map[string]uint64) []byte {
	names := []byte{0}
	type section struct {
		name uint32
		size uint64
	}
	var list []section
	for _, n := range []string{".text.k0", ".nv.constant0.k0", ".nv.constant2.k0", ".text.gemv", ".nv.info", ".text.other"} {
		if size, ok := sections[n]; ok {
			list = append(list, section{uint32(len(names)), size})
			names = append(names, n...)
			names = append(names, 0)
		}
	}
	shstr := uint32(len(names))
	names = append(names, ".shstrtab\x00"...)
	var b bytes.Buffer
	b.Write([]byte{0x7f, 'E', 'L', 'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0})
	le := binary.LittleEndian
	put := func(v any) { binary.Write(&b, le, v) }
	put(uint16(2))   // ET_EXEC
	put(uint16(190)) // EM_CUDA
	put(uint32(1))
	put(uint64(0))               // entry
	put(uint64(0))               // phoff
	put(uint64(64 + len(names))) // shoff
	put(uint32(0))               // flags
	put(uint16(64))              // ehsize
	put(uint16(0))               // phentsize
	put(uint16(0))               // phnum
	put(uint16(64))              // shentsize
	put(uint16(len(list) + 2))   // shnum
	put(uint16(len(list) + 1))   // shstrndx
	b.Write(names)
	header := func(name, typ uint32, offset, size uint64) {
		put(name)
		put(typ)
		put(uint64(0)) // flags
		put(uint64(0)) // addr
		put(offset)
		put(size)
		put(uint32(0)) // link
		put(uint32(0)) // info
		put(uint64(1)) // addralign
		put(uint64(0)) // entsize
	}
	header(0, 0, 0, 0)
	for _, s := range list {
		header(s.name, 8, 0, s.size) // SHT_NOBITS: a size with no bytes behind it
	}
	header(shstr, 3, 64, uint64(len(names)))
	return b.Bytes()
}

func TestKernelSectionBytes(t *testing.T) {
	got := kernelSectionBytes(testCubin(map[string]uint64{".text.k0": 131072, ".nv.constant0.k0": 96, ".nv.constant2.k0": 32, ".text.gemv": 4096, ".nv.info": 500}))
	want := map[string][2]uint64{"k0": {131072, 128}, "gemv": {4096, 0}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("kernelSectionBytes = %v, want %v", got, want)
	}
	if got := kernelSectionBytes([]byte("not an image")); got != nil {
		t.Errorf("kernelSectionBytes of garbage = %v, want nil", got)
	}
}

func icacheTestCapture(m *captureMetrics) *cudaprof.Capture {
	cap := testCapture(map[string][]byte{
		"module-0000.cubin": testCubin(map[string]uint64{".text.k0": 204800, ".nv.constant0.k0": 512, ".text.gemv": 2048}),
	}, map[string]any{"metrics": m})
	cap.Modules = []cudaprof.Module{{ID: "module-0000", ImageSHA256: "aa", Code: cudaprof.CodeFiles{CUBIN: "module-0000.cubin"}}}
	return cap
}

func TestIcacheReport(t *testing.T) {
	// no-instruction, warps active, idc requests, idc misses, gcc requests,
	// gcc misses, instructions
	m := &captureMetrics{
		Chip: "STUB", Names: metricSets["icache"], LaunchesSeen: 1000, Sampled: 5, SpentNanos: 45e6, KernelNanos: 1000,
		Unavailable: []metricUnavailable{{Name: "dram__bytes_read.sum", Error: "CUPTI_ERROR_INVALID_PARAMETER"}},
		Kernels: []kernelMetrics{
			{Name: "k0", Launches: 600, Nanos: 750, ModuleSHA256: "aa", State: "ok", Sets: []metricSet{
				{Values: []float64{400, 1000, 5000, 4000, 800, 200, 100000}},
				{Values: []float64{100, 1000, 5000, 1000, 800, 0, 100000}},
				{Error: "smsp__inst_executed.sum evaluates to NaN"},
				{Values: []float64{300, 1000, 5000, 3000, 0, 0, 100000}},
				{Values: []float64{200, 1000, 5000, 2000, 800, 80, 100000}},
			}},
			{Name: "gemv", Launches: 300, Nanos: 250, ModuleSHA256: "aa", State: "ok", Sets: []metricSet{
				{Values: []float64{0, 2000, 241, 240, 0, 0, 1200000}},
			}},
			{Name: "attention", Launches: 100, ModuleSHA256: "cc", State: "failed", Error: "cuptiRangeProfilerStart: CUPTI_ERROR_UNKNOWN"},
		},
	}
	r, err := icacheReport(icacheTestCapture(m), regexp.MustCompile(""))
	if err != nil {
		t.Fatal(err)
	}
	f := func(v float64) *float64 { return &v }
	u := func(v uint64) *uint64 { return &v }
	want := []IcacheStat{
		{Kernel: "k0", Launches: 600, Sets: 4, State: "ok", Error: "smsp__inst_executed.sum evaluates to NaN", TimeShare: f(0.75), CodeBytes: u(204800), ConstantBytes: u(512),
			Cold: &IcacheRatios{NoInstruction: f(0.4), IDCMiss: f(0.8), IDCRequests: f(5000), IDCMPKI: f(40), GCCMiss: f(0.25), GCCRequests: f(800), GCCMPKI: f(2)},
			// The median of the three later sets, each field over the
			// sets that have it: the set with no code-cache requests has
			// no miss rate, and contributes none.
			Warm:   &IcacheRatios{NoInstruction: f(0.2), IDCMiss: f(0.4), IDCRequests: f(5000), IDCMPKI: f(20), GCCMiss: f(0.05), GCCRequests: f(800), GCCMPKI: f(0)},
			Values: [][]float64{m.Kernels[0].Sets[0].Values, m.Kernels[0].Sets[1].Values, m.Kernels[0].Sets[3].Values, m.Kernels[0].Sets[4].Values}},
		{Kernel: "gemv", Launches: 300, Sets: 1, State: "ok", TimeShare: f(0.25), CodeBytes: u(2048), ConstantBytes: u(0),
			Cold:   &IcacheRatios{NoInstruction: f(0), IDCMiss: f(240.0 / 241), IDCRequests: f(241), IDCMPKI: f(0.2), GCCRequests: f(0), GCCMPKI: f(0)},
			Values: [][]float64{m.Kernels[1].Sets[0].Values}},
		{Kernel: "attention", Launches: 100, State: "failed", Error: "cuptiRangeProfilerStart: CUPTI_ERROR_UNKNOWN"},
	}
	if !reflect.DeepEqual(r.Kernels, want) {
		got, _ := json.MarshalIndent(r.Kernels, "", " ")
		wantJSON, _ := json.MarshalIndent(want, "", " ")
		t.Errorf("kernels\n%s\nwant\n%s", got, wantJSON)
	}
	var b strings.Builder
	if err := r.write(&b); err != nil {
		t.Fatal(err)
	}
	const table = `counters on STUB from 5 of 1000 launches (45.0 ms sampling)
cold = a kernel's earliest sample, warm = median of the rest; MPKI = misses per 1000 instructions executed
unavailable on STUB: dram__bytes_read.sum (CUPTI_ERROR_INVALID_PARAMETER)
KERNEL     LAUNCHES  SETS  TIME%  CODE KB  CONST KB  NO-INST% cold  warm   IDC MPKI cold  warm    GCC MPKI cold  warm   NOTE
k0         600       4     75.00  200.0    0.5       40.00          20.00  40.000         20.000  2.000          0.000  smsp__inst_executed.sum evaluates to NaN
gemv       300       1     25.00  2.0      0.0       0.00           -      0.200          -       0.000          -
attention  100       0     -      -        -         -              -      -              -       -              -      cuptiRangeProfilerStart: CUPTI_ERROR_UNKNOWN
`
	if b.String() != table {
		t.Errorf("table\n%s\nwant\n%s", b.String(), table)
	}

	r, err = icacheReport(icacheTestCapture(m), regexp.MustCompile("^gemv$"))
	if err != nil || len(r.Kernels) != 1 || r.Kernels[0].Kernel != "gemv" {
		t.Errorf("-grep ^gemv$ gave %+v, %v", r.Kernels, err)
	}
}

// TestIcacheReportMissingCounter checks that a ratio whose counter the chip
// lacks is absent, in the JSON and in the table, and not zero.
func TestIcacheReportMissingCounter(t *testing.T) {
	names := []string{metricNoInstruction, metricWarpsActive, metricIDCRequests, metricInstructions}
	m := &captureMetrics{Chip: "STUB", Names: names, LaunchesSeen: 10, Sampled: 1, Unavailable: []metricUnavailable{{Name: metricIDCMisses, Error: "no"}},
		Kernels: []kernelMetrics{{Name: "k0", Launches: 10, State: "ok", Sets: []metricSet{{Values: []float64{10, 100, 50, 1000}}}}}}
	r, err := icacheReport(icacheTestCapture(m), regexp.MustCompile(""))
	if err != nil {
		t.Fatal(err)
	}
	first := r.Kernels[0].Cold
	if first == nil || first.NoInstruction == nil || *first.NoInstruction != 0.1 {
		t.Fatalf("first = %+v, want a no-instruction share of 0.1", first)
	}
	if first.IDCMiss != nil || first.IDCMPKI != nil || first.GCCMiss != nil || first.GCCMPKI != nil || first.GCCRequests != nil {
		t.Errorf("first = %+v: ratios of counters that were not collected must be absent", first)
	}
	data, _ := json.Marshal(r.Kernels[0].Cold)
	if string(data) != `{"no_instruction":0.1}` {
		t.Errorf("JSON %s, want only the no-instruction share", data)
	}
	var b strings.Builder
	r.write(&b)
	lines := strings.Split(strings.TrimSpace(b.String()), "\n")
	if got, want := strings.Fields(lines[len(lines)-1]), strings.Fields("k0 10 1 - - - 10.00 - - - - -"); !reflect.DeepEqual(got, want) {
		t.Errorf("row %q, want %q: an absent ratio prints as a dash", got, want)
	}
}

func TestIcacheReportNoCounters(t *testing.T) {
	for _, tt := range []struct {
		name string
		m    *captureMetrics
		want string
	}{
		{"off", &captureMetrics{Reason: "off"}, "no counters: off\n"},
		{"no request", nil, "no counters: the capture records no counter request; it predates counters or ran without an agent\n"},
		// A run too short to sample still lists what launched, under its
		// reason and not under a chip no agent named.
		{"nothing sampled", &captureMetrics{Reason: "no kernel was sampled within the request's budget", LaunchesSeen: 600,
			Kernels: []kernelMetrics{{Name: "k0", Launches: 600, State: "ok"}}},
			"no counters from 600 launches: no kernel was sampled within the request's budget\n" +
				"cold = a kernel's earliest sample, warm = median of the rest; MPKI = misses per 1000 instructions executed\n" +
				"KERNEL  LAUNCHES  SETS  TIME%  CODE KB  CONST KB  NO-INST% cold  warm  IDC MPKI cold  warm  GCC MPKI cold  warm  NOTE\n" +
				"k0      600       0     -      -        -         -              -     -              -     -              -\n"},
		// An agent that sampled nothing and gave no reason still gets a
		// header that says so.
		{"nothing sampled, no reason", &captureMetrics{LaunchesSeen: 7},
			"no counters from 7 launches: no launch was sampled\n" +
				"cold = a kernel's earliest sample, warm = median of the rest; MPKI = misses per 1000 instructions executed\n" +
				"KERNEL  LAUNCHES  SETS  TIME%  CODE KB  CONST KB  NO-INST% cold  warm  IDC MPKI cold  warm  GCC MPKI cold  warm  NOTE\n"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cap := testCapture(nil, map[string]any{"outcome": "collected"})
			if tt.m != nil {
				cap = icacheTestCapture(tt.m)
			}
			r, err := icacheReport(cap, regexp.MustCompile(""))
			if err != nil {
				t.Fatal(err)
			}
			var b strings.Builder
			r.write(&b)
			if b.String() != tt.want {
				t.Errorf("wrote %q, want %q", b.String(), tt.want)
			}
		})
	}
}

func TestIcacheCommand(t *testing.T) {
	path := filepath.Join(t.TempDir(), "capture.pprof")
	m := &captureMetrics{Chip: "STUB", Names: metricSets["icache"], LaunchesSeen: 9, Sampled: 1, KernelNanos: 10,
		Kernels: []kernelMetrics{{Name: "k0", Launches: 9, Nanos: 10, ModuleSHA256: "aa", State: "ok", Sets: []metricSet{{Values: []float64{1, 10, 5, 1, 4, 2, 1000}}}}}}
	writeTestCaptureFile(t, path, icacheTestCapture(m))
	var b bytes.Buffer
	if err := runIcacheCommand([]string{"-json", path}, &b); err != nil {
		t.Fatal(err)
	}
	var r IcacheReport
	if err := json.Unmarshal(b.Bytes(), &r); err != nil {
		t.Fatalf("%v\n%s", err, b.String())
	}
	if r.Capture != path || len(r.Kernels) != 1 || r.Kernels[0].CodeBytes == nil || *r.Kernels[0].CodeBytes != 204800 || *r.Kernels[0].Cold.GCCMPKI != 2 {
		t.Errorf("report %s", b.String())
	}
	if err := runIcacheCommand([]string{"-grep", "(", path}, io.Discard); err == nil || !strings.Contains(err.Error(), "-grep") {
		t.Errorf("bad -grep: %v", err)
	}
	if err := runIcacheCommand(nil, io.Discard); err == nil || err.Error() != icacheUsage {
		t.Errorf("no arguments: %v", err)
	}
}

func TestCaptureMetricsFlags(t *testing.T) {
	o, err := parseCaptureArgs([]string{"--metrics", "icache-l2,smsp__cycles_active.avg", "--metrics-exclude=^k[0-9]+$", "--no-inject", "-o", "x", "--", "target"})
	if err != nil || o.Metrics != "icache-l2,smsp__cycles_active.avg" || o.MetricsExclude != "^k[0-9]+$" {
		t.Errorf("options %q %q, %v", o.Metrics, o.MetricsExclude, err)
	}
	for _, v := range []string{"off", "on"} {
		if o, err := parseCaptureArgs([]string{"--metrics=" + v, "--no-inject", "-o", "x", "--", "target"}); err != nil || o.Metrics != v {
			t.Errorf("--metrics=%s: %q, %v", v, o.Metrics, err)
		}
	}
	for _, tt := range []struct{ arg, want string }{
		{"--metrics=nonesuch", `invalid --metrics: "nonesuch" is neither`},
		{"--metrics-exclude=(", "invalid --metrics-exclude"},
		{"--metrics-exclude=a\nb", "line break"},
	} {
		if _, err := parseCaptureArgs([]string{tt.arg, "--no-inject", "-o", "x", "--", "target"}); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%q: %v, want error containing %q", tt.arg, err, tt.want)
		}
	}
	help := captureHelp()
	for _, name := range append(metricSetNames(), "--metrics <sets>", "--metrics-exclude <re>", "cudaprof icache") {
		if !strings.Contains(help, name) {
			t.Errorf("capture help does not mention %s", name)
		}
	}
}

// TestMetricsSetAside plants a capture in which one launch of k0 was
// sampled and took 9000 ns where the others take 10: left in, it and the
// launches beside it would move the kernel's mean and, with few launches,
// its median, and the profiler's own kernel would appear as a kernel of
// the workload. It checks that exactly the records carrying a sampled
// launch's id and the kernel launch either side of them leave the
// projection.
func TestMetricsSetAside(t *testing.T) {
	kernel := func(pid uint64, corr uint32, start, end uint64) captureActivity {
		return captureActivity{Process: pid, Subtype: "kernel", Name: "k0", Valid: true, Correlation: corr, Start: start, End: end}
	}
	base := []captureActivity{
		kernel(10, 1, 100, 110),
		kernel(10, 2, 200, 210),
		kernel(10, 3, 300, 9300), // sampled
		// The profiler's own kernel, on another stream under the sampled
		// launch's correlation id.
		{Process: 10, Subtype: "kernel", Name: "WaitNs", Valid: true, Correlation: 3, Stream: 6, Start: 9350, End: 9390},
		{Process: 10, Subtype: "kernel", Name: "k0", Correlation: 4, Start: 9400, End: 9425}, // not valid: no time
		kernel(10, 5, 9500, 9510),
		kernel(10, 6, 9600, 9720), // ends after the launch that follows it
		kernel(10, 7, 9700, 9710),
		// Not kernels of process 10: a copy with a sampled launch's
		// correlation id, and another process's launch with the same id.
		{Process: 10, Subtype: "memcpy", Valid: true, Correlation: 3, Start: 9300, End: 9390},
		kernel(11, 3, 300, 310),
	}
	corrs := func(as []captureActivity) string {
		var b strings.Builder
		for _, a := range as {
			fmt.Fprintf(&b, "%d/%s%d ", a.Process, a.Subtype[:1], a.Correlation)
		}
		return strings.TrimSpace(b.String())
	}
	for _, tt := range []struct {
		name      string
		processes []metricsProcess
		kept      string
		aside     *metricsSetAside
	}{
		{name: "nothing sampled", processes: []metricsProcess{{PID: 10}},
			kept: "10/k1 10/k2 10/k3 10/k3 10/k4 10/k5 10/k6 10/k7 10/m3 11/k3"},
		{name: "one in the middle", processes: []metricsProcess{{PID: 10, SampledCorrelationIDs: []uint64{3}}},
			kept:  "10/k1 10/k5 10/k6 10/k7 10/m3 11/k3",
			aside: &metricsSetAside{Records: 4, Nanos: 10 + 9000 + 40, Sampled: 1, ProfilerRecords: 1, Windows: []metricsWindow{{10, 200, 9425}}}},
		{name: "both processes at once", processes: []metricsProcess{{PID: 10, SampledCorrelationIDs: []uint64{3}}, {PID: 11, SampledCorrelationIDs: []uint64{3}}},
			kept:  "10/k1 10/k5 10/k6 10/k7 10/m3",
			aside: &metricsSetAside{Records: 5, Nanos: 10 + 9000 + 40 + 10, Sampled: 2, ProfilerRecords: 1, Windows: []metricsWindow{{10, 200, 9425}, {11, 300, 310}}}},
		{name: "first and last have one neighbour", processes: []metricsProcess{{PID: 10, SampledCorrelationIDs: []uint64{7, 1}}},
			kept:  "10/k3 10/k3 10/k4 10/k5 10/m3 11/k3",
			aside: &metricsSetAside{Records: 4, Nanos: 10 + 10 + 120 + 10, Sampled: 2, Windows: []metricsWindow{{10, 100, 210}, {10, 9600, 9720}}}},
		{name: "adjacent samples merge", processes: []metricsProcess{{PID: 10, SampledCorrelationIDs: []uint64{3, 4}}},
			kept:  "10/k1 10/k6 10/k7 10/m3 11/k3",
			aside: &metricsSetAside{Records: 5, Nanos: 10 + 9000 + 40 + 10, Sampled: 2, ProfilerRecords: 1, Windows: []metricsWindow{{10, 200, 9510}}}},
		{name: "two generations of one process, one id twice", processes: []metricsProcess{{PID: 10, SampledCorrelationIDs: []uint64{3}}, {PID: 10, Generation: 2, SampledCorrelationIDs: []uint64{3, 6}}},
			kept:  "10/k1 10/m3 11/k3",
			aside: &metricsSetAside{Records: 7, Nanos: 10 + 9000 + 40 + 10 + 120 + 10, Sampled: 2, ProfilerRecords: 1, Windows: []metricsWindow{{10, 200, 9425}, {10, 9500, 9720}}}},
		{name: "the other process", processes: []metricsProcess{{PID: 11, SampledCorrelationIDs: []uint64{3}}},
			kept:  "10/k1 10/k2 10/k3 10/k3 10/k4 10/k5 10/k6 10/k7 10/m3",
			aside: &metricsSetAside{Records: 1, Nanos: 10, Sampled: 1, Windows: []metricsWindow{{11, 300, 310}}}},
		{name: "a sampled launch with no record", processes: []metricsProcess{{PID: 10, SampledCorrelationIDs: []uint64{99, 5}}},
			kept:  "10/k1 10/k2 10/k3 10/k3 10/k7 10/m3 11/k3",
			aside: &metricsSetAside{Records: 3, Nanos: 10 + 120, Sampled: 1, Unmatched: 1, Windows: []metricsWindow{{10, 9400, 9720}}}},
		{name: "a truncated list", processes: []metricsProcess{{PID: 10, SampledIDsTruncated: true}},
			kept:  "10/k1 10/k2 10/k3 10/k3 10/k4 10/k5 10/k6 10/k7 10/m3 11/k3",
			aside: &metricsSetAside{Incomplete: true}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			// Out of start order, as a capture's records can be.
			activities := append(append([]captureActivity{}, base[5:]...), base[:5]...)
			before := corrs(activities)
			m := &captureMetrics{Processes: tt.processes}
			kept := append([]captureActivity{}, m.setAside(activities)...)
			sort.SliceStable(kept, func(i, j int) bool {
				a, b := kept[i], kept[j]
				if a.Process != b.Process {
					return a.Process < b.Process
				}
				if a.Subtype != b.Subtype {
					return a.Subtype < b.Subtype
				}
				return a.Correlation < b.Correlation
			})
			if got := corrs(kept); got != tt.kept {
				t.Errorf("kept %s, want %s", got, tt.kept)
			}
			if !reflect.DeepEqual(m.SetAside, tt.aside) {
				t.Errorf("set aside %+v, want %+v", m.SetAside, tt.aside)
			}
			if got := corrs(activities); got != before {
				t.Errorf("the caller's records were rewritten: %s", got)
			}
		})
	}
}

// TestCollectSetsSampledAside checks that collect returns the records left
// after the sampled launches are set aside, and joins kernel time from
// those alone.
func TestCollectSetsSampledAside(t *testing.T) {
	dir := t.TempDir()
	m := &captureMetrics{dir: dir, plan: &stubPlan{names: []string{"a"}}, Names: []string{"a"}, Chip: "STUB", cupti: stubCUPTI}
	writeAgentMetrics(t, dir, 10, map[string]any{
		"launches": 5, "starts": 1, "sampled_correlation_ids": []uint64{3},
		"kernels": []map[string]any{{"index": 0, "name": "k0", "launches": 5, "state": "ok"}},
		"sets":    []map[string]any{{"image": 0, "kernel": 0, "ranges": 1, "ns": 9000}},
	}, map[int][]byte{0: stubImage(7)})
	var activities []captureActivity
	for i, d := range []uint64{10, 10, 9000, 25, 10} {
		activities = append(activities, captureActivity{Process: 10, Subtype: "kernel", Name: "k0", Valid: true, Correlation: uint32(i + 1), Start: uint64(i) * 10000, End: uint64(i)*10000 + d})
	}
	// Two launches of a replayed graph: counted, never sampled.
	activities = append(activities,
		captureActivity{Process: 10, Subtype: "kernel", Name: "gemv", Valid: true, GraphID: 4, Correlation: 40, Start: 90000, End: 90007},
		captureActivity{Process: 10, Subtype: "kernel", Name: "gemv", Valid: true, GraphID: 4, Correlation: 40, Start: 90010, End: 90017},
		captureActivity{Process: 10, Subtype: "memcpy", Valid: true, GraphID: 4, Correlation: 40, Start: 90020, End: 90030})
	kept := m.collect(activities)
	if m.GraphRecords != 2 || !strings.HasPrefix(m.GraphNote, "no counters for the 2 kernel launches of CUDA graph replays") {
		t.Errorf("graph records %d, note %q; want 2 and a note naming them", m.GraphRecords, m.GraphNote)
	}
	kept = kept[:2]
	if len(kept) != 2 || kept[0].Correlation != 1 || kept[1].Correlation != 5 {
		t.Fatalf("collect kept %+v, want launches 1 and 5", kept)
	}
	if m.SetAside == nil || m.SetAside.Records != 3 || m.KernelNanos != 34 || len(m.Kernels) != 1 || m.Kernels[0].Nanos != 20 || m.Kernels[0].Records != 2 {
		t.Errorf("set aside %+v, kernel ns %d, kernels %+v; want 3 records aside and 20 ns over 2 records left", m.SetAside, m.KernelNanos, m.Kernels)
	}
	data, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	if want := `"set_aside":{"records":3,"nanos":9035,"sampled":1,"windows":[{"process":10,"start":10000,"end":30025}]}`; !strings.Contains(string(data), want) {
		t.Errorf("status %s lacks %s", data, want)
	}
	if note := projectionNotes(captureResult{Metrics: m}); !strings.Contains(note, "set aside 3 kernel record(s) (9.035µs)") || !strings.Contains(note, "1 launch(es) sampled") {
		t.Errorf("projection note %q does not report the records set aside", note)
	}
}

// TestProjectionNotesMetricsCost checks that the headline reports what
// counters cost the capture, in total and by part, whether or not a launch
// was sampled, and says nothing when they were off.
func TestProjectionNotesMetricsCost(t *testing.T) {
	tests := []struct {
		name string
		m    *captureMetrics
		want string
	}{
		{"sampled", &captureMetrics{Sampled: 3, SpentNanos: 522_000_000, FirstNanos: 465_000_000, PrepareNanos: 150_000_000},
			"hardware counters added about 672ms to this capture: 150ms configuring them before the target started, 465ms holding the target while the profiler was set up and the first of 3 launch(es) sampled, 57ms for the later ones, which alone count against the sampling budget; --metrics=off captures without them\n"},
		{"one sample", &captureMetrics{Sampled: 1, SpentNanos: 400_000_000, FirstNanos: 400_000_000, PrepareNanos: 100_000_000},
			"added about 500ms to this capture: 100ms configuring them before the target started, 400ms holding the target while the profiler was set up and the first of 1 launch(es) sampled, 0s for the later ones"},
		{"none sampled", &captureMetrics{LaunchesSeen: 9, PrepareNanos: 150_000_000},
			"hardware counters added about 150ms to this capture: 150ms configuring them before the target started; --metrics=off captures without them\n"},
		{"setup without a sample", &captureMetrics{LaunchesSeen: 9, SpentNanos: 30_000_000, FirstNanos: 30_000_000, PrepareNanos: 150_000_000},
			"hardware counters added about 180ms to this capture: 150ms configuring them before the target started; --metrics=off"},
		{"off", &captureMetrics{Reason: "off"}, ""},
		{"no request", nil, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			note := projectionNotes(captureResult{Metrics: tt.m, ChildrenFollowed: true})
			if tt.want == "" && note != "" {
				t.Errorf("note %q for a capture that asked for no counters", note)
			}
			if !strings.Contains(note, tt.want) {
				t.Errorf("note %q lacks %q", note, tt.want)
			}
		})
	}
}

// TestCollectMetricsGraphReplay checks what a capture says of a target that
// launches its kernels by CUDA graph replay, which the sampler never sees:
// the reason names it, and the report carries the note.
func TestCollectMetricsGraphReplay(t *testing.T) {
	dir := t.TempDir()
	writeAgentMetrics(t, dir, 1, map[string]any{}, nil)
	m := &captureMetrics{dir: dir, plan: &stubPlan{}}
	m.collect([]captureActivity{
		{Process: 1, Subtype: "kernel", Name: "attention", Valid: true, GraphID: 2, Start: 10, End: 20},
		{Process: 1, Subtype: "kernel", Name: "attention", GraphID: 2, Start: 30, End: 40}, // not valid
		{Process: 1, Subtype: "memcpy", Valid: true, GraphID: 2, Start: 50, End: 60},
	})
	if want := "the target launched kernels only by CUDA graph replay, which the sampler does not sample"; m.Reason != want || m.GraphRecords != 1 {
		t.Errorf("reason %q with %d graph records, want %q with 1", m.Reason, m.GraphRecords, want)
	}
	m.Chip, m.Kernels = "STUB", []kernelMetrics{{Name: "k0", State: "ok"}}
	status, err := json.Marshal(map[string]any{"status": map[string]any{"metrics": m}})
	if err != nil {
		t.Fatal(err)
	}
	r, err := icacheReport(&cudaprof.Capture{Files: map[string][]byte{"capture-status.json": status}}, regexp.MustCompile(""))
	if err != nil {
		t.Fatal(err)
	}
	var b bytes.Buffer
	if err := r.write(&b); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(b.String(), "\nno counters for the 1 kernel launches of CUDA graph replays: ") {
		t.Errorf("report does not carry the graph note:\n%s", b.String())
	}
	// With no graph record there is neither.
	writeAgentMetrics(t, dir, 1, map[string]any{}, nil)
	m = &captureMetrics{dir: dir, plan: &stubPlan{}}
	m.collect([]captureActivity{{Process: 1, Subtype: "kernel", Name: "attention", Valid: true, Start: 10, End: 20}})
	if m.Reason != "the target launched no kernel the sampler saw" || m.GraphRecords != 0 || m.GraphNote != "" {
		t.Errorf("without a graph: reason %q, %d graph records, note %q", m.Reason, m.GraphRecords, m.GraphNote)
	}
}

func TestFabricCounterAvailability(t *testing.T) {
	names, err := parseMetricsSpec("icache-l2")
	if err != nil {
		t.Fatal(err)
	}
	for _, missing := range names[len(names)-3 : len(names)-1] {
		t.Run(missing, func(t *testing.T) {
			c := planChip(stubMetrics{lacks: map[string]bool{missing: true}}, "GB10", names)
			if len(c.unavailable) != 1 || c.unavailable[0].Name != missing {
				t.Fatalf("unavailable = %+v, want %s", c.unavailable, missing)
			}
			if c.plan != nil {
				defer c.plan.Close()
			}
		})
	}
}

func TestCollectMetricSetLaunchIdentity(t *testing.T) {
	for _, test := range []struct {
		name   string
		change func(report, first, second map[string]any, images map[int][]byte)
		raw    func([]byte) []byte
		want   []uint32
	}{
		{name: "two completed sets, intervening failed sample", want: []uint32{11, 19}},
		{name: "legacy set", change: func(_, first, _ map[string]any, _ map[int][]byte) {
			delete(first, "launch")
		}, want: []uint32{0, 19}},
		{name: "multiple passes", change: func(_, first, _ map[string]any, _ map[int][]byte) {
			first["passes"] = 2
		}, want: []uint32{0, 19}},
		{name: "invalid image", change: func(_, _, _ map[string]any, images map[int][]byte) {
			images[0] = []byte("incomplete")
		}, want: []uint32{0, 19}},
		{name: "duplicate image", change: func(_, _, second map[string]any, _ map[int][]byte) {
			second["image"] = 0
		}, want: []uint32{0, 0}},
		{name: "duplicate claim", change: func(_, first, second map[string]any, _ map[int][]byte) {
			second["launch"] = first["launch"]
		}, want: []uint32{0, 0}},
		{name: "duplicate sample", change: func(report, _, _ map[string]any, _ map[int][]byte) {
			report["sampled_correlation_ids"] = []uint64{11, 11, 19}
		}, want: []uint32{0, 19}},
		{name: "missing sample", change: func(report, _, _ map[string]any, _ map[int][]byte) {
			report["sampled_correlation_ids"] = []uint64{15, 19}
			report["starts"] = 2
		}, want: []uint32{0, 19}},
		{name: "truncated sample list", change: func(report, _, _ map[string]any, _ map[int][]byte) {
			report["sampled_ids_truncated"] = true
		}, want: []uint32{0, 0}},
		{name: "absent zero image selector", change: func(_, first, _ map[string]any, _ map[int][]byte) {
			delete(first, "image")
		}, want: []uint32{0, 0}},
		{name: "absent zero kernel selector", change: func(_, first, _ map[string]any, _ map[int][]byte) {
			delete(first, "kernel")
		}, want: []uint32{0, 0}},
		{name: "null zero image selector", change: func(_, first, _ map[string]any, _ map[int][]byte) {
			first["image"] = nil
		}, want: []uint32{0, 0}},
		{name: "poison status absent", change: func(report, _, _ map[string]any, _ map[int][]byte) {
			delete(report, "profiler_poisoned")
		}, want: []uint32{0, 0}},
		{name: "duplicate image selector key", raw: func(b []byte) []byte {
			return bytes.Replace(b, []byte(`"image":0`), []byte(`"image":1,"image":0`), 1)
		}, want: []uint32{0, 0}},
		{name: "case alias for kernel selector", raw: func(b []byte) []byte {
			return bytes.Replace(b, []byte(`"kernel":0`), []byte(`"KERNEL":0`), 1)
		}, want: []uint32{0, 0}},
		{name: "nested case alias", raw: func(b []byte) []byte {
			return bytes.Replace(b, []byte(`"context_id":2`), []byte(`"Context_ID":3,"context_id":2`), 1)
		}, want: []uint32{0, 0}},
		{name: "nested launch is not an object", change: func(_, first, _ map[string]any, _ map[int][]byte) {
			first["launch"] = "bad"
		}, want: []uint32{0, 0}},
		{name: "duplicate report guard", raw: func(b []byte) []byte {
			return bytes.Replace(b, []byte(`"sampled_ids_truncated":false`), []byte(`"sampled_ids_truncated":true,"sampled_ids_truncated":false`), 1)
		}, want: []uint32{0, 0}},
		{name: "duplicate kernel definition selector", raw: func(b []byte) []byte {
			return bytes.Replace(b, []byte(`"index":0`), []byte(`"index":1,"index":0`), 1)
		}, want: []uint32{0, 0}},
	} {
		t.Run(test.name, func(t *testing.T) {
			dir := t.TempDir()
			m := &captureMetrics{dir: dir, plan: &stubPlan{names: []string{"a"}}, Names: []string{"a"}, Chip: "STUB", cupti: stubCUPTI}
			first := map[string]any{"image": 0, "kernel": 0, "ranges": 1, "passes": 1,
				"launch": map[string]uint32{"context_id": 2, "correlation_id": 11}}
			second := map[string]any{"image": 1, "kernel": 0, "ranges": 1, "passes": 1,
				"launch": map[string]uint32{"context_id": 2, "correlation_id": 19}}
			report := map[string]any{
				"launches": 4, "starts": 3, "passes": 1, "sampled_correlation_ids": []uint64{11, 15, 19},
				"chip": "STUB", "cupti_version": stubCUPTI, "reason": "", "profiler_poisoned": "", "sampled_ids_truncated": false,
				"kernels": []map[string]any{{"index": 0, "name": "k0", "launches": 4, "state": "ok"}},
				"sets":    []map[string]any{first, second},
			}
			images := map[int][]byte{0: stubImage(7), 1: stubImage(9)}
			if test.change != nil {
				test.change(report, first, second, images)
			}
			writeAgentMetrics(t, dir, 10, report, images)
			if test.raw != nil {
				path := filepath.Join(dir, "metrics-10-7.json")
				original, err := os.ReadFile(path)
				if err != nil {
					t.Fatal(err)
				}
				data := test.raw(original)
				if bytes.Equal(data, original) {
					t.Fatal("fixture mutation did not change the report")
				}
				if err := os.WriteFile(path, data, 0600); err != nil {
					t.Fatal(err)
				}
			}
			m.collect(nil)
			if len(m.Kernels) != 1 || len(m.Kernels[0].Sets) != len(test.want) {
				t.Fatalf("collected %+v", m.Kernels)
			}
			for i, want := range test.want {
				set := m.Kernels[0].Sets[i]
				if test.name != "invalid image" && (set.Error != "" || len(set.Values) != 1) {
					t.Fatalf("set %d lost displayable counter values: %+v", i, set)
				}
				if want == 0 {
					if set.Launch != nil {
						t.Fatalf("set %d has ambiguous launch identity %+v", i, set.Launch)
					}
					continue
				}
				if set.PID != 10 || set.Launch == nil ||
					*set.Launch != (metricLaunch{Generation: 7, ContextID: 2, CorrelationID: want}) {
					t.Fatalf("set %d launch = %+v (PID %d)", i, set.Launch, set.PID)
				}
			}
		})
	}
}
