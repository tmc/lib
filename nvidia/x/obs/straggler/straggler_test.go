package straggler_test

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/straggler"
)

func makeIdentity(node string, gpu int) straggler.DeviceIdentity {
	return straggler.DeviceIdentity{
		Node:     node,
		GPU:      gpu,
		Name:     "NVIDIA B200",
		UUID:     fmt.Sprintf("GPU-%s-%02d", node, gpu),
		Serial:   fmt.Sprintf("SN-%s-%02d", node, gpu),
		PCIBusID: fmt.Sprintf("0000:%02x:00.0", gpu+1),
	}
}

func makeWindows(n int, baseDur float64, jitter func(w int) float64, rate float64, clock uint32, power float64, temp uint32, mask uint64) []straggler.WindowSample {
	out := make([]straggler.WindowSample, n)
	for w := 0; w < n; w++ {
		d := baseDur
		if jitter != nil {
			d += jitter(w)
		}
		out[w] = straggler.WindowSample{
			WindowIndex:  w,
			DurationMS:   d,
			Rate:         rate,
			ClockMHz:     clock,
			PowerW:       power,
			TempC:        temp,
			PowerCapped:  mask&straggler.ThrottleSwPowerCap != 0,
			ThrottleMask: mask,
		}
	}
	return out
}

// TestStasB200ClusterScenario reproduces the 32-GPU, 4-node B200 cluster
// scenario:
//   - cluster-a-3 GPU 3 has intermittent slowdowns on step -> flagged unsteady (z > 3.5).
//   - cluster-a-0 GPU 1 is slow only on matmul -> flagged on matmul, NOT falsely flagged on step.
func TestStasB200ClusterScenario(t *testing.T) {
	nodes := []string{"cluster-a-0", "cluster-a-1", "cluster-a-2", "cluster-a-3"}
	var runs []straggler.GPURun

	for ni, node := range nodes {
		for gpu := 0; gpu < 8; gpu++ {
			id := makeIdentity(node, gpu)
			// Deterministic tiny per-GPU/per-window noise (~0.15%).
			smallJitter := func(w int) float64 {
				return float64(((ni*7+gpu*3+w)%5)-2) * 0.25
			}

			// Step workload (30 x 2s windows = 60s, ~500 ms per step).
			stepWindows := makeWindows(30, 500.0, smallJitter, 1400.0, 1965, 920, 68, 0)
			if node == "cluster-a-3" && gpu == 3 {
				// Intermittent straggler: 6 of 30 windows spike +5.5% (+27.5 ms) with power cap.
				for _, idx := range []int{4, 9, 14, 19, 24, 28} {
					stepWindows[idx].DurationMS = 527.5
					stepWindows[idx].ClockMHz = 1710
					stepWindows[idx].PowerW = 1000
					stepWindows[idx].TempC = 82
					stepWindows[idx].PowerCapped = true
					stepWindows[idx].ThrottleMask = straggler.ThrottleSwPowerCap | straggler.ThrottleSwThermalSlowdown
				}
			}
			runs = append(runs, straggler.GPURun{Device: id, Workload: straggler.WorkloadStep, Windows: stepWindows})

			// Matmul workload (15 x 2s windows = 30s, ~40 ms per GEMM).
			mmBase := 40.0
			if node == "cluster-a-0" && gpu == 1 {
				mmBase = 41.6 // +4.0% slower on matmul only
			}
			mmWindows := makeWindows(15, mmBase, func(w int) float64 {
				return float64(((ni*5+gpu*3+w)%5)-2) * 0.02
			}, 1600.0, 1920, 950, 70, 0)
			runs = append(runs, straggler.GPURun{Device: id, Workload: straggler.WorkloadMatmul, Windows: mmWindows})

			// Copy & Stream workloads (healthy across all 32 GPUs).
			copyWindows := makeWindows(15, 2.50, func(w int) float64 {
				return float64(((gpu+w)%3)-1) * 0.002
			}, 6400.0, 1965, 420, 58, 0)
			runs = append(runs, straggler.GPURun{Device: id, Workload: straggler.WorkloadCopy, Windows: copyWindows})

			streamWindows := makeWindows(15, 3.10, func(w int) float64 {
				return float64(((gpu+w)%3)-1) * 0.003
			}, 6100.0, 1965, 510, 61, 0)
			runs = append(runs, straggler.GPURun{Device: id, Workload: straggler.WorkloadStream, Windows: streamWindows})
		}
	}

	rep, err := straggler.Analyze(runs, nil, straggler.DefaultThresholds())
	if err != nil {
		t.Fatalf("Analyze failed: %v", err)
	}
	if rep.NodeCount != 4 || len(rep.GPUs) != 32 {
		t.Fatalf("got %d nodes / %d GPUs, want 4 / 32", rep.NodeCount, len(rep.GPUs))
	}

	var foundUnsteadyStep bool
	var foundSlowMatmul bool
	for _, f := range rep.FlaggedGPUs {
		if f.Device.Node == "cluster-a-3" && f.Device.GPU == 3 && f.Workload == straggler.WorkloadStep && f.Reason == straggler.ReasonUnsteady {
			foundUnsteadyStep = true
			if f.ModifiedZ <= 3.5 {
				t.Errorf("expected cluster-a-3:3 unsteady z > 3.5, got %.2f", f.ModifiedZ)
			}
			if f.Device.UUID != "GPU-cluster-a-3-03" || f.Device.Serial != "SN-cluster-a-3-03" || f.Device.PCIBusID != "0000:04:00.0" {
				t.Errorf("unexpected identity on flagged GPU: %+v", f.Device)
			}
		}
		if f.Device.Node == "cluster-a-0" && f.Device.GPU == 1 {
			if f.Workload == straggler.WorkloadStep {
				t.Errorf("cluster-a-0:1 must NOT be falsely flagged on step: %+v", f)
			}
			if f.Workload == straggler.WorkloadMatmul && f.Reason == straggler.ReasonSlow {
				foundSlowMatmul = true
			}
		}
		if !(f.Device.Node == "cluster-a-3" && f.Device.GPU == 3) && !(f.Device.Node == "cluster-a-0" && f.Device.GPU == 1) {
			t.Errorf("unexpected false positive flag: %+v", f)
		}
	}
	if !foundUnsteadyStep {
		t.Fatalf("expected cluster-a-3 GPU 3 to be flagged unsteady on step; got flags: %+v", rep.FlaggedGPUs)
	}
	if !foundSlowMatmul {
		t.Fatalf("expected cluster-a-0 GPU 1 to be flagged slow on matmul; got flags: %+v", rep.FlaggedGPUs)
	}
}

func TestSlowGPUDetection(t *testing.T) {
	var runs []straggler.GPURun
	for gpu := 0; gpu < 8; gpu++ {
		id := makeIdentity("node-0", gpu)
		stepBase := 200.0
		copyBase := 4.0
		if gpu == 5 {
			stepBase = 208.0 // +4%
			copyBase = 4.20  // +5%
		}
		runs = append(runs,
			straggler.GPURun{
				Device:   id,
				Workload: straggler.WorkloadStep,
				Windows:  makeWindows(15, stepBase, func(w int) float64 { return float64((gpu+w)%3-1) * 0.1 }, 1000, 1900, 700, 65, 0),
			},
			straggler.GPURun{
				Device:   id,
				Workload: straggler.WorkloadCopy,
				Windows:  makeWindows(15, copyBase, func(w int) float64 { return float64((gpu+w)%3-1) * 0.002 }, 5000, 1900, 350, 55, 0),
			},
		)
	}

	rep, err := straggler.Analyze(runs, nil, straggler.DefaultThresholds())
	if err != nil {
		t.Fatalf("Analyze: %v", err)
	}

	want := map[straggler.Workload]bool{straggler.WorkloadStep: false, straggler.WorkloadCopy: false}
	for _, f := range rep.FlaggedGPUs {
		if f.Device.GPU != 5 || f.Reason != straggler.ReasonSlow {
			t.Errorf("unexpected flag: %+v", f)
		}
		want[f.Workload] = true
	}
	for w, seen := range want {
		if !seen {
			t.Errorf("expected GPU 5 slow flag on %s", w)
		}
	}
}

func TestSlowNodeDetectionAndBaseline(t *testing.T) {
	buildNode := func(node string, baseDur float64) []straggler.GPURun {
		var out []straggler.GPURun
		for gpu := 0; gpu < 8; gpu++ {
			out = append(out, straggler.GPURun{
				Device:   makeIdentity(node, gpu),
				Workload: straggler.WorkloadStep,
				Windows:  makeWindows(10, baseDur, func(w int) float64 { return float64((gpu+w)%3-1) * 0.1 }, 1200, 1950, 800, 66, 0),
			})
		}
		return out
	}

	// 4-node cluster where node-3 is +5% slower than median node.
	var multi []straggler.GPURun
	multi = append(multi, buildNode("node-0", 100.0)...)
	multi = append(multi, buildNode("node-1", 100.2)...)
	multi = append(multi, buildNode("node-2", 99.9)...)
	multi = append(multi, buildNode("node-3", 105.2)...)

	rep, err := straggler.Analyze(multi, nil, straggler.DefaultThresholds())
	if err != nil {
		t.Fatalf("Analyze multi-node: %v", err)
	}
	if len(rep.FlaggedNodes) != 1 || rep.FlaggedNodes[0].Node != "node-3" {
		t.Fatalf("expected only node-3 flagged slow_node, got %+v", rep.FlaggedNodes)
	}

	// 1-node cluster compared against 2 healthy baseline nodes.
	singleSlow := buildNode("solo-node", 104.5)
	baselines := append(buildNode("base-0", 100.0), buildNode("base-1", 100.2)...)

	repBase, err := straggler.Analyze(singleSlow, baselines, straggler.DefaultThresholds())
	if err != nil {
		t.Fatalf("Analyze with baselines: %v", err)
	}
	if repBase.BaselineNodeCount != 2 {
		t.Fatalf("expected BaselineNodeCount=2, got %d", repBase.BaselineNodeCount)
	}
	if len(repBase.FlaggedNodes) != 1 || repBase.FlaggedNodes[0].Node != "solo-node" {
		t.Fatalf("expected solo-node flagged against baselines, got %+v", repBase.FlaggedNodes)
	}

	// Healthy 1-node cluster against same baselines must not flag.
	singleHealthy := buildNode("solo-ok", 100.5)
	repOK, err := straggler.Analyze(singleHealthy, baselines, straggler.DefaultThresholds())
	if err != nil {
		t.Fatalf("Analyze healthy with baselines: %v", err)
	}
	if len(repOK.FlaggedNodes) != 0 {
		t.Fatalf("expected no slow_node flags for healthy solo node, got %+v", repOK.FlaggedNodes)
	}
}

func TestConsensusRepeat3(t *testing.T) {
	makeRepeat := func(transientSpike bool) *straggler.Report {
		var runs []straggler.GPURun
		for gpu := 0; gpu < 8; gpu++ {
			amp := 0.1 + float64(gpu%4)*0.05
			ws := makeWindows(15, 200.0, func(w int) float64 { return float64((gpu+w)%3-1) * amp }, 1000, 1950, 750, 64, 0)
			if gpu == 2 {
				// Persistent intermittent straggler in every repeat.
				for _, idx := range []int{2, 7, 12} {
					ws[idx].DurationMS = 212.0
				}
			}
			if transientSpike && gpu == 6 {
				// One-off spike in repeat 2 only.
				for _, idx := range []int{3, 8, 13} {
					ws[idx].DurationMS = 211.0
				}
			}
			runs = append(runs, straggler.GPURun{
				Device:   makeIdentity("node-0", gpu),
				Workload: straggler.WorkloadStep,
				Windows:  ws,
			})
		}
		rep, err := straggler.Analyze(runs, nil, straggler.DefaultThresholds())
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		return rep
	}

	reps := []*straggler.Report{makeRepeat(false), makeRepeat(true), makeRepeat(false)}
	cons := straggler.Consensus(reps)
	if cons.Repeats != 3 {
		t.Fatalf("got Repeats=%d, want 3", cons.Repeats)
	}

	var confirmedGPU2, transientGPU6 bool
	for _, g := range cons.ConfirmedGPUs {
		if g.Device.GPU == 2 && g.Reason == straggler.ReasonUnsteady && g.FlagCount == 3 {
			confirmedGPU2 = true
		}
		if g.Device.GPU == 6 {
			t.Errorf("transient GPU 6 must not be in ConfirmedGPUs: %+v", g)
		}
	}
	for _, g := range cons.TransientGPUs {
		if g.Device.GPU == 6 && g.FlagCount == 1 {
			transientGPU6 = true
		}
	}
	if !confirmedGPU2 {
		t.Fatalf("expected GPU 2 in ConfirmedGPUs, got %+v", cons.ConfirmedGPUs)
	}
	if !transientGPU6 {
		t.Fatalf("expected GPU 6 in TransientGPUs, got %+v", cons.TransientGPUs)
	}
}

func TestMADZeroAndConstantWindows(t *testing.T) {
	if z := straggler.ModifiedZScore(105, 100, 0); math.IsNaN(z) || math.IsInf(z, 0) || z != 0 {
		t.Fatalf("ModifiedZScore(mad=0) = %v, want 0", z)
	}
	if z := straggler.ModifiedZScore(105, 100, -1); z != 0 {
		t.Fatalf("ModifiedZScore(mad<0) = %v, want 0", z)
	}

	// All-constant windows across 8 GPUs (MAD == 0 and meanAD == 0).
	var constantRuns []straggler.GPURun
	for gpu := 0; gpu < 8; gpu++ {
		constantRuns = append(constantRuns, straggler.GPURun{
			Device:   makeIdentity("const-node", gpu),
			Workload: straggler.WorkloadMatmul,
			Windows:  makeWindows(10, 50.0, nil, 1500, 1900, 700, 62, 0),
		})
	}
	rep, err := straggler.Analyze(constantRuns, nil, straggler.DefaultThresholds())
	if err != nil {
		t.Fatalf("Analyze constant: %v", err)
	}
	if len(rep.FlaggedGPUs) != 0 {
		t.Fatalf("expected 0 flags for identical GPUs, got %+v", rep.FlaggedGPUs)
	}
	for _, g := range rep.GPUs {
		st := g.Workloads[straggler.WorkloadMatmul]
		for name, v := range map[string]float64{
			"SlowPct": st.SlowPct, "SlowZ": st.SlowZ,
			"UnsteadyPct": st.UnsteadyPct, "UnsteadyZ": st.UnsteadyZ,
		} {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				t.Fatalf("GPU %d %s is non-finite: %v", g.Device.GPU, name, v)
			}
		}
	}

	// Majority-constant (7 identical GPUs + 1 slow GPU): MAD == 0, meanAD > 0.
	constantRuns[7].Windows = makeWindows(10, 53.0, nil, 1415, 1800, 710, 70, 0)
	rep2, err := straggler.Analyze(constantRuns, nil, straggler.DefaultThresholds())
	if err != nil {
		t.Fatalf("Analyze majority-constant: %v", err)
	}
	if len(rep2.FlaggedGPUs) != 1 || rep2.FlaggedGPUs[0].Device.GPU != 7 {
		t.Fatalf("expected GPU 7 flagged despite MAD==0, got %+v", rep2.FlaggedGPUs)
	}
	if z := rep2.FlaggedGPUs[0].ModifiedZ; math.IsNaN(z) || math.IsInf(z, 0) || z <= 3.5 {
		t.Fatalf("expected finite z > 3.5, got %v", z)
	}
}

func TestJSONRoundTripAndFormatReport(t *testing.T) {
	var runs []straggler.GPURun
	for gpu := 0; gpu < 16; gpu++ {
		node := fmt.Sprintf("node-%d", gpu/8)
		dur := 100.0
		mask := uint64(0)
		if gpu == 11 {
			dur = 105.0
			mask = straggler.ThrottleSwPowerCap | straggler.ThrottleHwThermalSlowdown
		}
		runs = append(runs, straggler.GPURun{
			Device:   makeIdentity(node, gpu%8),
			Workload: straggler.WorkloadStep,
			Windows:  makeWindows(10, dur, func(w int) float64 { return float64((gpu+w)%3-1) * 0.1 }, 1200, 1950, 720, 67, mask),
		})
	}
	rep, err := straggler.Analyze(runs, nil, straggler.DefaultThresholds())
	if err != nil {
		t.Fatalf("Analyze: %v", err)
	}

	snap := &straggler.JSONSnapshot{
		Version:   1,
		Timestamp: time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC),
		Config:    straggler.DefaultRunConfig(),
		Runs:      runs,
		Report:    rep,
	}
	var jsonBuf bytes.Buffer
	if err := straggler.WriteJSON(&jsonBuf, snap); err != nil {
		t.Fatalf("WriteJSON: %v", err)
	}
	gotSnap, err := straggler.ReadBaselineJSON(&jsonBuf)
	if err != nil {
		t.Fatalf("ReadBaselineJSON: %v", err)
	}
	if len(gotSnap.Runs) != len(runs) || gotSnap.Report == nil || len(gotSnap.Report.FlaggedGPUs) != len(rep.FlaggedGPUs) {
		t.Fatalf("JSON round-trip mismatch: runs=%d flagged=%d", len(gotSnap.Runs), len(gotSnap.Report.FlaggedGPUs))
	}

	var out bytes.Buffer
	if err := straggler.FormatReport(&out, rep, false); err != nil {
		t.Fatalf("FormatReport: %v", err)
	}
	text := out.String()
	for _, want := range []string{
		"Nodes vs median node",
		"Per-GPU summary:",
		"<-- straggler:",
		"RMA summary (flagged GPUs):",
		"GPU-node-1-03",
		"SN-node-1-03",
		"0000:04:00.0",
		"hw_thermal",
		"more healthy GPUs omitted",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("FormatReport output missing %q:\n%s", want, text)
		}
	}

	var outAll bytes.Buffer
	if err := straggler.FormatReport(&outAll, rep, true); err != nil {
		t.Fatalf("FormatReport(showAll=true): %v", err)
	}
	if strings.Contains(outAll.String(), "omitted") {
		t.Errorf("showAll=true should not omit rows:\n%s", outAll.String())
	}
}

type mockBackend struct {
	devs      []straggler.DeviceIdentity
	inFlight  atomic.Int32
	maxInFlt  atomic.Int32
	callDelay time.Duration
}

func (m *mockBackend) Devices(ctx context.Context) ([]straggler.DeviceIdentity, error) {
	return m.devs, nil
}

func (m *mockBackend) RunWorkload(ctx context.Context, dev straggler.DeviceIdentity, w straggler.Workload, cfg straggler.RunConfig) (straggler.GPURun, error) {
	cur := m.inFlight.Add(1)
	for {
		prev := m.maxInFlt.Load()
		if cur <= prev || m.maxInFlt.CompareAndSwap(prev, cur) {
			break
		}
	}
	if m.callDelay > 0 {
		select {
		case <-time.After(m.callDelay):
		case <-ctx.Done():
			m.inFlight.Add(-1)
			return straggler.GPURun{}, ctx.Err()
		}
	}
	m.inFlight.Add(-1)
	return straggler.GPURun{
		Device:   dev,
		Workload: w,
		Windows:  makeWindows(5, 100.0, nil, 1000, 1900, 600, 60, 0),
	}, nil
}

func TestRunAllConcurrentAndFilter(t *testing.T) {
	mb := &mockBackend{
		devs: []straggler.DeviceIdentity{
			makeIdentity("node-0", 0),
			makeIdentity("node-0", 1),
			makeIdentity("node-0", 2),
			makeIdentity("node-0", 3),
		},
		callDelay: 15 * time.Millisecond,
	}
	cfg := straggler.RunConfig{
		Node:           "node-0",
		Devices:        []int{1, 3},
		StepDuration:   2 * time.Second,
		MatmulDuration: 2 * time.Second,
		Window:         2 * time.Second,
	}
	runs, err := straggler.RunAll(context.Background(), mb, cfg)
	if err != nil {
		t.Fatalf("RunAll: %v", err)
	}
	if len(runs) != 4 { // 2 devices x 2 enabled workloads
		t.Fatalf("got %d runs, want 4", len(runs))
	}
	if mb.maxInFlt.Load() < 2 {
		t.Errorf("expected concurrent per-GPU execution (maxInFlight >= 2), got %d", mb.maxInFlt.Load())
	}
	for _, r := range runs {
		if r.Device.GPU != 1 && r.Device.GPU != 3 {
			t.Errorf("unexpected GPU %d after device filter", r.Device.GPU)
		}
	}
}

func TestGatherHTTPRoundTrip(t *testing.T) {
	gs, err := straggler.NewGatherServer("127.0.0.1:0", "secret-token", 3)
	if err != nil {
		t.Fatalf("NewGatherServer: %v", err)
	}
	defer gs.Close()

	// Unauthorized submission must be rejected.
	err = straggler.SubmitRuns(context.Background(), gs.Addr(), "wrong-token", "node-1", nil)
	if err == nil || !strings.Contains(err.Error(), "401") {
		t.Fatalf("expected 401 unauthorized error, got %v", err)
	}

	makeNodeRun := func(node string) []straggler.GPURun {
		return []straggler.GPURun{{
			Device:   makeIdentity(node, 0),
			Workload: straggler.WorkloadStep,
			Windows:  makeWindows(5, 100.0, nil, 1000, 1900, 600, 60, 0),
		}}
	}

	gs.AddLocal("node-0", makeNodeRun("node-0"))
	if err := straggler.SubmitRuns(context.Background(), gs.Addr(), "secret-token", "node-2", makeNodeRun("node-2")); err != nil {
		t.Fatalf("SubmitRuns node-2: %v", err)
	}
	if err := straggler.SubmitRuns(context.Background(), gs.Addr(), "secret-token", "node-1", makeNodeRun("node-1")); err != nil {
		t.Fatalf("SubmitRuns node-1: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	all, err := gs.Wait(ctx)
	if err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if len(all) != 3 {
		t.Fatalf("got %d gathered runs, want 3", len(all))
	}
	if all[0].Device.Node != "node-0" || all[1].Device.Node != "node-1" || all[2].Device.Node != "node-2" {
		t.Fatalf("unexpected gather order: %s, %s, %s", all[0].Device.Node, all[1].Device.Node, all[2].Device.Node)
	}
}
