package rank

import (
	"bytes"
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/lower"
)

var (
	describeNVCC = flag.String("cudalower.nvcc", "", "nvcc to compile the decode plan of the Describe device tests with; empty skips them")
	describeNCU  = flag.String("cudalower.ncu", "", "ncu to read TestDescribeCounters' hardware counters with; empty skips it")
)

// Hidden, attention and FFN widths of two Llama models.
var (
	llama8B = [3]int{4096, 4096, 14336} // Llama 3.1 8B
	llama1B = [3]int{2048, 2048, 8192}  // Llama 3.2 1B
)

// llamaDecodePost returns the post plan of a Llama decoder layer of the
// widths dims over rows rows for the GB10, unfused (the form
// model.CompileLayer lowers): the o projection with its residual, the FFN
// RMSNorm, the gate-up and down projections and the next layer's RMSNorm.
func llamaDecodePost(t *testing.T, dims [3]int, rows int) *lower.Plan {
	t.Helper()
	h, qDim, inter := dims[0], dims[1], dims[2]
	b := lower.NewBuilder()
	ao := b.Cast(lower.BF16, b.Input("attn", lower.F32, rows, qDim))
	x := b.Input("x", lower.F32, rows, h)
	hid := b.Map(lower.MustLambda("(add $0 $1)"), b.MatMul(ao, b.Input("w_o", lower.BF16, h, qDim)), x)
	norm := b.Cast(lower.BF16, b.RMSNorm(hid, b.Input("ffn_norm", lower.F32, h), h, 1e-5))
	act := b.SwiGLU(b.MatMul(norm, b.Input("w_gu", lower.BF16, 2*inter, h)))
	out := b.Map(lower.MustLambda("(add $0 $1)"), b.MatMul(act, b.Input("w_down", lower.BF16, h, inter)), hid)
	root := b.Cast(lower.BF16, b.RMSNorm(out, b.Input("next_norm", lower.F32, h), h, 1e-5))
	e, err := lower.Optimize(b.G, root)
	if err != nil {
		t.Fatal(err)
	}
	p, err := lower.CompileFor(e, "llama_post", lower.BF16, "sm_121a")
	if err != nil {
		t.Fatal(err)
	}
	if err := p.UseSMs(48); err != nil {
		t.Fatal(err)
	}
	return p
}

// nvccCompile compiles src with *describeNVCC for sm_121a, to a cubin
// with -cubin and otherwise to an executable, and returns its path.
func nvccCompile(t *testing.T, dir, name, src string, cubin bool) string {
	t.Helper()
	in := filepath.Join(dir, name+".cu")
	if err := os.WriteFile(in, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, name)
	args := []string{"-std=c++20", "-O3", "-arch=sm_121a", "-o", out, in}
	if cubin {
		out += ".cubin"
		args = append([]string{"-cubin"}, args...)
		args[len(args)-2] = out
	}
	cmd := exec.Command(*describeNVCC, args...)
	if b, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("nvcc: %v\n%s", err, b)
	}
	return out
}

// decodeResources compiles p and returns its kernels' resources.
func decodeResources(t *testing.T, p *lower.Plan) map[string]lower.Resources {
	t.Helper()
	src, err := p.Source()
	if err != nil {
		t.Fatal(err)
	}
	cubin, err := os.ReadFile(nvccCompile(t, t.TempDir(), "plan", src+harnessKeep(p), true))
	if err != nil {
		t.Fatal(err)
	}
	res, err := lower.CubinResources(cubin)
	if err != nil {
		t.Fatal(err)
	}
	return res
}

// harnessKeep takes the address of every launcher of p, so each template
// instantiation a launcher names is compiled.
func harnessKeep(p *lower.Plan) string {
	var b strings.Builder
	for i, k := range p.Kernels {
		fmt.Fprintf(&b, "void* eg_keep_%d = (void*)&%s_launch;\n", i, k.Name())
	}
	return b.String()
}

func shapeSize(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}

// harness returns a program that allocates p's buffers, zeroed, and
// launches its steps [lo, hi) each split into count microbatches, step by
// step, through the plan's own launchers.
func harness(p *lower.Plan, lo, hi, count int) (string, error) {
	src, err := p.Source()
	if err != nil {
		return "", err
	}
	var b strings.Builder
	b.WriteString(src)
	b.WriteString("\n#include <cstdio>\nint main() {\n")
	types := make(map[string]string)
	for _, tn := range append(append(append([]lower.Tensor(nil), p.Inputs...), p.Temps...), p.Output) {
		n := shapeSize(tn.Shape) * tn.DType.Bits() / 8
		types[tn.Name] = tn.DType.CType()
		fmt.Fprintf(&b, "    %s* %s; cudaMalloc(&%s, %d); cudaMemset(%s, 0, %d);\n", tn.DType.CType(), tn.Name, tn.Name, n, tn.Name, n)
	}
	for i := lo; i < hi; i++ {
		k := p.Kernels[i]
		for mb := range count {
			rows, offs, err := p.MicrobatchOffsets(i, mb, count)
			if err != nil {
				return "", err
			}
			args := []string{strconv.Itoa(rows)}
			for j, a := range k.Args {
				args = append(args, fmt.Sprintf("reinterpret_cast<%s*>(reinterpret_cast<char*>(%s) + %d)", types[a], a, offs[j]))
			}
			fmt.Fprintf(&b, "    %s_launch(%s, 0);\n", k.Name(), strings.Join(args, ", "))
		}
	}
	b.WriteString("    cudaError_t err = cudaDeviceSynchronize();\n    if (err != cudaSuccess) { printf(\"%s\\n\", cudaGetErrorString(err)); return 1; }\n    printf(\"ok\\n\");\n    return 0;\n}\n")
	return b.String(), nil
}

// describeGB10Device returns the GB10 device record.
func describeGB10Device(t *testing.T) Device {
	t.Helper()
	raw, err := os.ReadFile("testdata/gb10-device.json")
	if err != nil {
		t.Fatal(err)
	}
	var dev Device
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&dev); err != nil {
		t.Fatal(err)
	}
	return dev
}

// ncuMetrics are the counters TestDescribeCounters reads.
var ncuMetrics = []string{
	"l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
	"lts__t_sectors_op_read.sum",
	"l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
	"lts__t_sectors_op_read_lookup_miss.sum", // the GB10 has no dram__ counters
	"smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
	"smsp__sass_thread_inst_executed_op_fmul_pred_on.sum",
	"smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
	"gpu__time_duration.sum",            // ns
	"sm__cycles_elapsed.avg.per_second", // Hz
}

// gb10FP32Lanes is the FP32 lanes of the GB10: 48 SMs of 128.
const gb10FP32Lanes = 48 * 128

// ncuRun runs exe under ncu and returns each launch's metrics, in launch
// order. Caches are flushed before each launch and clocks held at base.
func ncuRun(t *testing.T, exe string) []map[string]float64 {
	t.Helper()
	cmd := exec.Command(*describeNCU, "--csv", "--print-units", "base", "--cache-control", "all", "--clock-control", "base",
		"--metrics", strings.Join(ncuMetrics, ","), exe)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("ncu: %v\n%s\n%s", err, out, stderr.Bytes())
	}
	// ncu prints the program's output and its own ==PROF== lines first.
	i := bytes.Index(out, []byte(`"ID"`))
	if i < 0 {
		t.Fatalf("ncu printed no metrics:\n%s", out)
	}
	recs, err := csv.NewReader(bytes.NewReader(out[i:])).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	col := make(map[string]int)
	for j, h := range recs[0] {
		col[h] = j
	}
	var launches []map[string]float64
	for _, r := range recs[1:] {
		id, _ := strconv.Atoi(r[col["ID"]])
		for len(launches) <= id {
			launches = append(launches, make(map[string]float64))
		}
		v, err := strconv.ParseFloat(strings.ReplaceAll(r[col["Metric Value"]], ",", ""), 64)
		if err != nil {
			t.Fatalf("metric %s: %v", r[col["Metric Name"]], err)
		}
		launches[id][r[col["Metric Name"]]] = v
	}
	return launches
}

// TestDescribeCounters checks the work DescribePlan derives for the decode
// plan against the GB10's hardware counters, read by ncu, with the steps
// launched whole and the first two staged in 2 and 4 microbatches: the
// sectors the global loads and stores request must equal ReadBytes/32 and
// WriteBytes/32 exactly. The sectors L2 reads and misses, and the FP32
// instructions, are logged beside the working set and ScalarFLOPs, and
// each kernel's DRAM and FP32 rates beside the device's. Run it under
// gpu-lock with -cudalower.nvcc and -cudalower.ncu set.
func TestDescribeCounters(t *testing.T) {
	if *describeNVCC == "" || *describeNCU == "" {
		t.Skip("set -cudalower.nvcc and -cudalower.ncu to read the device's counters")
	}
	p := llamaDecodePost(t, llama8B, 4)
	dev := describeGB10Device(t)
	dir := t.TempDir()
	for _, run := range []struct {
		name          string
		lo, hi, count int
	}{
		{"whole", 0, len(p.Kernels), 1},
		{"x2", 0, 2, 2},
		{"x4", 0, 2, 4},
	} {
		t.Run(run.name, func(t *testing.T) {
			src, err := harness(p, run.lo, run.hi, run.count)
			if err != nil {
				t.Fatal(err)
			}
			got := ncuRun(t, nvccCompile(t, dir, "harness_"+run.name, src, false))
			if want := (run.hi - run.lo) * run.count; len(got) != want {
				t.Fatalf("ncu read %d launches, want %d", len(got), want)
			}
			for i := run.lo; i < run.hi; i++ {
				k := p.Kernels[i]
				w, err := planKernelWorkCounts(k, run.count)
				if err != nil {
					t.Fatal(err)
				}
				var ld, l2, st, miss, flops, ns, hz float64
				for mb := range run.count {
					m := got[(i-run.lo)*run.count+mb]
					ld += m[ncuMetrics[0]]
					l2 += m[ncuMetrics[1]]
					st += m[ncuMetrics[2]]
					miss += m[ncuMetrics[3]]
					flops += m[ncuMetrics[4]] + m[ncuMetrics[5]] + 2*m[ncuMetrics[6]]
					ns += m[ncuMetrics[7]]
					hz += m[ncuMetrics[8]] / float64(run.count)
				}
				name := k.Name()
				t.Logf("%s: load sectors %.0f (derived %d), L2 read sectors %.0f, store sectors %.0f (derived %d), L2 read misses %.0f sectors (working set %d, %.3f), fp32 flops %.0f (derived %.0f, %.3f)",
					name, ld, w.ReadBytes/32, l2, st, w.WriteBytes/32, miss, w.WorkingSetBytes/32, miss*32/float64(w.WorkingSetBytes), flops, w.ScalarFLOPs, flops/w.ScalarFLOPs)
				// Boundness: the rate each kernel reached against the
				// device's, the DRAM rate from the L2 read misses (reads
				// only), the FP32 peak from the clock ncu held.
				dram := dev.Facts["dram_bytes_per_ns_alone:48"].Value
				peak := gb10FP32Lanes * 2 * hz / 1e9
				t.Logf("%s: %.0f ns at %.3f GHz; DRAM %.1f bytes/ns (%.3f of %.1f), derived working set over the time %.1f bytes/ns; FP32 %.1f flop/ns (%.4f of %.0f); derived intensity %.3f flop/byte, ridge %.1f",
					name, ns, hz/1e9, miss*32/ns, miss*32/ns/dram, dram, float64(w.WorkingSetBytes)/ns, w.ScalarFLOPs/ns, w.ScalarFLOPs/ns/peak, peak,
					w.ScalarFLOPs/float64(w.WorkingSetBytes), peak/dram)
				if ld != float64(w.ReadBytes/32) {
					t.Errorf("%s: %.0f load sectors, derived %d", name, ld, w.ReadBytes/32)
				}
				if st != float64(w.WriteBytes/32) {
					t.Errorf("%s: %.0f store sectors, derived %d", name, st, w.WriteBytes/32)
				}
				// Null control: Workload's byte estimate, which reads x
				// once, must not pass for the loads of a gemm.
				if k.GEMM != nil && run.count == 1 {
					naive, _ := k.Workload(lower.CostConfig{})
					if r := ld * 32 / float64(naive); math.Abs(r-1) < 0.5 {
						t.Errorf("%s: Workload's %d bytes is within 50%% of the %.0f loaded: the counter cannot tell the derivations apart", name, naive, ld*32)
					}
				}
			}
		})
	}
}

// TestDescribeDecodeGB10 describes the first two steps of the decode
// plans of Llama 3.1 8B and 3.2 1B over 4 rows, the o projection and the
// FFN RMSNorm, from the cubin nvcc compiles, and prices them with
// kernelrank on the GB10's device record: one after the other on all 48
// SMs, and staged on 24+24, 8+40 and 16+32 SMs over 2 and 4 microbatches.
// It logs each price or the reason it is declined. It asserts only that
// every launch is described, and that 8 microbatches of 4 rows are not.
func TestDescribeDecodeGB10(t *testing.T) {
	if *describeNVCC == "" {
		t.Skip("set -cudalower.nvcc to compile the decode plan")
	}
	t.Run("llama 8B", func(t *testing.T) { describeDecodeGB10(t, llamaDecodePost(t, llama8B, 4)) })
	t.Run("llama 1B", func(t *testing.T) { describeDecodeGB10(t, llamaDecodePost(t, llama1B, 4)) })
}

func describeDecodeGB10(t *testing.T, p *lower.Plan) {
	res := decodeResources(t, p)
	for name, r := range res {
		t.Logf("cubin: %s: %d registers, %d static shared, %d frame, %d code bytes", name, r.Registers, r.StaticShared, r.FrameBytes, r.CodeBytes)
	}
	region := &lower.Plan{Name: p.Name, Kernels: p.Kernels[:2]}
	dev := describeGB10Device(t)
	d := Decision{Device: dev, Boundary: Boundary{Kind: DeviceSpan}}
	// The model of TestStagedGB10: no fitted rates, a launch floor of zero,
	// prices only from the device's facts.
	m := &Model{Product: dev.Product,
		LaunchFloor: Rate{NsPerUnit: 0, Basis: CorpusFit, Note: "zero; candidates compared launch alike"}}
	candidate := func(name string, s lower.Staging, sms ...int) Candidate {
		ls, err := DescribePlan(region, s, res)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		c := Candidate{Name: name, Launches: ls}
		c.Work.Derivation = "sum of the described launches"
		for i := range c.Launches {
			l := &c.Launches[i]
			l.Count, l.SMs = 1, sms[i]
			if !s.IsZero() {
				l.Count = s.Microbatches
			}
			w := l.Work
			c.Work.ReadBytes += w.ReadBytes
			c.Work.WriteBytes += w.WriteBytes
			c.Work.WorkingSetBytes += w.WorkingSetBytes
			c.Work.ScalarFLOPs += w.ScalarFLOPs
		}
		if !s.IsZero() {
			c.Staging = &Staging{Microbatches: s.Microbatches, Segments: []Segment{{Pool: 0, Launches: []int{0}}, {Pool: 1, Launches: []int{1}}}}
			c.Launches[1].Follows = EventWait
		}
		return c
	}
	whole := candidate("whole device", lower.Staging{}, 48, 48)
	for _, l := range whole.Launches {
		t.Logf("%s: grid %v block %v registers %d static shared %d frame %d code %d; work %+v", l.Kernel, l.Grid, l.Block, *l.Registers, *l.StaticShared, *l.FrameBytes, *l.CodeBytes, *l.Work)
	}
	pw, err := m.Price(d, whole)
	t.Logf("whole device: %v, %v", pw, err)
	if _, err := DescribePlan(region, lower.Staging{Segments: []lower.Segment{{Steps: []int{0}, Groups: 1}, {Steps: []int{1}, Groups: 1}}, Microbatches: 8}, res); err == nil {
		t.Errorf("8 microbatches of 4 rows described")
	}
	for _, split := range [][2]int{{24, 24}, {8, 40}, {16, 32}} {
		for _, b := range []int{2, 4} {
			s := lower.Staging{Segments: []lower.Segment{{Steps: []int{0}, Groups: 1}, {Steps: []int{1}, Groups: 1}}, Microbatches: b}
			c := candidate(fmt.Sprintf("staged x%d on %d+%d", b, split[0], split[1]), s, split[0], split[1])
			ps, err := m.Price(d, c)
			v := Predictor(m.Predict).Ranker(0)(d, whole, c)
			t.Logf("%s: %v, %v; whole against it: %v (%s) ratio %.4f", c.Name, ps, err, v.Call, v.Reason, v.Ratio)
		}
	}
}
