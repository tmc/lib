package mioprobe_test

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/obs/diag/mioprobe"
)

var (
	armsFlag     = flag.String("mio.arms", "", "comma-separated arms to sweep; empty runs the smoke test")
	outFlag      = flag.String("mio.out", "", "append samples to this JSONL `file`")
	procFlag     = flag.Int("mio.proc", 0, "process index recorded in each sample")
	kFlag        = flag.String("mio.k", "4,8", "instructions under test per iteration")
	warpsFlag    = flag.String("mio.warps", "1,2,4,8,16,32", "warp counts, in the order to run them")
	repsFlag     = flag.Int("mio.reps", 7, "launches per arm, k and warp count")
	n0Flag       = flag.Int("mio.n0", 1024, "timed and tail loop iterations")
	ptxasFlag    = flag.String("mio.ptxas", "", "ptxas `path`; empty searches PATH")
	nvdisasmFlag = flag.String("mio.nvdisasm", "", "nvdisasm `path`; empty searches PATH")
	archFlag     = flag.String("mio.arch", "", "target SM architecture (e.g. sm_90a); empty probes the device")
	tmpFlag      = flag.String("mio.tmp", "", "scratch `dir` for ptxas and nvdisasm")
	dumpFlag     = flag.String("mio.dump", "", "write each built kernel's PTX and SASS to this `dir`")
	inFlag       = flag.String("mio.in", "", "JSONL `file` of samples for TestReport; empty reads testdata/smoke.jsonl")
)

func toolchain(t *testing.T) mioprobe.Toolchain {
	t.Helper()
	tc := mioprobe.Toolchain{PTXAS: *ptxasFlag, NVDisasm: *nvdisasmFlag, TempDir: *tmpFlag, Arch: *archFlag}
	ptxas, nvdisasm := tc.PTXAS, tc.NVDisasm
	if ptxas == "" {
		ptxas = "ptxas"
	}
	if nvdisasm == "" {
		nvdisasm = "nvdisasm"
	}
	for _, tool := range []string{ptxas, nvdisasm} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skipf("SKIPPED, NOT VERIFIED: %s not found: %v", tool, err)
		}
	}
	return tc
}

func ints(t *testing.T, s string) []int {
	t.Helper()
	var xs []int
	for f := range strings.SplitSeq(s, ",") {
		x, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil {
			t.Fatalf("bad integer list %q: %v", s, err)
		}
		xs = append(xs, x)
	}
	return xs
}

// TestBuildAll checks every arm's kernel with the local ptxas and nvdisasm:
// each must pass its census, and each patched arm's decode gate.
func TestBuildAll(t *testing.T) {
	tc := toolchain(t)
	if tc.Arch == "" {
		tc.Arch = "sm_90a"
	}
	for _, a := range mioprobe.Arms() {
		for _, k := range []int{4, 8} {
			b, err := tc.Build(context.Background(), a, k)
			if errors.Is(err, cuda.ErrUnsupported) && a.Patched() {
				continue
			}
			if err != nil {
				t.Errorf("%v", err)
				continue
			}
			t.Logf("%s k=%d: timed loop %d instructions, ops %v", a.Name, k, len(b.Loops[0].Body), b.Loops[0].Ops)
			if *dumpFlag != "" {
				base := filepath.Join(*dumpFlag, fmt.Sprintf("%s.k%d", a.Name, k))
				if err := os.WriteFile(base+".ptx", []byte(b.PTX), 0o644); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(base+".sass", []byte(b.SASS), 0o644); err != nil {
					t.Fatal(err)
				}
			}
		}
	}
}

type launcher struct {
	dev  *cuda.Device
	sms  int
	mod  *cuda.Module
	fn   *cuda.Kernel
	out  cuda.Slice[uint64]
	fill []uint64
}

func newLauncher(t *testing.T, dev *cuda.Device, b *mioprobe.Built) *launcher {
	t.Helper()
	mod, err := cuda.LoadModule(dev, b.Cubin)
	if err != nil {
		t.Fatalf("load %s k=%d: %v", b.Arm.Name, b.K, err)
	}
	t.Cleanup(func() { mod.Close() })
	fn, err := mod.Function(mioprobe.Kernel)
	if err != nil {
		t.Fatalf("function: %v", err)
	}
	out, err := cuda.Alloc[uint64](dev, 32*mioprobe.Words)
	if err != nil {
		t.Fatalf("alloc: %v", err)
	}
	t.Cleanup(func() { out.Close() })
	sms, err := dev.MultiprocessorCount()
	if err != nil {
		t.Fatalf("sm count: %v", err)
	}
	return &launcher{dev: dev, sms: sms, mod: mod, fn: fn, out: out, fill: slices.Repeat([]uint64{^uint64(0)}, 32*mioprobe.Words)}
}

// launch runs one CTA of warps warps and returns what each warp wrote.
func (l *launcher) launch(warps, n0, n1 int) ([]mioprobe.Warp, error) {
	if err := l.out.CopyFromHost(l.fill); err != nil {
		return nil, err
	}
	if err := cuda.OwnedKernel(l.fn).Grid(1, 1, 1).Block(uint32(32*warps), 1, 1).Launch(l.out, uint32(n0), uint32(n1)); err != nil {
		return nil, err
	}
	if err := l.dev.WithContext(driver.CtxSynchronize); err != nil {
		return nil, err
	}
	words := make([]uint64, 32*mioprobe.Words)
	if err := l.out.CopyToHost(words); err != nil {
		return nil, err
	}
	ws, err := mioprobe.Decode(words, warps)
	if err != nil {
		return nil, err
	}
	for i, w := range ws {
		if w.T0 == ^uint64(0) {
			return nil, fmt.Errorf("warp %d wrote nothing", i)
		}
	}
	return ws, nil
}

func sample(a mioprobe.Arm, k, warps, rep, n0, n1, sms int, ws []mioprobe.Warp) mioprobe.Sample {
	w0 := ws[0]
	s := mioprobe.Sample{
		Proc: *procFlag, Arm: a.Name, K: k, Warps: warps, Rep: rep, N0: n0, N1: n1,
		Ticks: w0.Ticks(), NS: w0.G1 - w0.G0, Covered: mioprobe.Covered(ws), Last: w0.Last,
	}
	if s.NS > 0 {
		s.MHz = float64(s.Ticks) / float64(s.NS) * 1e3
	}
	for _, w := range ws {
		if err := a.CheckValue(w, sms); err != nil {
			s.Value = err.Error()
			break
		}
	}
	return s
}

// sweep runs arm a at every k and warp count, reps times, alternating the
// order of the k values ABBA, and returns every sample.
func sweep(t *testing.T, dev *cuda.Device, tc mioprobe.Toolchain, a mioprobe.Arm, ks, warps []int, reps, n0 int) []mioprobe.Sample {
	t.Helper()
	ls := map[int]*launcher{}
	for _, k := range ks {
		b, err := tc.Build(context.Background(), a, k)
		if err != nil {
			t.Fatalf("%v", err)
		}
		ls[k] = newLauncher(t, dev, b)
	}
	n1 := n0
	var out []mioprobe.Sample
	for _, w := range warps {
		for _, k := range ks { // warm-up, not recorded
			if _, err := ls[k].launch(w, n0, n1); err != nil {
				t.Fatalf("%s k=%d warps=%d warm-up: %v", a.Name, k, w, err)
			}
		}
		for rep := range reps {
			order := ks
			if rep%4 == 1 || rep%4 == 2 {
				order = slices.Clone(ks)
				slices.Reverse(order)
			}
			for _, k := range order {
				ws, err := ls[k].launch(w, n0, n1)
				if err != nil {
					t.Fatalf("%s k=%d warps=%d rep=%d: %v", a.Name, k, w, rep, err)
				}
				out = append(out, sample(a, k, w, rep, n0, n1, ls[k].sms, ws))
			}
		}
	}
	return out
}

// TestDeviceSweep runs the arms named by -mio.arms and appends their
// samples to -mio.out. Without -mio.arms it runs a smoke test: the FADD
// control, the shared-atomic positive control and CS2R on SR_CLOCKLO at 1
// and 32 warps, which must all produce valid samples and the positive
// control must cost more at 32 warps than at 1.
func TestDeviceSweep(t *testing.T) {
	tc := toolchain(t)
	dev := cudatest.Require(t, cudatest.MinCompute(7, 5))
	if dev == nil {
		return
	}
	if tc.Arch == "" {
		sm, err := dev.SM()
		if err != nil {
			t.Fatalf("query device SM: %v", err)
		}
		tc.Arch = sm.ArchAccelerated().Target()
	}
	names, warps, reps, n0 := *armsFlag, ints(t, *warpsFlag), *repsFlag, *n0Flag
	smoke := names == ""
	if smoke {
		names, warps, reps, n0 = "fadd,atoms,cs2r.clock", []int{1, 32}, 3, 256
	}
	var all []mioprobe.Sample
	for name := range strings.SplitSeq(names, ",") {
		a, ok := mioprobe.LookupArm(name)
		if !ok {
			t.Fatalf("unknown arm %q", name)
		}
		all = append(all, sweep(t, dev, tc, a, ints(t, *kFlag), warps, reps, n0)...)
	}
	if *outFlag != "" {
		f, err := os.OpenFile(*outFlag, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
		if err != nil {
			t.Fatal(err)
		}
		enc := json.NewEncoder(f)
		for _, s := range all {
			if err := enc.Encode(s); err != nil {
				t.Fatal(err)
			}
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
	fits, err := mioprobe.Fit(all)
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range fits {
		t.Logf("%s: valid %d/%d slope %v perOp %v MHz %.0f", f.Arm, f.Valid, f.Samples, f.Slope, f.PerOp, f.MHz.Median)
	}
	if !smoke {
		return
	}
	for _, s := range all {
		if !s.Valid() {
			t.Errorf("invalid sample %+v", s)
		}
	}
	for _, f := range fits {
		if f.Arm == "atoms" && !(f.PerOp[32].Median > 2*f.PerOp[1].Median) {
			t.Errorf("positive control atoms: %.2f ticks/op at 32 warps, %.2f at 1; want more than double", f.PerOp[32].Median, f.PerOp[1].Median)
		}
	}
}

// TestReport fits the samples in -mio.in and prints one row per arm.
//
// Without -mio.in it reads testdata/smoke.jsonl, the samples of one
// TestDeviceSweep smoke run on a GB10 (-mio.out), and checks what that run
// checked: every sample is valid and the atoms positive control costs more
// than twice as much per op at 32 warps as at 1.
func TestReport(t *testing.T) {
	in, smoke := *inFlag, *inFlag == ""
	if smoke {
		in = filepath.Join("testdata", "smoke.jsonl")
	}
	f, err := os.Open(in)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var ss []mioprobe.Sample
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		var s mioprobe.Sample
		if err := json.Unmarshal(sc.Bytes(), &s); err != nil {
			t.Fatal(err)
		}
		ss = append(ss, s)
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	fits, err := mioprobe.Fit(ss)
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range fits {
		ws := make([]int, 0, len(f.PerOp))
		for w := range f.PerOp {
			ws = append(ws, w)
		}
		slices.Sort(ws)
		var b strings.Builder
		for _, w := range ws {
			p := f.PerOp[w]
			fmt.Fprintf(&b, " w%d=%.2f[%.2f,%.2f]", w, p.Median, p.Min, p.Max)
		}
		fmt.Printf("%-12s valid %4d/%4d slope %-34v high %-34v MHz %.0f[%.0f,%.0f] perOp%s\n",
			f.Arm, f.Valid, f.Samples, f.Slope, f.SlopeHigh, f.MHz.Median, f.MHz.Min, f.MHz.Max, b.String())
		fmt.Printf("%-12s slopes %.3f high %.3f\n", f.Arm, f.Slope.Values, f.SlopeHigh.Values)
	}
	if !smoke {
		return
	}
	arms := map[string]bool{}
	for _, f := range fits {
		arms[f.Arm] = true
		if f.Samples == 0 || f.Valid != f.Samples {
			t.Errorf("%s: %d of %d samples valid, want all", f.Arm, f.Valid, f.Samples)
		}
		if f.Arm == "atoms" && !(f.PerOp[32].Median > 2*f.PerOp[1].Median) {
			t.Errorf("positive control atoms: %.2f ticks/op at 32 warps, %.2f at 1; want more than double", f.PerOp[32].Median, f.PerOp[1].Median)
		}
	}
	if !arms["fadd"] || !arms["atoms"] || !arms["cs2r.clock"] {
		t.Errorf("fit arms %v, want fadd, atoms and cs2r.clock", arms)
	}
}
