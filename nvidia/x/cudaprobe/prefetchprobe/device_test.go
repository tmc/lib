package prefetchprobe_test

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaoccupancy"
	"github.com/tmc/lib/nvidia/x/cudaprobe/prefetchprobe"
	"github.com/tmc/lib/nvidia/x/cudatest"
	"github.com/tmc/lib/nvidia/x/elfinspect"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// Environment of the device test. TestDevice reads outEnv and roundsEnv;
// the rest pass work from TestDevice to the TestChild processes it starts.
const (
	outEnv      = "PREFETCHPROBE_OUT"     // new directory for facts.json, samples.jsonl, report.txt
	roundsEnv   = "PREFETCHPROBE_ROUNDS"  // samples per arm, default 12
	exploreEnv  = "PREFETCHPROBE_EXPLORE" // if set, also run the single-shot eviction trials
	childEnv    = "PREFETCHPROBE_CHILD"   // the mode of a TestChild process
	childArgEnv = "PREFETCHPROBE_CHILD_ARG"
	childOutEnv = "PREFETCHPROBE_CHILD_OUT"
	factsEnv    = "PREFETCHPROBE_FACTS"
)

// A Fact is what the device did with one feature.
type Fact struct {
	Feature string `json:"feature"`
	Asm     string `json:"asm"`
	Outcome string `json:"outcome"` // "runs", "does not assemble", "does not run", "wrong result"
	Detail  string `json:"detail,omitempty"`
}

// Facts is what the probe established about the device before measuring.
type Facts struct {
	Device     string      `json:"device"`
	Compute    string      `json:"compute"`
	SMs        int         `json:"sms"`
	L2Bytes    int         `json:"l2_bytes"`                // cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
	Persisting int         `json:"max_persisting_l2_bytes"` // CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE
	Driver     string      `json:"driver"`
	Toolkit    string      `json:"toolkit"`
	TimerMinNS int         `json:"timer_min_step_ns"` // smallest and largest step between
	TimerMaxNS int         `json:"timer_max_step_ns"` // globaltimer reads that differ, of 4096
	TimerRead  int         `json:"timer_4096_reads_ns"`
	Features   []Fact      `json:"features"`
	Spellings  []SpellFact `json:"spellings"`
}

// A SpellFact is what the toolchain and the device did with one spelling
// of a load.
type SpellFact struct {
	Spelling  string   `json:"spelling"`
	Load      string   `json:"load"`
	Outcome   string   `json:"outcome"` // as for a Fact
	Detail    string   `json:"detail,omitempty"`
	Registers int      `json:"registers"`  // of pf_spell, from the cubin
	CodeBytes int      `json:"code_bytes"` // of pf_spell
	SASS      []string `json:"sass"`       // the distinct global-load instructions nvdisasm shows in pf_spell
}

func (f Facts) have() map[string]bool {
	m := make(map[string]bool)
	for _, x := range f.Features {
		m[x.Feature] = x.Outcome == "runs"
	}
	for _, x := range f.Spellings {
		m["spell:"+x.Spelling] = x.Outcome == "runs"
	}
	return m
}

// TestDevice runs the probe on a CUDA device. It first tries each feature
// in a process of its own, since an instruction the device does not have
// can take the process down, then runs every arm the device supports once
// per fresh process, in plan order and reverse order alternately (ABBA).
func TestDevice(t *testing.T) {
	dir := os.Getenv(outEnv)
	if dir == "" || os.Getenv(childEnv) != "" {
		t.Skipf("set %s to a new directory to run the probe on a CUDA device", outEnv)
	}
	rounds := 12
	if s := os.Getenv(roundsEnv); s != "" {
		n, err := strconv.Atoi(s)
		if err != nil || n < 0 {
			t.Fatalf("%s=%q: want a count", roundsEnv, s)
		}
		rounds = n
	}
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}

	var facts Facts
	for _, f := range prefetchprobe.Features {
		out := filepath.Join(dir, "child.json")
		log, err := child(t, "feature", strconv.Itoa(f.ID), out)
		fact := Fact{Feature: f.Name, Asm: f.Asm}
		data, rerr := os.ReadFile(out)
		os.Remove(out)
		switch {
		case rerr != nil && err == nil && strings.Contains(log, "--- SKIP"):
			os.Remove(dir)
			t.Skipf("no device:\n%s", log)
		case rerr != nil:
			fact.Outcome, fact.Detail = "does not run", fmt.Sprintf("%v: %s", err, tail(log))
		default:
			var got struct {
				Facts
				Fact
			}
			if err := json.Unmarshal(data, &got); err != nil {
				t.Fatalf("feature %s: %v", f.Name, err)
			}
			fact.Outcome, fact.Detail = got.Outcome, got.Detail
			if f.ID == 0 {
				facts = got.Facts
			}
		}
		t.Logf("%-28s %-18s %s", fact.Feature, fact.Outcome, fact.Detail)
		facts.Features = append(facts.Features, fact)
	}
	for i, sp := range prefetchprobe.Spellings {
		out := filepath.Join(dir, "child.json")
		log, err := child(t, "spell", strconv.Itoa(i), out)
		fact := SpellFact{Spelling: sp.Name, Load: sp.Load}
		data, rerr := os.ReadFile(out)
		os.Remove(out)
		if rerr != nil {
			fact.Outcome, fact.Detail = "does not run", fmt.Sprintf("%v: %s", err, tail(log))
		} else if err := json.Unmarshal(data, &fact); err != nil {
			t.Fatalf("spelling %s: %v", sp.Name, err)
		}
		t.Logf("%-34s %-18s %3d regs %5d bytes  %s  %s", fact.Spelling, fact.Outcome, fact.Registers, fact.CodeBytes, strings.Join(fact.SASS, " "), fact.Detail)
		facts.Spellings = append(facts.Spellings, fact)
	}
	factsJSON, err := json.MarshalIndent(facts, "", "\t")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "facts.json"), append(factsJSON, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("%s sm_%s, %d SMs, L2 %d bytes, at most %d persisting, driver %s, %s, timer step %d-%d ns",
		facts.Device, facts.Compute, facts.SMs, facts.L2Bytes, facts.Persisting, facts.Driver, facts.Toolkit, facts.TimerMinNS, facts.TimerMaxNS)
	if !facts.have()["bulk-copy"] {
		t.Fatalf("the device does not run bulk copies; the probe has no consumer")
	}

	t.Setenv(factsEnv, string(factsJSON))
	if os.Getenv(exploreEnv) != "" {
		log, err := child(t, "explore", "0", "")
		if err != nil {
			t.Fatalf("explore: %v\n%s", err, log)
		}
		t.Logf("\n%s", log)
	}
	if rounds == 0 {
		return
	}

	samples, err := prefetchprobe.Create(filepath.Join(dir, "samples.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	defer samples.Close()
	var all []prefetchprobe.Sample
	sha := ""
	for r := range rounds {
		out := filepath.Join(dir, "child.jsonl")
		if log, err := child(t, "round", strconv.Itoa(r), out); err != nil {
			t.Fatalf("round %d: %v\n%s", r, err, log)
		}
		f, err := os.Open(out)
		if err != nil {
			t.Fatalf("round %d wrote no samples: %v", r, err)
		}
		got, err := prefetchprobe.ReadSamples(f)
		f.Close()
		os.Remove(out)
		if err != nil {
			t.Fatal(err)
		}
		for _, s := range got {
			if sha == "" {
				sha = s.CubinSHA256
			}
			if s.CubinSHA256 != sha {
				t.Fatalf("round %d: cubin %s differs from round 0's %s", r, s.CubinSHA256, sha)
			}
			if err := samples.Write(s); err != nil {
				t.Fatal(err)
			}
		}
		all = append(all, got...)
	}
	arms, err := prefetchprobe.Plan(facts.L2Bytes, facts.SMs)
	if err != nil {
		t.Fatal(err)
	}
	var report bytes.Buffer
	if err := prefetchprobe.Report(&report, all, arms); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "report.txt"), report.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("\n%s", report.String())
}

// child runs TestChild in a new process and returns its output.
func child(t *testing.T, mode, arg, out string) (string, error) {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, exe, "-test.run=^TestChild$", "-test.v")
	cmd.Env = append(os.Environ(), childEnv+"="+mode, childArgEnv+"="+arg, childOutEnv+"="+out)
	b, err := cmd.CombinedOutput()
	return string(b), err
}

func tail(s string) string {
	lines := strings.Split(strings.TrimSpace(s), "\n")
	return strings.Join(lines[max(0, len(lines)-4):], " | ")
}

// TestChild is one process of TestDevice.
func TestChild(t *testing.T) {
	mode := os.Getenv(childEnv)
	if mode == "" {
		t.Skip("runs only as a child of TestDevice")
	}
	arg, err := strconv.Atoi(os.Getenv(childArgEnv))
	if err != nil {
		t.Fatal(err)
	}
	dev := cudatest.Require(t)
	defer dev.Close()
	var result any
	switch mode {
	case "feature":
		result = tryFeature(t, dev, arg)
	case "spell":
		result = trySpelling(t, dev, arg)
	case "explore":
		explore(t, dev)
		return
	case "round":
		writeRound(t, dev, arg, os.Getenv(childOutEnv))
		return
	case "smrank":
		writeSMRound(t, dev, arg, os.Getenv(childOutEnv))
		return
	case "green":
		result = greenFacts(t, dev)
	default:
		t.Fatalf("unknown child mode %q", mode)
	}
	data, err := json.Marshal(result)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(os.Getenv(childOutEnv), data, 0o644); err != nil {
		t.Fatal(err)
	}
}

func versions(t *testing.T) (drv, toolkit string) {
	t.Helper()
	v, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatal(err)
	}
	major, minor, err := nvrtc.Version()
	if err != nil {
		t.Fatal(err)
	}
	return fmt.Sprintf("cuda driver api %d.%d", v/1000, v%1000/10), fmt.Sprintf("nvrtc %d.%d", major, minor)
}

// tryFeature compiles pf_feat for one feature and runs it. Feature 0
// also reports the device's facts.
func tryFeature(t *testing.T, dev *cuda.Device, id int) any {
	f := prefetchprobe.Features[id]
	res := struct {
		Facts
		Fact
	}{Fact: Fact{Feature: f.Name, Asm: f.Asm}}
	defines := []string{"PF_FEATURE=" + strconv.Itoa(id)}
	if f.Policy {
		defines = append(defines, "PF_HAVE_POLICY=1")
	}
	compiled, err := nvrtcx.Compile(prefetchprobe.Source, nvrtcx.WithDeviceArch(dev), nvrtcx.WithNoCache(), nvrtcx.WithDefines(defines...))
	if err != nil {
		res.Outcome, res.Detail = "does not assemble", tail(err.Error())
		return res
	}
	mod, err := compiled.LoadModule(dev)
	if err != nil {
		res.Outcome, res.Detail = "does not run", "load: "+err.Error()
		return res
	}
	defer dev.WithContext(mod.Close)
	fn, err := mod.Function("pf_feat")
	if err != nil {
		t.Fatal(err)
	}
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(stream.Close)
	host := make([]uint32, prefetchprobe.Tile/4)
	for i := range host {
		host[i] = uint32(i)*2654435761 + 5
	}
	src, err := cudamem.Alloc[uint32](dev, len(host))
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(src.Free)
	out, err := cudamem.Alloc[uint32](dev, 64)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(out.Free)
	if err := src.CopyFromHost(host); err != nil {
		t.Fatal(err)
	}
	if err := out.CopyFromHost(make([]uint32, 64)); err != nil {
		t.Fatal(err)
	}
	err = cudalaunch.OwnedKernel(fn).Grid(1, 1, 1).Block(32, 1, 1).On(stream).Launch(src, out)
	if err == nil {
		err = stream.Synchronize(nil)
	}
	got := make([]uint32, 64)
	if err == nil {
		err = out.CopyToHost(got)
	}
	if err != nil {
		res.Outcome, res.Detail = "does not run", err.Error()
		return res
	}
	res.Outcome = "runs"
	if id == 0 {
		name, err := dev.Name()
		if err != nil {
			t.Fatal(err)
		}
		major, minor, err := dev.ComputeCapability()
		if err != nil {
			t.Fatal(err)
		}
		sms, err := dev.MultiprocessorCount()
		if err != nil {
			t.Fatal(err)
		}
		l2, err := dev.Attribute(driver.DevAttrL2CacheSize)
		if err != nil {
			t.Fatal(err)
		}
		persisting, err := dev.Attribute(driver.DevAttrMaxPersistingL2CacheSize)
		if err != nil {
			t.Fatal(err)
		}
		drv, toolkit := versions(t)
		res.Facts = Facts{Device: name, Compute: fmt.Sprintf("%d%d", major, minor), SMs: sms, L2Bytes: l2, Persisting: persisting,
			Driver: drv, Toolkit: toolkit, TimerMinNS: int(got[0]), TimerMaxNS: int(got[1]), TimerRead: int(got[2])}
		res.Detail = fmt.Sprintf("step %d-%d ns, 4096 reads in %d ns", got[0], got[1], got[2])
		return res
	}
	if !slices.Equal(got[:32], host[:32]) {
		res.Outcome, res.Detail = "wrong result", fmt.Sprintf("got %x, want %x", got[:4], host[:4])
	}
	if f.Policy {
		res.Detail = fmt.Sprintf("policy descriptor %#x", uint64(got[33])<<32|uint64(got[32]))
	}
	return res
}

// errorLine returns the first line of a compiler log that reports an
// error, or the log's tail.
func errorLine(log string) string {
	for _, line := range strings.Split(log, "\n") {
		if strings.Contains(line, "error") {
			return strings.TrimSpace(line)
		}
	}
	return tail(log)
}

// loads returns the distinct global-load instructions in the disassembly
// of the cubin's function fn, with their operands removed. It returns nil
// if nvdisasm is not to be found under CUDA_HOME or on PATH.
func loads(t *testing.T, cubin []byte, fn string) []string {
	t.Helper()
	tool := filepath.Join(os.Getenv("CUDA_HOME"), "bin", "nvdisasm")
	if _, err := os.Stat(tool); err != nil {
		if tool, err = exec.LookPath("nvdisasm"); err != nil {
			return nil
		}
	}
	path := filepath.Join(t.TempDir(), "k.cubin")
	if err := os.WriteFile(path, cubin, 0o644); err != nil {
		t.Fatal(err)
	}
	out, err := exec.Command(tool, "-c", path).CombinedOutput()
	if err != nil {
		t.Logf("nvdisasm: %v: %s", err, tail(string(out)))
		return nil
	}
	var got []string
	in := false
	for _, line := range strings.Split(string(out), "\n") {
		if strings.Contains(line, ".text.") {
			in = strings.Contains(line, ".text."+fn)
		}
		if !in {
			continue
		}
		for _, f := range strings.Fields(line) {
			if strings.HasPrefix(f, "LDG") || strings.HasPrefix(f, "LD.") {
				if !slices.Contains(got, f) {
					got = append(got, f)
				}
			}
		}
	}
	return got
}

// trySpelling compiles pf_spell for one spelling, reads its registers and
// loads from the cubin, and runs it on one tile.
func trySpelling(t *testing.T, dev *cuda.Device, i int) any {
	sp := prefetchprobe.Spellings[i]
	res := SpellFact{Spelling: sp.Name, Load: sp.Load}
	compiled, err := nvrtcx.Compile(prefetchprobe.SpellSource(sp), nvrtcx.WithDeviceArch(dev), nvrtcx.WithNoCache())
	if err != nil {
		res.Outcome, res.Detail = "does not assemble", errorLine(err.Error())
		return res
	}
	cubin := compiled.CUBIN()
	infos, err := cudaoccupancy.ReadKernelInfoBytes(cubin)
	if err != nil {
		t.Fatal(err)
	}
	for _, k := range infos {
		if k.Name == prefetchprobe.SpellKernel {
			res.Registers = k.Registers
		}
	}
	if f, err := elfinspect.OpenCubin(bytes.NewReader(cubin)); err == nil {
		if sec := f.Section(".text." + prefetchprobe.SpellKernel); sec != nil {
			res.CodeBytes = int(sec.Size)
		}
	}
	res.SASS = loads(t, cubin, prefetchprobe.SpellKernel)
	mod, err := compiled.LoadModule(dev)
	if err != nil {
		res.Outcome, res.Detail = "does not run", "load: "+err.Error()
		return res
	}
	defer dev.WithContext(mod.Close)
	fn, err := mod.Function(prefetchprobe.SpellKernel)
	if err != nil {
		t.Fatal(err)
	}
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(stream.Close)
	host := make([]uint32, prefetchprobe.Tile/4)
	var want uint32
	for i := range host {
		host[i] = uint32(i)*2654435761 + 5
		want += host[i]
	}
	src, err := cudamem.Alloc[uint32](dev, len(host))
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(src.Free)
	stamps, err := cudamem.Alloc[uint64](dev, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(stamps.Free)
	sums, err := cudamem.Alloc[uint32](dev, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(sums.Free)
	if err := src.CopyFromHost(host); err != nil {
		t.Fatal(err)
	}
	err = cudalaunch.OwnedKernel(fn).Grid(1, 1, 1).Block(256, 1, 1).On(stream).Launch(src, uint64(len(host)/4), stamps, sums)
	if err == nil {
		err = stream.Synchronize(nil)
	}
	got := make([]uint32, 1)
	if err == nil {
		err = sums.CopyToHost(got)
	}
	switch {
	case err != nil:
		res.Outcome, res.Detail = "does not run", err.Error()
	case got[0] != want:
		res.Outcome, res.Detail = "wrong result", fmt.Sprintf("sum %#x, want %#x", got[0], want)
	default:
		res.Outcome = "runs"
	}
	return res
}

// codeBytes returns the total size of the cubin's .text sections.
func codeBytes(cubin []byte) (int, error) {
	f, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return 0, fmt.Errorf("read cubin: %w", err)
	}
	n := 0
	for _, s := range f.Sections {
		if strings.HasPrefix(s.Name, ".text") {
			n += int(s.Size)
		}
	}
	return n, nil
}

// reset returns the persisting L2 lines, which is what evict_last makes,
// to normal.
func (r *rig) reset() {
	r.t.Helper()
	if err := r.dev.WithContext(driver.CtxResetPersistingL2Cache); err != nil {
		r.t.Fatalf("reset persisting L2 lines: %v", err)
	}
}

// A rig is the probe's kernel and buffers on a device.
type rig struct {
	t      *testing.T
	dev    *cuda.Device
	stream *cuda.Stream
	op     *cuda.Kernel
	sms    int
	bufs   map[string]cudamem.Slice[uint32]
	tiles  map[string]int
	stamps cudamem.Slice[uint64]
	sums   cudamem.Slice[uint32]
	want   map[string]uint32 // memo of prefetchprobe.Sum
	code   int               // bytes of .text in the cubin
	sha    string            // of the cubin

	spell     map[string]*cuda.Kernel // pf_spell by spelling
	codes     map[int]*cuda.Kernel    // pf_code by statement count
	codeBytes map[int]int
	codeOut   cudamem.Slice[uint64]
}

// load compiles src and returns its kernel fn and the size of fn's code.
func (r *rig) load(src, fn string) (*cuda.Kernel, int) {
	t := r.t
	t.Helper()
	compiled, err := nvrtcx.Compile(src, nvrtcx.WithDeviceArch(r.dev), nvrtcx.WithNoCache())
	if err != nil {
		t.Fatalf("compile %s: %v", fn, err)
	}
	size := 0
	if f, err := elfinspect.OpenCubin(bytes.NewReader(compiled.CUBIN())); err == nil {
		if sec := f.Section(".text." + fn); sec != nil {
			size = int(sec.Size)
		}
	}
	mod, err := compiled.LoadModule(r.dev)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.dev.WithContext(mod.Close) })
	k, err := mod.Function(fn)
	if err != nil {
		t.Fatal(err)
	}
	return k, size
}

// runSpell streams g through the named spelling's kernel and returns its
// time and the number of distinct SMs.
func (r *rig) runSpell(name string, g prefetchprobe.Region) (phase, int) {
	t := r.t
	t.Helper()
	b := r.bufs[g.Buf]
	err := cudalaunch.OwnedKernel(r.spell[name]).Grid(uint32(r.sms), 1, 1).Block(256, 1, 1).On(r.stream).
		Launch(b.Slice(g.Off*r.sms*prefetchprobe.Tile/4, b.Len()), uint64(g.Tiles*prefetchprobe.Tile/16), r.stamps, r.sums)
	if err == nil {
		err = r.stream.Synchronize(nil)
	}
	if err != nil {
		t.Fatalf("spelling %s: %v", name, err)
	}
	stamps := make([]uint64, 8*r.sms)
	if err := r.stamps.CopyToHost(stamps); err != nil {
		t.Fatal(err)
	}
	sums := make([]uint32, 4*r.sms)
	if err := r.sums.CopyToHost(sums); err != nil {
		t.Fatal(err)
	}
	var p phase
	var got uint32
	var t0, t1 []uint64
	seen := make(map[uint64]bool)
	for k := range r.sms {
		s := stamps[4*k:]
		p.ns += float64(s[1]-s[0]) / float64(r.sms)
		t0, t1 = append(t0, s[0]), append(t1, s[1])
		seen[s[2]] = true
		got += sums[k]
	}
	p.span = slices.Max(t1) - slices.Min(t0)
	key := fmt.Sprint("all", g)
	want, ok := r.want[key]
	if !ok {
		want = prefetchprobe.SumAll(prefetchprobe.Seed(g.Buf), g, r.sms)
		r.want[key] = want
	}
	if got != want {
		t.Fatalf("spelling %s over %+v summed to %#x, want %#x", name, g, got, want)
	}
	return p, len(seen)
}

// runCode launches the code kernel of n statements, one warp per SM, and
// returns the time of its first and second pass.
func (r *rig) runCode(n int) (first, second phase, sms int) {
	t := r.t
	t.Helper()
	const seed = 99
	err := cudalaunch.OwnedKernel(r.codes[n]).Grid(uint32(r.sms), 1, 1).Block(32, 1, 1).On(r.stream).Launch(r.codeOut, uint32(seed))
	if err == nil {
		err = r.stream.Synchronize(nil)
	}
	if err != nil {
		t.Fatalf("code kernel of %d statements: %v", n, err)
	}
	out := make([]uint64, 4*r.sms)
	if err := r.codeOut.CopyToHost(out); err != nil {
		t.Fatal(err)
	}
	seen := make(map[uint64]bool)
	for k := range r.sms {
		o := out[4*k:]
		first.ns += float64(o[0]) / float64(r.sms)
		second.ns += float64(o[1]) / float64(r.sms)
		first.span, second.span = max(first.span, o[0]), max(second.span, o[1])
		seen[o[2]] = true
		if want := prefetchprobe.CodeState(n, seed, k); o[3] != want {
			t.Fatalf("code kernel of %d statements: block %d ended in state %#x, want %#x", n, k, o[3], want)
		}
	}
	return first, second, len(seen)
}

// A phase is the device time of one operation of a launch.
type phase struct {
	ns   float64 // mean over blocks of the block's own time
	span uint64  // first block's start to last block's end
}

// run launches op and returns the time of its operations A and B and the
// number of distinct SMs its blocks ran on. It fails the test if a wait
// gave up or a sum is wrong.
func (r *rig) run(op prefetchprobe.Op) (a, b phase, sms int) {
	t := r.t
	t.Helper()
	region := func(g prefetchprobe.Region) (cudamem.Slice[uint32], uint64) {
		if g.Buf == "" || g.Tiles == 0 {
			return r.bufs["D"], 0
		}
		if g.Off+g.Tiles > r.tiles[g.Buf] {
			t.Fatalf("region %+v: buffer has %d tiles per block", g, r.tiles[g.Buf])
		}
		b := r.bufs[g.Buf]
		return b.Slice(g.Off*r.sms*prefetchprobe.Tile/4, b.Len()), uint64(g.Tiles) * prefetchprobe.Tile
	}
	ap, an := region(op.A)
	bp, bn := region(op.B)
	pp, pn := region(op.P)
	awork := op.AWork
	if awork == 0 {
		awork = op.Work
	}
	ahead := int32(0)
	if op.Ahead {
		ahead = 1
	}
	if err := r.sums.CopyFromHost(make([]uint32, 4*r.sms)); err != nil {
		t.Fatal(err)
	}
	err := cudalaunch.OwnedKernel(r.op).Grid(uint32(r.sms), 1, 1).Block(256, 1, 1).SharedMem(3*prefetchprobe.Tile).On(r.stream).
		Launch(ap, an, int32(op.AHint), int32(awork), bp, bn, int32(op.BHint), ahead, int32(op.Work),
			pp, pn, int32(op.Mode), uint32(op.Line), r.stamps, r.sums)
	if err == nil {
		err = r.stream.Synchronize(nil)
	}
	if err != nil {
		t.Fatalf("launch %+v: %v", op, err)
	}
	stamps := make([]uint64, 8*r.sms)
	if err := r.stamps.CopyToHost(stamps); err != nil {
		t.Fatal(err)
	}
	sums := make([]uint32, 4*r.sms)
	if err := r.sums.CopyToHost(sums); err != nil {
		t.Fatal(err)
	}
	var got [2]uint32
	var touched uint32
	seen := make(map[uint64]bool)
	var t0, t1, t2 []uint64
	for k := range r.sms {
		s := stamps[8*k:]
		if s[4] != 0 {
			t.Fatalf("launch %+v: block %d gave up waiting on a barrier", op, k)
		}
		t0, t1, t2 = append(t0, s[0]), append(t1, s[1]), append(t2, s[2])
		a.ns += float64(s[1]-s[0]) / float64(r.sms)
		b.ns += float64(s[2]-s[1]) / float64(r.sms)
		seen[s[3]] = true
		got[0] += sums[4*k]
		got[1] += sums[4*k+1]
		touched += sums[4*k+2]
	}
	if op.Mode == prefetchprobe.TouchPrefetch {
		if want := prefetchprobe.TouchSum(prefetchprobe.Seed(op.P.Buf), op.P, r.sms, op.Line); touched != want {
			t.Fatalf("launch %+v: spare warps read a sum of %#x, want %#x", op, touched, want)
		}
	}
	a.span = slices.Max(t1) - slices.Min(t0)
	b.span = slices.Max(t2) - slices.Min(t1)
	for i, g := range []prefetchprobe.Region{op.A, op.B} {
		work := []int{awork, op.Work}[i]
		key := fmt.Sprint(g, work)
		want, ok := r.want[key]
		if !ok {
			want = prefetchprobe.Sum(prefetchprobe.Seed(g.Buf), g, r.sms, work)
			r.want[key] = want
		}
		if g.Buf != "" && got[i] != want {
			t.Fatalf("launch %+v: operation %c summed to %#x, want %#x", op, 'A'+i, got[i], want)
		}
	}
	return a, b, len(seen)
}

// newRig compiles the kernels for the features the device has, and
// allocates and fills the buffers. The test's cleanup frees them.
func newRig(t *testing.T, dev *cuda.Device, facts Facts) *rig {
	t.Helper()
	tiles, err := prefetchprobe.Buffers(facts.L2Bytes, facts.SMs)
	if err != nil {
		t.Fatal(err)
	}
	have := facts.have()
	compiled, err := nvrtcx.Compile(prefetchprobe.Source, nvrtcx.WithDeviceArch(dev), nvrtcx.WithNoCache(),
		nvrtcx.WithDefines(prefetchprobe.Defines(have)...))
	if err != nil {
		t.Fatal(err)
	}
	cubin := compiled.CUBIN()
	code, err := codeBytes(cubin)
	if err != nil {
		t.Fatal(err)
	}
	sha := sha256.Sum256(cubin)
	mod, err := compiled.LoadModule(dev)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.WithContext(mod.Close) })
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.WithContext(stream.Close) })
	r := &rig{t: t, dev: dev, stream: stream, sms: facts.SMs, tiles: tiles, code: code, sha: hex.EncodeToString(sha[:]),
		bufs: make(map[string]cudamem.Slice[uint32]), want: make(map[string]uint32)}
	if r.op, err = mod.Function("pf_op"); err != nil {
		t.Fatal(err)
	}
	fill, err := mod.Function("pf_fill")
	if err != nil {
		t.Fatal(err)
	}
	for name, n := range tiles {
		words := n * r.sms * prefetchprobe.Tile / 4
		b, err := cudamem.Alloc[uint32](dev, words)
		if err != nil {
			t.Fatalf("allocate %s: %v", name, err)
		}
		t.Cleanup(func() { dev.WithContext(b.Free) })
		r.bufs[name] = b
		err = cudalaunch.OwnedKernel(fill).Grid(1024, 1, 1).Block(256, 1, 1).On(stream).Launch(b, uint64(words), prefetchprobe.Seed(name))
		if err != nil {
			t.Fatalf("fill %s: %v", name, err)
		}
	}
	if err := stream.Synchronize(nil); err != nil {
		t.Fatal(err)
	}
	if r.stamps, err = cudamem.Alloc[uint64](dev, 8*r.sms); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.WithContext(r.stamps.Free) })
	if r.sums, err = cudamem.Alloc[uint32](dev, 4*r.sms); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.WithContext(r.sums.Free) })
	if r.codeOut, err = cudamem.Alloc[uint64](dev, 4*r.sms); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.WithContext(r.codeOut.Free) })
	r.spell = make(map[string]*cuda.Kernel)
	for _, sp := range prefetchprobe.Spellings {
		if have["spell:"+sp.Name] {
			r.spell[sp.Name], _ = r.load(prefetchprobe.SpellSource(sp), prefetchprobe.SpellKernel)
		}
	}
	r.codes, r.codeBytes = make(map[int]*cuda.Kernel), make(map[int]int)
	for _, n := range prefetchprobe.CodeSizes {
		r.codes[n], r.codeBytes[n] = r.load(prefetchprobe.CodeSource(n), prefetchprobe.CodeKernel)
	}
	return r
}

// writeRound runs every arm the device supports, in plan order or, on
// rounds 1 and 2 of every 4, in reverse, and writes one sample per emit.
// Each arm runs three times; the third is the sample.
func writeRound(t *testing.T, dev *cuda.Device, round int, path string) {
	var facts Facts
	if err := json.Unmarshal([]byte(os.Getenv(factsEnv)), &facts); err != nil {
		t.Fatalf("%s: %v", factsEnv, err)
	}
	have := facts.have()
	arms, err := prefetchprobe.Plan(facts.L2Bytes, facts.SMs)
	if err != nil {
		t.Fatal(err)
	}
	arms = slices.DeleteFunc(arms, func(a prefetchprobe.Arm) bool {
		return slices.ContainsFunc(a.Needs, func(f string) bool { return !have[f] })
	})
	order := "plan order"
	if round%4 == 1 || round%4 == 2 {
		slices.Reverse(arms)
		order = "reverse order"
	}

	r := newRig(t, dev, facts)

	log, err := prefetchprobe.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer log.Close()
	r.reset()
	defer r.reset()
	for _, arm := range arms {
		for rep := range 3 {
			for _, st := range arm.Steps {
				if st.Reset {
					r.reset()
					continue
				}
				var a, b, first, second phase
				var sms int
				note := ""
				switch {
				case st.Spell != "":
					b, sms = r.runSpell(st.Spell, st.Op.B)
				case st.Code != 0:
					first, second, sms = r.runCode(st.Code)
					note = fmt.Sprintf("; code %d bytes", r.codeBytes[st.Code])
				default:
					a, b, sms = r.run(st.Op)
				}
				if rep < 2 {
					continue
				}
				for _, e := range st.Emit {
					p := b
					switch e.Phase {
					case 'A':
						p = a
					case 'T':
						p = phase{a.ns + b.ns, a.span + b.span}
					case 'F':
						p = first
					case 'S':
						p = second
					}
					err := log.Write(prefetchprobe.Sample{
						Probe: e.Probe, Arm: e.Arm, Null: e.IsNull, Sample: round, NS: p.ns,
						Unit: "device ns per operation, mean over blocks", SMs: sms,
						CodeBytes: r.code, CubinSHA256: r.sha,
						Driver: facts.Driver, Toolkit: facts.Toolkit,
						Note: fmt.Sprintf("span %d ns; %s; from launch of %s%s", p.span, order, arm.Name, note),
					})
					if err != nil {
						t.Fatal(err)
					}
				}
			}
		}
	}
}

// explore prints single-shot trials of what keeps a region in L2 and what
// lets it go. Each trial uses a region of its own, an eighth of L2, that
// no other trial touches, because an eviction hint may outlive the launch
// that gave it. A trial is a sequence of steps and ends by reading its
// region; the time of that read is the result.
func explore(t *testing.T, dev *cuda.Device) {
	var facts Facts
	if err := json.Unmarshal([]byte(os.Getenv(factsEnv)), &facts); err != nil {
		t.Fatalf("%s: %v", factsEnv, err)
	}
	r := newRig(t, dev, facts)
	m := r.tiles["M"]
	l2 := facts.L2Bytes / (facts.SMs * prefetchprobe.Tile)
	const (
		load    = "load"
		first   = "load evict_first"
		last    = "load evict_last"
		normal  = "load evict_normal"
		markL   = "prefetch evict_last"
		markN   = "prefetch evict_normal"
		reset   = "cuCtxResetPersistingL2Cache"
		disturb = "8xL2 stream"
		half    = "L2/2 stream"
		one     = "1xL2 stream"
		two     = "2xL2 stream"
		halfF   = "L2/2 evict_first stream"
		oneF    = "1xL2 evict_first stream"
		twoF    = "2xL2 evict_first stream"
	)
	trials := [][]string{
		{load},
		{load, disturb},
		{last, disturb},
		{last, disturb, disturb, disturb, disturb},
		{last, load, disturb},
		{last, normal, disturb},
		{last, first, disturb},
		{last, markN, disturb},
		{last, reset, disturb},
		{load, markL, disturb},
		{load, markL, markN, disturb},
		{first},
		{first, half},
		{load, half},
		{load, one},
		{load, two},
		{load, halfF},
		{load, oneF},
		{load, twoF},
		{first, halfF},
		{normal, disturb},
		{load, disturb},
	}
	if len(trials) > r.tiles["K"]/m {
		t.Fatalf("%d trials, %d regions", len(trials), r.tiles["K"]/m)
	}
	stream := func(tiles, hint int) prefetchprobe.Op {
		return prefetchprobe.Op{B: prefetchprobe.Region{Buf: "W", Tiles: tiles}, BHint: hint, Work: 1}
	}
	// Warm the kernel and the buffers' mappings on M, which no trial uses.
	for range 3 {
		r.run(stream(4*l2, 0))
		r.run(prefetchprobe.Op{B: prefetchprobe.Region{Buf: "M", Tiles: m}, Work: 1})
	}
	for i, steps := range trials {
		k := prefetchprobe.Region{Buf: "K", Tiles: m, Off: i * m}
		for _, s := range steps {
			switch s {
			case load, first, last, normal:
				hint := map[string]int{load: 0, first: prefetchprobe.EvictFirst, last: prefetchprobe.EvictLast, normal: prefetchprobe.EvictNormal}[s]
				r.run(prefetchprobe.Op{B: k, BHint: hint, Work: 1})
			case markL, markN:
				mode := map[string]int{markL: prefetchprobe.MarkEvictLast, markN: prefetchprobe.MarkEvictNormal}[s]
				r.run(prefetchprobe.Op{P: k, Mode: mode, Line: 128, Work: 1})
			case reset:
				r.reset()
			case disturb:
				r.run(prefetchprobe.Op{B: prefetchprobe.Region{Buf: "D", Tiles: 8 * l2}, Work: 1})
			case half, one, two:
				r.run(stream(map[string]int{half: l2 / 2, one: l2, two: 2 * l2}[s], 0))
			case halfF, oneF, twoF:
				r.run(stream(map[string]int{halfF: l2 / 2, oneF: l2, twoF: 2 * l2}[s], prefetchprobe.EvictFirst))
			}
		}
		_, b, _ := r.run(prefetchprobe.Op{B: k, Work: 1})
		fmt.Printf("explore %2d %7.0f ns  %s, read\n", i, b.ns, strings.Join(steps, ", "))
	}
	// How much can persist: load all of W, 4 times L2, evict_last, pass
	// the 8-L2 stream, and read W back an L2/2 at a time. A cold L2/2
	// takes about 4.5 times as long as one in L2.
	r.reset()
	w := prefetchprobe.Region{Buf: "W", Tiles: 4 * l2}
	r.run(prefetchprobe.Op{B: w, BHint: prefetchprobe.EvictLast, Work: 1})
	r.run(prefetchprobe.Op{B: prefetchprobe.Region{Buf: "D", Tiles: 8 * l2}, Work: 1})
	for off := 0; off < 4*l2; off += l2 / 2 {
		_, b, _ := r.run(prefetchprobe.Op{B: prefetchprobe.Region{Buf: "W", Tiles: l2 / 2, Off: off}, Work: 1})
		fmt.Printf("explore    %7.0f ns  4xL2 loaded evict_last, 8xL2 stream, read L2/2 at %g L2\n", b.ns, float64(off)/float64(l2))
	}
	r.reset()
	for _, tiles := range []int{l2 / 4, l2 / 2, 3 * l2 / 4, l2} {
		w := prefetchprobe.Region{Buf: "W", Tiles: tiles}
		r.run(prefetchprobe.Op{B: w, BHint: prefetchprobe.EvictLast, Work: 1})
		r.run(prefetchprobe.Op{B: prefetchprobe.Region{Buf: "D", Tiles: 8 * l2}, Work: 1})
		_, last, _ := r.run(prefetchprobe.Op{B: w, Work: 1})
		r.reset()
		r.run(prefetchprobe.Op{B: prefetchprobe.Region{Buf: "D", Tiles: 8 * l2}, Work: 1})
		_, cold, _ := r.run(prefetchprobe.Op{B: w, Work: 1})
		_, warm, _ := r.run(prefetchprobe.Op{B: w, Work: 1})
		fmt.Printf("explore    %7.0f ns  %g L2 loaded evict_last, 8xL2 stream, read; cold %.0f ns, just read %.0f ns\n",
			last.ns, float64(tiles)/float64(l2), cold.ns, warm.ns)
	}
	// The first trials' regions again, after everything above.
	for i := range 5 {
		_, b, _ := r.run(prefetchprobe.Op{B: prefetchprobe.Region{Buf: "K", Tiles: m, Off: i * m}, Work: 1})
		fmt.Printf("explore %2d %7.0f ns  read again at the end\n", i, b.ns)
	}
}
