// Kernelrankcorpus writes the L4 planted-kernel corpus of package
// kernelrank from the retained captures of the advisecheck G2 campaign.
//
//	kernelrankcorpus -cudaprof BIN -captures DIR -confirm confirm_receipts.json \
//		-advisecheck ../../../cudaprof/advise/advisecheck/testdata/g2_l4 \
//		-o ../../testdata/l4-planted.jsonl
//
// The captures are not in the repository; their digests are, in the
// advisecheck manifest, and a capture whose digest differs is refused.
// Times and launch geometry are read with "cudaprof kernels -json",
// compiled resources from the cubins each capture embeds. The work of
// each candidate is arithmetic on the planted kernel sources and launch
// parameters (advisecheck/testdata/planted, internal/cmd/adviseplanted),
// written out beside each number below.
package main

import (
	"crypto/sha256"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaoccupancy"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

var (
	cudaprof    = flag.String("cudaprof", "cudaprof", "cudaprof binary")
	captures    = flag.String("captures", "", "directory of cNNN.pprof captures")
	confirm     = flag.String("confirm", "", "confirm_receipts.json of the campaign")
	advisecheck = flag.String("advisecheck", "", "advisecheck testdata/g2_l4 directory (labels.json, manifest.json)")
	out         = flag.String("o", "", "output corpus file")
)

const mib = 1 << 20

// An experiment maps one planted cause to a decision.
type experiment struct {
	cause      string
	label      string
	kernels    []string
	span       bool // time the device span instead of the kernel sum
	unmodelled []string
	shapes     map[string]int64
	work       func(setting float64) kernelrank.Work
}

func experiments() []experiment {
	const threads = 232 * 256
	idx := func(s float64, vals ...float64) float64 { return vals[int(s)] }
	launchWork := func(s float64) kernelrank.Work {
		// s = 0: four launches each of k04a over 3*2097152 floats and k04d
		// over 2097152. s > 0: 98*s launches over 116*256 floats each.
		// Every element is one 4-byte load, one FMA or divide, one store.
		elems, ws := 4.0*(3*2097152+2097152), 2.0*4*3*2097152
		if s > 0 {
			elems, ws = 98*s*116*256, 2*4*116*256
		}
		return kernelrank.Work{ReadBytes: int64(4 * elems), WriteBytes: int64(4 * elems), WorkingSetBytes: int64(ws),
			ScalarFLOPs: 2 * elems, Access: kernelrank.Sweep,
			Derivation: "k04.cu, adviseplanted main.go kindK04: elements = launches x count; 4 B read, 4 B written, 2 FLOPs each"}
	}
	return []experiment{
		{cause: "memory-bound-stream", label: "saxpy-like stream over three 64 MiB arrays", kernels: []string{"k01"},
			shapes: map[string]int64{"elements": 4 << 20, "element_bytes": 16},
			work: func(s float64) kernelrank.Work {
				reps, passes := idx(s, 128, 32, 8, 2, 0), idx(s, 1, 2, 3, 4, 6)
				perComp := 2 + 5*reps // mul+add, then per rep two FMAs and a mul
				if reps > 0 {
					perComp += 2
				}
				return kernelrank.Work{ReadBytes: int64(128 * mib * passes), WriteBytes: int64(64 * mib * passes), WorkingSetBytes: 192 * mib,
					ScalarFLOPs: (4 << 20) * 4 * perComp * passes, Access: kernelrank.Sweep,
					Derivation: "k01.cu: per pass reads a and b (2 x 64 MiB), writes c (64 MiB); FLOPs = 4194304 x 4 x (2 + 5*FMA_REPS [+2]) x passes"}
			}},
		{cause: "compute-bound-mma", label: "mma.sync m16n8k16 loop", kernels: []string{"k02"},
			shapes: map[string]int64{"outer_iters": 1024},
			work: func(s float64) kernelrank.Work {
				const t = 232 * 128
				w := kernelrank.Work{ReadBytes: t * 1024 * 32, WriteBytes: t * 4, WorkingSetBytes: 4*mib + t*4, Access: kernelrank.Sweep,
					Derivation: "k02.cu: 29696 threads x 1024 iters x one 32 B sector of a 4 MiB source; INNER_STEPS mma per warp per iter at 2*16*8*16 FLOPs; with INNER_STEPS=0, 16 x 4 scalar FMAs per thread per iter"}
				if s == 0 {
					w.ScalarFLOPs = t * 1024 * 16 * 4 * 2
				} else {
					// k02.cu issues mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32.
					w.TensorFLOPs, w.TensorPrecision = (t/32)*1024*s*4096, cudaroofline.FP16Tensor
				}
				return w
			}},
		{cause: "latency-tiny-grid", label: "fixed 4640 chunks spread over the grid", kernels: []string{"k03"},
			shapes: map[string]int64{"total_chunks": 4640, "inner_reps": 64},
			work: func(float64) kernelrank.Work {
				return kernelrank.Work{ReadBytes: 4640 * 128 * 4, WriteBytes: 0, WorkingSetBytes: 4640 * 128 * 4, ScalarFLOPs: 4640 * 128 * (64*4*2 + 1), Access: kernelrank.Sweep,
					Derivation: "k03.cu: 4640 chunks x 128 threads, each one 4 B load and 64 x 4 FMAs, whatever the grid; the output store is under 0.1 MiB and not counted"}
			}},
		{cause: "launch-overhead", label: "elementwise maps, batched or split into short launches", kernels: []string{"k04a", "k04b", "k04c", "k04d"},
			unmodelled: []string{"candidates do different amounts of work"}, work: launchWork},
		{cause: "launch-overhead", label: "elementwise maps, batched or split into short launches", kernels: []string{"k04a", "k04b", "k04c", "k04d"}, span: true,
			unmodelled: []string{"candidates do different amounts of work"}, work: launchWork},
		{cause: "bank-conflict", label: "shared-memory gather at a stride", kernels: []string{"k05"},
			shapes: map[string]int64{"iters": 8192}, unmodelled: []string{"shared-memory access stride (bank conflicts)"},
			work: func(float64) kernelrank.Work {
				return kernelrank.Work{ReadBytes: 232 * 4096 * 4, WriteBytes: threads * 4, WorkingSetBytes: 65536*4 + threads*4, ScalarFLOPs: threads * 8192 * (8*2 + 4), Access: kernelrank.Sweep,
					Derivation: "k05.cu: 232 blocks fill 4096 floats of shared memory from a 64 Ki-float source; 8192 iters x (8 FMAs + 4 multiplies) per thread"}
			}},
		{cause: "uncoalesced-load", label: "warp loads at a lane stride", kernels: []string{"k06"},
			shapes:     map[string]int64{"iters": 1024},
			unmodelled: []string{"cache-line and TLB reach of a warp load beyond its 32 B sectors"},
			work: func(s float64) kernelrank.Work {
				// A warp load of 32 lanes at stride s floats touches
				// min(32, 4*max(1,s)) sectors of 32 B.
				sectors := min(32, 4*max(1, s))
				const warps, starts = threads / 32, 2 * (1855 + 4*1023 + 1)
				return kernelrank.Work{ReadBytes: int64(warps * 1024 * 2 * sectors * 32), WriteBytes: threads * 4,
					WorkingSetBytes: int64(starts*sectors*32) + threads*4, ScalarFLOPs: threads * 1024 * 2, Access: kernelrank.Sweep,
					Derivation: "k06.cu: 1856 warps x 1024 iters x 2 loads x sectors x 32 B; distinct load bases are 2 x 5948 multiples of 1024 floats"}
			}},
		{cause: "register-spill", label: "recurrence over a live array", kernels: []string{"k07"},
			shapes: map[string]int64{"iters": 512},
			work: func(s float64) kernelrank.Work {
				live := idx(s, 8, 56, 80, 112, 152)
				return kernelrank.Work{ReadBytes: int64(threads * (live + 512) * 4), WriteBytes: threads * 4, WorkingSetBytes: 4*mib + threads*4,
					ScalarFLOPs: threads * 512 * live * 5, Access: kernelrank.Sweep,
					Derivation: "k07.cu: per thread LIVE_ARR + 512 loads of 4 B from a 4 MiB source; 512 iters x LIVE_ARR x (FMA + 3 scalar ops)"}
			}},
		{cause: "occupancy-limit", label: "dependent random loads with a live register array", kernels: []string{"k08"},
			shapes:     map[string]int64{"iters": 1024},
			unmodelled: []string{"each load's address depends on the previous load (latency, not bandwidth)"},
			work: func(s float64) kernelrank.Work {
				const t = 696 * 128
				live := idx(s, 8, 52, 84, 124, 184)
				return kernelrank.Work{ReadBytes: int64(t * (live*4 + 1024*32)), WriteBytes: t * 4, WorkingSetBytes: 256 * mib,
					ScalarFLOPs: t * 1024 * live * 5, Access: kernelrank.Random,
					Derivation: "k08.cu: 89088 threads x 1024 loads, each its own 32 B sector of a 256 MiB buffer at a hashed address; 1024 iters x LIVE_N x (FMA + 3 scalar ops)"}
			}},
		{cause: "barrier-stall", label: "four barrier phases with extra work on warp 0", kernels: []string{"k09"},
			shapes:     map[string]int64{"outer_iters": 512},
			unmodelled: []string{"per-thread serial work: seven warps of each block wait at the barrier for warp 0"},
			work: func(s float64) kernelrank.Work {
				return kernelrank.Work{ReadBytes: threads * 4, WriteBytes: threads * 4, WorkingSetBytes: 65536*4 + threads*4,
					ScalarFLOPs: threads*4*128*16*2 + 232*32*4*128*s*2*2, Access: kernelrank.Sweep,
					Derivation: "k09.cu: 4 phases x 128 iters x 16 FMAs per thread, plus 2*w0_extra FMAs per iter on the 32 threads of warp 0 of each of 232 blocks"}
			}},
		{cause: "l2-thrash", label: "2 GiB of warp line reads over a working set", kernels: []string{"k10"},
			shapes: map[string]int64{"total_reads": 16 << 20},
			work: func(s float64) kernelrank.Work {
				return kernelrank.Work{ReadBytes: (16 << 20) * 128, WriteBytes: threads * 4, WorkingSetBytes: int64(idx(s, 6, 36, 72, 144, 384) * mib),
					ScalarFLOPs: (16 << 20) * 32 * 4 * 2, Access: kernelrank.Random,
					Derivation: "k10.cu: 16777216 warp reads of one 128 B line at a hashed line index within ws_lines x 128 B; 4 FMAs per lane per read"}
			}},
		{cause: "host-idle", label: "20 stream launches with a host sleep between them", kernels: []string{"k11"},
			shapes: map[string]int64{"launches": 20}, unmodelled: []string{"host sleep between launches, outside the kernel-sum boundary"},
			work: func(float64) kernelrank.Work {
				return kernelrank.Work{ReadBytes: 20 * 3 * 8 * mib, WriteBytes: 20 * 3 * 8 * mib, WorkingSetBytes: 16 * mib,
					ScalarFLOPs: 20 * 3 * 524288 * 4 * 2, Access: kernelrank.Sweep,
					Derivation: "k11.cu: 20 launches x 3 reps over 524288 float4 (8 MiB) read and written; 4 FMAs per element"}
			}},
	}
}

type label struct {
	Case    string  `json:"case"`
	Cause   string  `json:"cause"`
	Knob    string  `json:"knob"`
	Setting float64 `json:"setting"`
}

type kernelsReport struct {
	Validity struct {
		Contention struct {
			Summary string `json:"summary"`
		} `json:"contention"`
	} `json:"validity"`
	Window struct {
		WindowNs int64 `json:"window_ns"`
	} `json:"window"`
	Kernels []struct {
		Kernel   string `json:"kernel"`
		Launches int    `json:"launches"`
		SummedNs int64  `json:"summed_ns"`
		Configs  []struct {
			Grid     [3]uint32 `json:"grid"`
			Block    [3]uint32 `json:"block"`
			Dynamic  int       `json:"dynamic_shared_memory"`
			Launches int       `json:"launches"`
		} `json:"configs"`
	} `json:"kernels"`
}

type capture struct {
	id, sha string
	report  kernelsReport
	cubin   map[string]cudaoccupancy.KernelResourceInfo
}

func main() {
	log.SetFlags(0)
	log.SetPrefix("kernelrankcorpus: ")
	flag.Parse()
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func readJSON(path string, v any) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, v)
}

func run() error {
	var labels struct {
		Cases []label `json:"cases"`
	}
	if err := readJSON(filepath.Join(*advisecheck, "labels.json"), &labels); err != nil {
		return err
	}
	var manifest struct {
		Cases []struct {
			ID  string `json:"id"`
			SHA string `json:"capture_sha256"`
		} `json:"cases"`
	}
	if err := readJSON(filepath.Join(*advisecheck, "manifest.json"), &manifest); err != nil {
		return err
	}
	want := make(map[string]string)
	for _, c := range manifest.Cases {
		want[c.ID] = c.SHA
	}
	var receipts []struct {
		Cause    string  `json:"cause"`
		Setting  float64 `json:"setting"`
		Metric   string  `json:"metric"`
		Mode     string  `json:"mode"`
		Measured float64 `json:"measured"`
		Case     string  `json:"rep_case_id"`
	}
	if err := readJSON(*confirm, &receipts); err != nil {
		return err
	}

	type key struct {
		cause   string
		setting float64
	}
	byArm := make(map[key][]label)
	knob := make(map[string]string)
	for _, l := range labels.Cases {
		byArm[key{l.Cause, l.Setting}] = append(byArm[key{l.Cause, l.Setting}], l)
		knob[l.Cause] = l.Knob
	}
	tmp, err := os.MkdirTemp("", "kernelrankcorpus")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	caps := make(map[string]*capture)
	load := func(id string) (*capture, error) {
		if c := caps[id]; c != nil {
			return c, nil
		}
		c, err := readCapture(tmp, id, want[id])
		caps[id] = c
		return c, err
	}

	f, err := os.Create(*out)
	if err != nil {
		return err
	}
	defer f.Close()
	enc := json.NewEncoder(f)
	for _, e := range experiments() {
		d := kernelrank.Decision{
			Schema: kernelrank.Schema, ID: "l4-planted/" + e.cause + "/kernel-sum", Experiment: "l4-planted/" + e.cause,
			Workload: kernelrank.Workload{Label: e.label, Shapes: e.shapes, Unmodelled: e.unmodelled},
			Device: kernelrank.Device{Product: "NVIDIA L4", Arch: "sm_89", Driver: "580.178.04", Marking: kernelrank.Retained, Facts: map[string]kernelrank.Fact{
				kernelrank.FactL2Bytes: {Value: 48 * mib, Basis: kernelrank.Unverified,
					Note: "48 MiB, as stated in nvidia/x/cudaroofline/doc.go and nvidia/internal/cmd/adviseplanted/plan.go; no probe is retained"},
			}},
			Toolchain: kernelrank.Toolchain{Compiler: "Cuda compilation tools, release 12.9, V12.9.41", Profiler: "cudaprof capture v3, CUPTI 27 (libcupti.so.12), agent 712b19448", Marking: kernelrank.Retained},
			Boundary: kernelrank.Boundary{Kind: kernelrank.KernelSum, Marking: kernelrank.Retained,
				Method: "cudaprof kernels -json: summed CUPTI device durations of " + strings.Join(e.kernels, ", ") + " in one capture"},
			Provenance: kernelrank.Provenance{
				Custody: kernelrank.Local, Interleaved: true,
				Source: "nvidia/x/cudaprof/advise/advisecheck/testdata/g2_l4 (manifest digests); sources in testdata/planted; runner nvidia/internal/cmd/adviseplanted",
				Commit: "07f23cdc92c11aefa3e5a3aeec14a07bdd2664c5", Date: "2026-11-10", Host: "lib-nccl-2xl4-20261106 GPU1",
				Contention: "gpu-lock held for the campaign; every capture reports uncontended (host_cpu=clean); order randomized, three replicates per candidate",
				Note:       "captures carry PC sampling at period 10",
			},
		}
		if e.span {
			d.ID = "l4-planted/" + e.cause + "/device-span"
			d.Boundary = kernelrank.Boundary{Kind: kernelrank.DeviceSpan, SubmitGaps: true, Marking: kernelrank.Retained,
				Method: "cudaprof kernels -json: window_ns, first to last device activity of the capture, idle between launches included"}
		}
		var settings []float64
		for k := range byArm {
			if k.cause == e.cause {
				settings = append(settings, k.setting)
			}
		}
		sort.Float64s(settings)
		var control []int64
		for i, s := range settings {
			c := kernelrank.Candidate{Name: fmt.Sprintf("%s=%g", knob[e.cause], s), Split: kernelrank.Fit, Work: e.work(s)}
			if i%2 == 1 {
				c.Split = kernelrank.HeldOut
			}
			ls := byArm[key{e.cause, s}]
			sort.Slice(ls, func(i, j int) bool { return ls[i].Case < ls[j].Case })
			for n, l := range ls {
				cp, err := load(l.Case)
				if err != nil {
					return err
				}
				if !strings.HasPrefix(cp.report.Validity.Contention.Summary, "uncontended") {
					return fmt.Errorf("%s: contention %q", l.Case, cp.report.Validity.Contention.Summary)
				}
				launches, ns, err := cp.launches(e.kernels)
				if err != nil {
					return fmt.Errorf("%s: %w", l.Case, err)
				}
				if e.span {
					ns = cp.report.Window.WindowNs
				}
				if n == 0 {
					c.Launches = launches
				} else if fmt.Sprint(deref(launches)) != fmt.Sprint(deref(c.Launches)) {
					return fmt.Errorf("%s: launches differ between replicates", l.Case)
				}
				c.Samples = append(c.Samples, kernelrank.Sample{Ns: ns, Marking: kernelrank.Retained, Capture: l.Case, CaptureSHA256: cp.sha})
				for _, k := range cp.report.Kernels {
					if k.Kernel == "k00" {
						control = append(control, k.SummedNs)
					}
				}
			}
			for _, r := range receipts {
				if r.Cause == e.cause && r.Setting == s && r.Mode == "ncu" {
					c.Profiles = append(c.Profiles, kernelrank.Profile{Metric: r.Metric, Value: r.Measured,
						Source: "ncu replay of " + r.Case + ", campaign confirm_receipts.json"})
				}
			}
			d.Candidates = append(d.Candidates, c)
		}
		if len(control) > 0 {
			d.Control = &kernelrank.Control{Kernel: "k00", Ns: control}
		}
		// The campaign kept no build flags, source digests, device-reported
		// residency or stall profile per candidate; the record says so.
		d.Provenance.Waived = d.Missing()
		if err := d.Validate(); err != nil {
			return err
		}
		if err := enc.Encode(d); err != nil {
			return err
		}
	}
	return f.Close()
}

func deref(ls []kernelrank.Launch) []string {
	var out []string
	for _, l := range ls {
		out = append(out, fmt.Sprint(l.Kernel, l.Count, l.Grid, l.Block, l.DynamicShared, *l.Registers, *l.StaticShared, *l.FrameBytes))
	}
	return out
}

func readCapture(tmp, id, want string) (*capture, error) {
	path := filepath.Join(*captures, id+".pprof")
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	c := &capture{id: id, sha: fmt.Sprintf("%x", sha256.Sum256(b)), cubin: make(map[string]cudaoccupancy.KernelResourceInfo)}
	if c.sha != want {
		return nil, fmt.Errorf("%s: sha256 %s, manifest says %s", id, c.sha, want)
	}
	js, err := exec.Command(*cudaprof, "kernels", "-json", path).Output()
	if err != nil {
		return nil, fmt.Errorf("cudaprof kernels %s: %w", id, err)
	}
	if err := json.Unmarshal(js, &c.report); err != nil {
		return nil, fmt.Errorf("cudaprof kernels %s: %w", id, err)
	}
	dir := filepath.Join(tmp, id)
	if msg, err := exec.Command(*cudaprof, "-extract", dir, path).CombinedOutput(); err != nil {
		return nil, fmt.Errorf("cudaprof -extract %s: %w\n%s", id, err, msg)
	}
	cubins, err := filepath.Glob(filepath.Join(dir, "*.cubin"))
	if err != nil {
		return nil, err
	}
	for _, name := range cubins {
		img, err := os.ReadFile(name)
		if err != nil {
			return nil, err
		}
		infos, err := cudaoccupancy.ReadKernelInfoBytes(img)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		for _, k := range infos {
			if _, dup := c.cubin[k.Name]; dup {
				return nil, fmt.Errorf("%s: kernel %s in two modules", id, k.Name)
			}
			c.cubin[k.Name] = k
		}
	}
	return c, os.RemoveAll(dir)
}

// launches returns the capture's launch configurations of the named
// kernels and the sum of their device durations.
func (c *capture) launches(kernels []string) ([]kernelrank.Launch, int64, error) {
	var out []kernelrank.Launch
	var ns int64
	for _, name := range kernels {
		for _, k := range c.report.Kernels {
			if k.Kernel != name {
				continue
			}
			info, ok := c.cubin[name]
			if !ok || info.RegisterAllocation != cudaoccupancy.RegisterAllocationPresent {
				return nil, 0, fmt.Errorf("no compiled resources for %s", name)
			}
			ns += k.SummedNs
			for _, cfg := range k.Configs {
				reg, shared, frame := info.Registers, info.SharedMemBytes, info.FrameSizeBytes
				out = append(out, kernelrank.Launch{Kernel: name, Count: cfg.Launches, Grid: cfg.Grid, Block: cfg.Block,
					DynamicShared: cfg.Dynamic, Registers: &reg, StaticShared: &shared, FrameBytes: &frame})
			}
		}
	}
	if len(out) == 0 {
		return nil, 0, fmt.Errorf("none of %v launched", kernels)
	}
	return out, ns, nil
}
