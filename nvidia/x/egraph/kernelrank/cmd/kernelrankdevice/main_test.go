package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaoccupancy"
	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

func readCorpus(t *testing.T, name string) []kernelrank.Decision {
	t.Helper()
	f, err := os.Open(name)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	ds, err := kernelrank.Read(f)
	if err != nil {
		t.Fatal(err)
	}
	return ds
}

func TestSuite(t *testing.T) {
	for _, sms := range []int{48, 58, 1} {
		ids := make(map[string]bool)
		es := suite(sms)
		if len(es) < 4 {
			t.Errorf("%d SMs: %d experiments, want at least 4", sms, len(es))
		}
		for _, e := range es {
			if ids[e.id] || e.label == "" || len(e.arms) < 2 {
				t.Errorf("%d SMs: experiment %q repeated, unlabelled or with %d arms", sms, e.id, len(e.arms))
			}
			ids[e.id] = true
			names := make(map[string]bool)
			for _, a := range e.arms {
				switch {
				case names[a.name]:
					t.Errorf("%s: arm %s repeated", e.id, a.name)
				case a.grid == 0 || a.block == 0 || a.block > 1024 || a.block%32 != 0:
					t.Errorf("%s/%s: grid %d, block %d", e.id, a.name, a.grid, a.block)
				case a.count < 1 || a.count > maxLaunches || (a.count > 1 && !e.span):
					t.Errorf("%s/%s: %d launches", e.id, a.name, a.count)
				case a.work.Derivation == "" || a.work.ReadBytes <= 0 || a.work.WorkingSetBytes <= 0 || a.work.ScalarFLOPs <= 0:
					t.Errorf("%s/%s: work %+v", e.id, a.name, a.work)
				case !strings.Contains(unitSource(max(1, a.unroll)), "__global__ void "+a.kernel+"("):
					t.Errorf("%s/%s: no kernel %s in kernels.cu", e.id, a.name, a.kernel)
				case a.args == nil || a.out == nil || a.want <= 0:
					t.Errorf("%s/%s: no arguments or no check", e.id, a.name)
				}
				names[a.name] = true
			}
		}
	}
}

// TestSuiteWork recomputes the work of a few arms on 48 SMs by hand.
func TestSuiteWork(t *testing.T) {
	arms := make(map[string]arm)
	for _, e := range suite(48) {
		for _, a := range e.arms {
			arms[e.id+"/"+a.name] = a
		}
	}
	for _, tt := range []struct {
		arm              string
		grid, block      uint32
		read, write, set int64
		flops            float64
	}{
		// 8 Mi elements, 2 passes: 16 B read and 8 B written per element; 3 FLOPs per pass.
		{"stream-mix/reps=0,passes=2", 192, 256, 134217728, 67108864, 100663296, 50331648},
		// 3 passes at 3 + 2*64 FLOPs.
		{"stream-mix/reps=64,passes=3", 192, 256, 201326592, 100663296, 100663296, 3296722944},
		// 49152 threads in 1536 warps, 4096 lines of 128 B each.
		{"working-set/working-set-mib=24", 192, 256, 805306368, 196608, 25362432, 402653184},
		// 5760 chunks of 128 threads; 256 reps of 4 multiply-adds and an add.
		{"grid-shape/grid=6", 6, 128, 2949120, 0, 2949120, 1510686720},
		{"block-size/block=1024", 48, 1024, 134217728, 67108864, 100663296, 184549376},
		// 49152 rows by 512 columns.
		{"unroll/unroll=4", 192, 256, 201326592, 196608, 100859904, 50331648},
		{"launch-split/launches=16", 192, 256, 134217728, 67108864, 201326592, 50331648},
	} {
		a, ok := arms[tt.arm]
		if !ok {
			t.Errorf("no arm %s", tt.arm)
			continue
		}
		w := a.work
		if a.grid != tt.grid || a.block != tt.block || w.ReadBytes != tt.read || w.WriteBytes != tt.write || w.WorkingSetBytes != tt.set || w.ScalarFLOPs != tt.flops {
			t.Errorf("%s: grid %d block %d, read %d write %d set %d flops %.0f; want %d %d, %d %d %d %.0f",
				tt.arm, a.grid, a.block, w.ReadBytes, w.WriteBytes, w.WorkingSetBytes, w.ScalarFLOPs,
				tt.grid, tt.block, tt.read, tt.write, tt.set, tt.flops)
		}
	}
}

func TestUnitSource(t *testing.T) {
	for _, u := range []int{1, 8} {
		src := unitSource(u)
		if strings.Contains(src, "UNROLL\n") || !strings.Contains(src, fmt.Sprintf("#pragma unroll %d\n", u)) {
			t.Errorf("unroll=%d: source keeps the placeholder or lacks the pragma", u)
		}
	}
}

// fakeRecord returns a record as a device run would fill it, for a
// device the tree has records of.
func fakeRecord(t *testing.T) record {
	t.Helper()
	r := record{
		dev:      kernelrank.Device{Product: "NVIDIA GB10", Arch: "sm_121", Driver: "1.2; cuda driver api 13000", Marking: kernelrank.Retained},
		compiler: "NVRTC 13.0", flags: "-arch=sm_121", units: make(map[int]*unit),
		opt: options{id: "t", samples: 10, contention: "none", rawName: "dir/t.raw.jsonl"},
	}
	for _, u := range []int{1, 2, 4, 8} {
		r.units[u] = &unit{sourceSHA: strings.Repeat(fmt.Sprint(u), 64), info: make(map[string]cudaoccupancy.KernelResourceInfo), code: make(map[string]int)}
		for _, k := range []string{"stream", "spread", "gather", "gemv"} {
			r.units[u].code[k] = 640
			r.units[u].info[k] = cudaoccupancy.KernelResourceInfo{Name: k, RegisterAllocation: cudaoccupancy.RegisterAllocationPresent, Registers: 16}
		}
	}
	return r
}

// fakeTimes returns ten timings per arm of e and of its null arm: arm i
// takes 1000*(i+1) ns give or take 1%, the null arm what arm 0 takes.
func fakeTimes(e experiment) [][]timing {
	times := make([][]timing, len(e.arms)+1)
	for i := range times {
		base := int64(1000 * (i%len(e.arms) + 1))
		for s := range 10 {
			ns := base + base*int64(s%3-1)/100
			times[i] = append(times[i], timing{sum: ns, span: 2 * ns, capture: fmt.Sprintf("t.raw.jsonl:%d", 1+s), sha: strings.Repeat("a", 64)})
		}
	}
	return times
}

// TestDecision builds every decision of the suite from invented timings
// and checks that the records are complete, say what they lack and
// survive the corpus reader.
// TestLaunchWork checks that the work recorded per launch sums to the
// candidate's for every arm of more than one launch, and one share by
// hand.
func TestLaunchWork(t *testing.T) {
	r := fakeRecord(t)
	split := 0
	for _, e := range suite(48) {
		d, err := r.decision(e, kernelrank.KernelSpan, fakeTimes(e))
		if err != nil {
			t.Fatalf("%s: %v", e.id, err)
		}
		for i, c := range d.Candidates {
			a := e.arms[i]
			var sum kernelrank.Work
			own := 0
			for _, l := range c.Launches {
				if l.Work == nil {
					continue
				}
				own++
				if !strings.HasPrefix(l.Work.Derivation, c.Work.Derivation) || l.Work.Derivation == c.Work.Derivation || l.Work.Access != c.Work.Access {
					t.Errorf("%s/%s: launch derivation %q, access %q", e.id, c.Name, l.Work.Derivation, l.Work.Access)
				}
				sum.ReadBytes += l.Work.ReadBytes
				sum.WriteBytes += l.Work.WriteBytes
				sum.WorkingSetBytes += l.Work.WorkingSetBytes
				sum.TensorFLOPs += l.Work.TensorFLOPs
				sum.ScalarFLOPs += l.Work.ScalarFLOPs
			}
			if a.count == 1 {
				if own != 0 {
					t.Errorf("%s/%s: one launch records its own work", e.id, c.Name)
				}
				continue
			}
			split++
			w := c.Work
			if own != len(c.Launches) || sum.ReadBytes != w.ReadBytes || sum.WriteBytes != w.WriteBytes || sum.WorkingSetBytes != w.WorkingSetBytes ||
				math.Abs(sum.ScalarFLOPs-w.ScalarFLOPs) > 1e-9*w.ScalarFLOPs || sum.TensorFLOPs != w.TensorFLOPs {
				t.Errorf("%s/%s: %d of %d launches sum to read %d write %d set %d flops %.0f; candidate has %d %d %d %.0f",
					e.id, c.Name, own, len(c.Launches), sum.ReadBytes, sum.WriteBytes, sum.WorkingSetBytes, sum.ScalarFLOPs,
					w.ReadBytes, w.WriteBytes, w.WorkingSetBytes, w.ScalarFLOPs)
			}
			if c.Name != "launches=4" {
				continue
			}
			// 16 Mi elements in four launches of 4 Mi: one launch reads
			// 8 B, writes 4 B and does 3 FLOPs per element, and touches
			// 12 B of each; the other three do three times that.
			one, rest := c.Launches[0].Work, c.Launches[1].Work
			if one.ReadBytes != 33554432 || one.WriteBytes != 16777216 || one.WorkingSetBytes != 50331648 || one.ScalarFLOPs != 12582912 ||
				rest.ReadBytes != 100663296 || rest.WriteBytes != 50331648 || rest.WorkingSetBytes != 150994944 || rest.ScalarFLOPs != 37748736 {
				t.Errorf("%s/%s: launch work %+v and %+v", e.id, c.Name, *one, *rest)
			}
		}
	}
	if split != 4 {
		t.Errorf("%d arms of more than one launch, want 4", split)
	}
}

func TestDecision(t *testing.T) {
	r := fakeRecord(t)
	var buf bytes.Buffer
	var n int
	for _, e := range suite(48) {
		kinds := []string{kernelrank.KernelSpan}
		if e.span {
			kinds = append(kinds, kernelrank.DeviceSpan)
		}
		for _, kind := range kinds {
			d, err := r.decision(e, kind, fakeTimes(e))
			if err != nil {
				t.Fatalf("%s %s: %v", e.id, kind, err)
			}
			n++
			if want := []string{kernelrank.NeedResidency, kernelrank.NeedStalls}; !slices.Equal(d.Provenance.Waived, want) {
				t.Errorf("%s: waives %v, want %v", d.ID, d.Provenance.Waived, want)
			}
			// Each arm's ten samples are four at 0.99 of its base,
			// three at the base and three at 1.01. Their median is the
			// base, and the absolute deviations are three zeros and
			// seven of 0.01 base, whose median is 0.01 base. The scale
			// for ten samples is 1.4826 x 10/9.2, so every arm's robust
			// spread is 1.4826 x 10/9.2 x 0.01 = 0.01612. The null arm
			// has the samples of the candidate it repeats, so the A/A
			// gap is 0 and the spread is the floor. The range is
			// (1.01 - 0.99) = 0.02. Neighbouring groups are as far
			// apart as the wider group is wide, so nothing is bimodal.
			f := d.Floors()
			if want := 1.4826 * 10 / 9.2 * 0.01; math.Abs(f.Floor-want) > 1e-12 || math.Abs(f.Range-0.02) > 1e-12 ||
				f.AA != 0 || !f.Repeated || len(f.Bimodal) != 0 || f.BimodalControl {
				t.Errorf("%s: floors %+v, want floor %v, range 0.02, no A/A gap, nothing bimodal", d.ID, f, want)
			}
			if d.Boundary.SubmitGaps != (kind == kernelrank.DeviceSpan) || d.Boundary.Kind != kind {
				t.Errorf("%s: boundary %+v", d.ID, d.Boundary)
			}
			want := int64(1000)
			if kind == kernelrank.DeviceSpan {
				want = 2000
			}
			if got := d.Candidates[0].MedianNs(); got != float64(want) || len(d.Control.Ns) != 10 || d.Control.Candidate != e.arms[0].name {
				t.Errorf("%s: first candidate median %v, want %d; %d control samples", d.ID, got, want, len(d.Control.Ns))
			}
			for i, c := range d.Candidates {
				if (c.Split == kernelrank.HeldOut) != (i%2 == 1) || len(c.Samples) != 10 {
					t.Errorf("%s/%s: split %s, %d samples", d.ID, c.Name, c.Split, len(c.Samples))
				}
				// One launch that does not say how it follows, then
				// the rest of the sample's launches queued behind it.
				a, queued := e.arms[i], 0
				for j, l := range c.Launches {
					if l.CodeBytes == nil || *l.CodeBytes != 640 {
						t.Errorf("%s/%s: launch %d records code bytes %v, want 640", d.ID, c.Name, j, l.CodeBytes)
					}
					if (l.Follows == kernelrank.StreamQueued) != (j == 1) || (j == 0 && (l.Follows != "" || l.Count != 1)) {
						t.Errorf("%s/%s: launch %d: count %d follows %q", d.ID, c.Name, j, l.Count, l.Follows)
					}
					queued += l.Count
				}
				if queued != a.count || len(c.Launches) != min(a.count, 2) {
					t.Errorf("%s/%s: %d launches in %d records, want %d", d.ID, c.Name, queued, len(c.Launches), a.count)
				}
			}
			if strings.Contains(d.Provenance.Source, "dir/") {
				t.Errorf("%s: provenance names a directory: %s", d.ID, d.Provenance.Source)
			}
			if err := json.NewEncoder(&buf).Encode(d); err != nil {
				t.Fatal(err)
			}
		}
	}
	ds, err := kernelrank.Read(&buf)
	if err != nil || len(ds) != n || n != 7 {
		t.Fatalf("read back %d of %d decisions: %v", len(ds), n, err)
	}
	var out bytes.Buffer
	report(&out, ds, true)
	for _, want := range []string{"stepplan form", "cudalower form", "structural model",
		"noise floor 1.61% (robust spread or A/A gap; a smaller difference is a tie), A/A gap 0.00%, range 2.00%\n",
		"recorded state: none\n", "all:      pairs 66:", "held out: pairs 47:", "all:      candidates 34: predicted 34,", "held out: candidates 14: predicted 14,",
		"t/stream-mix/kernel-span/reps=0,passes=2 fit: measured 3000 ns, predicted "} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("report lacks %q", want)
		}
	}
	// Time error leads, the tally follows, and the floors the tally was
	// judged under come last.
	text := out.String()
	if e, r, f := strings.Index(text, "time error"), strings.Index(text, "ranking, each pair"), strings.Index(text, "decisions and the floor"); e < 0 || e > r || r > f {
		t.Errorf("report sections at %d, %d, %d; want time error, ranking, floors in that order", e, r, f)
	}
}

// TestOrders checks the arm orders: the same seed gives the same orders,
// another seed or another experiment gives others, every round holds
// every arm once, and the rounds are not all alike.
func TestOrders(t *testing.T) {
	const rounds, arms = 22, 6
	got := orders(7, 2, rounds, arms)
	if again := orders(7, 2, rounds, arms); !reflect.DeepEqual(got, again) {
		t.Errorf("seed 7 gave two different sets of orders")
	}
	if reflect.DeepEqual(got, orders(8, 2, rounds, arms)) || reflect.DeepEqual(got, orders(7, 3, rounds, arms)) {
		t.Errorf("orders do not depend on the seed or on the experiment")
	}
	if len(got) != rounds {
		t.Fatalf("%d rounds, want %d", len(got), rounds)
	}
	distinct := make(map[string]bool)
	follows := make(map[[2]int]bool)
	for i, order := range got {
		sorted := slices.Clone(order)
		slices.Sort(sorted)
		for j, arm := range sorted {
			if len(sorted) != arms || arm != j {
				t.Fatalf("round %d runs %v: not every arm once", i, order)
			}
		}
		distinct[fmt.Sprint(order)] = true
		for j := 1; j < arms; j++ {
			follows[[2]int{order[j-1], order[j]}] = true
		}
	}
	// 22 draws from 720 orders: an alternating schedule has 2 distinct
	// orders and 10 predecessor pairs; a random one has nearly 22 and
	// most of the 30.
	if len(distinct) < rounds/2 || len(follows) < 20 {
		t.Errorf("%d distinct orders and %d predecessor pairs in %d rounds: the order is not drawn per round", len(distinct), len(follows), rounds)
	}
}

func TestParseApps(t *testing.T) {
	for _, tt := range []struct {
		name string
		out  string
		n    int
		mib  int64
		bad  bool
	}{
		{"nothing", "", 0, 0, false},
		{"only this process", "100, 412\n", 0, 0, false},
		{"two others", "100, 412\n7, 1000\n8, 24\n", 2, 1024, false},
		{"memory not reported", "7, [N/A]\n8, 24\n", 2, -1, false},
		{"not a row", "No devices were found\n", -1, -1, true},
	} {
		n, mib, err := parseApps([]byte(tt.out), 100)
		if n != tt.n || mib != tt.mib || (err != nil) != tt.bad {
			t.Errorf("%s: %d apps, %d MiB, error %v; want %d, %d, error %v", tt.name, n, mib, err, tt.n, tt.mib, tt.bad)
		}
	}
}

// TestQuiet checks the one statement the collector makes about a run:
// quiet only when both stamps show no other compute process, and never
// when the list could not be read.
func TestQuiet(t *testing.T) {
	clear := stamp{Load: "0.10 0.20 0.30", OtherApps: 0, FreeMiB: 100, TotalMiB: 200}
	busy := stamp{Load: "9.00 8.00 7.00", OtherApps: 2, OtherMiB: 512, FreeMiB: 50, TotalMiB: 200}
	unread := stamp{OtherApps: -1, OtherMiB: -1, FreeMiB: -1, TotalMiB: -1}
	for _, tt := range []struct {
		name       string
		start, end stamp
		want       string
	}{
		{"clear at both ends", clear, clear, "quiet: yes"},
		{"busy at the start", busy, clear, "quiet: no"},
		{"busy at the end", clear, busy, "quiet: no"},
		{"list not read", clear, unread, "quiet: no"},
	} {
		if got := (runState{start: tt.start, end: tt.end}).quiet(); !strings.HasPrefix(got, tt.want+" ") {
			t.Errorf("%s: %q, want %s", tt.name, got, tt.want)
		}
	}
	got := contentionText("lock held", runState{start: clear, end: busy})
	want := "lock held; at the start: host load average 0.10 0.20 0.30, other compute apps on the device 0, device memory free 100 of 200 MiB; " +
		"at the end: host load average 9.00 8.00 7.00, other compute apps on the device 2 holding 512 MiB, device memory free 50 of 200 MiB"
	if got != want {
		t.Errorf("contention:\n got %s\nwant %s", got, want)
	}
	if s := unread.String(); s != "host load average not read, other compute apps on the device not read, device memory free not read" {
		t.Errorf("unread stamp prints %q", s)
	}
	if got := parseLoad([]byte("1.50 2.25 3.00 4/1234 5678\n")); got != "1.50 2.25 3.00" {
		t.Errorf("load average %q", got)
	}
}

// TestCodeBytes reads the text sizes of a hand-built ELF image: two
// kernels' text sections count, a constant section does not.
func TestCodeBytes(t *testing.T) {
	img := elfImage(t, []section{{".text.alpha", 96}, {".nv.constant0.alpha", 40}, {".text.beta", 4096}})
	got, err := codeBytes(img)
	if want := map[string]int{"alpha": 96, "beta": 4096}; err != nil || !reflect.DeepEqual(got, want) {
		t.Errorf("code bytes %v, error %v; want %v", got, err, want)
	}
	if _, err := codeBytes([]byte("not an ELF image")); err == nil {
		t.Error("no error for an image that is not ELF")
	}
}

type section struct {
	name string
	size int
}

// elfImage returns a 64-bit little-endian ELF image holding the named
// sections, each of the given size, and a section name table.
func elfImage(t *testing.T, sections []section) []byte {
	t.Helper()
	names := []byte{0}
	offsets := make([]uint32, len(sections))
	for i, s := range sections {
		offsets[i] = uint32(len(names))
		names = append(names, s.name...)
		names = append(names, 0)
	}
	strtab := uint32(len(names))
	names = append(names, ".shstrtab\x00"...)
	var body bytes.Buffer
	body.Write(make([]byte, 64)) // header, filled in below
	type shdr struct {
		Name, Type         uint32
		Flags, Addr, Off   uint64
		Size               uint64
		Link, Info         uint32
		Addralign, Entsize uint64
	}
	hdrs := []shdr{{}}
	for i, s := range sections {
		hdrs = append(hdrs, shdr{Name: offsets[i], Type: 1, Off: uint64(body.Len()), Size: uint64(s.size)})
		body.Write(make([]byte, s.size))
	}
	hdrs = append(hdrs, shdr{Name: strtab, Type: 3, Off: uint64(body.Len()), Size: uint64(len(names))})
	body.Write(names)
	shoff := body.Len()
	if err := binary.Write(&body, binary.LittleEndian, hdrs); err != nil {
		t.Fatal(err)
	}
	img := body.Bytes()
	copy(img, []byte{0x7f, 'E', 'L', 'F', 2, 1, 1})
	le := binary.LittleEndian
	le.PutUint16(img[16:], 1)                   // e_type: relocatable
	le.PutUint16(img[18:], 190)                 // e_machine: CUDA
	le.PutUint32(img[20:], 1)                   // e_version
	le.PutUint64(img[40:], uint64(shoff))       // e_shoff
	le.PutUint16(img[52:], 64)                  // e_ehsize
	le.PutUint16(img[58:], 64)                  // e_shentsize
	le.PutUint16(img[60:], uint16(len(hdrs)))   // e_shnum
	le.PutUint16(img[62:], uint16(len(hdrs)-1)) // e_shstrndx
	return img
}

// TestDecisionRefusesMissingResources checks that a kernel whose cubin
// states no register count is an error, not a record with a zero.
func TestDecisionRefusesMissingResources(t *testing.T) {
	r := fakeRecord(t)
	delete(r.units[1].info, "stream")
	e := suite(48)[0]
	if _, err := r.decision(e, kernelrank.KernelSpan, fakeTimes(e)); err == nil {
		t.Error("decision built without compiled resources")
	}
	r = fakeRecord(t)
	delete(r.units[1].code, "stream")
	if _, err := r.decision(e, kernelrank.KernelSpan, fakeTimes(e)); err == nil {
		t.Error("decision built without a text section")
	}
}

// TestCollectDevice runs the suite on a CUDA device and checks the
// corpus it returns. Without a device it does not pass: it skips.
func TestCollectDevice(t *testing.T) {
	dir := t.TempDir()
	raw, err := os.Create(filepath.Join(dir, "c.raw.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	ds, state, err := collect(raw, options{id: "test", samples: 10, seed: 1, contention: "not stated", rawName: raw.Name()})
	if errors.Is(err, errNoDevice) {
		t.Skipf("NOT RUN: %v; nothing was measured", err)
	}
	if err != nil {
		t.Fatal(err)
	}
	if err := writeCorpus(filepath.Join(dir, "c.jsonl"), ds); err != nil {
		t.Fatal(err)
	}
	t.Log(state.quiet())
	back := readCorpus(t, filepath.Join(dir, "c.jsonl"))
	if len(back) != len(ds) || len(ds) < 4 {
		t.Fatalf("collected %d decisions, read back %d", len(ds), len(back))
	}
	for _, d := range ds {
		if d.Floor() <= 0 || d.Control == nil || len(d.Control.Ns) < 10 {
			t.Errorf("%s: no null arm or no floor", d.ID)
		}
	}
}
