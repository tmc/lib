package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudaprof/kernelstat"
)

// section is a named section of a test module image and its size.
type section struct {
	name string
	size int
}

// cubinSections returns a module image for sm holding the given sections,
// each filled with zeros.
func cubinSections(sm uint32, sections ...section) []byte {
	const ehsize, shentsize = 64, 64
	strtab := []byte{0}
	names := make([]uint32, len(sections))
	for i, s := range sections {
		names[i] = uint32(len(strtab))
		strtab = append(append(strtab, s.name...), 0)
	}
	shstr := uint32(len(strtab))
	strtab = append(append(strtab, ".shstrtab"...), 0)

	img := cubinHeader(sm)
	var heads []byte
	head := func(name, typ uint32, size int) {
		h := make([]byte, shentsize)
		binary.LittleEndian.PutUint32(h[0:], name)
		binary.LittleEndian.PutUint32(h[4:], typ)
		binary.LittleEndian.PutUint64(h[24:], uint64(len(img)))
		binary.LittleEndian.PutUint64(h[32:], uint64(size))
		heads = append(heads, h...)
	}
	heads = append(heads, make([]byte, shentsize)...) // the null section
	for i, s := range sections {
		head(names[i], 1, s.size) // SHT_PROGBITS
		img = append(img, make([]byte, s.size)...)
	}
	head(shstr, 3, len(strtab)) // SHT_STRTAB
	img = append(img, strtab...)

	binary.LittleEndian.PutUint16(img[16:], 2) // ET_EXEC
	binary.LittleEndian.PutUint32(img[20:], 1) // EV_CURRENT
	binary.LittleEndian.PutUint64(img[40:], uint64(len(img)))
	binary.LittleEndian.PutUint16(img[52:], ehsize)
	binary.LittleEndian.PutUint16(img[58:], shentsize)
	binary.LittleEndian.PutUint16(img[60:], uint16(len(sections)+2))
	binary.LittleEndian.PutUint16(img[62:], uint16(len(sections)+1))
	return append(img, heads...)
}

// moduleNode appends a graph node kernel that ran from a driver module.
func (j *caseJournal) moduleNode(name string, module, graph, corr uint32, id uint64, start, dur int64) {
	j.b.append(wire.KindActivity, map[string]any{
		"kind": "activity", "subtype": "kernel", "valid": true, "name": name, "module_id": module,
		"start": start, "end": start + dur, "correlation": corr, "graph_id": graph, "graph_node_id": id,
	})
}

// codeCapture is graph 5 replayed twice from module 7, nodes attention,
// gemv, k0, gemv, with k9 of no stored module launched between the replays.
// The image gives attention 4096 bytes of text and 192+64 of constants,
// gemv 1024 and k0 512.
//
// In the first replay gemv starts 10 us before attention ends, k0 starts
// 10 us after gemv ends and the last gemv starts as k0 ends; in the second
// the figures are 30 early, 20 late and 5 early.
func codeCapture(nodeIDs bool) *cudacapture.Capture {
	j := newCaseJournal()
	id := func(n uint64) uint64 {
		if !nodeIDs {
			return 0
		}
		return n
	}
	const t0, t1 = 1000 * us, 3000 * us
	j.moduleNode("attention", 7, 5, 1, id(11), t0, 100*us)
	j.moduleNode("gemv", 7, 5, 1, id(12), t0+90*us, 50*us)
	j.moduleNode("k0", 7, 5, 1, id(13), t0+150*us, 20*us)
	j.moduleNode("gemv", 7, 5, 1, id(14), t0+170*us, 30*us)
	j.corr = 100
	j.kernel("k9", 2000*us, 10*us)
	j.moduleNode("attention", 7, 5, 2, id(11), t1, 100*us)
	j.moduleNode("gemv", 7, 5, 2, id(12), t1+70*us, 50*us)
	j.moduleNode("k0", 7, 5, 2, id(13), t1+140*us, 20*us)
	j.moduleNode("gemv", 7, 5, 2, id(14), t1+155*us, 35*us)
	// A range named step holds each replay and not k9.
	j.nvtx("step", t0, t0+200*us)
	j.nvtx("step", t1, t1+190*us)
	cap := j.capture(completeStatus())
	cap.Files["m7.cubin"] = cubinSections(121,
		section{".text.attention", 4096}, section{".nv.constant0.attention", 192}, section{".nv.constant2.attention", 64},
		section{".text.gemv", 1024}, section{".text.k0", 512}, section{".nv.info", 24})
	cap.Modules = []cudacapture.Module{{ID: "m7", DriverID: 7, Code: cudacapture.CodeFiles{CUBIN: "m7.cubin"}}}
	return cap
}

func kernelsJSON(t *testing.T, args ...string) *KernelReport {
	t.Helper()
	var out bytes.Buffer
	if err := runKernelsCommand(append([]string{"-json"}, args...), &out); err != nil {
		t.Fatal(err)
	}
	var r KernelReport
	if err := json.Unmarshal(out.Bytes(), &r); err != nil {
		t.Fatal(err)
	}
	return &r
}

// TestCaseCodeBytes checks a kernel's code bytes, the bytes between its
// launches and the bytes one replay runs against a module image whose
// section sizes the test wrote.
func TestCaseCodeBytes(t *testing.T) {
	path := writeCaseCapture(t, t.TempDir(), "code.pprof", codeCapture(true))
	r := kernelsJSON(t, path)

	u := func(n uint64) *uint64 { return &n }
	type code struct {
		text, constant *uint64
		reuse          kernelstat.Reuse
	}
	// Launch order: attention gemv k0 gemv, k9, attention gemv k0 gemv.
	// k9's size is unknown, so a reuse that spans it is a lower bound.
	want := map[string]code{
		"attention": {u(4096), u(256), kernelstat.Reuse{Reuses: 1, MedianBytes: 1536, MaxBytes: 1536, MedianLaunches: 4, MaxLaunches: 4, LowerBound: true}},
		"gemv":      {u(1024), u(0), kernelstat.Reuse{Reuses: 3, MedianBytes: 512, MaxBytes: 4096, MedianLaunches: 1, MaxLaunches: 2, LowerBound: true}},
		"k0":        {u(512), u(0), kernelstat.Reuse{Reuses: 1, MedianBytes: 5120, MaxBytes: 5120, MedianLaunches: 4, MaxLaunches: 4, LowerBound: true}},
		"k9":        {nil, nil, kernelstat.Reuse{}},
	}
	val := func(n *uint64) int64 {
		if n == nil {
			return -1
		}
		return int64(*n)
	}
	for name, w := range want {
		k := kernelNamed(t, r, name)
		if val(k.Code.TextBytes) != val(w.text) || val(k.Code.ConstantBytes) != val(w.constant) {
			t.Errorf("%s: text %d, constants %d; want %d, %d", name, val(k.Code.TextBytes), val(k.Code.ConstantBytes), val(w.text), val(w.constant))
		}
		var reuse kernelstat.Reuse
		if k.Code.Reuse != nil {
			reuse = *k.Code.Reuse
		}
		if reuse != w.reuse {
			t.Errorf("%s: reuse %+v, want %+v", name, reuse, w.reuse)
		}
	}
	if k9 := kernelNamed(t, r, "k9"); k9.Code.Unknown == "" {
		t.Error("k9 has no size and no reason")
	}

	if r.Code == nil {
		t.Fatal("no code report")
	}
	if w := (kernelstat.Footprint{Kernels: 4, TextBytes: 5632, Unknown: 1}); r.Code.Window != w {
		t.Errorf("window footprint = %+v, want %+v", r.Code.Window, w)
	}
	// One replay runs attention, gemv and k0: gemv twice, counted once.
	step := StepFootprint{Steps: "graph 5", Count: 2, MedianKernels: 3, MedianTextBytes: 5632, MaxTextBytes: 5632}
	if len(r.Code.Steps) != 1 || r.Code.Steps[0] != step {
		t.Errorf("step footprints = %+v, want %+v", r.Code.Steps, step)
	}

	// A step named by an NVTX range runs what started and ended inside it:
	// the three kernels of a replay, and not k9 between the ranges.
	ranged := StepFootprint{Steps: "nvtx:step", Count: 2, MedianKernels: 3, MedianTextBytes: 5632, MaxTextBytes: 5632}
	if steps := kernelsJSON(t, "-per-step", "nvtx:step", path).Code.Steps; len(steps) != 2 || steps[0] != step || steps[1] != ranged {
		t.Errorf("step footprints with -per-step nvtx:step = %+v, want %+v and %+v", steps, step, ranged)
	}

	var text bytes.Buffer
	if err := runKernelsCommand([]string{path}, &text); err != nil {
		t.Fatal(err)
	}
	// The first line names the capture file.
	_, report, _ := strings.Cut(text.String(), "\n")
	checkGolden(t, filepath.Join("testdata", "kernels", "code.txt"), []byte(report))
	if strings.Contains(report, "128") {
		t.Errorf("the report holds a 128: it must print bytes, not a verdict against a cache size:\n%s", report)
	}
}

// TestCaseCodeBytesJoined checks that a row joining two kernels has no code
// size: the two have one each.
func TestCaseCodeBytesJoined(t *testing.T) {
	j := newCaseJournal()
	for i, name := range []string{"gemv<float>", "gemv<double>"} {
		j.b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": name, "module_id": 7,
			"start": 1000*us + int64(i)*100*us, "end": 1000*us + int64(i)*100*us + 10*us, "correlation": i + 1,
		})
	}
	cap := j.capture(completeStatus())
	cap.Files["m7.cubin"] = cubinSections(121, section{".text.gemv<float>", 800}, section{".text.gemv<double>", 1200})
	cap.Modules = []cudacapture.Module{{ID: "m7", DriverID: 7, Code: cudacapture.CodeFiles{CUBIN: "m7.cubin"}}}
	path := writeCaseCapture(t, t.TempDir(), "joined.pprof", cap)

	joined := kernelNamed(t, kernelsJSON(t, path), "gemv")
	if joined.Code.TextBytes != nil || !strings.Contains(joined.Code.Unknown, "-templates") {
		t.Errorf("joined row: text %v, unknown %q; want no size and a pointer to -templates", joined.Code.TextBytes, joined.Code.Unknown)
	}
	split := kernelsJSON(t, "-templates", path)
	for name, want := range map[string]uint64{"gemv<float>": 800, "gemv<double>": 1200} {
		if k := kernelNamed(t, split, name); k.Code.TextBytes == nil || *k.Code.TextBytes != want {
			t.Errorf("%s: text %v, want %d", name, k.Code.TextBytes, want)
		}
	}
	// The window ran both, whichever way the rows are joined.
	if w := (kernelstat.Footprint{Kernels: 2, TextBytes: 2000}); kernelsJSON(t, path).Code.Window != w {
		t.Errorf("window footprint with joined rows = %+v, want %+v", kernelsJSON(t, path).Code.Window, w)
	}
}

// TestCaseGraphEdges checks the overlap of consecutive graph nodes over two
// replays, and that records without node ids give no edges and say so.
func TestCaseGraphEdges(t *testing.T) {
	dir := t.TempDir()
	r := kernelsJSON(t, writeCaseCapture(t, dir, "edges.pprof", codeCapture(true)))
	want := []kernelstat.Edge{
		{GraphID: 5, Position: 0, From: 11, To: 12, FromKernel: "attention", ToKernel: "gemv", Replays: 2, Overlapped: 2, OverlapMedianNanos: 10 * us, OverlapMaxNanos: 30 * us},
		{GraphID: 5, Position: 1, From: 12, To: 13, FromKernel: "gemv", ToKernel: "k0", Replays: 2, GapMedianNanos: 10 * us},
		{GraphID: 5, Position: 2, From: 13, To: 14, FromKernel: "k0", ToKernel: "gemv", Replays: 2, Overlapped: 1, OverlapMaxNanos: 5 * us},
	}
	if len(r.Edges) != len(want) {
		t.Fatalf("%d edges, want %d: %+v", len(r.Edges), len(want), r.Edges)
	}
	for i, w := range want {
		got := r.Edges[i]
		got.Journal = ""
		if got != w {
			t.Errorf("edge %d = %+v, want %+v", i, got, w)
		}
	}
	// The edges of a replay account for its overlap: 10+0 and 30+5 us.
	if len(r.Graphs) != 1 || r.Graphs[0].KernelOverlapNanos != 45*us {
		t.Errorf("graphs = %+v, want one with 45000 ns of overlap", r.Graphs)
	}

	bare := writeCaseCapture(t, dir, "bare.pprof", codeCapture(false))
	if r := kernelsJSON(t, bare); len(r.Edges) != 0 || len(r.Graphs) != 1 || r.Graphs[0].KernelOverlapNanos != 45*us {
		t.Errorf("without node ids: %d edges, graphs %+v; want no edges and the replay overlap kept", len(r.Edges), r.Graphs)
	}
	var text bytes.Buffer
	if err := runKernelsCommand([]string{bare}, &text); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(text.String(), "not per edge") || strings.Contains(text.String(), "from -> to") {
		t.Errorf("without node ids the report must say edges are not given and print no edge table:\n%s", text.String())
	}
}

// TestStepFootprint checks the figures over steps that differ.
func TestStepFootprint(t *testing.T) {
	got := stepFootprint("graph 5", []kernelstat.Footprint{
		{Kernels: 3, TextBytes: 5632}, {Kernels: 2, TextBytes: 1536}, {Kernels: 4, TextBytes: 6000, Unknown: 1},
	})
	want := StepFootprint{Steps: "graph 5", Count: 3, MedianKernels: 3, MedianTextBytes: 5632, MaxTextBytes: 6000, Unknown: 1}
	if got != want {
		t.Errorf("step footprint = %+v, want %+v", got, want)
	}
}
