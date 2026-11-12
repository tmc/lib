package cudalower

import (
	"fmt"
	"math/rand/v2"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudatma"
)

// stageBranch returns the branch of the megakernel's entry that runs the
// stage whose blocks end before end.
func stageBranch(t *testing.T, src string, st MegaStage) string {
	t.Helper()
	e := entry(t, src)
	open := fmt.Sprintf("    if (eg_bid < %d) {\n", st.BlockBase+st.Blocks)
	start := strings.Index(e, open)
	if start < 0 {
		t.Fatalf("entry has no branch %q", strings.TrimSpace(open))
	}
	end := strings.Index(e[start:], "        return;\n    }\n")
	if end < 0 {
		t.Fatalf("branch of stage %s does not return", st.Name)
	}
	return e[start : start+end]
}

// TestPreloadSource checks that a preload to L2 issues the tensor prefetch
// before its stage's wait and nowhere else, that the entry gains the
// tensor map it reads and that the launcher encodes it.
func TestPreloadSource(t *testing.T) {
	base := implRowGEMM(t) // stage 1 is a gemm that waits and reads the input w [32, 256] bf16
	plain, err := base.Source()
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range []string{"eg_preload", "eg_pl_", "cp.async.bulk.prefetch", "EG_PL_TMAP"} {
		if strings.Contains(plain, s) {
			t.Fatalf("the plain source contains %q", s)
		}
	}
	m := base
	m.Stages = slices.Clone(base.Stages)
	m.Stages[1].Impl.Preload = []Preload{{"w", LoadL2}}
	src, err := m.Source()
	if err != nil {
		t.Fatal(err)
	}

	instr, err := cudatma.EmitPrefetchTile2DL2("%0", "%1", "%2", "%3")
	if err != nil {
		t.Fatal(err)
	}
	if want := `            if (box % parts == part)
                asm volatile("` + instr + `" :: "l"(map), "r"(c0), "r"(c1), "l"(policy) : "memory");`; strings.Count(src, want) != 1 {
		t.Errorf("source issues %s %d times, want once", want, strings.Count(src, want))
	}
	if strings.Contains(src, "EG_PRELOAD_PREFETCH") {
		t.Error("source keeps the prefetch placeholder")
	}

	// 32 rows of 256 bf16 values: 512 bytes a row, in boxes of 256 by 32.
	call := fmt.Sprintf("        if (threadIdx.x == 0) eg_preload_l2(&eg_pl_w, 512, 32, 256, 32, eg_local, %d);\n", m.Stages[1].Blocks)
	if n := strings.Count(src, "eg_preload_l2(&"); n != 1 {
		t.Errorf("source calls eg_preload_l2 %d times, want once", n)
	}
	got, want := stageBranch(t, src, m.Stages[1]), stageBranch(t, plain, base.Stages[1])
	wait := strings.Index(want, "        {\n            unsigned eg_cause")
	if wait < 0 {
		t.Fatal("the plain stage does not wait")
	}
	if got != want[:wait]+call+want[wait:] {
		t.Errorf("stage 1 runs\n%s\nwant the plain branch with the preload before its wait:\n%s", got, want[:wait]+call+want[wait:])
	}
	if stageBranch(t, src, m.Stages[0]) != stageBranch(t, plain, base.Stages[0]) {
		t.Error("the preload changed stage 0's branch")
	}
	for _, st := range base.Stages {
		if stageFunc(t, src, st.Name) != stageFunc(t, plain, st.Name) {
			t.Errorf("the preload changed the body of stage %s", st.Name)
		}
	}
	if !strings.Contains(entry(t, src), "    unsigned int epoch,\n    EG_PL_TMAP eg_pl_w) {\n") {
		t.Error("the entry does not take the tensor map last")
	}

	launcher, err := m.Launcher()
	if err != nil {
		t.Fatal(err)
	}
	plainLauncher, err := base.Launcher()
	if err != nil {
		t.Fatal(err)
	}
	undone := strings.Replace(launcher, "    const eg_pl_tmap eg_pl_w = eg_preload_map(w, 512, 32, 256, 32);\n", "", 1)
	undone = strings.Replace(undone, ", epoch, eg_pl_w);", ", epoch);", 1)
	if !strings.Contains(launcher, ", epoch, eg_pl_w);") || undone != plainLauncher {
		t.Errorf("launcher is\n%s\nwant the plain launcher encoding the map and passing it last", launcher)
	}
}

// preloadLoop is the loop of eg_preload_l2 as the source must spell it for
// preloadBoxes to be a model of it.
const preloadLoop = `    int box = 0;
    for (int c1 = 0; c1 < outer; c1 += box_outer)
        for (int c0 = 0; c0 < inner; c0 += box_inner, ++box)
            if (box % parts == part)
                asm volatile(`

// preloadBoxes returns the box coordinates that a call of eg_preload_l2
// with these arguments asks for.
func preloadBoxes(inner, outer, boxInner, boxOuter, part, parts int) [][2]int {
	var boxes [][2]int
	box := 0
	for c1 := 0; c1 < outer; c1 += boxOuter {
		for c0 := 0; c0 < inner; c0 += boxInner {
			if box%parts == part {
				boxes = append(boxes, [2]int{c0, c1})
			}
			box++
		}
	}
	return boxes
}

// TestPreloadPartition checks that the blocks of a stage ask for each box
// of a preloaded tensor once between them, whatever the number of blocks
// and boxes. It reads the arguments each block passes from the emitted
// call and runs them through a model of the emitted loop.
func TestPreloadPartition(t *testing.T) {
	call := regexp.MustCompile(`if \(threadIdx\.x == 0\) eg_preload_l2\(&eg_pl_w, (\d+), (\d+), (\d+), (\d+), (\w+), (\d+)\);`)
	for _, tt := range []struct {
		shape  []int // of w, bf16
		blocks int   // of the preloading stage
	}{
		{[]int{32, 256}, 1},
		{[]int{32, 256}, 2},
		{[]int{32, 256}, 3},
		{[]int{32, 256}, 7},   // more blocks than boxes
		{[]int{600, 1024}, 4}, // 8 boxes along a row, 3 down
		{[]int{600, 1024}, 5},
		{[]int{600, 1024}, 24},
		{[]int{600, 1024}, 25},
	} {
		m := implRowGEMM(t)
		i := slices.IndexFunc(m.Inputs, func(t Tensor) bool { return t.Name == "w" })
		m.Inputs = slices.Clone(m.Inputs)
		m.Inputs[i].Shape = tt.shape
		m.Stages[1].Blocks = tt.blocks
		m.Stages[1].Impl.Preload = []Preload{{"w", LoadL2}}
		src, err := m.CUDA()
		if err != nil {
			t.Fatal(err)
		}
		if strings.Count(src, preloadLoop) != 1 {
			t.Fatalf("eg_preload_l2 does not loop as the model does:\n%s", preloadLoop)
		}
		args := call.FindAllStringSubmatch(src, -1)
		if len(args) != 1 {
			t.Fatalf("w %v, %d blocks: %d preload calls, want 1", tt.shape, tt.blocks, len(args))
		}
		var n [4]int
		for j := range n {
			n[j], _ = strconv.Atoi(args[0][1+j])
		}
		inner, outer, boxInner, boxOuter := n[0], n[1], n[2], n[3]
		parts, _ := strconv.Atoi(args[0][6])
		if args[0][5] != "eg_local" || parts != tt.blocks {
			t.Errorf("w %v, %d blocks: block passes part %s of %d, want its stage-local index of %d", tt.shape, tt.blocks, args[0][5], parts, tt.blocks)
		}
		if inner != tt.shape[1]*2 || outer != tt.shape[0] {
			t.Errorf("w %v: preload covers %d bytes by %d rows", tt.shape, inner, outer)
		}
		asked := make(map[[2]int]int)
		for local := range tt.blocks { // eg_local of each block of the stage
			for _, b := range preloadBoxes(inner, outer, boxInner, boxOuter, local, parts) {
				asked[b]++
			}
		}
		boxes := ((inner + boxInner - 1) / boxInner) * ((outer + boxOuter - 1) / boxOuter)
		if len(asked) != boxes {
			t.Errorf("w %v, %d blocks: %d of %d boxes asked for", tt.shape, tt.blocks, len(asked), boxes)
		}
		for b, k := range asked {
			if k != 1 {
				t.Errorf("w %v, %d blocks: box %v asked for %d times, want once", tt.shape, tt.blocks, b, k)
			}
		}
	}
}

// TestPreloadEmitters checks that only the plain source methods take a
// preload to L2, and that they refuse one that is not legal or that has no
// tensor map.
func TestPreloadEmitters(t *testing.T) {
	with := func(stage int, p ...Preload) Megakernel {
		m := implRowGEMM(t)
		m.Stages[stage].Impl.Preload = p
		return m
	}
	const name = "stage 1: Preload w l2"
	for _, e := range []struct {
		name  string
		plain bool
		emit  func(m Megakernel) error
	}{
		{"CUDA", true, func(m Megakernel) error { _, err := m.CUDA(); return err }},
		{"LineInfoCUDA", true, func(m Megakernel) error { _, _, err := m.LineInfoCUDA(); return err }},
		{"Launcher", true, func(m Megakernel) error { _, err := m.Launcher(); return err }},
		{"Source", true, func(m Megakernel) error { _, err := m.Source(); return err }},
		{"LineInfoSource", true, func(m Megakernel) error { _, _, err := m.LineInfoSource(); return err }},
		{"TracedCUDA", false, func(m Megakernel) error { _, err := m.TracedCUDA(); return err }},
		{"TracedLauncher", false, func(m Megakernel) error { _, err := m.TracedLauncher(); return err }},
		{"TracedSource", false, func(m Megakernel) error { _, err := m.TracedSource(); return err }},
		{"InstrumentedSource", false, func(m Megakernel) error { _, _, err := m.InstrumentedSource(); return err }},
		{"BuildWarpSpecializedMegakernel", false, func(m Megakernel) error {
			_, err := BuildWarpSpecializedMegakernel(&m, DefaultWarpSpecializedConfig())
			return err
		}},
	} {
		err := e.emit(with(1, Preload{"w", LoadL2}))
		switch {
		case e.plain && err != nil:
			t.Errorf("%s: %v", e.name, err)
		case !e.plain && (err == nil || !strings.Contains(err.Error(), name+" is not implemented")):
			t.Errorf("%s: error %v, want one saying the preload is not implemented", e.name, err)
		}
	}

	odd := with(1, Preload{"bias", LoadL2}) // the gemm's bias, [32] f32, widened to rows that are no multiple of 16 bytes
	i := slices.IndexFunc(odd.Inputs, func(t Tensor) bool { return t.Name == "bias" })
	odd.Inputs = slices.Clone(odd.Inputs)
	odd.Inputs[i].Shape = []int{31}
	y := with(1).Stages[0].Outputs[0].Name
	for _, tt := range []struct {
		name string
		m    Megakernel
		want string
	}{
		{"no wait", with(0, Preload{"x", LoadL2}), "stage 0: Preload x l2: the stage waits for nothing to load ahead of"},
		{"written", with(1, Preload{y, LoadL2}), "stage 1: Preload " + y + " l2: stage 0 writes " + y},
		{"twice", with(1, Preload{"w", LoadL2}, Preload{"w", LoadL2}), "stage 1: Preload w l2: w is preloaded twice"},
		{"rows off a 16-byte multiple", odd, "stage 1: Preload bias l2: rows of bias are 124 bytes, and a tensor map needs a multiple of 16"},
	} {
		for _, emit := range []func(Megakernel) error{
			func(m Megakernel) error { _, err := m.CUDA(); return err },
			func(m Megakernel) error { _, err := m.Launcher(); return err },
		} {
			if err := emit(tt.m); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("%s: error %v, want %q", tt.name, err, tt.want)
			}
		}
	}
}

// TestPreloadHostEmu checks that a megakernel with a preload compiles,
// takes its tensor map from its launcher and computes what the plain one
// does.
func TestPreloadHostEmu(t *testing.T) {
	m := implRowGEMM(t)
	r := rand.New(rand.NewPCG(41, 42))
	envs := []map[string]Value{randEnv(r, m.Inputs...)}
	want, _, err := runMegakernelEpochs(t, m, envs)
	if err != nil {
		t.Fatal(err)
	}
	v := m
	v.Stages = slices.Clone(m.Stages)
	v.Stages[1].Impl.Preload = []Preload{{"w", LoadL2}, {"bias", LoadL2}}
	got, _, err := runMegakernelEpochs(t, v, envs)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got[0], want[0]) {
		t.Error("output differs from the plain megakernel's")
	}
}

// sassMnemonic matches the mnemonic of a disassembled instruction, after
// its address and any predicate.
var sassMnemonic = regexp.MustCompile(`(?m)^\s*/\*[0-9a-f]+\*/\s+(?:@!?P\d+\s+)?([A-Z][A-Z0-9_.]*)`)

// TestPreloadNVCC compiles a megakernel with an L2 preload for a device,
// where nvcc is present, and logs what it costs in registers and code
// bytes against the plain megakernel.
func TestPreloadNVCC(t *testing.T) {
	base := implRowGEMM(t)
	plain, err := base.Source()
	if err != nil {
		t.Fatal(err)
	}
	m := base
	m.Stages = slices.Clone(base.Stages)
	m.Stages[1].Impl.Preload = []Preload{{"w", LoadL2}}
	src, err := m.Source()
	if err != nil {
		t.Fatal(err)
	}
	for _, arch := range implNativeArchs {
		t.Run(arch, func(t *testing.T) {
			base, out, err := nvccCubin(t, plain, arch)
			if err != nil {
				t.Fatalf("plain: %v\n%s", err, out)
			}
			got, out, err := nvccCubin(t, src, arch)
			if err != nil {
				t.Fatalf("preload: %v\n%s", err, out)
			}
			t.Logf("plain: %d registers, %d code bytes; with the preload: %d registers (%+d), %d code bytes (%+d)",
				base.regs, base.code, got.regs, got.regs-base.regs, got.code, got.code-base.code)
			if got.loads == nil {
				return
			}
			// The prefetch must reach the machine code: it is an
			// instruction the plain megakernel does not have.
			mnemonics := func(sass string) []string {
				var ms []string
				for _, m := range sassMnemonic.FindAllStringSubmatch(sass, -1) {
					if !slices.Contains(ms, m[1]) {
						ms = append(ms, m[1])
					}
				}
				return ms
			}
			had := mnemonics(base.sass)
			var added []string
			for _, m := range mnemonics(got.sass) {
				if !slices.Contains(had, m) {
					added = append(added, m)
				}
			}
			t.Logf("instructions the plain megakernel does not have: %q", added)
			if len(added) == 0 {
				t.Error("the preload added no instruction")
			}
		})
	}
}

// TestPreloadBound checks that preloads to L2 are held to the caller's
// bound on what they stage between them, that a megakernel without a
// bound is held to none, and that the emitter refuses what the rule does.
func TestPreloadBound(t *testing.T) {
	// The gemm of rg reads w, 32 by 256 bf16, 16384 bytes, and bias, 32
	// f32, 128 bytes. The bounds below are sizes for this test, not any
	// device's.
	const wBytes, biasBytes = 32 * 256 * 2, 32 * 4
	w, bias := Preload{"w", LoadL2}, Preload{"bias", LoadL2}
	preload := func(p ...Preload) func(m *Megakernel) {
		return func(m *Megakernel) { m.Stages[1].Impl.Preload = p }
	}
	bounded := func(n int64) Megakernel {
		m := implRowGEMM(t)
		m.MaxL2PreloadBytes = n
		return m
	}
	over := func(n, bound int, tensor string) string {
		return fmt.Sprintf("the megakernel's L2 preloads come to %d bytes with %s, over the bound of %d", n, tensor, bound)
	}
	checkImpl(t, "no bound", bounded(0), preload(w, bias), 1, "", "")
	checkImpl(t, "negative is no bound", bounded(-1), preload(w, bias), 1, "", "")
	checkImpl(t, "at the bound", bounded(wBytes), preload(w), 1, "", "")
	checkImpl(t, "both at the bound", bounded(wBytes+biasBytes), preload(w, bias), 1, "", "")
	checkImpl(t, "one byte over", bounded(wBytes-1), preload(w), 1, w.String(), over(wBytes, wBytes-1, "w"))
	checkImpl(t, "small tensor under", bounded(wBytes-1), preload(bias), 1, "", "")
	checkImpl(t, "ring and L2 counts", bounded(wBytes-1), preload(Preload{"w", LoadRingAndL2}), 1, "Preload w ring_l2", over(wBytes, wBytes-1, "w"))
	checkImpl(t, "ring alone does not", bounded(1), preload(Preload{"w", LoadRing}), 1, "", "")

	// Together over a bound each is under: both are refused.
	m := bounded(wBytes + biasBytes - 1)
	preload(w, bias)(&m)
	refused := m.ImplRefusals()
	if len(refused) != 2 || refused[0].Reason != over(wBytes+biasBytes, wBytes+biasBytes-1, "w") || refused[1].Reason != over(wBytes+biasBytes, wBytes+biasBytes-1, "bias") {
		t.Errorf("together over the bound: refusals %v, want both preloads", refused)
	}
	if _, err := m.CUDA(); err == nil || !strings.Contains(err.Error(), "stage 1: Preload w l2: "+over(wBytes+biasBytes, wBytes+biasBytes-1, "w")) {
		t.Errorf("CUDA over the bound: error %v", err)
	}

	// What another preload stages in L2 counts whether or not it also
	// loads through the ring; what it loads through the ring alone does
	// not.
	m = bounded(wBytes + biasBytes - 1)
	preload(bias, Preload{"w", LoadRingAndL2})(&m)
	if refused := m.ImplRefusals(); len(refused) != 2 || refused[0].Reason != over(wBytes+biasBytes, wBytes+biasBytes-1, "bias") {
		t.Errorf("beside ring and L2: refusals %v, want both preloads", refused)
	}
	checkImpl(t, "beside ring alone", bounded(wBytes+biasBytes-1), preload(bias, Preload{"w", LoadRing}), 1, "", "")

	// ImplVariants offers the preload that fits and refuses the other,
	// and from a megakernel that already preloads, only what still fits.
	count := func(m Megakernel) (variants []string, refusals int) {
		vs, refused := m.ImplVariants(ImplAxes{Preload: []LoadPlace{LoadL2}})
		for _, v := range vs[1:] {
			for _, p := range v.Stages[1].Impl.Preload {
				if !slices.ContainsFunc(m.Stages[1].Impl.Preload, func(q Preload) bool { return q == p }) {
					variants = append(variants, p.Tensor)
				}
			}
		}
		for _, r := range refused {
			if strings.Contains(r.Reason, "over the bound") {
				refusals++
			}
		}
		return variants, refusals
	}
	if v, n := count(bounded(wBytes - 1)); !slices.Equal(v, []string{"bias"}) || n != 1 {
		t.Errorf("under a bound below w: variants preload %v with %d bound refusals, want bias and 1", v, n)
	}
	if v, n := count(bounded(0)); !slices.Equal(v, []string{"w", "bias"}) || n != 0 {
		t.Errorf("without a bound: variants preload %v with %d bound refusals, want w, bias and 0", v, n)
	}
	withW := bounded(wBytes + biasBytes - 1)
	preload(w)(&withW)
	if v, n := count(withW); len(v) != 0 || n != 1 {
		t.Errorf("w preloaded, bias one byte too many: variants preload %v with %d bound refusals, want none and 1", v, n)
	}
}
