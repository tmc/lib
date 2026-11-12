package cudalower

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph"
)

// implRowGEMM returns a two-stage megakernel: a row kernel that reads the
// inputs x and gain, and a skinny gemm that waits for it and reads its
// output and the inputs w and bias.
func implRowGEMM(t *testing.T) Megakernel {
	t.Helper()
	b := NewBuilder()
	x := b.Input("x", F32, 3, 256)
	gain := b.Input("gain", BF16, 256)
	w := b.Input("w", BF16, 32, 256)
	bias := b.Input("bias", F32, 32)
	ss := b.ReduceSum(b.Map(MustLambda("(mul $0 $0)"), x))
	normed := b.Map(MustLambda("(mul (mul $0 (rsqrt (add (div $1 256) 1e-5))) (add 1 $2))"), x, ss, gain)
	root := b.Map(MustLambda("(silu (add $0 $1))"), b.MatMul(b.Cast(BF16, normed), w), bias)
	return implCompile(t, b, root, "rg", F32, "map", "gemm")
}

// implGEMMRow returns a two-stage megakernel: a skinny gemm that reads the
// inputs x and w, and a row kernel that waits for it and reads its output
// and the input gain.
func implGEMMRow(t *testing.T) Megakernel {
	t.Helper()
	b := NewBuilder()
	x := b.Input("x", BF16, 2, 256)
	w := b.Input("w", BF16, 256, 256)
	gain := b.Input("gain", BF16, 256)
	y := b.MatMul(x, w)
	ss := b.ReduceSum(b.Map(MustLambda("(mul $0 $0)"), y))
	root := b.Map(MustLambda("(mul (mul $0 (rsqrt (add (div $1 256) 1e-5))) (add 1 $2))"), y, ss, gain)
	return implCompile(t, b, root, "gr", BF16, "gemm", "map")
}

// implCompile lowers root to a megakernel whose stages are of the kinds in
// want.
func implCompile(t *testing.T, b *Builder, root egraph.Id, name string, out DType, want ...string) Megakernel {
	t.Helper()
	expr, err := Optimize(b.G, root)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := Compile(expr, name, out)
	if err != nil {
		t.Fatal(err)
	}
	m, err := plan.Megakernel("")
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, st := range m.Stages {
		got = append(got, stageDefaultENode(st))
	}
	if !slices.Equal(got, want) {
		t.Fatalf("megakernel %s has stages %v, want %v", name, got, want)
	}
	return m
}

// implMoE returns a two-stage megakernel: a grouped tile gemm that reads
// the inputs inter, w2, offsets and post_w, and an expert sum that waits
// for it and reads its outputs and the inputs slots and weights.
func implMoE(t *testing.T) Megakernel {
	t.Helper()
	const tokens, local, width, routes = 3, 2, 64, 2
	plan := &Plan{
		Name: "moe",
		Inputs: []Tensor{
			{"inter", BF16, []int{tokens * routes, width}},
			{"w2", BF16, []int{local, width, width}},
			{"offsets", I32, []int{local + 1}},
			{"post_w", BF16, []int{width}},
			{"slots", I32, []int{tokens * routes}},
			{"weights", F32, []int{tokens, routes}},
		},
		Temps: []Tensor{
			{"y", BF16, []int{tokens * routes, width}},
			{"ss", F32, []int{tokens * routes, width / 32}},
		},
		Output: Tensor{"out", F32, []int{tokens, width}},
		Kernels: []PlanKernel{
			{
				Tile: &TileGEMM{
					Name: "moe_down", N: width, K: width, Weight: WeightBF16, Out: BF16, BM: 64, BN: 64,
					Grouped: true, SumSq: true,
					Epilogue: MustLambda("(mul $0 (add 1 $1))"),
					Extras:   []Operand{{"post_w", BF16, PerCol}},
				},
				M: tokens * routes, MaxRows: tokens * routes, Experts: local,
				Args: []string{"inter", "w2", "offsets", "post_w", "y", "ss"},
			},
			{
				ExpertSum: &ExpertSum{Name: "moe_esum", Width: width, K: routes, Y: BF16, Out: F32, Eps: 1e-8},
				Rows:      tokens,
				Args:      []string{"y", "ss", "slots", "weights", "out"},
			},
		},
	}
	m, err := plan.Megakernel("")
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// TestMegakernelZeroImplSource checks that a megakernel lowered from a plan
// records no implementation choice and that its source is the golden one,
// which was written before the records existed.
func TestMegakernelZeroImplSource(t *testing.T) {
	m := implMoE(t)
	if !m.Impl.IsZero() {
		t.Errorf("Plan.Megakernel set launch choices %+v", m.Impl)
	}
	for i, st := range m.Stages {
		if !st.Impl.IsZero() {
			t.Errorf("Plan.Megakernel set stage %d choices %+v", i, st.Impl)
		}
	}
	if r := m.ImplRefusals(); len(r) != 0 {
		t.Errorf("zero record refused: %v", r)
	}
	src, err := m.Source()
	if err != nil {
		t.Fatal(err)
	}
	checkGolden(t, "megakernel/moe_mega.cu", src)

	// An empty, non-nil preload list is the zero record too.
	m.Stages[1].Impl.Preload = []Preload{}
	again, err := m.Source()
	if err != nil {
		t.Fatal(err)
	}
	if again != src {
		t.Error("an empty preload list changed the source")
	}
}

// TestMegakernelImplNotEmitted checks that every source method refuses a
// megakernel that records any implementation choice, legal or not.
func TestMegakernelImplNotEmitted(t *testing.T) {
	choices := []struct {
		want string
		set  func(m *Megakernel)
	}{
		{"stage 1: Rolled", func(m *Megakernel) { m.Stages[1].Impl.Rolled = true }},
		{"stage 1: DryPass", func(m *Megakernel) { m.Stages[1].Impl.DryPass = true }},
		{"stage 1: Preload gain ring", func(m *Megakernel) { m.Stages[1].Impl.Preload = []Preload{{"gain", LoadRing}} }},
		{"stage 1: Preload gain ring_l2", func(m *Megakernel) { m.Stages[1].Impl.Preload = []Preload{{"gain", LoadRingAndL2}} }},
		{"stage 0: Handoff sentinel", func(m *Megakernel) { m.Stages[0].Impl.Handoff = HandoffSentinel }},
		{"gr_mega: WarmCodeBlocks 1", func(m *Megakernel) { m.Impl.WarmCodeBlocks = 1 }},
		{"gr_mega: ExpertPrefetch 8", func(m *Megakernel) { m.Impl.ExpertPrefetch = 8 }},
	}
	emitters := []struct {
		name string
		emit func(m Megakernel) error
	}{
		{"CUDA", func(m Megakernel) error { _, err := m.CUDA(); return err }},
		{"LineInfoCUDA", func(m Megakernel) error { _, _, err := m.LineInfoCUDA(); return err }},
		{"Launcher", func(m Megakernel) error { _, err := m.Launcher(); return err }},
		{"Source", func(m Megakernel) error { _, err := m.Source(); return err }},
		{"LineInfoSource", func(m Megakernel) error { _, _, err := m.LineInfoSource(); return err }},
		{"TracedCUDA", func(m Megakernel) error { _, err := m.TracedCUDA(); return err }},
		{"TracedLineInfoCUDA", func(m Megakernel) error { _, _, err := m.TracedLineInfoCUDA(); return err }},
		{"TracedLauncher", func(m Megakernel) error { _, err := m.TracedLauncher(); return err }},
		{"TracedSource", func(m Megakernel) error { _, err := m.TracedSource(); return err }},
		{"InstrumentedSource", func(m Megakernel) error { _, _, err := m.InstrumentedSource(); return err }},
		{"BuildWarpSpecializedMegakernel", func(m Megakernel) error {
			_, err := BuildWarpSpecializedMegakernel(&m, DefaultWarpSpecializedConfig())
			return err
		}},
	}
	for _, e := range emitters {
		if err := e.emit(implGEMMRow(t)); err != nil {
			t.Errorf("%s of the zero record: %v", e.name, err)
		}
		for _, c := range choices {
			m := implGEMMRow(t)
			c.set(&m)
			err := e.emit(m)
			if err == nil || !strings.Contains(err.Error(), c.want+" is not implemented") {
				t.Errorf("%s with %s: error %v, want one saying it is not implemented", e.name, c.want, err)
			}
		}
	}
}

// implRefusal returns the reason refused gives for choice on stage, or "".
func implRefusal(refused []ImplRefusal, stage int, choice string) string {
	for _, r := range refused {
		if r.Stage == stage && r.Choice == choice {
			return r.Reason
		}
	}
	return ""
}

// checkImpl checks that m, with its record changed by set, refuses choice
// on stage with a reason containing want, or, when want is empty, refuses
// nothing.
func checkImpl(t *testing.T, name string, m Megakernel, set func(m *Megakernel), stage int, choice, want string) {
	t.Helper()
	m.Stages = slices.Clone(m.Stages)
	set(&m)
	refused := m.ImplRefusals()
	if want == "" {
		if len(refused) != 0 {
			t.Errorf("%s: refused %v, want legal", name, refused)
		}
		return
	}
	if got := implRefusal(refused, stage, choice); len(refused) != 1 || !strings.Contains(got, want) {
		t.Errorf("%s: refusals %v, want one of %q on stage %d containing %q", name, refused, choice, stage, want)
	}
}

func TestImplRolled(t *testing.T) {
	const cannotTell = "does not record which of its loops carry register state"
	tests := []struct {
		name  string
		mega  Megakernel
		stage int
	}{
		{"row kernel", implRowGEMM(t), 0},
		{"skinny gemm", implRowGEMM(t), 1},
		{"grouped tile gemm", implMoE(t), 0},
		{"expert sum", implMoE(t), 1},
	}
	for _, tt := range tests {
		checkImpl(t, tt.name, tt.mega, func(m *Megakernel) { m.Stages[tt.stage].Impl.Rolled = true }, tt.stage, "Rolled", cannotTell)
	}
}

func TestImplDryPass(t *testing.T) {
	tests := []struct {
		name  string
		mega  Megakernel
		stage int
		want  string
	}{
		{"row kernel that waits", implGEMMRow(t), 1, ""},
		{"row kernel that does not wait", implRowGEMM(t), 0, "waits for nothing"},
		{"skinny gemm that waits", implRowGEMM(t), 1, "a gemm stage is not known to replay without stores or signals"},
		{"skinny gemm that does not wait", implGEMMRow(t), 0, "waits for nothing"},
		{"grouped tile gemm", implMoE(t), 0, "waits for nothing"},
		{"expert sum that waits", implMoE(t), 1, "a expert_sum stage is not known to replay without stores or signals"},
	}
	for _, tt := range tests {
		checkImpl(t, tt.name, tt.mega, func(m *Megakernel) { m.Stages[tt.stage].Impl.DryPass = true }, tt.stage, "DryPass", tt.want)
	}
}

func TestImplHandoff(t *testing.T) {
	tests := []struct {
		name    string
		mega    Megakernel
		stage   int
		handoff Handoff
		want    string
	}{
		{"counter", implGEMMRow(t), 0, HandoffCounter, ""},
		{"sentinel on bf16 output", implRowGEMM(t), 0, HandoffSentinel, "no output declares a value its producer never stores"},
		{"sentinel on f32 output", implGEMMRow(t), 0, HandoffSentinel, "no output declares a value its producer never stores"},
		{"sentinel on two outputs", implMoE(t), 0, HandoffSentinel, "no output declares a value its producer never stores"},
		{"sentinel on last stage", implGEMMRow(t), 1, HandoffSentinel, "publishes nothing"},
		{"unknown", implGEMMRow(t), 0, Handoff(7), "unknown handoff"},
	}
	for _, tt := range tests {
		checkImpl(t, tt.name, tt.mega, func(m *Megakernel) { m.Stages[tt.stage].Impl.Handoff = tt.handoff }, tt.stage, tt.handoff.String(), tt.want)
	}
}

func TestImplPreload(t *testing.T) {
	// writes returns m with stage also recorded as writing the tensor name.
	writes := func(m Megakernel, stage int, name string) Megakernel {
		m.Stages = slices.Clone(m.Stages)
		m.Stages[stage].Outputs = append(slices.Clone(m.Stages[stage].Outputs), Tensor{Name: name})
		return m
	}
	// reads returns m with stage also recorded as reading the tensor name.
	reads := func(m Megakernel, stage int, name string) Megakernel {
		m.Stages = slices.Clone(m.Stages)
		m.Stages[stage].Reads = append(slices.Clone(m.Stages[stage].Reads), name)
		return m
	}
	rg, gr, moe := implRowGEMM(t), implGEMMRow(t), implMoE(t)
	tests := []struct {
		name    string
		mega    Megakernel
		stage   int
		preload []Preload
		choice  string
		want    string
	}{
		{"gemm weight to l2", rg, 1, []Preload{{"w", LoadL2}}, "", ""},
		{"gemm weight to ring", rg, 1, []Preload{{"w", LoadRing}}, "", ""},
		{"gemm weight and bias", rg, 1, []Preload{{"w", LoadRingAndL2}, {"bias", LoadL2}}, "", ""},
		{"row kernel gain", gr, 1, []Preload{{"gain", LoadL2}}, "", ""},
		{"on demand", rg, 1, []Preload{{"w", LoadOnDemand}}, "Preload w on_demand", "not a preload"},
		{"unknown place", rg, 1, []Preload{{"w", LoadPlace(9)}}, "Preload w LoadPlace(9)", "unknown place"},
		{"stage that does not wait", rg, 0, []Preload{{"gain", LoadL2}}, "Preload gain l2", "waits for nothing"},
		{"tensor the stage does not read", rg, 1, []Preload{{"gain", LoadL2}}, "Preload gain l2", "does not record that it reads gain"},
		{"the awaited tensor", rg, 1, []Preload{{"rg_t1", LoadL2}}, "Preload rg_t1 l2", "stage 0 writes rg_t1"},
		{"input an earlier stage writes", writes(rg, 0, "w"), 1, []Preload{{"w", LoadL2}}, "Preload w l2", "stage 0 writes w"},
		{"input the stage itself writes", writes(rg, 1, "w"), 1, []Preload{{"w", LoadL2}}, "Preload w l2", "stage 1 writes w"},
		{"tensor that is no input", reads(rg, 1, "elsewhere"), 1, []Preload{{"elsewhere", LoadL2}}, "Preload elsewhere l2", "not an input of the megakernel"},
		{"twice", rg, 1, []Preload{{"w", LoadL2}, {"w", LoadRing}}, "Preload w ring", "w is preloaded twice"},
		{"indexed stage that waits for an input", moe, 1, []Preload{{"slots", LoadL2}}, "Preload slots l2",
			"a expert_sum stage may address slots by y, which it waits for stage 0 to write"},
	}
	for _, tt := range tests {
		checkImpl(t, tt.name, tt.mega, func(m *Megakernel) { m.Stages[tt.stage].Impl.Preload = tt.preload }, tt.stage, tt.choice, tt.want)
	}

	// An indexed stage whose inputs no stage writes has nothing to wait
	// for that could decide an address.
	free := moe
	free.Stages = slices.Clone(moe.Stages)
	free.Stages[0].Outputs = nil
	checkImpl(t, "indexed stage that waits for no input", free, func(m *Megakernel) {
		m.Stages[1].Impl.Preload = []Preload{{"slots", LoadL2}}
	}, 1, "", "")
}

func TestImplLaunch(t *testing.T) {
	gr := implGEMMRow(t)
	grid, _ := gr.Grid()
	has := fmt.Sprintf("the launch has %d blocks", grid[0])
	routed := gr
	routed.Stages = slices.Clone(gr.Stages)
	routed.Stages[0].Kernel.TopK = &RowTopK{}
	tests := []struct {
		name   string
		mega   Megakernel
		impl   MegaImpl
		choice string
		want   string
	}{
		{"zero", gr, MegaImpl{}, "", ""},
		{"warm with every block", gr, MegaImpl{WarmCodeBlocks: grid[0]}, "", ""},
		{"warm with too many blocks", gr, MegaImpl{WarmCodeBlocks: grid[0] + 1}, fmt.Sprintf("WarmCodeBlocks %d", grid[0]+1), has},
		{"warm with negative blocks", gr, MegaImpl{WarmCodeBlocks: -1}, "WarmCodeBlocks -1", has},
		{"prefetch with routing", routed, MegaImpl{ExpertPrefetch: 8}, "", ""},
		{"prefetch without routing", gr, MegaImpl{ExpertPrefetch: 8}, "ExpertPrefetch 8", "no top-k routing stage"},
		{"negative prefetch", routed, MegaImpl{ExpertPrefetch: -1}, "ExpertPrefetch -1", "negative expert count"},
	}
	for _, tt := range tests {
		checkImpl(t, tt.name, tt.mega, func(m *Megakernel) { m.Impl = tt.impl }, -1, tt.choice, tt.want)
	}
}

// TestImplVariants checks that ImplVariants returns the megakernel and each
// legal one-choice change of it, a refusal for every other choice it
// tried, and nothing for axes it was not asked for.
func TestImplVariants(t *testing.T) {
	m := implRowGEMM(t)
	if v, r := m.ImplVariants(ImplAxes{}); len(v) != 1 || len(r) != 0 {
		t.Fatalf("no axes: %d variants, %d refusals; want the megakernel alone", len(v), len(r))
	}

	axes := ImplAxes{
		Rolled:         true,
		DryPass:        true,
		Preload:        []LoadPlace{LoadL2, LoadRing},
		Handoff:        []Handoff{HandoffCounter, HandoffSentinel},
		WarmCodeBlocks: []int{0, 1, 99},
		ExpertPrefetch: []int{0, 8},
	}
	variants, refused := m.ImplVariants(axes)

	var got []string
	for i, v := range variants {
		c := v.Impl.choices()
		for j, st := range v.Stages {
			for _, s := range st.Impl.choices(false) {
				c = append(c, fmt.Sprintf("stage %d: %s", j, s))
			}
		}
		if i == 0 {
			if len(c) != 0 {
				t.Errorf("first variant makes choices %v, want the megakernel itself", c)
			}
			continue
		}
		if len(c) != 1 {
			t.Errorf("variant %d makes choices %v, want one", i, c)
		}
		if r := v.ImplRefusals(); len(r) != 0 {
			t.Errorf("variant %d (%v) is not legal: %v", i, c, r)
		}
		got = append(got, c...)
	}
	want := []string{
		"stage 1: Preload w l2",
		"stage 1: Preload w ring",
		"stage 1: Preload bias l2",
		"stage 1: Preload bias ring",
		"WarmCodeBlocks 1",
	}
	if !slices.Equal(got, want) {
		t.Errorf("variants make choices\n\t%q\nwant\n\t%q", got, want)
	}

	got = nil
	for _, r := range refused {
		if r.Reason == "" {
			t.Errorf("refusal %v has no reason", r)
		}
		got = append(got, strings.TrimSuffix(r.String(), ": "+r.Reason))
	}
	want = []string{
		"stage 0: Rolled",
		"stage 0: DryPass",
		"stage 0: Preload x l2",
		"stage 0: Preload x ring",
		"stage 0: Preload gain l2",
		"stage 0: Preload gain ring",
		"stage 0: Handoff sentinel",
		"stage 1: Rolled",
		"stage 1: DryPass",
		"stage 1: Preload rg_t1 l2",
		"stage 1: Preload rg_t1 ring",
		"stage 1: Handoff sentinel",
		"WarmCodeBlocks 99",
		"ExpertPrefetch 8",
	}
	if !slices.Equal(got, want) {
		t.Errorf("refused\n\t%q\nwant\n\t%q", got, want)
	}

	// The variants are copies: the megakernel records nothing still.
	if c := m.Stages[1].Impl.choices(false); len(c) != 0 || !m.Impl.IsZero() {
		t.Errorf("ImplVariants changed its receiver: %v %+v", c, m.Impl)
	}

	// A legal variant is varied in turn; what it already chose is not
	// tried again.
	base := variants[1]
	next, _ := base.ImplVariants(ImplAxes{Preload: []LoadPlace{LoadL2}})
	if len(next) != 2 || len(next[1].Stages[1].Impl.Preload) != 2 || len(base.Stages[1].Impl.Preload) != 1 {
		t.Errorf("varying %v gave %d variants, want it and one with a second preload", base.Stages[1].Impl.choices(false), len(next))
	}

	// A megakernel whose own record is not legal has no variants.
	bad := m
	bad.Stages = slices.Clone(m.Stages)
	bad.Stages[0].Impl.Rolled = true
	if v, r := bad.ImplVariants(axes); len(v) != 0 || len(r) != 1 || r[0].Choice != "Rolled" {
		t.Errorf("illegal record: %d variants, refusals %v; want none and the Rolled refusal", len(v), r)
	}

	// A stage that records no reads is refused its preloads aloud.
	blind := m
	blind.Stages = slices.Clone(m.Stages)
	blind.Stages[1].Reads = nil
	_, r := blind.ImplVariants(ImplAxes{Preload: []LoadPlace{LoadL2}})
	if got := implRefusal(r, 1, "Preload"); !strings.Contains(got, "records no tensors it reads") {
		t.Errorf("stage with no reads: refusals %v, want one for its preloads", r)
	}
}
