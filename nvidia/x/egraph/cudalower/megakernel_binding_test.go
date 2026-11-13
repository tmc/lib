package cudalower

import (
	"fmt"
	"math/rand/v2"
	"reflect"
	"slices"
	"strings"
	"testing"
)

// bindStages returns a megakernel of stages with the given block counts,
// numbered in order, on the example placement.
func bindStages(blocks ...int) Megakernel {
	m := Megakernel{Name: "m", Placement: onePlacement()}
	base := 0
	for i, n := range blocks {
		m.Stages = append(m.Stages, MegaStage{Name: fmt.Sprint("s", i), BlockBase: base, Blocks: n, SignalSlot: -1})
		base += n
	}
	return m
}

// withPlacement returns m with placement p.
func withPlacement(m Megakernel, p BlockPlacement) Megakernel {
	m.Placement = p
	return m
}

// withBase returns a copy of m with stage i's blocks starting at base.
func withBase(m Megakernel, i, base int) Megakernel {
	m.Stages = slices.Clone(m.Stages)
	m.Stages[i].BlockBase = base
	return m
}

// withGroups returns a copy of m with stage i bound to groups[i].
func withGroups(m Megakernel, groups ...[]int) Megakernel {
	m.Stages = slices.Clone(m.Stages)
	for i, g := range groups {
		m.Stages[i].Impl.Groups = g
	}
	return m
}

func TestBind(t *testing.T) {
	tests := []struct {
		name   string
		blocks []int
		groups [][]int
		base   []int   // BlockBase after Bind
		grid   int     // launch grid after Bind
		where  [][]int // StageGroups after Bind
	}{
		{"in order", []int{5, 7, 12, 3}, [][]int{{0}, {0}, {1}, {2, 3}},
			[]int{0, 5, 12, 24}, 48, [][]int{{0, 1}, {2}, {3}, nil}},
		{"consumer first", []int{12, 12}, [][]int{{1}, {0}},
			[]int{12, 0}, 48, [][]int{{1}, {0}, nil, nil}},
		{"idle blocks", []int{5, 3, 2}, [][]int{{0}, {2}, {0}},
			[]int{0, 24, 5}, 48, [][]int{{0, 2}, nil, {1}, nil}},
		{"shared group", []int{4, 4}, [][]int{{3}, {3}},
			[]int{36, 40}, 48, [][]int{nil, nil, nil, {0, 1}}},
		{"adjacent groups", []int{20}, [][]int{{1, 2}},
			[]int{12}, 48, [][]int{nil, {0}, {0}, nil}},
	}
	for _, tt := range tests {
		m, err := withGroups(bindStages(tt.blocks...), tt.groups...).Bind()
		if err != nil {
			t.Errorf("%s: %v", tt.name, err)
			continue
		}
		var base []int
		for _, st := range m.Stages {
			base = append(base, st.BlockBase)
		}
		grid, _ := m.Grid()
		where, err := m.StageGroups(m.Placement)
		if !slices.Equal(base, tt.base) || grid[0] != tt.grid || err != nil || !reflect.DeepEqual(where, tt.where) {
			t.Errorf("%s: blocks at %v, grid %d, stage groups %v (%v); want %v, %d, %v",
				tt.name, base, grid[0], where, err, tt.base, tt.grid, tt.where)
		}
		if r := m.ImplRefusals(); len(r) != 0 {
			t.Errorf("%s: bound megakernel refused: %v", tt.name, r)
		}
	}

	// Binding nothing changes nothing.
	m := bindStages(5, 7)
	if got, err := m.Bind(); err != nil || !reflect.DeepEqual(got, m) {
		t.Errorf("unbound: %+v, %v; want the megakernel unchanged", got, err)
	}
}

func TestBindRefusals(t *testing.T) {
	const twoGroups = "names no groups"
	noTurn := onePlacement()
	noTurn.SMGroup = append(noTurn.SMGroup, 4) // an SM no block lands on
	tests := []struct {
		name  string
		m     Megakernel
		stage int
		want  string
	}{
		{"no placement", withPlacement(withGroups(bindStages(4), []int{0}), BlockPlacement{}), 0, "no measured block placement"},
		{"unknown group", withGroups(bindStages(4), []int{4}), 0, "group 4 is not a group of the placement"},
		{"negative group", withGroups(bindStages(4), []int{-1}), 0, "group -1 is not a group"},
		{"group no block lands in", withPlacement(withGroups(bindStages(4), []int{4}), noTurn),
			0, "no block of a launch lands in group 4"},
		{"group twice", withGroups(bindStages(4), []int{0, 0}), 0, "group 0 is named twice"},
		{"stage left unbound", withGroups(bindStages(4, 4), []int{0}), 1, twoGroups},
		{"too many blocks", withGroups(bindStages(13), []int{0}), 0, "13 blocks do not fit the 12 places of groups [0]"},
		{"lands elsewhere", withGroups(bindStages(4, 4), []int{0}, []int{1}), 1, "block 4 lands in group 0"},
		{"past the record", withBase(withGroups(bindStages(12, 12, 12, 12, 1), []int{0}, []int{1}, []int{2}, []int{3}, []int{0}), 4, 48),
			4, "block 48 is not a position of the placement record"},
	}
	for _, tt := range tests {
		refused := tt.m.ImplRefusals()
		got := ""
		for _, r := range refused {
			if r.Stage == tt.stage {
				got = r.Reason
			}
		}
		if !strings.Contains(got, tt.want) {
			t.Errorf("%s: refusals %v, want one on stage %d containing %q", tt.name, refused, tt.stage, tt.want)
		}
		if _, err := tt.m.Bind(); err == nil && tt.name != "lands elsewhere" && tt.name != "past the record" {
			t.Errorf("%s: Bind succeeded", tt.name)
		}
	}

	// The launch rule, which no stage's record breaks alone.
	overlap := withBase(withGroups(bindStages(4, 4), []int{0}, []int{0}), 1, 2)
	refused := overlap.ImplRefusals()
	if got := implRefusal(refused, -1, "Groups"); len(refused) != 1 || !strings.Contains(got, "stage 1 has blocks 2+4, which overlap") {
		t.Errorf("overlap: refusals %v, want one on the launch", refused)
	}
	if _, err := overlap.CUDA(); err == nil || !strings.Contains(err.Error(), "which overlap") {
		t.Errorf("overlap: CUDA error %v", err)
	}

	// No run of free places: the fit rule passes, first fit does not.
	split := withGroups(bindStages(20), []int{0, 2})
	if r := split.ImplRefusals(); implRefusal(r, 0, "Groups [0 2]") != "block 12 lands in group 1; Megakernel.Bind numbers the blocks" {
		t.Errorf("split: refusals %v", r)
	}
	if _, err := split.Bind(); err == nil || !strings.Contains(err.Error(), "no run of 20 free blocks lands in groups [0 2] among the 48 of the record") {
		t.Errorf("split: Bind error %v", err)
	}
}

// TestBindSource checks that a bound megakernel's entry tests its stages
// in block order with its idle blocks returning, and that an unbound one
// is emitted as it was, placement record or not.
func TestBindSource(t *testing.T) {
	m := implRowGEMM(t)
	plain, err := m.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	m.Placement = onePlacement()
	if src, err := m.CUDA(); err != nil || src != plain {
		t.Errorf("a placement record changed the source of an unbound megakernel (error %v)", err)
	}
	if b, err := m.Bind(); err != nil || !reflect.DeepEqual(b, m) {
		t.Errorf("Bind of an unbound megakernel: %v", err)
	}

	// The row kernel (1 block) in group 3, the gemm that waits for it
	// (32 blocks) in groups 0 to 2: the consumer is numbered first.
	bound, err := withGroups(m, []int{3}, []int{0, 1, 2}).Bind()
	if err != nil {
		t.Fatal(err)
	}
	src, err := bound.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	want := "    if (eg_bid < 32) {\n        const int eg_local = eg_bid - 0;\n" +
		"[^]*" + "    if (eg_bid < 36) return; // idle blocks of the binding\n    if (eg_bid < 37) {\n        const int eg_local = eg_bid - 36;\n"
	if bound.Stages[0].BlockBase != 36 || bound.Stages[1].BlockBase != 0 || !matchSource(src, want) {
		t.Errorf("bound source: row at %d, gemm at %d; entry:\n%s", bound.Stages[0].BlockBase, bound.Stages[1].BlockBase, src[strings.Index(src, "const int eg_bid"):])
	}
	if !strings.Contains(src, fmt.Sprintf("eg_ready_resolve_epoch(&ready[%d], epoch, 48)", bound.EpochSlot())) {
		t.Error("bound source does not resolve the epoch over its 48 blocks")
	}
}

// matchSource reports whether src contains the pieces of want, split at
// "[^]*", in order.
func matchSource(src, want string) bool {
	for _, piece := range strings.Split(want, "[^]*") {
		i := strings.Index(src, piece)
		if i < 0 {
			return false
		}
		src = src[i+len(piece):]
	}
	return true
}

// TestBindEmulated checks on the host emulator that bound megakernels
// compute what the unbound one does, epoch after epoch: one with idle
// blocks between its producer and its consumer, and one with its consumer
// numbered ahead of its producer. The emulator runs blocks one after
// another, not resident at once, so the second runs in reverse grid
// order; in grid order its consumer would wait out its budget for a
// producer not yet started, the hazard the residency rule of
// [Megakernel.ImplRefusals] excludes on a device.
func TestBindEmulated(t *testing.T) {
	parallelTest(t)
	m := implRowGEMM(t)
	m.Placement = onePlacement()
	r := rand.New(rand.NewPCG(5, 6))
	envs := make([]map[string]Value, 3)
	for i := range envs {
		envs[i] = randEnv(r, m.Inputs...)
	}
	want, _, err := runMegakernelEpochs(t, m, envs)
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name   string
		groups [][]int
		base   []int
		flags  []string
	}{
		{"idle blocks", [][]int{{0}, {1, 2, 3}}, []int{0, 12}, nil},
		{"consumer first", [][]int{{3}, {0, 1, 2}}, []int{36, 0}, []string{"-DEG_EMU_BLOCK_ORDER=1"}},
	} {
		bound, err := withGroups(m, tt.groups...).Bind()
		if err != nil {
			t.Fatal(err)
		}
		if base := []int{bound.Stages[0].BlockBase, bound.Stages[1].BlockBase}; !slices.Equal(base, tt.base) {
			t.Fatalf("%s: blocks at %v, want %v", tt.name, base, tt.base)
		}
		got, ready, err := runMegakernelEpochs(t, bound, envs, tt.flags...)
		if err != nil {
			t.Fatal(err)
		}
		for ep := range envs {
			agree(t, fmt.Sprintf("%s: epoch %d", tt.name, ep+1), m.Output.DType, got[ep], want[ep])
		}
		if w := PackReadyWord(3, uint32(bound.Stages[0].Blocks)); ready[0] != w {
			t.Errorf("%s: ready[0] = %#x, want %#x", tt.name, ready[0], w)
		}
	}
}

func TestImplVariantsBind(t *testing.T) {
	m := bindStages(6, 6, 6, 6)
	if v, r := m.ImplVariants(ImplAxes{BindRuns: 1}); len(v) != 1 || len(r) != 0 {
		t.Errorf("one run: %d variants, refusals %v; want the megakernel alone", len(v), r)
	}
	variants, refused := m.ImplVariants(ImplAxes{BindRuns: 2})
	var got []string
	for _, v := range variants[1:] {
		if r := v.ImplRefusals(); len(r) != 0 {
			t.Errorf("variant %v refused: %v", bindingOf(v), r)
		}
		got = append(got, bindingOf(v))
	}
	// Three cuts, and the four equal groups shared 3+1, 2+2 or 1+3.
	// Three stages of 6 blocks do not fit one group of 12.
	want := []string{
		"[0 1] [2 3] [2 3] [2 3]",
		"[0] [1 2 3] [1 2 3] [1 2 3]",
		"[0 1 2] [0 1 2] [3] [3]",
		"[0 1] [0 1] [2 3] [2 3]",
		"[0] [0] [1 2 3] [1 2 3]",
		"[0 1 2] [0 1 2] [0 1 2] [3]",
		"[0 1] [0 1] [0 1] [2 3]",
	}
	if !slices.Equal(got, want) {
		t.Errorf("bindings\n\t%q\nwant\n\t%q", got, want)
	}
	var gotRefused []string
	for _, r := range refused {
		gotRefused = append(gotRefused, r.String())
	}
	wantRefused := []string{
		"Bind 0-0 [0 1 2]; 1-3 [3]: stage 3: no run of 6 free blocks lands in groups [3] among the 48 of the record",
		"Bind 0-2 [0]; 3-3 [1 2 3]: stage 2: no run of 6 free blocks lands in groups [0] among the 48 of the record",
	}
	if !slices.Equal(gotRefused, wantRefused) {
		t.Errorf("refused\n\t%q\nwant\n\t%q", gotRefused, wantRefused)
	}

	// A run whose stages do not fit its groups is refused, not proposed.
	m = bindStages(20, 6)
	variants, refused = m.ImplVariants(ImplAxes{BindRuns: 2})
	if len(variants) != 3 || len(refused) != 1 || !strings.Contains(refused[0].String(), "Bind 0-0 [0]; 1-1 [1 2 3]: stage 0: 20 blocks do not fit the 12 places") {
		t.Errorf("20+6 blocks: %d variants, refusals %v", len(variants), refused)
	}

	// Groups of unequal size are not interchangeable.
	m = bindStages(1, 1)
	m.Placement = BlockPlacement{SMOrder: []int{0, 1, 2}, SMGroup: []int{0, 1, 1}}
	variants, _ = m.ImplVariants(ImplAxes{BindRuns: 2})
	got = nil
	for _, v := range variants[1:] {
		got = append(got, bindingOf(v))
	}
	if want := []string{"[1] [0]", "[0] [1]"}; !slices.Equal(got, want) {
		t.Errorf("unequal groups: bindings %q, want %q", got, want)
	}

	// The count is bounded, and facts are needed.
	if _, r := bindStages(slices.Repeat([]int{1}, 40)...).ImplVariants(ImplAxes{BindRuns: 4}); len(r) != 1 || !strings.Contains(r[0].String(), "more than 4096 bindings") {
		t.Errorf("40 stages in 4 runs: refusals %v", r)
	}
	m = bindStages(1, 1)
	m.Placement = BlockPlacement{}
	if _, r := m.ImplVariants(ImplAxes{BindRuns: 2}); len(r) != 1 || r[0].String() != "Bind: no measured block placement" {
		t.Errorf("no placement: refusals %v", r)
	}
}

// bindingOf returns the groups of each stage of m.
func bindingOf(m Megakernel) string {
	var s []string
	for _, st := range m.Stages {
		s = append(s, fmt.Sprint(st.Impl.Groups))
	}
	return strings.Join(s, " ")
}

func TestBindNotEmitted(t *testing.T) {
	m := implRowGEMM(t)
	m.Placement = onePlacement()
	m, err := withGroups(m, []int{3}, []int{0, 1, 2}).Bind()
	if err != nil {
		t.Fatal(err)
	}
	for name, emit := range map[string]func() error{
		"TracedCUDA":   func() error { _, err := m.TracedCUDA(); return err },
		"TracedSource": func() error { _, err := m.TracedSource(); return err },
		"WarpSpecialized": func() error {
			_, err := BuildWarpSpecializedMegakernel(&m, DefaultWarpSpecializedConfig())
			return err
		},
	} {
		if err := emit(); err == nil || !strings.Contains(err.Error(), "stage 0: Groups [3] is not implemented") {
			t.Errorf("%s: error %v, want one saying Groups is not implemented", name, err)
		}
	}
	if _, err := m.Source(); err != nil {
		t.Errorf("Source: %v", err)
	}
}
