package cudalower

import (
	"fmt"
	"slices"
	"strings"
)

// A megakernel is bound when its stages name the sharing groups of
// [Megakernel.Placement] their blocks are to land in ([StageImpl.Groups]).
// A megakernel whose stages name none is unbound, and is emitted and
// launched as it was before bindings existed.
//
// A binding is realised in one launch by block numbering
// ([Megakernel.Bind]): the launch is given exactly one block per position
// of the placement record, len(Placement.SMOrder) blocks, the launch
// shape the record was measured with; each stage's block range is moved
// to positions that land in its groups, block b on SM
// Placement.SMOrder[b]; and positions no stage takes are idle blocks that
// return at once. Nothing on the device enforces this: a binding holds
// exactly as far as the placement record does, for the device, driver and
// launch shape it was measured under, with the megakernel launched alone.
// A launch of another number of blocks lands differently on at least one
// device, which is why the launch is padded rather than trusted.

// bound reports whether any stage of m names groups.
func (m Megakernel) bound() bool {
	return slices.ContainsFunc(m.Stages, func(st MegaStage) bool { return len(st.Impl.Groups) > 0 })
}

// turnPlaces returns, for each sharing group of p, the number of blocks
// of one turn of p's order that land in it.
func (p BlockPlacement) turnPlaces() []int {
	n := make([]int, slices.Max(p.SMGroup)+1)
	for _, sm := range p.SMOrder {
		n[p.SMGroup[sm]]++
	}
	return n
}

// groupsChoice returns the name [ImplRefusal] gives a stage's groups.
func groupsChoice(groups []int) string {
	return fmt.Sprintf("Groups %v", groups)
}

// bindFactRefusal returns why no stage of m can be bound, or "": a fact a
// binding is checked against is missing.
func (m Megakernel) bindFactRefusal() string {
	if err := m.Placement.check(); err != nil {
		return err.Error()
	}
	return ""
}

// groupsRefusal returns why stage i of a bound megakernel m cannot run in
// the groups it names, or "", whatever positions its blocks have.
func (m Megakernel) groupsRefusal(i int) string {
	if r := m.bindFactRefusal(); r != "" {
		return r
	}
	st := m.Stages[i]
	if len(st.Impl.Groups) == 0 {
		return "another stage is bound and this one names no groups"
	}
	turn := m.Placement.turnPlaces()
	places := 0
	for j, g := range st.Impl.Groups {
		switch {
		case g < 0 || g >= len(turn):
			return fmt.Sprintf("group %d is not a group of the placement", g)
		case turn[g] == 0:
			return fmt.Sprintf("no block of a launch lands in group %d", g)
		case slices.Contains(st.Impl.Groups[:j], g):
			return fmt.Sprintf("group %d is named twice", g)
		}
		places += turn[g]
	}
	if st.Blocks > places {
		return fmt.Sprintf("%d blocks do not fit the %d places of groups %v", st.Blocks, places, st.Impl.Groups)
	}
	return ""
}

// landsRefusal returns why the blocks of stage i of m, as numbered, do not
// all land in the groups it names, or "".
func (m Megakernel) landsRefusal(i int) string {
	st := m.Stages[i]
	for b := st.BlockBase; b < st.BlockBase+st.Blocks; b++ {
		if b < 0 || b >= len(m.Placement.SMOrder) {
			return fmt.Sprintf("block %d is not a position of the placement record", b)
		}
		if g, _ := m.Placement.Group(b); !slices.Contains(st.Impl.Groups, g) {
			return fmt.Sprintf("block %d lands in group %d; Megakernel.Bind numbers the blocks", b, g)
		}
	}
	return ""
}

// launchBindRefusal returns why the block numbering of a bound megakernel
// m is not one launch can run, or "".
func (m Megakernel) launchBindRefusal() string {
	order := m.dispatchOrder()
	end := 0
	for _, i := range order {
		st := m.Stages[i]
		if st.Blocks == 0 {
			continue
		}
		if st.BlockBase < end {
			return fmt.Sprintf("stage %d has blocks %d+%d, which overlap another stage's", i, st.BlockBase, st.Blocks)
		}
		end = st.BlockBase + st.Blocks
	}
	return ""
}

// dispatchOrder returns the indices of m's stages in the order its entry
// tests their block ranges: stage order for an unbound megakernel, as it
// always was, and for a bound one the stages with blocks in order of
// BlockBase.
func (m Megakernel) dispatchOrder() []int {
	var order []int
	for i, st := range m.Stages {
		if !m.bound() || st.Blocks > 0 {
			order = append(order, i)
		}
	}
	if m.bound() {
		slices.SortStableFunc(order, func(a, b int) int { return m.Stages[a].BlockBase - m.Stages[b].BlockBase })
	}
	return order
}

// idleCUDA returns the entry's return of the idle blocks of a bound m
// before the j'th stage of its dispatch order, or "".
func (m Megakernel) idleCUDA(j int) string {
	if !m.bound() {
		return ""
	}
	order := m.dispatchOrder()
	next := 0
	if j > 0 {
		prev := m.Stages[order[j-1]]
		next = prev.BlockBase + prev.Blocks
	}
	if base := m.Stages[order[j]].BlockBase; base > next {
		return fmt.Sprintf("    if (eg_bid < %d) return; // idle blocks of the binding\n", base)
	}
	return ""
}

// boundGrid returns the launch grid of a bound m: a block for each
// position of its placement record, or as many as its stages' block
// ranges reach if that is more.
func (m Megakernel) boundGrid() int {
	n := len(m.Placement.SMOrder)
	for _, st := range m.Stages {
		if st.Blocks > 0 {
			n = max(n, st.BlockBase+st.Blocks)
		}
	}
	return n
}

// Bind returns a copy of m whose stages' block ranges are renumbered so
// that, under m.Placement, each stage's blocks land in the groups it
// names ([StageImpl.Groups]), or an error saying why they cannot. An
// unbound megakernel is returned as it is.
//
// Bind gives the stages positions in stage order, each the first run of
// free positions that all land in the stage's groups, among the
// len(Placement.SMOrder) positions of the record, one block per SM. A
// position no stage takes is an idle block that returns before any wait,
// and the launch is always of len(Placement.SMOrder) blocks
// ([Megakernel.Grid]). The copy differs from m in BlockBase; the code
// each stage runs, its slots and its block count are unchanged. With one
// block on every SM, every block is resident at once, so a stage numbered
// ahead of one it waits for cannot hold the SMs its producer needs.
//
// First fit in stage order keeps producers numbered before their
// consumers where it can, and may refuse a binding that another order
// would realise. A stage whose blocks need more than one block per SM is
// refused: a record of one block per SM says nothing of where more land.
// The result is only as true as the placement record: [BlockPlacement]
// was measured on one device with one kernel, and Bind cannot know
// whether this kernel lands the same way.
func (m Megakernel) Bind() (Megakernel, error) {
	v, reason := m.bind()
	if reason != "" {
		return Megakernel{}, fmt.Errorf("megakernel %s: bind: %s", m.Name, reason)
	}
	return v, nil
}

// bind is [Megakernel.Bind], returning why it cannot bind m in place of
// an error.
func (m Megakernel) bind() (Megakernel, string) {
	if !m.bound() {
		return m, ""
	}
	for i := range m.Stages {
		if r := m.groupsRefusal(i); r != "" {
			return Megakernel{}, fmt.Sprintf("stage %d: %s", i, r)
		}
	}
	n := len(m.Placement.SMOrder)
	land := make([]int, n)
	for b := range land {
		land[b], _ = m.Placement.Group(b)
	}
	taken := make([]bool, n)
	v := m
	v.Stages = slices.Clone(m.Stages)
	for i, st := range v.Stages {
		if st.Blocks == 0 {
			v.Stages[i].BlockBase = 0
			continue
		}
		base, run := -1, 0
		for b := 0; b < n && base < 0; b++ {
			if taken[b] || !slices.Contains(st.Impl.Groups, land[b]) {
				run = 0
				continue
			}
			if run++; run == st.Blocks {
				base = b - run + 1
			}
		}
		if base < 0 {
			return Megakernel{}, fmt.Sprintf("stage %d: no run of %d free blocks lands in groups %v among the %d of the record",
				i, st.Blocks, st.Impl.Groups, n)
		}
		for b := base; b < base+st.Blocks; b++ {
			taken[b] = true
		}
		v.Stages[i].BlockBase = base
	}
	return v, ""
}

// sameBinding reports whether x and y are bound to the same groups and
// numbered alike.
func sameBinding(x, y MegaStage) bool {
	return x.BlockBase == y.BlockBase && slices.Equal(x.Impl.Groups, y.Impl.Groups)
}

// A binding is a binding of runs of consecutive stages to sets of groups,
// as [Megakernel.ImplVariants] proposes them.
type binding []bindRun

// A bindRun binds stages first through last to groups.
type bindRun struct {
	first, last int
	groups      []int
}

func (b binding) String() string {
	var s strings.Builder
	s.WriteString("Bind")
	for r, run := range b {
		if r > 0 {
			s.WriteString(";")
		}
		fmt.Fprintf(&s, " %d-%d %v", run.first, run.last, run.groups)
	}
	return s.String()
}

// set returns a copy of m with each stage bound as b says, renumbered by
// [Megakernel.Bind], or why it cannot be.
func (b binding) set(m Megakernel) (Megakernel, string) {
	v := m
	v.Stages = slices.Clone(m.Stages)
	for _, run := range b {
		for i := run.first; i <= run.last; i++ {
			v.Stages[i].Impl.Groups = slices.Clone(run.groups)
		}
	}
	return v.bind()
}

// maxBindings bounds the bindings [Megakernel.ImplVariants] proposes.
const maxBindings = 4096

// bindings returns the bindings of m's stages in at most runs runs that
// [Megakernel.ImplVariants] proposes, or why it proposes none.
//
// A proposal cuts the stages into k runs of consecutive stages, 2 <= k <=
// runs, and gives each run a set of groups, the sets disjoint, each
// non-empty, and covering every group a launch lands in: the pools of SMs
// of the stages of a pipeline. Groups that take as many blocks of a turn
// of the placement are taken to be interchangeable, so only the number of
// groups of each such size a run gets is varied, and the groups are given
// to runs in order of their first block. Exhaustive up to that symmetry,
// the count is the sum over k of C(stages-1, k-1) cuts times, for each
// size of group, C(groups of that size+k-1, k-1) ways to share them out,
// less the ways that leave a run without a group. If that count, before
// the ways that leave a run without a group are taken out, is more than
// maxBindings, the axis is refused as a whole.
func (m Megakernel) bindings(runs int) ([]binding, string) {
	if r := m.bindFactRefusal(); r != "" {
		return nil, r
	}
	turn := m.Placement.turnPlaces()
	var order []int // groups a launch lands in, by first block
	for b := range m.Placement.SMOrder {
		if g, _ := m.Placement.Group(b); !slices.Contains(order, g) {
			order = append(order, g)
		}
	}
	var sizes []int // distinct places per turn, in order of first group
	for _, g := range order {
		if !slices.Contains(sizes, turn[g]) {
			sizes = append(sizes, turn[g])
		}
	}
	bySize := make([][]int, len(sizes)) // groups of each size, in order
	for _, g := range order {
		s := slices.Index(sizes, turn[g])
		bySize[s] = append(bySize[s], g)
	}

	total := 0
	for k := 2; k <= min(runs, len(order), len(m.Stages)); k++ {
		n := cappedBinomial(len(m.Stages)-1, k-1)
		for _, gs := range bySize {
			n = min(n*cappedBinomial(len(gs)+k-1, k-1), maxBindings+1)
		}
		if total += n; total > maxBindings {
			return nil, fmt.Sprintf("more than %d bindings in up to %d runs", maxBindings, runs)
		}
	}
	var out []binding
	for k := 2; k <= min(runs, len(order), len(m.Stages)); k++ {
		shares := groupShares(bySize, k)
		for _, cut := range choose(len(m.Stages)-1, k-1) {
			for _, share := range shares {
				var b binding
				first := 0
				for r := range k {
					last := len(m.Stages) - 1
					if r < k-1 {
						last = cut[r]
					}
					b = append(b, bindRun{first, last, share[r]})
					first = last + 1
				}
				out = append(out, b)
			}
		}
	}
	return out, ""
}

// groupShares returns each way to share the groups of each size among k
// runs, every run getting at least one group: for each run, its groups,
// sorted. A run gets the groups of a size in order, after the runs before
// it.
func groupShares(bySize [][]int, k int) [][][]int {
	// counts[s] is each way to split len(bySize[s]) among k runs.
	counts := make([][][]int, len(bySize))
	for s, gs := range bySize {
		counts[s] = compositions(len(gs), k)
	}
	var out [][][]int
	pick := make([]int, len(bySize))
	for {
		share := make([][]int, k)
		for s, gs := range bySize {
			next := 0
			for r, n := range counts[s][pick[s]] {
				share[r] = append(share[r], gs[next:next+n]...)
				next += n
			}
		}
		if !slices.ContainsFunc(share, func(g []int) bool { return len(g) == 0 }) {
			for _, g := range share {
				slices.Sort(g)
			}
			out = append(out, share)
		}
		s := 0
		for ; s < len(pick); s++ {
			if pick[s]++; pick[s] < len(counts[s]) {
				break
			}
			pick[s] = 0
		}
		if s == len(pick) {
			return out
		}
	}
}

// compositions returns each way to write n as an ordered sum of k
// numbers at least zero.
func compositions(n, k int) [][]int {
	if k == 1 {
		return [][]int{{n}}
	}
	var out [][]int
	for first := n; first >= 0; first-- {
		for _, rest := range compositions(n-first, k-1) {
			out = append(out, append([]int{first}, rest...))
		}
	}
	return out
}

// choose returns each set of k numbers from 0 to n-1, in increasing order.
func choose(n, k int) [][]int {
	if k == 0 {
		return [][]int{nil}
	}
	var out [][]int
	for first := 0; first <= n-k; first++ {
		for _, rest := range choose(n-first-1, k-1) {
			c := []int{first}
			for _, r := range rest {
				c = append(c, first+1+r)
			}
			out = append(out, c)
		}
	}
	return out
}

// cappedBinomial returns n choose k, or maxBindings+1 if it is more than
// maxBindings.
func cappedBinomial(n, k int) int {
	if k < 0 || k > n {
		return 0
	}
	c := 1
	for i := range min(k, n-k) {
		c = c * (n - i) / (i + 1)
		if c > maxBindings {
			return maxBindings + 1
		}
	}
	return c
}
