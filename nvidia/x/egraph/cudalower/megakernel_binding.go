package cudalower

import (
	"fmt"
	"slices"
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
