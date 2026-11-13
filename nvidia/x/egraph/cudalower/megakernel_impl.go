package cudalower

import (
	"fmt"
	"slices"
)

// A StageImpl selects among implementations of one [MegaStage] that produce
// the same bytes. The zero value is the stage as emitted without one.
//
// The plain source ([Megakernel.CUDA], [Megakernel.Source] and their line
// info forms) implements Hints, a Preload to [LoadL2] and Groups. No
// emitter implements another choice, and
// the other emitters implement none: a megakernel that makes a choice its
// emitter does not implement is refused, so that no caller takes the plain
// source for a variant.
type StageImpl struct {
	Rolled  bool       // loops that carry no register state between iterations are not unrolled
	DryPass bool       // the body runs once before the stage's wait, storing and signaling nothing
	Preload []Preload  // loads issued before the stage's wait
	Handoff Handoff    // how the stage publishes its outputs
	Hints   []LoadHint // L2 eviction priorities on the stage's own loads

	// Groups are the sharing groups of [Megakernel.Placement] the
	// stage's blocks are to land in. A megakernel is bound when any
	// stage names groups, and then every stage must; [Megakernel.Bind]
	// numbers the blocks so that they land there.
	Groups []int `json:",omitempty"`
}

// IsZero reports whether s selects the plain emission.
func (s StageImpl) IsZero() bool {
	return !s.Rolled && !s.DryPass && len(s.Preload) == 0 && s.Handoff == HandoffCounter && len(s.Hints) == 0 &&
		len(s.Groups) == 0
}

// choices returns the name of each choice s makes, leaving out those the
// plain emitter implements, the load hints, the preloads to L2 and the
// groups, if plain is true.
func (s StageImpl) choices(plain bool) []string {
	var c []string
	if !plain {
		for _, h := range s.Hints {
			c = append(c, h.String())
		}
	}
	if s.Rolled {
		c = append(c, "Rolled")
	}
	if s.DryPass {
		c = append(c, "DryPass")
	}
	for _, p := range s.Preload {
		if !plain || p.Place != LoadL2 {
			c = append(c, p.String())
		}
	}
	if s.Handoff != HandoffCounter {
		c = append(c, s.Handoff.String())
	}
	if !plain && len(s.Groups) > 0 {
		c = append(c, groupsChoice(s.Groups))
	}
	return c
}

// A Preload is a load of Tensor to Place that a stage issues before its
// wait instead of after it.
type Preload struct {
	Tensor string
	Place  LoadPlace
}

// String returns the name [ImplRefusal] gives p.
func (p Preload) String() string {
	return fmt.Sprintf("Preload %s %s", p.Tensor, p.Place)
}

// A LoadPlace says where a [Preload] puts what it loads.
type LoadPlace int

const (
	LoadOnDemand  LoadPlace = iota // loaded when first used; not a preload
	LoadL2                         // prefetched into the L2 cache
	LoadRing                       // copied into the stage's shared-memory ring
	LoadRingAndL2                  // both
)

func (p LoadPlace) String() string {
	switch p {
	case LoadOnDemand:
		return "on_demand"
	case LoadL2:
		return "l2"
	case LoadRing:
		return "ring"
	case LoadRingAndL2:
		return "ring_l2"
	}
	return fmt.Sprintf("LoadPlace(%d)", int(p))
}

// A Handoff says how a stage tells its consumers that its outputs are
// written.
type Handoff int

const (
	// HandoffCounter fences the stores and advances the stage's ready
	// counter, which consumers poll.
	HandoffCounter Handoff = iota

	// HandoffSentinel makes the data its own flag: consumers poll the
	// output for a value its producer never stores.
	HandoffSentinel
)

func (h Handoff) String() string {
	switch h {
	case HandoffCounter:
		return "Handoff counter"
	case HandoffSentinel:
		return "Handoff sentinel"
	}
	return fmt.Sprintf("Handoff(%d)", int(h))
}

// A MegaImpl holds the implementation choices that belong to a
// [Megakernel]'s launch and not to one stage. The zero value is the launch
// as emitted without one, and, as for [StageImpl], no emitter implements
// another.
type MegaImpl struct {
	WarmCodeBlocks int // blocks whose first warp reads the kernel's code before any wait
	ExpertPrefetch int // experts of the previous step prefetched before routing
}

// IsZero reports whether i selects the plain emission.
func (i MegaImpl) IsZero() bool {
	return i == MegaImpl{}
}

// choices returns the name of each choice i makes.
func (i MegaImpl) choices() []string {
	var c []string
	if i.WarmCodeBlocks != 0 {
		c = append(c, fmt.Sprintf("WarmCodeBlocks %d", i.WarmCodeBlocks))
	}
	if i.ExpertPrefetch != 0 {
		c = append(c, fmt.Sprintf("ExpertPrefetch %d", i.ExpertPrefetch))
	}
	return c
}

// implErr returns an error naming the first implementation choice of m
// that its emitter does not implement. The plain emitter implements load
// hints, preloads to L2 and groups; the others implement nothing.
func (m Megakernel) implErr(plain bool) error {
	if r := m.launchBindRefusal(); m.bound() && r != "" {
		return fmt.Errorf("megakernel %s: %s", m.Name, r)
	}
	if c := m.Impl.choices(); len(c) > 0 {
		return fmt.Errorf("megakernel %s: %s is not implemented", m.Name, c[0])
	}
	for i, st := range m.Stages {
		if c := st.Impl.choices(plain); len(c) > 0 {
			return fmt.Errorf("megakernel %s: stage %d: %s is not implemented", m.Name, i, c[0])
		}
	}
	return nil
}

// An ImplRefusal says why one implementation choice is not legal for a
// megakernel.
type ImplRefusal struct {
	Stage  int    // index in Megakernel.Stages, or -1 for a launch choice
	Choice string // such as "Rolled" or "Preload w l2"
	Reason string
}

func (r ImplRefusal) String() string {
	if r.Stage < 0 {
		return fmt.Sprintf("%s: %s", r.Choice, r.Reason)
	}
	return fmt.Sprintf("stage %d: %s: %s", r.Stage, r.Choice, r.Reason)
}

// ImplRefusals returns a refusal for each implementation choice m records
// that is not legal for it, stage choices in stage order and then launch
// choices. It returns nil when every choice is legal.
//
// The rules, each over what the megakernel itself records:
//
//   - Rolled needs a loop that carries no register state from one
//     iteration to the next, since it rolls only those. Stages do not
//     record which of their loops do, so it is refused.
//   - DryPass needs a stage that waits and whose body, replayed with its
//     output stores and its signal masked, stores and signals nothing
//     else. Only row kernel stages are known to.
//   - A Preload needs a stage that waits and reads the tensor, a tensor no
//     stage of the megakernel writes, and addresses that no tensor the
//     stage waits for decides. Preloads to L2 must also fit, between
//     them, in [Megakernel.MaxL2PreloadBytes] when the caller supplied
//     it.
//   - HandoffSentinel needs each output to declare a value its producer
//     never stores. Outputs cannot declare one, so it is refused.
//   - A hint needs a tensor no stage may write during the launch, and a
//     load of it the emitter can rewrite: evict-first a stream load,
//     evict-last a load that is not a stream. A spelling that moves the
//     load off its coherence path also needs the tensor to be an input,
//     which the kernel declares read-only. A legal hint is still subject
//     to [Megakernel.ImplArchRefusals] and to the register check of
//     [Megakernel.NeedsResourceCheck].
//   - WarmCodeBlocks is at most the launch's blocks, and ExpertPrefetch
//     needs a top-k routing stage to learn the experts from.
//   - Groups need a measured [Megakernel.Placement]. Once one stage
//     names groups every stage must, each group must be one a block of
//     a launch lands in and be named once, and the stage's blocks must
//     fit the places its groups offer at one block per SM, the shape
//     the record measures. Its blocks, as numbered, must be positions
//     of the record that land in those groups ([Megakernel.Bind]
//     numbers them so), and the stages' block ranges must not overlap.
//     Stages may share a group; which do is what
//     [Megakernel.StageGroups] reports.
func (m Megakernel) ImplRefusals() []ImplRefusal {
	var refused []ImplRefusal
	add := func(stage int, choice, reason string) {
		if reason != "" {
			refused = append(refused, ImplRefusal{stage, choice, reason})
		}
	}
	for i, st := range m.Stages {
		if st.Impl.Rolled {
			add(i, "Rolled", m.rolledRefusal(i))
		}
		if st.Impl.DryPass {
			add(i, "DryPass", m.dryPassRefusal(i))
		}
		for j, p := range st.Impl.Preload {
			reason := m.preloadRefusal(i, p)
			if reason == "" && slices.ContainsFunc(st.Impl.Preload[:j], func(q Preload) bool { return q.Tensor == p.Tensor }) {
				reason = fmt.Sprintf("%s is preloaded twice", p.Tensor)
			}
			add(i, p.String(), reason)
		}
		if st.Impl.Handoff != HandoffCounter {
			add(i, st.Impl.Handoff.String(), m.handoffRefusal(i, st.Impl.Handoff))
		}
		for j, h := range st.Impl.Hints {
			reason := m.hintRefusal(i, h)
			if reason == "" && slices.ContainsFunc(st.Impl.Hints[:j], func(q LoadHint) bool { return q.Tensor == h.Tensor }) {
				reason = fmt.Sprintf("%s is hinted twice", h.Tensor)
			}
			add(i, h.String(), reason)
		}
		if m.bound() {
			reason := m.groupsRefusal(i)
			if reason == "" {
				reason = m.landsRefusal(i)
			}
			add(i, groupsChoice(st.Impl.Groups), reason)
		}
	}
	if m.bound() {
		add(-1, "Groups", m.launchBindRefusal())
	}
	if n := m.Impl.WarmCodeBlocks; n != 0 {
		add(-1, fmt.Sprintf("WarmCodeBlocks %d", n), m.warmCodeRefusal(n))
	}
	if n := m.Impl.ExpertPrefetch; n != 0 {
		add(-1, fmt.Sprintf("ExpertPrefetch %d", n), m.expertPrefetchRefusal(n))
	}
	return refused
}

// rolledRefusal returns why stage i cannot keep its loops rolled, or "".
func (m Megakernel) rolledRefusal(i int) string {
	return "the stage does not record which of its loops carry register state between iterations"
}

// dryPassRefusal returns why stage i cannot run a dry pass, or "".
func (m Megakernel) dryPassRefusal(i int) string {
	st := m.Stages[i]
	if len(st.WaitSlots) == 0 {
		return "the stage waits for nothing to run ahead of"
	}
	if st.Kernel.Row == nil {
		return fmt.Sprintf("a %s stage is not known to replay without stores or signals", stageDefaultENode(st))
	}
	return ""
}

// preloadRefusal returns why stage i cannot issue p before its wait, or "".
func (m Megakernel) preloadRefusal(i int, p Preload) string {
	st := m.Stages[i]
	switch p.Place {
	case LoadL2, LoadRing, LoadRingAndL2:
	case LoadOnDemand:
		return "an on-demand load is not a preload"
	default:
		return fmt.Sprintf("unknown place %s", p.Place)
	}
	if len(st.WaitSlots) == 0 {
		return "the stage waits for nothing to load ahead of"
	}
	if !slices.Contains(st.Reads, p.Tensor) {
		return fmt.Sprintf("the stage does not record that it reads %s", p.Tensor)
	}
	if j := m.writer(p.Tensor); j >= 0 {
		return fmt.Sprintf("stage %d writes %s", j, p.Tensor)
	}
	if !slices.ContainsFunc(m.Inputs, func(t Tensor) bool { return t.Name == p.Tensor }) {
		return fmt.Sprintf("%s is not an input of the megakernel", p.Tensor)
	}
	if !st.denseReads() {
		for _, r := range st.Reads {
			if j := m.writer(r); j >= 0 {
				return fmt.Sprintf("a %s stage may address %s by %s, which it waits for stage %d to write",
					stageDefaultENode(st), p.Tensor, r, j)
			}
		}
	}
	if p.Place == LoadL2 || p.Place == LoadRingAndL2 {
		if n := m.l2PreloadBytes(p.Tensor); m.MaxL2PreloadBytes > 0 && n > m.MaxL2PreloadBytes {
			return fmt.Sprintf("the megakernel's L2 preloads come to %d bytes with %s, over the bound of %d", n, p.Tensor, m.MaxL2PreloadBytes)
		}
	}
	return ""
}

// l2PreloadBytes returns the bytes of the tensors the stages of m preload
// to L2, and of the input named name, each counted once.
func (m Megakernel) l2PreloadBytes(name string) int64 {
	names := []string{name}
	for _, st := range m.Stages {
		for _, p := range st.Impl.Preload {
			if (p.Place == LoadL2 || p.Place == LoadRingAndL2) && !slices.Contains(names, p.Tensor) {
				names = append(names, p.Tensor)
			}
		}
	}
	var n int64
	for _, t := range m.Inputs {
		if slices.Contains(names, t.Name) {
			n += tensorByteSize(t)
		}
	}
	return n
}

// writer returns the index of the first stage that writes the tensor named
// name, or -1.
func (m Megakernel) writer(name string) int {
	return slices.IndexFunc(m.Stages, func(st MegaStage) bool {
		return slices.ContainsFunc(st.Outputs, func(t Tensor) bool { return t.Name == name })
	})
}

// denseReads reports whether the addresses st reads are fixed by its
// shape, whatever its inputs hold: true of the dense gemms and of row
// kernels, and not known of the kinds that index by a tensor (grouped
// gemms, attention, routing).
func (st MegaStage) denseReads() bool {
	k := st.Kernel
	return k.GEMM != nil || k.MMA != nil || k.Row != nil || k.Tile != nil && !k.Tile.Grouped
}

// handoffRefusal returns why stage i cannot publish its outputs by h, or "".
func (m Megakernel) handoffRefusal(i int, h Handoff) string {
	switch h {
	case HandoffCounter:
		return ""
	case HandoffSentinel:
		if m.Stages[i].SignalSlot < 0 {
			return "the stage publishes nothing"
		}
		return "no output declares a value its producer never stores"
	}
	return fmt.Sprintf("unknown handoff %s", h)
}

// warmCodeRefusal returns why n blocks cannot warm the kernel's code, or "".
func (m Megakernel) warmCodeRefusal(n int) string {
	grid, _ := m.Grid()
	if n < 0 || n > grid[0] {
		return fmt.Sprintf("the launch has %d blocks", grid[0])
	}
	return ""
}

// expertPrefetchRefusal returns why the launch cannot prefetch the n
// experts most used on the previous step, or "".
func (m Megakernel) expertPrefetchRefusal(n int) string {
	if n < 0 {
		return "a negative expert count"
	}
	if n > 0 && !slices.ContainsFunc(m.Stages, func(st MegaStage) bool { return st.Kernel.TopK != nil }) {
		return "no top-k routing stage records the experts a step used"
	}
	return ""
}

// ImplAxes names the implementation choices [Megakernel.ImplVariants]
// tries. The zero value tries none.
type ImplAxes struct {
	Rolled         bool        // set Rolled on each stage
	DryPass        bool        // set DryPass on each stage
	Preload        []LoadPlace // add a preload of each tensor each stage reads, to each place
	Handoff        []Handoff   // set each handoff on each stage
	Hints          []LoadHint  // add each hint, whose Tensor is ignored, for each tensor each stage reads
	WarmCodeBlocks []int       // set each block count
	ExpertPrefetch []int       // set each expert count

	// BindRuns, when at least 2, proposes bindings of runs of
	// consecutive stages, at most BindRuns of them, to disjoint sets of
	// groups ([StageImpl.Groups]), each realised by [Megakernel.Bind].
	BindRuns int
}

// ImplVariants returns m followed by every legal copy of m that differs
// from it in one implementation choice named by axes, and a refusal for
// every such choice that is not legal: each choice tried is in exactly one
// of the two results, except a value m already has, which is no change.
// A stage that records no tensors it reads is refused its preloads and
// hints as a whole. The variants share m's name, tensors and kernels.
//
// A binding (axes.BindRuns) sets the groups of every stage and renumbers
// the blocks, so it differs from m in each stage, not in one choice.
// Bindings are proposed for the groups of [Megakernel.Placement]; see
// that axis for which are tried and how many.
//
// A variant with a load hint is legal only as far as the megakernel
// records: it needs the resource check of [Megakernel.NeedsResourceCheck]
// before it is launched.
//
// If m's own record is not legal, ImplVariants returns no variants and the
// refusals of [Megakernel.ImplRefusals].
func (m Megakernel) ImplVariants(axes ImplAxes) ([]Megakernel, []ImplRefusal) {
	if refused := m.ImplRefusals(); len(refused) > 0 {
		return nil, refused
	}
	variants := []Megakernel{m}
	var refused []ImplRefusal
	try := func(stage int, choice, reason string, set func(v *Megakernel)) {
		if reason != "" {
			refused = append(refused, ImplRefusal{stage, choice, reason})
			return
		}
		v := m
		v.Stages = slices.Clone(m.Stages)
		set(&v)
		variants = append(variants, v)
	}
	for i, st := range m.Stages {
		if axes.Rolled && !st.Impl.Rolled {
			try(i, "Rolled", m.rolledRefusal(i), func(v *Megakernel) { v.Stages[i].Impl.Rolled = true })
		}
		if axes.DryPass && !st.Impl.DryPass {
			try(i, "DryPass", m.dryPassRefusal(i), func(v *Megakernel) { v.Stages[i].Impl.DryPass = true })
		}
		if len(axes.Preload) > 0 && len(st.Reads) == 0 {
			try(i, "Preload", "the stage records no tensors it reads", nil)
		}
		if len(axes.Hints) > 0 && len(st.Reads) == 0 {
			try(i, "Hint", "the stage records no tensors it reads", nil)
		}
		for j, name := range st.Reads {
			if slices.Contains(st.Reads[:j], name) ||
				slices.ContainsFunc(st.Impl.Preload, func(p Preload) bool { return p.Tensor == name }) {
				continue
			}
			for _, place := range axes.Preload {
				p := Preload{name, place}
				try(i, p.String(), m.preloadRefusal(i, p), func(v *Megakernel) {
					v.Stages[i].Impl.Preload = append(slices.Clone(st.Impl.Preload), p)
				})
			}
		}
		for j, name := range st.Reads {
			if slices.Contains(st.Reads[:j], name) ||
				slices.ContainsFunc(st.Impl.Hints, func(h LoadHint) bool { return h.Tensor == name }) {
				continue
			}
			for _, h := range axes.Hints {
				h.Tensor = name
				try(i, h.String(), m.hintRefusal(i, h), func(v *Megakernel) {
					v.Stages[i].Impl.Hints = append(slices.Clone(st.Impl.Hints), h)
				})
			}
		}
		for _, h := range axes.Handoff {
			if h != st.Impl.Handoff {
				try(i, h.String(), m.handoffRefusal(i, h), func(v *Megakernel) { v.Stages[i].Impl.Handoff = h })
			}
		}
	}
	for _, n := range axes.WarmCodeBlocks {
		if n != m.Impl.WarmCodeBlocks {
			try(-1, fmt.Sprintf("WarmCodeBlocks %d", n), m.warmCodeRefusal(n), func(v *Megakernel) { v.Impl.WarmCodeBlocks = n })
		}
	}
	for _, n := range axes.ExpertPrefetch {
		if n != m.Impl.ExpertPrefetch {
			try(-1, fmt.Sprintf("ExpertPrefetch %d", n), m.expertPrefetchRefusal(n), func(v *Megakernel) { v.Impl.ExpertPrefetch = n })
		}
	}
	if axes.BindRuns >= 2 {
		bindings, reason := m.bindings(axes.BindRuns)
		if reason != "" {
			refused = append(refused, ImplRefusal{-1, "Bind", reason})
		}
		for _, b := range bindings {
			v, reason := b.set(m)
			switch {
			case reason != "":
				refused = append(refused, ImplRefusal{-1, b.String(), reason})
			case !slices.EqualFunc(v.Stages, m.Stages, sameBinding):
				variants = append(variants, v)
			}
		}
	}
	return variants, refused
}
