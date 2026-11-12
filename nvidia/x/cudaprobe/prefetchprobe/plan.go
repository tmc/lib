package prefetchprobe

import (
	_ "embed"
	"fmt"
	"strconv"
	"strings"
)

// Source is the CUDA source of the probe's kernels.
//
//go:embed kernel.cu
var Source string

// Tile is the size in bytes of one bulk copy, and of one ring slot.
const Tile = 32768

// consumers is the number of threads of a 256-thread block that sum a tile;
// thread t sums the words whose index is t mod 256.
const consumers = 224

// A Feature is an instruction the kernels use only if the device
// assembles and runs it. ID selects it in the kernel's pf_feat.
type Feature struct {
	ID     int
	Name   string
	Policy bool   // needs createpolicy
	Asm    string // the instruction tried
}

// Features lists what the device test tries before it measures anything.
// Feature 0 is not an instruction: it measures the timer's step.
var Features = []Feature{
	{0, "globaltimer", false, "mov.u64 %globaltimer"},
	{1, "bulk-copy", false, "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"},
	{2, "bulk-copy-evict-first", true, "createpolicy.fractional.L2::evict_first.b64; cp.async.bulk...bytes.L2::cache_hint"},
	{3, "bulk-copy-evict-last", true, "createpolicy.fractional.L2::evict_last.b64; cp.async.bulk...bytes.L2::cache_hint"},
	{4, "ld-evict-first", true, "createpolicy.fractional.L2::evict_first.b64; ld.global.L2::cache_hint.b32"},
	{5, "ld-evict-last", true, "createpolicy.fractional.L2::evict_last.b64; ld.global.L2::cache_hint.b32"},
	{6, "bulk-prefetch", false, "cp.async.bulk.prefetch.L2.global"},
	{7, "bulk-prefetch-evict-last", true, "cp.async.bulk.prefetch.L2.global.L2::cache_hint"},
	{8, "line-prefetch", false, "prefetch.global.L2"},
	{9, "line-prefetch-evict-last", false, "prefetch.global.L2::evict_last"},
	{10, "line-prefetch-evict-normal", false, "prefetch.global.L2::evict_normal"},
	{11, "ld-l1-evict-first", false, "ld.global.L1::evict_first.b32"},
	{12, "bulk-copy-evict-normal", true, "createpolicy.fractional.L2::evict_normal.b64; cp.async.bulk...bytes.L2::cache_hint"},
}

// Defines returns the macros to compile Source with when the named
// features work.
func Defines(have map[string]bool) []string {
	var d []string
	if have["bulk-copy-evict-first"] && have["bulk-copy-evict-last"] && have["bulk-copy-evict-normal"] {
		d = append(d, "PF_HAVE_POLICY=1")
	}
	if have["bulk-prefetch"] {
		d = append(d, "PF_HAVE_BULK_PREFETCH=1")
	}
	if have["line-prefetch"] {
		d = append(d, "PF_HAVE_LINE_PREFETCH=1")
	}
	if have["line-prefetch-evict-last"] && have["line-prefetch-evict-normal"] {
		d = append(d, "PF_HAVE_LINE_EVICT_LAST=1")
	}
	return d
}

// Hints on a load, as the kernel numbers them.
const (
	NoHint = iota
	EvictFirst
	EvictLast
	EvictNormal
)

// What the spare warp does, as the kernel numbers it.
const (
	NoPrefetch = iota
	BulkPrefetch
	LinePrefetch
	TouchPrefetch
	MarkEvictLast
	MarkEvictNormal
	CopyPrefetch // bulk copies into a shared-memory slot nobody reads
)

// A Region is each block's slice of a named buffer, in tiles. The slices
// are those of the part of the buffer that starts Off tiles per block in.
// The zero Region is empty.
type Region struct {
	Buf   string
	Tiles int
	Off   int
}

// An Op is one launch of pf_op: operation A, then operation B, with the
// spare warp working on P while A runs.
type Op struct {
	A, B, P      Region
	AHint, BHint int
	Ahead        bool // B fills the ring one tile ahead
	Mode         int  // what the spare warp does with P
	Line         int  // bytes between the spare warp's per-line prefetches
	Work         int  // passes over each tile
	AWork        int  // passes over each tile of A; if zero, Work
}

// An Emit names the sample one operation of a step produces.
type Emit struct {
	Phase   byte   // 'A', 'B', or 'T' for the two together; of pf_code, 'F' or 'S' for the first or second pass
	Probe   string // "P6a" ... "P6e"
	Arm     string
	Control string // arm compared against; empty for a control
	Null    string // arm that repeats NullOf
	NullOf  string // if empty, Control
	IsNull  bool
}

// A Step is one launch and the samples taken from it: of pf_op, or with
// Spell set of that spelling's pf_spell over Op.B, or with Code set of
// the pf_code of that many statements. With Reset set there is no launch
// but a call of cuCtxResetPersistingL2Cache.
type Step struct {
	Op    Op
	Emit  []Emit
	Reset bool
	Spell string
	Code  int
}

// An Arm is a sequence of launches. Needs names the features it uses.
type Arm struct {
	Name  string
	Needs []string
	Steps []Step
}

// Buffers returns the size of each buffer in tiles per block, for an L2
// of l2 bytes read by sms blocks: D, the stream that disturbs the cache,
// is 8 times L2; W, the weights, and X, the wrong guess, 4 times; A, the
// preceding operation's weights, half; M, the region that must stay, an
// eighth; K, 32 more regions of M's size, 4 times.
func Buffers(l2, sms int) (map[string]int, error) {
	if sms <= 0 {
		return nil, fmt.Errorf("plan: %d blocks", sms)
	}
	t := l2 / (sms * Tile)
	if t < 16 {
		return nil, fmt.Errorf("plan: L2 of %d bytes is under 16 tiles for each of %d blocks", l2, sms)
	}
	return map[string]int{"D": 8 * t, "W": 4 * t, "X": 4 * t, "A": t / 2, "M": t / 8, "K": 4 * t}, nil
}

// Plan returns the arms for an L2 of l2 bytes read by sms blocks.
func Plan(l2, sms int) ([]Arm, error) {
	buf, err := Buffers(l2, sms)
	if err != nil {
		return nil, err
	}
	t := l2 / (sms * Tile)
	size := func(tiles int) string {
		return strconv.FormatFloat(float64(tiles*sms*Tile)/(1<<20), 'g', -1, 64) + "MiB"
	}
	read := func(b string, tiles int) Op { return Op{B: Region{Buf: b, Tiles: tiles}, Work: 1} }
	disturb := Step{Op: read("D", buf["D"])}
	var arms []Arm

	// a: cold against just read, over the size sweep. Each cold arm is
	// also compared with the cold arm of half its size.
	for w := t / 16; w <= 4*t; w *= 2 {
		cold, null := "a.cold/"+size(w), "a.cold-null/"+size(w)
		half := ""
		if w > t/16 {
			half = "a.cold/" + size(w/2)
		}
		arms = append(arms,
			Arm{Name: cold, Steps: []Step{disturb, {Op: read("W", w), Emit: []Emit{{Phase: 'B', Probe: "P6a", Arm: cold, Control: half, Null: null, NullOf: cold}}}}},
			Arm{Name: null, Steps: []Step{disturb, {Op: read("W", w), Emit: []Emit{{Phase: 'B', Probe: "P6a", Arm: null, Control: cold, Null: null, IsNull: true}}}}},
			Arm{Name: "a.warm/" + size(w), Steps: []Step{disturb, {Op: read("W", w)},
				{Op: read("W", w), Emit: []Emit{{Phase: 'B', Probe: "P6a", Arm: "a.warm/" + size(w), Control: cold, Null: null}}}}},
		)
	}

	// b, e and t: operation A with the spare warp prefetching W, then
	// operation B on W. b is B's time, e is A's, t is both. A is
	// memory-bound in the "mem" arms, a cold stream of half an L2, and
	// compute-bound in the "cpu" arms, many passes over an eighth of an
	// L2, which takes about as long as an L2 of cold stream.
	hints := []string{"bulk-copy-evict-first", "bulk-copy-evict-last", "bulk-copy-evict-normal"}
	type variant struct {
		name  string
		needs []string
		p     string
		mode  int
		line  int
		ahint int
		only  string // if set, the one family and
		size  int    // size it runs at
		pre   []Step // steps between the disturbing stream and the launch
	}
	variants := []variant{
		{name: "none"},
		{name: "none-null"},
		{name: "bulk", needs: []string{"bulk-prefetch"}, p: "W", mode: BulkPrefetch},
		{name: "line", needs: []string{"line-prefetch"}, p: "W", mode: LinePrefetch, line: 128},
		{name: "line64", needs: []string{"line-prefetch"}, p: "W", mode: LinePrefetch, line: 64, only: "cpu", size: t / 2},
		{name: "touch", p: "W", mode: TouchPrefetch, line: 128},
		{name: "touch64", p: "W", mode: TouchPrefetch, line: 64, only: "cpu", size: t / 2},
		{name: "copy", p: "W", mode: CopyPrefetch},
		{name: "wrong", p: "X", mode: CopyPrefetch},
		{name: "disturbed3", only: "cpu", pre: []Step{disturb, disturb}},
		{name: "warm", only: "cpu", pre: []Step{{Op: Op{B: Region{Buf: "W", Tiles: 4 * t}, Work: 1}}}},
		{name: "afirst", needs: hints, ahint: EvictFirst, only: "mem"},
		{name: "copy-afirst", needs: hints, p: "W", mode: CopyPrefetch, ahint: EvictFirst, only: "mem"},
	}
	for _, fam := range []struct {
		name string
		a    Region
		work int
	}{{"cpu", Region{Buf: "A", Tiles: t / 8}, 256}, {"mem", Region{Buf: "A", Tiles: t / 2}, 1}} {
		for w := t / 16; w <= 4*t; w *= 2 {
			for _, v := range variants {
				if v.only != "" && v.only != fam.name || v.size != 0 && v.size != w {
					continue
				}
				op := Op{A: fam.a, AWork: fam.work, AHint: v.ahint, B: Region{Buf: "W", Tiles: w}, Mode: v.mode, Line: v.line, Work: 1}
				if v.mode != NoPrefetch {
					op.P = Region{Buf: v.p, Tiles: w}
				}
				suffix := "/" + fam.name + "/" + size(w)
				var emit []Emit
				for _, g := range []struct {
					phase byte
					probe string
				}{{'B', "P6b"}, {'A', "P6e"}, {'T', "P6b+e"}} {
					pre := strings.ToLower(string(g.phase)) + "."
					if g.phase == 'A' {
						pre = "e."
					}
					e := Emit{Phase: g.phase, Probe: g.probe, Arm: pre + v.name + suffix,
						Control: pre + "none" + suffix, Null: pre + "none-null" + suffix, IsNull: v.name == "none-null"}
					if v.name == "none" {
						e.Control = ""
					}
					emit = append(emit, e)
				}
				steps := append([]Step{disturb}, v.pre...)
				for i := range steps[1:] {
					if b := &steps[1+i].Op.B; b.Buf == "W" {
						b.Tiles = w
					}
				}
				arms = append(arms, Arm{Name: "b." + v.name + suffix, Needs: v.needs, Steps: append(steps, Step{Op: op, Emit: emit})})
			}
		}
	}

	// c: the ring filled one tile ahead against on demand, from a cold
	// region and from one just read, with little and more work per tile.
	for _, w := range []int{t / 2, 4 * t} {
		for _, work := range []int{1, 8} {
			for _, warm := range []bool{false, true} {
				if warm && w > t {
					continue
				}
				suffix := "/" + size(w) + "/work" + strconv.Itoa(work)
				if warm {
					suffix = ".warm" + suffix
				}
				ctl, null := "c.demand"+suffix, "c.demand-null"+suffix
				for _, v := range []struct {
					name  string
					ahead bool
				}{{ctl, false}, {null, false}, {"c.ahead" + suffix, true}} {
					steps := []Step{disturb}
					if warm {
						steps = append(steps, Step{Op: read("W", w)})
					}
					e := Emit{Phase: 'B', Probe: "P6c", Arm: v.name, Control: ctl, Null: null, IsNull: v.name == null}
					if v.name == ctl {
						e.Control = ""
					}
					steps = append(steps, Step{Op: Op{B: Region{Buf: "W", Tiles: w}, Ahead: v.ahead, Work: work}, Emit: []Emit{e}})
					arms = append(arms, Arm{Name: v.name, Steps: steps})
				}
			}
		}
	}

	// d: M, an eighth of an L2, reread after other traffic. d.cold and
	// d.warm bound the answer. The first arms ask what an eviction hint
	// on M's load does against the 8-L2 stream; the rest pass a stream
	// of W, plain or evict_first, over M loaded plain or evict_last.
	// An arm that asks for evict_last ends by resetting the persisting
	// lines, so that it leaves nothing behind for the next arm.
	m := Region{Buf: "M", Tiles: buf["M"]}
	load := func(hint int) Step { return Step{Op: Op{B: m, BHint: hint, Work: 1}} }
	mark := Step{Op: Op{P: m, Mode: MarkEvictLast, Line: 128, Work: 1}}
	reset := Step{Reset: true}
	for _, v := range []struct {
		name  string
		needs []string
		steps []Step
	}{
		{"d.cold", nil, []Step{disturb, load(NoHint)}},
		{"d.cold-null", nil, []Step{disturb, load(NoHint)}},
		{"d.warm", nil, []Step{disturb, load(NoHint), load(NoHint)}},
		{"d.first-reread", hints, []Step{disturb, load(EvictFirst), load(NoHint)}},
		{"d.last-disturbed", hints, []Step{load(EvictLast), disturb, load(NoHint), reset}},
		{"d.last-disturbed4", hints, []Step{load(EvictLast), disturb, disturb, disturb, disturb, load(NoHint), reset}},
		{"d.last-reset-disturbed", hints, []Step{load(EvictLast), reset, disturb, load(NoHint)}},
		{"d.last-normal-disturbed", hints, []Step{load(EvictLast), load(EvictNormal), disturb, load(NoHint), reset}},
		{"d.last-plain-disturbed", hints, []Step{load(EvictLast), load(NoHint), disturb, load(NoHint), reset}},
		{"d.mark-disturbed", []string{"line-prefetch-evict-last", "line-prefetch-evict-normal"}, []Step{load(NoHint), mark, disturb, load(NoHint), reset}},
	} {
		e := Emit{Phase: 'B', Probe: "P6d", Arm: v.name, Control: "d.cold", Null: "d.cold-null", IsNull: v.name == "d.cold-null"}
		if v.name == "d.cold" {
			e.Control = ""
		}
		last := len(v.steps) - 1
		if v.steps[last].Reset {
			last--
		}
		v.steps[last].Emit = []Emit{e}
		arms = append(arms, Arm{Name: v.name, Needs: v.needs, Steps: v.steps})
	}
	for _, s := range []int{t / 2, t, 2 * t} {
		for _, v := range []struct {
			name         string
			needs        []string
			mhint, shint int
		}{
			{"plain-plain", nil, NoHint, NoHint},
			{"plain-plain-null", nil, NoHint, NoHint},
			{"plain-first", hints, NoHint, EvictFirst},
			{"last-plain", hints, EvictLast, NoHint},
			{"last-first", hints, EvictLast, EvictFirst},
		} {
			emit := func(what string) []Emit {
				e := Emit{Phase: 'B', Probe: "P6d", Arm: "d." + what + "." + v.name + "/" + size(s),
					Control: "d." + what + ".plain-plain/" + size(s), Null: "d." + what + ".plain-plain-null/" + size(s),
					IsNull: v.name == "plain-plain-null"}
				if v.name == "plain-plain" {
					e.Control = ""
				}
				return []Emit{e}
			}
			steps := []Step{disturb, load(v.mhint),
				{Op: Op{B: Region{Buf: "W", Tiles: s}, BHint: v.shint, Work: 1}, Emit: emit("stream")},
				{Op: read("M", m.Tiles), Emit: emit("stay")}}
			if v.mhint == EvictLast {
				steps = append(steps, reset)
			}
			arms = append(arms, Arm{Name: "d." + v.name + "/" + size(s), Needs: v.needs, Steps: steps})
		}
	}

	// d.spell: the stream of 2 L2 read with plain loads spelled each way
	// in Spellings, over M loaded plain. The stream's time says what the
	// spelling costs, M's reread whether its policy took.
	for _, sp := range append([]Spelling{{Name: "plain-null"}}, Spellings...) {
		spell, isNull := sp.Name, sp.Name == "plain-null"
		if isNull {
			spell = "plain"
		}
		emit := func(what string) []Emit {
			e := Emit{Phase: 'B', Probe: "P6d-spell", Arm: "d.spell-" + what + "." + sp.Name,
				Control: "d.spell-" + what + ".plain", Null: "d.spell-" + what + ".plain-null", IsNull: isNull}
			if sp.Name == "plain" {
				e.Control = ""
			}
			return []Emit{e}
		}
		arms = append(arms, Arm{Name: "d.spell." + sp.Name, Needs: []string{"spell:" + spell}, Steps: []Step{disturb, load(NoHint),
			{Op: Op{B: Region{Buf: "W", Tiles: 2 * t}}, Spell: spell, Emit: emit("stream")},
			{Op: read("M", m.Tiles), Emit: emit("stay")}}})
	}

	// d.code: the first pass of a kernel of straight-line code, after it
	// ran and then something else did: nothing, a stream of 2 L2 plain
	// or evict_first, or the 8-L2 stream. The second pass of the same
	// launch is the time with the code where the first pass left it.
	for _, n := range CodeSizes {
		suffix := "/" + strconv.Itoa(n)
		stream := func(hint int) Step { return Step{Op: Op{B: Region{Buf: "W", Tiles: 2 * t}, BHint: hint, Work: 1}} }
		for _, v := range []struct {
			name    string
			needs   []string
			between []Step
		}{
			{"plain", nil, []Step{stream(NoHint)}},
			{"plain-null", nil, []Step{stream(NoHint)}},
			{"first", hints, []Step{stream(EvictFirst)}},
			{"disturbed", nil, []Step{disturb}},
			{"again", nil, nil},
		} {
			e := Emit{Phase: 'F', Probe: "P6d-code", Arm: "d.code." + v.name + suffix,
				Control: "d.code.plain" + suffix, Null: "d.code.plain-null" + suffix, IsNull: v.name == "plain-null"}
			emit := []Emit{e}
			if v.name == "plain" {
				emit[0].Control = ""
				e.Phase, e.Arm = 'S', "d.code.second-pass"+suffix
				emit = append(emit, e)
			}
			steps := append([]Step{{Code: n}}, v.between...)
			arms = append(arms, Arm{Name: "d.code." + v.name + suffix, Needs: v.needs, Steps: append(steps, Step{Code: n, Emit: emit})})
		}
	}
	return arms, nil
}

// CodeSizes is the statement counts of the code kernels in the plan.
var CodeSizes = []int{512, 4096}

// Seed returns the fill seed of a buffer: pf_fill writes word i as
// i*2654435761 + seed.
func Seed(buf string) uint32 {
	var s uint32 = 17
	for _, c := range []byte(buf) {
		s = s*131 + uint32(c)
	}
	return s
}

// Sum returns what the blocks' sums of one operation on r add up to, with
// sms blocks, a buffer filled with seed, and work passes over each tile.
func Sum(seed uint32, r Region, sms, work int) uint32 {
	var s uint32
	first := r.Off * sms * Tile / 4
	for i := first; i < first+r.Tiles*sms*Tile/4; i++ {
		if i%256 < consumers {
			s += uint32(i)*2654435761 + seed
		}
	}
	return s * uint32(work*(work+1)/2)
}

// TouchSum returns what the spare warps' sums add up to when they read
// one word every line bytes of r.
func TouchSum(seed uint32, r Region, sms, line int) uint32 {
	var s uint32
	first := r.Off * sms * Tile / 4
	for i := first; i < first+r.Tiles*sms*Tile/4; i += line / 4 {
		s += uint32(i)*2654435761 + seed
	}
	return s
}
