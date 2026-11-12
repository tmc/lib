package prefetchprobe_test

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudagreen"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprobe/prefetchprobe"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// A GreenSplit is what one way of splitting the device's SMs gave: the
// SM numbers a probe launched on each group's green context ran on.
type GreenSplit struct {
	Split         string  `json:"split"` // how the split was asked for
	Err           string  `json:"err,omitempty"`
	Counts        []int   `json:"counts"`                   // SMs the driver says each group holds
	Groups        [][]int `json:"groups"`                   // SM numbers seen, on a stream of the group's green context
	Default       [][]int `json:"default_stream"`           // the same on the green context's default stream
	RemainderSMs  int     `json:"remainder_count"`          // SMs the driver says it left over
	Remainder     []int   `json:"remainder"`                // SM numbers seen on a green context of the remainder
	RemainderNote string  `json:"remainder_note,omitempty"` // why Remainder is empty
}

// GreenFacts is what one process learned about the device's SM groups.
type GreenFacts struct {
	SMs          int          `json:"sms"`
	MinPartition int          `json:"min_sm_partition_size"`
	Alignment    int          `json:"sm_coscheduled_alignment"`
	Unbound      []int        `json:"unbound"` // SM numbers seen in the primary context
	Splits       []GreenSplit `json:"splits"`
}

// greenProbeGrid is the probe's blocks per SM of the device.
const greenProbeGrid = 8

// greenSMs launches the SM probe on s in ctx and returns the distinct SM
// numbers its blocks ran on.
func greenSMs(ctx driver.Context, s driver.Stream, total int) ([]int, error) {
	probe, err := cudagreen.NewSMProbe(ctx, greenProbeGrid*total)
	if err != nil {
		return nil, err
	}
	defer probe.Close()
	if err := probe.Launch(s); err != nil {
		return nil, err
	}
	smids, err := probe.Read()
	if err != nil {
		return nil, err
	}
	spread, _ := cudagreen.CheckSMSpread(smids, total)
	out := make([]int, len(spread.SMs))
	for i, v := range spread.SMs {
		out[i] = int(v)
	}
	return out, nil
}

// greenGroup makes a green context of res and returns the SMs a probe ran
// on, launched on a stream of the green context and on its default stream.
func greenGroup(dev driver.Device, res *driver.DevResource, total int) (stream, deflt []int, err error) {
	return greenGroups(dev, []driver.DevResource{*res}, total)
}

// greenGroups is greenGroup for a green context of several resources.
func greenGroups(dev driver.Device, res []driver.DevResource, total int) (stream, deflt []int, err error) {
	desc, err := driver.DevResourceGenerateDesc(&res[0], uint32(len(res)))
	if err != nil {
		return nil, nil, fmt.Errorf("descriptor: %w", err)
	}
	g, err := driver.NewGreenCtx(desc, dev, driver.GreenCtxDefaultStream)
	if err != nil {
		return nil, nil, fmt.Errorf("create: %w", err)
	}
	defer g.Close()
	ctx, err := driver.CtxFromGreenCtx(g)
	if err != nil {
		return nil, nil, fmt.Errorf("context: %w", err)
	}
	s, err := g.StreamCreate(driver.StreamNonBlocking, 0)
	if err != nil {
		return nil, nil, fmt.Errorf("stream: %w", err)
	}
	defer s.Close()
	if stream, err = greenSMs(ctx, s, total); err != nil {
		return nil, nil, err
	}
	deflt, err = greenSMs(ctx, 0, total)
	return stream, deflt, err
}

// greenFacts splits the device's SMs each way the driver offers and
// probes every group and every remainder.
func greenFacts(t *testing.T, dev *cuda.Device) GreenFacts {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := cudagreen.Supported(); err != nil {
		t.Fatal(err)
	}
	raw := dev.Raw()
	root, err := raw.DevResource(driver.DevResourceTypeSm)
	if err != nil {
		t.Fatal(err)
	}
	sm := root.Sm()
	total := int(sm.SmCount)
	facts := GreenFacts{SMs: total, MinPartition: int(sm.MinSmPartitionSize), Alignment: int(sm.SmCoscheduledAlignment)}
	primary, err := raw.PrimaryCtxRetain()
	if err != nil {
		t.Fatal(err)
	}
	defer raw.PrimaryCtxRelease()
	if facts.Unbound, err = greenSMs(primary, 0, total); err != nil {
		t.Fatalf("unbound probe: %v", err)
	}

	probe := func(sp *GreenSplit, groups []driver.DevResource, rem *driver.DevResource) {
		for i := range groups {
			sp.Counts = append(sp.Counts, int(groups[i].Sm().SmCount))
			s, d, err := greenGroup(raw, &groups[i], total)
			if err != nil {
				sp.Err = fmt.Sprintf("group %d: %v", i, err)
				return
			}
			sp.Groups, sp.Default = append(sp.Groups, s), append(sp.Default, d)
		}
		sp.RemainderSMs = int(rem.Sm().SmCount)
		if sp.RemainderSMs == 0 {
			return
		}
		s, _, err := greenGroup(raw, rem, total)
		if err != nil {
			sp.RemainderNote = err.Error()
			return
		}
		sp.Remainder = s
	}

	flags := []struct {
		name string
		f    driver.DevsmresourcesplitbycountFlags
	}{
		{"default", 0},
		{"ignore-coscheduling", driver.DevSmResourceSplitIgnoreSmCoscheduling},
	}
	for _, fl := range flags {
		for _, min := range []int{2, 4, 8, 16, 24} {
			sp := GreenSplit{Split: fmt.Sprintf("by count, at least %d, %s", min, fl.name)}
			var n uint32
			if err := driver.DevSmResourceSplitByCount(nil, &n, &root, nil, fl.f, uint32(min)); err != nil || n == 0 {
				sp.Err = fmt.Sprintf("simulated split made %d groups: %v", n, err)
				facts.Splits = append(facts.Splits, sp)
				continue
			}
			groups := make([]driver.DevResource, n)
			var rem driver.DevResource
			if err := driver.DevSmResourceSplitByCount(&groups[0], &n, &root, &rem, fl.f, uint32(min)); err != nil {
				sp.Err = err.Error()
			} else {
				probe(&sp, groups[:n], &rem)
			}
			facts.Splits = append(facts.Splits, sp)
		}
	}
	// Any set of the smallest groups can be combined into one green
	// context: here four that are not neighbours.
	{
		sp := GreenSplit{Split: "groups 9, 10, 21, 22 of the split by count, at least 2, combined"}
		n := uint32(total / 2)
		groups := make([]driver.DevResource, n)
		if err := driver.DevSmResourceSplitByCount(&groups[0], &n, &root, nil, 0, 2); err != nil || n < 23 {
			sp.Err = fmt.Sprintf("split made %d groups: %v", n, err)
		} else {
			pick := []driver.DevResource{groups[9], groups[10], groups[21], groups[22]}
			s, d, err := greenGroups(raw, pick, total)
			if err != nil {
				sp.Err = err.Error()
			} else {
				sp.Counts, sp.Groups, sp.Default = []int{8}, [][]int{s}, [][]int{d}
			}
		}
		facts.Splits = append(facts.Splits, sp)
	}
	if driver.HasDevSmResourceSplit() {
		for _, sizes := range [][]int{{8, 40}, {4, 44}, {2, 2, 4, 8, 32}, {1, 47}} {
			sp := GreenSplit{Split: fmt.Sprintf("by sizes %v", sizes)}
			params := make([]driver.CuDevSmResourceGroupParams, len(sizes))
			for i, n := range sizes {
				params[i].SmCount = uint32(n)
			}
			groups := make([]driver.DevResource, len(sizes))
			var rem driver.DevResource
			if err := driver.DevSmResourceSplit(&groups[0], uint32(len(sizes)), &root, &rem, 0, &params[0]); err != nil {
				sp.Err = err.Error()
			} else {
				probe(&sp, groups, &rem)
			}
			facts.Splits = append(facts.Splits, sp)
		}
	}
	if err := primary.SetCurrent(); err != nil {
		t.Fatal(err)
	}
	return facts
}

// smVariants are the ways sr_map is launched: on every SM at once over
// three placements of the chains, on one SM at a time, on every SM at
// once with all of them following one chain, and on 8 and on 24 SMs at
// once, and on every SM at once with every load a plain one; then, with
// a chain that covers 512 KiB a line at a time, on 24, 8 and 1 SMs.
var smVariants = []struct {
	name   string
	shift  int
	solo   bool
	shared bool              // one chain for every SM
	keep   func(sm int) bool // which SMs measure; nil for all
	plain  bool              // no L1::no_allocate loads
	big    bool              // the chain of smBigNodes nodes
}{
	{name: "all/r0"},
	{name: "all/r1", shift: 17},
	{name: "all/r2", shift: 34},
	{name: "solo/r0", solo: true},
	{name: "shared/r0", shared: true},
	{name: "sub8/r0", keep: func(sm int) bool { return sm%12 < 2 }},
	{name: "sub24/r0", keep: func(sm int) bool { return sm%4 < 2 }},
	{name: "allplain/r0", plain: true},
	{name: "big24/r0", big: true, keep: func(sm int) bool { return sm%4 < 2 }},
	{name: "big24plain/r0", big: true, plain: true, keep: func(sm int) bool { return sm%4 < 2 }},
	{name: "big8plain/r0", big: true, plain: true, keep: func(sm int) bool { return sm%12 < 2 }},
	{name: "big1plain/r0", big: true, plain: true, keep: func(sm int) bool { return sm == 20 }},
}

const (
	smGridPerSM = 16 // blocks of sr_map per SM, so that every SM gets one
	smSeed      = 12345
	smBigNodes  = 8192 // the larger chain: more than an SM's L1 can hold,
	smBigLine   = 64   // and 24 of them half of a 24 MiB L2
)

// writeSMRound launches sr_map in every variant, in order or, on rounds 1
// and 2 of every 4, in reverse, and writes one sample per SM and metric.
// Each variant runs three times; the third is the sample.
func writeSMRound(t *testing.T, dev *cuda.Device, round int, path string) {
	sms, err := dev.Attribute(driver.DevAttrMultiprocessorCount)
	if err != nil {
		t.Fatal(err)
	}
	l2, err := dev.Attribute(driver.DevAttrL2CacheSize)
	if err != nil {
		t.Fatal(err)
	}
	drv, toolkit := versions(t)
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(stream.Close)
	launch := func(what string, err error) {
		t.Helper()
		if err == nil {
			err = stream.Synchronize(nil)
		}
		if err != nil {
			t.Fatalf("%s: %v", what, err)
		}
	}
	alloc := func(words int) cudamem.Slice[uint32] {
		b, err := cudamem.Alloc[uint32](dev, words)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { dev.WithContext(b.Free) })
		if err := dev.WithContext(func() error { return b.Ptr().MemsetD32(1, uint(words)) }); err != nil {
			t.Fatal(err)
		}
		return b
	}

	// A chain is sr_map compiled for one size of global chain, and one
	// such chain per SM.
	type chain struct {
		smap, disturb *cuda.Kernel
		buf           cudamem.Slice[uint32]
		nodes, line   int
		code          int
		sha           string
	}
	load := func(nodes, line int) chain {
		compiled, err := nvrtcx.Compile(prefetchprobe.SMRankSource, nvrtcx.WithDeviceArch(dev), nvrtcx.WithNoCache(),
			nvrtcx.WithDefines(fmt.Sprintf("SR_N=%d", nodes), fmt.Sprintf("SR_LINE=%d", line)))
		if err != nil {
			t.Fatal(err)
		}
		cubin := compiled.CUBIN()
		code, err := codeBytes(cubin)
		if err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256(cubin)
		mod, err := compiled.LoadModule(dev)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { dev.WithContext(mod.Close) })
		fn := func(name string) *cuda.Kernel {
			k, err := mod.Function(name)
			if err != nil {
				t.Fatal(err)
			}
			return k
		}
		c := chain{smap: fn("sr_map"), disturb: fn("sr_disturb"), buf: alloc(sms * nodes * line / 4),
			nodes: nodes, line: line, code: code, sha: hex.EncodeToString(sum[:])}
		launch("fill", cudalaunch.OwnedKernel(fn("sr_fill")).Grid(uint32(sms*nodes/256), 1, 1).Block(256, 1, 1).On(stream).
			Launch(c.buf, uint32(sms)))
		return c
	}
	small := load(prefetchprobe.SMRankNodes, prefetchprobe.SMRankLine)
	big := load(smBigNodes, smBigLine)
	stir := alloc(2 * l2 / 4)
	claim := alloc(sms)
	sink := alloc(1)
	grid := smGridPerSM * sms
	out, err := cudamem.Alloc[uint64](dev, grid*prefetchprobe.SMRankSlots)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(out.Free)

	// run launches sr_map once and returns the output words of the block
	// that measured on each SM.
	host := make([]uint64, grid*prefetchprobe.SMRankSlots)
	run := func(c chain, shift, solo, slicesN int, keep func(int) bool, plain bool) map[int][]uint64 {
		t.Helper()
		mode := 0
		if plain {
			mode = 1
		}
		claimed := make([]uint32, sms)
		for sm := range claimed {
			if keep != nil && !keep(sm) {
				claimed[sm] = 1 << 30 // as if another block had the SM
			}
		}
		if err := claim.CopyFromHost(claimed); err != nil {
			t.Fatal(err)
		}
		if err := out.CopyFromHost(make([]uint64, len(host))); err != nil {
			t.Fatal(err)
		}
		launch("disturb", cudalaunch.OwnedKernel(c.disturb).Grid(uint32(sms), 1, 1).Block(256, 1, 1).On(stream).
			Launch(stir, uint64(stir.Len()), sink))
		launch("map", cudalaunch.OwnedKernel(c.smap).Grid(uint32(grid), 1, 1).Block(32, 1, 1).On(stream).
			Launch(c.buf, uint32(slicesN), uint32(shift), int32(solo), claim, out, uint32(smSeed), uint32(mode)))
		if err := out.CopyToHost(host); err != nil {
			t.Fatal(err)
		}
		got := make(map[int][]uint64)
		for b := range grid {
			o := host[b*prefetchprobe.SMRankSlots:][:prefetchprobe.SMRankSlots]
			if o[0] == 0 {
				t.Fatalf("block %d did not run", b)
			}
			sm := int(o[0]) - 1
			if o[2] != o[0] {
				t.Fatalf("block %d started on SM %d and ended on SM %d", b, sm, int(o[2])-1)
			}
			if o[1] == 0 {
				continue
			}
			if got[sm] != nil {
				t.Fatalf("two blocks measured on SM %d", sm)
			}
			if want := prefetchprobe.SMRankEnds(sm, c.nodes); uint32(o[3]) != want {
				t.Fatalf("SM %d: chains ended on a sum of %d, want %d", sm, o[3], want)
			}
			if want := prefetchprobe.SMRankCompute(smSeed); uint32(o[prefetchprobe.SMRankComputeSlot]) != want {
				t.Fatalf("SM %d: compute chain gave %#x, want %#x", sm, o[prefetchprobe.SMRankComputeSlot], want)
			}
			if want := (sm + shift) % slicesN; int(o[prefetchprobe.SMRankSliceSlot]) != want {
				t.Fatalf("SM %d used slice %d, want %d", sm, o[prefetchprobe.SMRankSliceSlot], want)
			}
			got[sm] = slices.Clone(o)
		}
		return got
	}

	variants := slices.Clone(smVariants)
	order := "plan order"
	if round%4 == 1 || round%4 == 2 {
		slices.Reverse(variants)
		order = "reverse order"
	}
	log, err := prefetchprobe.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer log.Close()
	for _, v := range variants {
		var got map[int][]uint64
		c := small
		if v.big {
			c = big
		}
		n, want := sms, sms
		if v.shared {
			n = 1
		}
		if v.keep != nil {
			want = 0
			for sm := range sms {
				if v.keep(sm) {
					want++
				}
			}
		}
		for range 3 {
			if !v.solo {
				got = run(c, v.shift, -1, n, v.keep, v.plain)
				continue
			}
			got = make(map[int][]uint64)
			for sm := range sms {
				one := run(c, v.shift, sm, n, nil, v.plain)
				if len(one) != 1 || one[sm] == nil {
					t.Fatalf("%s: SM %d alone: %d SMs measured, of %d blocks", v.name, sm, len(one), grid)
				}
				got[sm] = one[sm]
			}
		}
		if len(got) != want {
			t.Fatalf("%s: %d of %d SMs measured, of %d blocks", v.name, len(got), want, grid)
		}
		for _, sm := range slices.Sorted(mapKeys(got)) {
			o := got[sm]
			for _, sec := range prefetchprobe.SMSections {
				steps := sec.Steps(c.nodes) // also for the control, whose longer chains must show
				err := log.WriteSM(prefetchprobe.SMSample{
					Sample: prefetchprobe.Sample{
						Probe: "smrank", Arm: sec.Metric + "/" + v.name, Sample: round,
						NS: float64(o[sec.Slot]) / float64(steps), Unit: "device ns per step of a dependent chain",
						SMs: len(got), CodeBytes: c.code, CubinSHA256: c.sha, Driver: drv, Toolkit: toolkit,
						Note: fmt.Sprintf("span %d ns; %s; %d blocks of 32 threads; chain slice %d of %d nodes %d bytes apart", o[sec.Slot], order, grid, o[prefetchprobe.SMRankSliceSlot], c.nodes, c.line),
					},
					SMID: sm, N: steps,
				})
				if err != nil {
					t.Fatal(err)
				}
			}
		}
	}
}

func mapKeys[K comparable, V any](m map[K]V) func(yield func(K) bool) {
	return func(yield func(K) bool) {
		for k := range m {
			if !yield(k) {
				return
			}
		}
	}
}

// TestSMRank ranks the device's SMs. It asks the driver, in ten fresh
// processes, which SMs each green-context group holds, then times sr_map's
// sections on every SM in fresh processes, and writes green.json,
// smrank.jsonl and smrank.report.txt.
func TestSMRank(t *testing.T) {
	dir := os.Getenv(outEnv)
	if dir == "" || os.Getenv(childEnv) != "" {
		t.Skipf("set %s to a new directory to run the probe on a CUDA device", outEnv)
	}
	rounds := 12
	if s := os.Getenv(roundsEnv); s != "" {
		n, err := strconv.Atoi(s)
		if err != nil || n < 1 {
			t.Fatalf("%s=%q: want a count", roundsEnv, s)
		}
		rounds = n
	}
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	var report bytes.Buffer

	var green []GreenFacts
	var first []byte
	same := 0
	for i := range 10 {
		out := filepath.Join(dir, "child.json")
		log, err := child(t, "green", strconv.Itoa(i), out)
		data, rerr := os.ReadFile(out)
		os.Remove(out)
		if rerr != nil && err == nil && strings.Contains(log, "--- SKIP") {
			os.Remove(dir)
			t.Skipf("no device:\n%s", log)
		}
		if rerr != nil {
			t.Fatalf("green %d: %v\n%s", i, err, log)
		}
		var g GreenFacts
		if err := json.Unmarshal(data, &g); err != nil {
			t.Fatal(err)
		}
		green = append(green, g)
		if first == nil {
			first = data
		}
		if bytes.Equal(data, first) {
			same++
		}
	}
	data, err := json.MarshalIndent(green, "", "\t")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "green.json"), append(data, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
	g := green[0]
	fmt.Fprintf(&report, "green contexts: %d SMs, minimum partition %d, alignment %d; unbound probe saw %d SMs\n",
		g.SMs, g.MinPartition, g.Alignment, len(g.Unbound))
	fmt.Fprintf(&report, "%d of %d processes reported exactly what the first did\n", same, len(green))
	groups := make(map[string][]int)
	for _, sp := range g.Splits {
		fmt.Fprintf(&report, "%s:", sp.Split)
		if sp.Err != "" {
			fmt.Fprintf(&report, " %s\n", sp.Err)
			continue
		}
		fmt.Fprintf(&report, " %d groups of %v SMs, remainder %d\n", len(sp.Groups), sp.Counts, sp.RemainderSMs)
		for i := range sp.Groups {
			fmt.Fprintf(&report, "\tgroup %d: %v", i, sp.Groups[i])
			if !slices.Equal(sp.Groups[i], sp.Default[i]) {
				fmt.Fprintf(&report, "; default stream: %v", sp.Default[i])
			}
			if len(sp.Groups[i]) > sp.Counts[i] {
				fmt.Fprintf(&report, "; ESCAPED: more SMs than the group holds")
			}
			fmt.Fprintln(&report)
		}
		if sp.RemainderSMs > 0 {
			fmt.Fprintf(&report, "\tremainder: %v %s\n", sp.Remainder, sp.RemainderNote)
		}
		if sp.Split == "by count, at least 8, default" {
			for i, s := range sp.Groups {
				groups[fmt.Sprintf("group %d", i)] = s
			}
			if len(sp.Remainder) > 0 {
				groups["remainder"] = sp.Remainder
			}
		}
	}
	t.Logf("\n%s", report.String())

	samples, err := prefetchprobe.Create(filepath.Join(dir, "smrank.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	defer samples.Close()
	var all []prefetchprobe.SMSample
	shas := make(map[string]string)
	for r := range rounds {
		out := filepath.Join(dir, "child.jsonl")
		if log, err := child(t, "smrank", strconv.Itoa(r), out); err != nil {
			t.Fatalf("round %d: %v\n%s", r, err, log)
		}
		f, err := os.Open(out)
		if err != nil {
			t.Fatalf("round %d wrote no samples: %v", r, err)
		}
		got, err := prefetchprobe.ReadSMSamples(f)
		f.Close()
		os.Remove(out)
		if err != nil {
			t.Fatal(err)
		}
		for _, s := range got {
			if shas[s.Arm] == "" {
				shas[s.Arm] = s.CubinSHA256
			}
			if s.CubinSHA256 != shas[s.Arm] {
				t.Fatalf("round %d: %s: cubin %s differs from round 0's %s", r, s.Arm, s.CubinSHA256, shas[s.Arm])
			}
			if err := samples.WriteSM(s); err != nil {
				t.Fatal(err)
			}
		}
		all = append(all, got...)
	}

	report.Reset()
	ranks := make(map[string]prefetchprobe.SMRank)
	var list []prefetchprobe.SMRank
	for _, m := range prefetchprobe.SMMetrics(all) {
		r, err := prefetchprobe.Rank(all, m)
		if err != nil {
			t.Fatal(err)
		}
		ranks[m] = r
		list = append(list, r)
	}
	slices.SortFunc(list, func(a, b prefetchprobe.SMRank) int { return strings.Compare(a.Metric, b.Metric) })
	fmt.Fprintf(&report, "ns per step by SM, %d fresh processes, cubins %s and %s\n", rounds, shas["l2_hit_ns/all/r0"], shas["l2_hit_ns/big24/r0"])
	if err := prefetchprobe.Summary(&report, list); err != nil {
		t.Fatal(err)
	}
	fmt.Fprintf(&report, "\ndo two measurements order the SMs alike? (rank correlation of per-SM medians)\n")
	for _, sec := range prefetchprobe.SMSections {
		m := sec.Metric
		fmt.Fprintf(&report, "%-16s r0~r1 %+.2f  r0~r2 %+.2f  r1~r2 %+.2f  all~solo %+.2f\n", m,
			prefetchprobe.Agree(ranks[m+"/all/r0"], ranks[m+"/all/r1"]),
			prefetchprobe.Agree(ranks[m+"/all/r0"], ranks[m+"/all/r2"]),
			prefetchprobe.Agree(ranks[m+"/all/r1"], ranks[m+"/all/r2"]),
			prefetchprobe.Agree(ranks[m+"/all/r0"], ranks[m+"/solo/r0"]))
	}
	fmt.Fprintf(&report, "misses against hits, all/r0: %+.2f; hits of the small chain against the large, 24 SMs: %+.2f\n",
		prefetchprobe.Agree(ranks["l2_miss_ns/all/r0"], ranks["plain_again_ns/all/r0"]),
		prefetchprobe.Agree(ranks["plain_again_ns/sub24/r0"], ranks["plain_again_ns/big24plain/r0"]))
	ctl := map[string][]int{"control": nil, "others": nil}
	for sm := range g.SMs {
		if sm%4 == 0 {
			ctl["control"] = append(ctl["control"], sm)
		} else {
			ctl["others"] = append(ctl["others"], sm)
		}
	}
	fmt.Fprintf(&report, "\nby group (median, min, max of the group's SMs' medians; then groups' spread over spread within a group)\n")
	for _, r := range list {
		join := groups
		if strings.HasPrefix(r.Metric, "l2_hit_ctl_ns") {
			join = ctl
		}
		gs, ratio := r.Groups(join)
		fmt.Fprintf(&report, "%-26s", r.Metric)
		for _, s := range gs {
			fmt.Fprintf(&report, "  %s(%d) %.2f [%.2f %.2f]", s.Group, s.SMs, s.Median, s.Min, s.Max)
		}
		fmt.Fprintf(&report, "  between/within %.2f\n", ratio)
	}
	fmt.Fprintln(&report)
	for _, m := range []string{"plain_again_ns/all/r0", "plain_again_ns/big24plain/r0", "l2_miss_ns/all/r0", "l2_hit_ns/solo/r0", "compute_ns/all/r0", "smem_load_ns/all/r0"} {
		if err := ranks[m].Table(&report); err != nil {
			t.Fatal(err)
		}
		fmt.Fprintln(&report)
	}
	if err := os.WriteFile(filepath.Join(dir, "smrank.report.txt"), report.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("\n%s", report.String())
}
