package stepplan_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/egraph"
	"github.com/tmc/lib/nvidia/x/egraph/stepplan"
	"github.com/tmc/lib/nvidia/x/egraph/tensorparallel"
	"github.com/tmc/lib/nvidia/x/nvl72"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

type recordedStepLog struct {
	Step         int    `json:"step_id"`
	Prompt       int    `json:"prompt_rows"`
	Decode       int    `json:"decode_rows"`
	PaddedRows   int    `json:"padded_rows"`
	Outputs      int    `json:"output_rows"`
	Singles      int    `json:"single_rows"`
	Tiles        bool   `json:"has_tiles"`
	GraphOrEager string `json:"graph_or_eager"`
	GraphHit     bool   `json:"-"`
	Launches     int    `json:"launch_count"`
}

func TestInventoryExpressiveness(t *testing.T) {
	entries := configInventory()
	if len(entries) != 14 {
		t.Fatalf("len(configInventory()) = %d, want 14", len(entries))
	}
	summary := summarizeInventory(entries)
	if summary.Total != 14 || summary.ExpressivenessVerified != 14 {
		t.Fatalf("summarizeInventory = %+v, want Total=14 ExpressivenessVerified=14", summary)
	}
	if summary.NativeTraceVerified != 2 || summary.NativeTraceNotRun != 12 {
		t.Fatalf("summarizeInventory trace counts = (verified=%d, not_run=%d), want (2, 12)",
			summary.NativeTraceVerified, summary.NativeTraceNotRun)
	}

	repoRoot := filepath.Clean(filepath.Join("..", "..", "..", ".."))
	for i, e := range entries {
		wantID := fmt.Sprintf("C%02d", i+1)
		if e.ID != wantID {
			t.Errorf("entry[%d].ID = %q, want %q", i, e.ID, wantID)
		}
		if e.Name == "" || e.Description == "" || e.IRSummary == "" || e.HandWrittenOracle == "" {
			t.Errorf("entry %s has empty metadata fields: %+v", e.ID, e)
		}
		if len(e.WhereDecided) == 0 {
			t.Errorf("entry %s has no WhereDecided citations", e.ID)
		}
		for _, cite := range e.WhereDecided {
			filePart, _, _ := strings.Cut(cite, ":")
			fullPath := filepath.Join(repoRoot, filePart)
			if _, err := os.Stat(fullPath); err != nil {
				t.Errorf("entry %s citation %q missing on disk (%s): %v", e.ID, cite, fullPath, err)
			}
		}
		switch e.ID {
		case "C01", "C05":
			if e.NativeTraceStatus != traceVerified {
				t.Errorf("entry %s NativeTraceStatus = %q, want %q", e.ID, e.NativeTraceStatus, traceVerified)
			}
			if !strings.Contains(e.NativeTraceProvenance, "NVIDIA L4") || !strings.Contains(e.NativeTraceProvenance, "580.178.04") {
				t.Errorf("entry %s missing 5-part L4 provenance: %q", e.ID, e.NativeTraceProvenance)
			}
		default:
			if e.NativeTraceStatus != traceNotRun {
				t.Errorf("entry %s NativeTraceStatus = %q, want %q (must never count NOT_RUN as PASS)",
					e.ID, e.NativeTraceStatus, traceNotRun)
			}
			if e.NativeTraceReason == "" {
				t.Errorf("entry %s missing NativeTraceReason for NOT_RUN", e.ID)
			}
		}

		plan, err := buildInventoryPlan(e.ID, stepplan.DefaultLlama1BModelDims())
		if err != nil {
			t.Fatalf("buildInventoryPlan(%s) failed: %v", e.ID, err)
		}
		if err := plan.Validate(); err != nil {
			t.Fatalf("plan.Validate(%s) failed: %v", e.ID, err)
		}
		if plan.PlanHash == ([32]byte{}) {
			t.Fatalf("plan %s has zero PlanHash", e.ID)
		}
		for _, b := range plan.Buckets {
			if b.Expr == nil || len(b.Substeps) == 0 || len(b.Kernels) == 0 {
				t.Fatalf("plan %s bucket %+v incomplete: expr=%v substeps=%d kernels=%d",
					e.ID, b.Key, b.Expr, len(b.Substeps), len(b.Kernels))
			}
			descs, ops, err := stepplan.LowerStep(plan, stepplan.StepInput{
				Epoch:      1,
				StepID:     uint64(i + 1),
				DecodeRows: b.Key.DecodeRows,
				PromptRows: b.Key.PromptRows,
				PaddedRows: b.Key.PaddedRows,
				OutputRows: b.Key.OutputRows,
				SingleRows: b.Key.SingleRows,
				Tiles:      b.Key.Tiles,
				GraphHit:   false,
			})
			if err != nil {
				t.Fatalf("LowerStep(%s, %+v) failed: %v", e.ID, b.Key, err)
			}
			if len(descs) != len(ops) || len(descs) == 0 {
				t.Fatalf("LowerStep(%s) returned %d descs and %d op slices", e.ID, len(descs), len(ops))
			}
			for subIdx, sd := range descs {
				if err := sd.Validate(); err != nil {
					t.Fatalf("LowerStep(%s) substep %d invalid stepdesc.Descriptor: %v", e.ID, subIdx, err)
				}
				raw, err := sd.MarshalBinary()
				if err != nil {
					t.Fatalf("LowerStep(%s) substep %d MarshalBinary: %v", e.ID, subIdx, err)
				}
				var roundTrip stepdesc.Descriptor
				if err := roundTrip.UnmarshalBinary(raw); err != nil {
					t.Fatalf("LowerStep(%s) substep %d UnmarshalBinary: %v", e.ID, subIdx, err)
				}
			}
		}
	}

	// Replay the 48 recorded Lane 58 L4 step logs in testdata against C01 and C05.
	records := loadRecordedSteps(t, filepath.Join("testdata", "lane58_l4_recorded_steps.jsonl"))
	if len(records) < 40 {
		t.Fatalf("loaded %d recorded steps, want >= 40", len(records))
	}
	var warmKeys []stepplan.BucketKey
	for _, r := range records {
		if r.GraphHit {
			warmKeys = append(warmKeys, stepplan.BucketKey{
				DecodeRows: r.Decode,
				PromptRows: r.Prompt,
				PaddedRows: r.PaddedRows,
				OutputRows: r.Outputs,
				SingleRows: r.Singles,
				Tiles:      r.Tiles,
			})
		}
	}
	for _, cfgID := range []string{"C01", "C05"} {
		plan, err := buildInventoryPlan(cfgID, stepplan.DefaultLlama1BModelDims())
		if err != nil {
			t.Fatal(err)
		}
		plan.WarmSet = append(plan.WarmSet, warmKeys...)
		plan.PlanHash = plan.ComputeHash()

		for _, rec := range records {
			ops, err := lowerStepOps(plan, stepplan.StepInput{
				Epoch:      1,
				StepID:     uint64(rec.Step),
				DecodeRows: rec.Decode,
				PromptRows: rec.Prompt,
				PaddedRows: rec.PaddedRows,
				OutputRows: rec.Outputs,
				SingleRows: rec.Singles,
				Tiles:      rec.Tiles,
				GraphHit:   rec.GraphHit,
			})
			if err != nil {
				t.Fatalf("%s step %d lowerStepOps failed: %v", cfgID, rec.Step, err)
			}
			if len(ops) != rec.Launches {
				t.Fatalf("%s step %d (M=%d P=%d pad=%d out=%d single=%d tiles=%t graph=%t): got %d launches, want %d",
					cfgID, rec.Step, rec.Decode, rec.Prompt, rec.PaddedRows, rec.Outputs, rec.Singles, rec.Tiles, rec.GraphHit,
					len(ops), rec.Launches)
			}
		}
	}

	// Verify LowerServeOps GQA group selection (ServeAttention4 for group<=4, ServeAttention8 for group>4)
	// and norm Block sizing (Hidden/8).
	dims4 := stepplan.DefaultLlama1BModelDims() // Heads=32, KVHeads=8 -> group=4, Hidden=2048 -> normBlock=256
	ops4 := stepplan.LowerServeOps(dims4, stepplan.BucketKey{DecodeRows: 1, PaddedRows: 1, OutputRows: 1, SingleRows: 1})
	if ops4[1].Stage != "norm" || ops4[1].Block != ([3]uint32{256, 1, 1}) {
		t.Fatalf("LowerServeOps(Hidden=2048) norm op = %+v, want Block=[256 1 1]", ops4[1])
	}
	if ops4[4].Stage != "attention" || ops4[4].Kernel != "ServeAttention4" {
		t.Fatalf("LowerServeOps(group=4) attention op = %+v, want Kernel=ServeAttention4", ops4[4])
	}
	dims8 := dims4
	dims8.Heads = 64 // Heads=64, KVHeads=8 -> group=8
	dims8.Hidden = 4096
	ops8 := stepplan.LowerServeOps(dims8, stepplan.BucketKey{DecodeRows: 1, PaddedRows: 1, OutputRows: 1, SingleRows: 1})
	if ops8[1].Stage != "norm" || ops8[1].Block != ([3]uint32{512, 1, 1}) {
		t.Fatalf("LowerServeOps(Hidden=4096) norm op = %+v, want Block=[512 1 1]", ops8[1])
	}
	if ops8[4].Stage != "attention" || ops8[4].Kernel != "ServeAttention8" {
		t.Fatalf("LowerServeOps(group=8) attention op = %+v, want Kernel=ServeAttention8", ops8[4])
	}

	// Planted mutant controls on DiffLaunchOps: Kernel, Block, SMs, DType, Grid, Stream, Rank.
	c01, err := buildInventoryPlan("C01", stepplan.DefaultLlama1BModelDims())
	if err != nil {
		t.Fatal(err)
	}
	wantOps := c01.Buckets[0].Kernels

	checkSingleDiff := func(field string, mutate func(op *stepplan.LaunchOp)) {
		t.Helper()
		mutatedOps := append([]stepplan.LaunchOp(nil), wantOps...)
		mutate(&mutatedOps[3])
		diffs := stepplan.DiffLaunchOps(mutatedOps, wantOps)
		if len(diffs) != 1 || diffs[0].Index != 3 || diffs[0].Field != field {
			t.Fatalf("DiffLaunchOps planted %s mutant = %+v, want 1 diff at index 3 Field=%s", field, diffs, field)
		}
	}
	checkSingleDiff("Kernel", func(op *stepplan.LaunchOp) { op.Kernel = "MutantBogusKernel" })
	checkSingleDiff("Block", func(op *stepplan.LaunchOp) { op.Block = [3]uint32{512, 1, 1} })
	checkSingleDiff("SMs", func(op *stepplan.LaunchOp) { op.SMs = 28 })
	checkSingleDiff("DType", func(op *stepplan.LaunchOp) { op.DType = "fp8" })
	checkSingleDiff("Grid", func(op *stepplan.LaunchOp) { op.Grid = [3]uint32{99, 1, 1} })
	checkSingleDiff("Stream", func(op *stepplan.LaunchOp) { op.Stream = 7 })
	checkSingleDiff("Rank", func(op *stepplan.LaunchOp) { op.Rank = 3 })
}

func loadRecordedSteps(t *testing.T, path string) []recordedStepLog {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatalf("open %s: %v", path, err)
	}
	defer f.Close()
	var out []recordedStepLog
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var r recordedStepLog
		if err := json.Unmarshal([]byte(line), &r); err != nil {
			t.Fatalf("unmarshal %q: %v", line, err)
		}
		r.GraphHit = r.GraphOrEager == "graph_hit"
		out = append(out, r)
	}
	if err := sc.Err(); err != nil {
		t.Fatalf("scan %s: %v", path, err)
	}
	return out
}

func substituteExprVars(e *egraph.Expr, env map[string]*egraph.Expr) *egraph.Expr {
	if e == nil {
		return nil
	}
	if len(e.Children) == 0 {
		key := strings.TrimPrefix(e.Op, "?")
		if sub, ok := env[key]; ok {
			return sub
		}
		return &egraph.Expr{Op: e.Op}
	}
	children := make([]*egraph.Expr, len(e.Children))
	for i, ch := range e.Children {
		children[i] = substituteExprVars(ch, env)
	}
	return &egraph.Expr{Op: e.Op, Children: children}
}

func enumerateClassExprs(g *egraph.EGraph, id egraph.Id, visiting map[egraph.Id]bool, maxDepth int) []*egraph.Expr {
	if maxDepth <= 0 {
		return nil
	}
	cid := g.Find(id)
	if visiting[cid] {
		return nil
	}
	var classNodes []egraph.ENode
	for _, c := range g.Classes() {
		if g.Find(c.ID) == cid {
			classNodes = c.Nodes
			break
		}
	}
	visiting[cid] = true
	defer delete(visiting, cid)

	var out []*egraph.Expr
	for _, nd := range classNodes {
		if len(nd.Children) == 0 {
			out = append(out, &egraph.Expr{Op: nd.Op})
			continue
		}
		childLists := make([][]*egraph.Expr, len(nd.Children))
		possible := true
		for i, ch := range nd.Children {
			sub := enumerateClassExprs(g, ch, visiting, maxDepth-1)
			if len(sub) == 0 {
				possible = false
				break
			}
			childLists[i] = sub
		}
		if !possible {
			continue
		}
		var combine func(idx int, cur []*egraph.Expr)
		combine = func(idx int, cur []*egraph.Expr) {
			if len(out) >= 256 {
				return
			}
			if idx == len(childLists) {
				cp := make([]*egraph.Expr, len(cur))
				copy(cp, cur)
				out = append(out, &egraph.Expr{Op: nd.Op, Children: cp})
				return
			}
			for _, ce := range childLists[idx] {
				combine(idx+1, append(cur, ce))
			}
		}
		combine(0, nil)
	}
	return out
}

func TestSoundness(t *testing.T) {
	opt := stepplan.DefaultRuleOptions()
	opt.DecodeLengths = []int{1, 2}
	rules := stepplan.Rules(opt)
	if len(rules) == 0 {
		t.Fatal("Rules returned empty slice")
	}

	// 1. Test every rule across 64 seeds with varied (M, P, ctx) operand instantiations.
	pChoices := []*egraph.Expr{
		{Op: "prefill:req=2:start=0:len=1"},
		{Op: "prefill:req=2:start=0:len=2"},
		{Op: "prefill:req=2:start=0:len=4"},
		{
			Op: "seq",
			Children: []*egraph.Expr{
				{Op: "prefill:req=2:start=0:len=2"},
				{Op: "prefill:req=2:start=2:len=2"},
			},
		},
	}
	wChoices := []*egraph.Expr{
		{Op: "decode:M=1:ctx=1"},
		{Op: "decode:M=2:ctx=2"},
		{Op: "decode:M=2:ctx=3"},
		{Op: "prefill:req=2:start=0:len=2"},
		{Op: "prefill:req=2:start=0:len=4"},
		{
			Op: "mixed",
			Children: []*egraph.Expr{
				{Op: "decode:M=2:ctx=2"},
				{Op: "prefill:req=2:start=0:len=2"},
			},
		},
	}

	for _, rw := range rules {
		if err := stepplan.CheckShardingRewrite(rw); err != nil {
			t.Fatalf("CheckShardingRewrite(%s) failed: %v", rw.Name, err)
		}
		for seed := int64(1); seed <= 64; seed++ {
			env := map[string]*egraph.Expr{
				"p": pChoices[int(seed-1)%len(pChoices)],
				"w": wChoices[int(seed-1)%len(wChoices)],
			}
			lhsExpr := substituteExprVars(nvl72.PatternExpr(rw.LHS), env)
			rhsExpr := substituteExprVars(nvl72.PatternExpr(rw.RHS), env)
			model := stepplan.NewToyModel(seed)
			state := stepplan.NewToyState(seed, model)
			resLHS, err := stepplan.Interpret(lhsExpr, model, state)
			if err != nil {
				t.Fatalf("rule %s seed %d Interpret(LHS=%s) failed: %v", rw.Name, seed, lhsExpr, err)
			}
			resRHS, err := stepplan.Interpret(rhsExpr, model, state)
			if err != nil {
				t.Fatalf("rule %s seed %d Interpret(RHS=%s) failed: %v", rw.Name, seed, rhsExpr, err)
			}
			if err := stepplan.EquivalentExec(resLHS, resRHS); err != nil {
				t.Fatalf("rule %s seed %d equivalence failed: %v", rw.Name, seed, err)
			}
		}
	}

	// 2. Reviewer composition probe: saturate root programs with Rules(DefaultRuleOptions())
	// and verify that (a) causally reversed prefill is NEVER in the root e-class and
	// (b) every candidate expression reachable in the root e-class after saturation
	// interprets cleanly and is EquivalentExec to the unrewritten root expression.
	t.Run("SaturationCompositionAndRootClassEquivalence", func(t *testing.T) {
		b := stepplan.NewBuilder()
		root := b.Prefill(2, 0, 4)
		sched := stepplan.DefaultSaturationSchedule(rules, 4)
		cm := stepplan.DefaultLocalCostModel(stepplan.DefaultLlama1BModelDims())
		_, _, sat, _, err := stepplan.SaturateAndExtract(
			context.Background(),
			b.G,
			root,
			sched,
			egraph.SaturationOptions{MaxIterations: 4, MaxNodes: 4000},
			cm,
		)
		if err != nil {
			t.Fatal(err)
		}
		rev := b.Seq(b.Prefill(2, 2, 2), b.Prefill(2, 0, 2))
		if b.G.Find(rev) == b.G.Find(root) {
			t.Fatalf("UNSOUND (stop=%s): causally reversed prefill landed in root e-class", sat.StopReason)
		}

		// Saturate a suite of composite programs and verify EVERY candidate expression in
		// the root e-class against the unrewritten root across multiple seeds.
		programs := []struct {
			name          string
			minCandidates int
			build         func(b *stepplan.Builder) (egraph.Id, *egraph.Expr)
		}{
			{
				name:          "split_prefill_4",
				minCandidates: 2,
				build: func(b *stepplan.Builder) (egraph.Id, *egraph.Expr) {
					return b.Prefill(2, 0, 4), &egraph.Expr{Op: "prefill:req=2:start=0:len=4"}
				},
			},
			{
				name:          "pd_disagg_serve",
				minCandidates: 2,
				build: func(b *stepplan.Builder) (egraph.Id, *egraph.Expr) {
					id := b.Place("prefill0", 1, 1, 1, b.Serve(3, 2, 2))
					expr := &egraph.Expr{
						Op:       "place:group=prefill0:tp=1:ep=1:dp=1",
						Children: []*egraph.Expr{{Op: "serve:req=3:P=2:ctx=2"}},
					}
					return id, expr
				},
			},
			{
				name:          "mixed_decode_and_split_prefill",
				minCandidates: 2,
				build: func(b *stepplan.Builder) (egraph.Id, *egraph.Expr) {
					id := b.Mixed(b.Decode(2, 2), b.Prefill(2, 0, 4))
					expr := &egraph.Expr{
						Op: "mixed",
						Children: []*egraph.Expr{
							{Op: "decode:M=2:ctx=2"},
							{Op: "prefill:req=2:start=0:len=4"},
						},
					}
					return id, expr
				},
			},
			{
				name:          "tp2_layer_block",
				minCandidates: 2,
				build: func(b *stepplan.Builder) (egraph.Id, *egraph.Expr) {
					id := b.Place("gpu0", 2, 1, 1, b.LayerBlock(b.Decode(2, 2)))
					expr := &egraph.Expr{
						Op: "place:group=gpu0:tp=2:ep=1:dp=1",
						Children: []*egraph.Expr{
							{Op: "layer_block", Children: []*egraph.Expr{{Op: "decode:M=2:ctx=2"}}},
						},
					}
					return id, expr
				},
			},
			{
				name:          "ep2_moe_layer",
				minCandidates: 2,
				build: func(b *stepplan.Builder) (egraph.Id, *egraph.Expr) {
					id := b.Place("gpu0", 1, 2, 1, b.MoELayer(b.Decode(2, 2)))
					expr := &egraph.Expr{
						Op: "place:group=gpu0:tp=1:ep=2:dp=1",
						Children: []*egraph.Expr{
							{Op: "moe_layer", Children: []*egraph.Expr{{Op: "decode:M=2:ctx=2"}}},
						},
					}
					return id, expr
				},
			},
			{
				name:          "decode_then_decodeslot0",
				minCandidates: 1,
				build: func(b *stepplan.Builder) (egraph.Id, *egraph.Expr) {
					id := b.Seq(b.Decode(2, 2), b.DecodeSlot(0, 3))
					expr := &egraph.Expr{
						Op: "seq",
						Children: []*egraph.Expr{
							{Op: "decode:M=2:ctx=2"},
							{Op: "decode_slot:req=0:ctx=3"},
						},
					}
					return id, expr
				},
			},
			{
				name:          "decode_then_decode",
				minCandidates: 1,
				build: func(b *stepplan.Builder) (egraph.Id, *egraph.Expr) {
					id := b.Seq(b.Decode(2, 2), b.Decode(2, 2))
					expr := &egraph.Expr{
						Op: "seq",
						Children: []*egraph.Expr{
							{Op: "decode:M=2:ctx=2"},
							{Op: "decode:M=2:ctx=2"},
						},
					}
					return id, expr
				},
			},
			{
				name:          "place_layerslice_mixed",
				minCandidates: 4,
				build: func(b *stepplan.Builder) (egraph.Id, *egraph.Expr) {
					id := b.Place("prefill0", 1, 1, 1, b.LayerSlice(0, 2, b.Mixed(b.Decode(2, 2), b.Prefill(2, 0, 2))))
					expr := &egraph.Expr{
						Op: "place:group=prefill0:tp=1:ep=1:dp=1",
						Children: []*egraph.Expr{
							{
								Op: "layer_slice:lo=0:hi=2",
								Children: []*egraph.Expr{
									{
										Op: "mixed",
										Children: []*egraph.Expr{
											{Op: "decode:M=2:ctx=2"},
											{Op: "prefill:req=2:start=0:len=2"},
										},
									},
								},
							},
						},
					}
					return id, expr
				},
			},
			{
				name:          "layerslice_split_seq",
				minCandidates: 4,
				build: func(b *stepplan.Builder) (egraph.Id, *egraph.Expr) {
					id := b.LayerSlice(1, 2, b.LayerSlice(0, 1, b.Seq(b.Decode(2, 2), b.Prefill(2, 0, 4))))
					expr := &egraph.Expr{
						Op: "layer_slice:lo=1:hi=2",
						Children: []*egraph.Expr{
							{
								Op: "layer_slice:lo=0:hi=1",
								Children: []*egraph.Expr{
									{
										Op: "seq",
										Children: []*egraph.Expr{
											{Op: "decode:M=2:ctx=2"},
											{Op: "prefill:req=2:start=0:len=4"},
										},
									},
								},
							},
						},
					}
					return id, expr
				},
			},
			{
				name:          "prefill_then_decode_m3",
				minCandidates: 1,
				build: func(b *stepplan.Builder) (egraph.Id, *egraph.Expr) {
					id := b.Seq(b.Prefill(2, 0, 3), b.Decode(3, 3))
					expr := &egraph.Expr{
						Op: "seq",
						Children: []*egraph.Expr{
							{Op: "prefill:req=2:start=0:len=3"},
							{Op: "decode:M=3:ctx=3"},
						},
					}
					return id, expr
				},
			},
			{
				name:          "layerslice_decode_then_decode",
				minCandidates: 2,
				build: func(b *stepplan.Builder) (egraph.Id, *egraph.Expr) {
					id := b.LayerSlice(0, 2, b.Seq(b.Decode(2, 2), b.Decode(2, 2)))
					expr := &egraph.Expr{
						Op: "layer_slice:lo=0:hi=2",
						Children: []*egraph.Expr{
							{
								Op: "seq",
								Children: []*egraph.Expr{
									{Op: "decode:M=2:ctx=2"},
									{Op: "decode:M=2:ctx=2"},
								},
							},
						},
					}
					return id, expr
				},
			},
			{
				name:          "slice_restart_prefill",
				minCandidates: 4,
				build: func(b *stepplan.Builder) (egraph.Id, *egraph.Expr) {
					id := b.LayerSlice(1, 2, b.LayerSlice(0, 1, b.Seq(b.Seq(b.Prefill(2, 0, 4), b.Decode(2, 2)), b.Prefill(2, 0, 2))))
					expr := &egraph.Expr{
						Op: "layer_slice:lo=1:hi=2",
						Children: []*egraph.Expr{
							{
								Op: "layer_slice:lo=0:hi=1",
								Children: []*egraph.Expr{
									{
										Op: "seq",
										Children: []*egraph.Expr{
											{
												Op: "seq",
												Children: []*egraph.Expr{
													{Op: "prefill:req=2:start=0:len=4"},
													{Op: "decode:M=2:ctx=2"},
												},
											},
											{Op: "prefill:req=2:start=0:len=2"},
										},
									},
								},
							},
						},
					}
					return id, expr
				},
			},
		}

		wideOpt := stepplan.DefaultRuleOptions()
		wideOpt.DecodeLengths = []int{1, 2, 3}
		wideOpt.ChunkLengths = []int{2, 3, 4}
		wideRules := stepplan.Rules(wideOpt)

		for _, ruleSet := range [][]*egraph.Rewrite{rules, wideRules} {
			for _, tc := range programs {
				gb := stepplan.NewBuilder()
				rootID, baseExpr := tc.build(gb)
				extracted, _, _, _, err := stepplan.SaturateAndExtract(
					context.Background(),
					gb.G,
					rootID,
					stepplan.DefaultSaturationSchedule(ruleSet, 4),
					egraph.SaturationOptions{MaxIterations: 4, MaxNodes: 4000},
					cm,
				)
				if err != nil {
					t.Fatalf("%s SaturateAndExtract failed: %v", tc.name, err)
				}
				candidates := enumerateClassExprs(gb.G, rootID, map[egraph.Id]bool{}, 6)
				if len(candidates) < tc.minCandidates {
					t.Fatalf("%s saturated root class has %d candidates, want >= %d", tc.name, len(candidates), tc.minCandidates)
				}
				candidates = append(candidates, extracted)
				for _, seed := range []int64{1, 7, 19, 42} {
					m := stepplan.NewToyModel(seed)
					st := stepplan.NewToyState(seed, m)
					wantExec, err := stepplan.Interpret(baseExpr, m, st)
					if err != nil {
						t.Fatalf("%s seed %d Interpret(base) failed: %v", tc.name, seed, err)
					}
					for cIdx, cand := range candidates {
						gotExec, err := stepplan.Interpret(cand, m, st)
						if err != nil {
							t.Fatalf("%s seed %d candidate[%d] (%s) Interpret failed: %v", tc.name, seed, cIdx, cand, err)
						}
						if err := stepplan.EquivalentExec(wantExec, gotExec); err != nil {
							t.Fatalf("%s seed %d candidate[%d] (%s) EquivalentExec failed: %v", tc.name, seed, cIdx, cand, err)
						}
					}
				}
			}
		}

		// Direct check that decode:M=3:ctx=3 decodes slot 2 at pos=3 after prefill[0,3).
		for _, seed := range []int64{1, 7} {
			m := stepplan.NewToyModel(seed)
			st := stepplan.NewToyState(seed, m)
			expr := &egraph.Expr{
				Op: "seq",
				Children: []*egraph.Expr{
					{Op: "prefill:req=2:start=0:len=3"},
					{Op: "decode:M=3:ctx=3"},
				},
			}
			res, err := stepplan.Interpret(expr, m, st)
			if err != nil {
				t.Fatalf("seed %d Interpret(prefill_then_decode_m3) failed: %v", seed, err)
			}
			if len(res.NextTokens) != 3 {
				t.Fatalf("seed %d decode:M=3 NextTokens count=%d, want 3", seed, len(res.NextTokens))
			}
			if !res.FinalKV[2][0].Positions[3].Populated {
				t.Fatalf("seed %d decode:M=3 did not populate slot 2 pos 3 KV", seed)
			}
		}

		// Nested layer_slice inside another chain's slice must return ErrUnsupported
		// (including all saturated forms of ls(0,2, seq(ls(0,2,d), d)) and nested
		// layer_slice inside par branches).
		nb := stepplan.NewBuilder()
		nestedRoot := nb.LayerSlice(0, 2, nb.Seq(nb.LayerSlice(0, 2, nb.Decode(2, 2)), nb.Decode(2, 2)))
		if _, _, _, _, err := stepplan.SaturateAndExtract(
			context.Background(),
			nb.G,
			nestedRoot,
			stepplan.DefaultSaturationSchedule(rules, 4),
			egraph.SaturationOptions{MaxIterations: 4, MaxNodes: 4000},
			cm,
		); err != nil {
			t.Fatalf("nested layer_slice SaturateAndExtract failed: %v", err)
		}
		nestedCandidates := enumerateClassExprs(nb.G, nestedRoot, map[egraph.Id]bool{}, 6)
		if len(nestedCandidates) < 2 {
			t.Fatalf("nested layer_slice saturated root class has %d candidates, want >= 2", len(nestedCandidates))
		}
		nestedCandidates = append(nestedCandidates,
			&egraph.Expr{
				Op: "layer_slice:lo=0:hi=2",
				Children: []*egraph.Expr{{
					Op: "par",
					Children: []*egraph.Expr{
						{Op: "part:sms=14"},
						{Op: "layer_slice:lo=0:hi=2", Children: []*egraph.Expr{{Op: "decode:M=2:ctx=2"}}},
						{Op: "part:sms=42"},
						{Op: "prefill:req=2:start=0:len=2"},
					},
				}},
			},
			&egraph.Expr{
				Op: "layer_slice:lo=0:hi=2",
				Children: []*egraph.Expr{{
					Op: "par",
					Children: []*egraph.Expr{
						{Op: "part:sms=14"},
						{Op: "decode:M=2:ctx=2"},
						{Op: "part:sms=42"},
						{Op: "layer_slice:lo=0:hi=2", Children: []*egraph.Expr{{Op: "prefill:req=2:start=0:len=2"}}},
					},
				}},
			},
		)
		mNested := stepplan.NewToyModel(1)
		stNested := stepplan.NewToyState(1, mNested)
		for cIdx, cand := range nestedCandidates {
			if _, err := stepplan.Interpret(cand, mNested, stNested); !errors.Is(err, stepplan.ErrUnsupported) {
				t.Fatalf("nested layer_slice candidate[%d] (%s) Interpret err = %v, want wrapping ErrUnsupported", cIdx, cand, err)
			}
		}

		// A par branch revisiting a (slot, pos) touched earlier in the same slice
		// must preserve the visit count across ToyState.clone() and match the
		// unsliced execution.
		parRevisitBody := &egraph.Expr{
			Op: "seq",
			Children: []*egraph.Expr{
				{Op: "decode_slot:req=0:ctx=2"},
				{
					Op: "par",
					Children: []*egraph.Expr{
						{Op: "part:sms=14"},
						{Op: "decode_slot:req=0:ctx=2"},
						{Op: "part:sms=42"},
						{Op: "prefill:req=2:start=0:len=2"},
					},
				},
			},
		}
		parRevisitSplit := &egraph.Expr{
			Op: "layer_slice:lo=1:hi=2",
			Children: []*egraph.Expr{{
				Op:       "layer_slice:lo=0:hi=1",
				Children: []*egraph.Expr{parRevisitBody},
			}},
		}
		for _, seed := range []int64{1, 7, 19, 42} {
			m := stepplan.NewToyModel(seed)
			st := stepplan.NewToyState(seed, m)
			flatRes, err := stepplan.Interpret(parRevisitBody, m, st)
			if err != nil {
				t.Fatalf("seed %d Interpret(parRevisitBody) failed: %v", seed, err)
			}
			slicedRes, err := stepplan.Interpret(parRevisitSplit, m, st)
			if err != nil {
				t.Fatalf("seed %d Interpret(parRevisitSplit) failed: %v", seed, err)
			}
			if err := stepplan.EquivalentExec(flatRes, slicedRes); err != nil {
				t.Fatalf("seed %d parRevisitSplit EquivalentExec failed: %v", seed, err)
			}
		}
	})

	// 3. Verify CollectiveRules (nvl72.AlgebraicCollectiveRules) across 64 seeded
	// random distributed matrix instances.
	collRules := stepplan.CollectiveRules()
	if len(collRules) == 0 {
		t.Fatal("CollectiveRules returned empty slice")
	}
	for _, rw := range collRules {
		lhs := nvl72.PatternExpr(rw.LHS)
		rhs := nvl72.PatternExpr(rw.RHS)
		for seed := int64(1); seed <= 64; seed++ {
			rng := rand.New(rand.NewSource(seed))
			cfg := nvl72.DistEvalConfig{Ranks: 4, Eps: 1e-5, TileM: 2, TileN: 2}
			env := randomDistEnv(rng, cfg.Ranks, 4, 4)
			gotL, err := nvl72.EvalDistExpr(lhs, cfg, env)
			if err != nil {
				t.Fatalf("collective rule %s seed %d EvalDistExpr(LHS) failed: %v", rw.Name, seed, err)
			}
			gotR, err := nvl72.EvalDistExpr(rhs, cfg, env)
			if err != nil {
				t.Fatalf("collective rule %s seed %d EvalDistExpr(RHS) failed: %v", rw.Name, seed, err)
			}
			for r := range gotL {
				for idx := range gotL[r].Data {
					diff := math.Abs(float64(gotL[r].Data[idx] - gotR[r].Data[idx]))
					if diff > 1e-3 {
						t.Fatalf("collective rule %s seed %d rank %d idx %d mismatch: %g vs %g",
							rw.Name, seed, r, idx, gotL[r].Data[idx], gotR[r].Data[idx])
					}
				}
			}
		}
	}

	// Planted Mutant (a): chunk split that drops one KV append
	// (prefill(req=2,start=0,len=4) rewritten to seq(prefill(req=2,start=0,len=2), prefill(req=2,start=2,len=1))).
	t.Run("PlantedMutantA_ChunkSplitDropsKVAppend", func(t *testing.T) {
		lhs := &egraph.Expr{Op: "prefill:req=2:start=0:len=4"}
		mutantRHS := &egraph.Expr{
			Op: "seq",
			Children: []*egraph.Expr{
				{Op: "prefill:req=2:start=0:len=2"},
				{Op: "prefill:req=2:start=2:len=1"}, // drops final KV append at pos 3
			},
		}
		m := stepplan.NewToyModel(11)
		st := stepplan.NewToyState(11, m)
		resL, err := stepplan.Interpret(lhs, m, st)
		if err != nil {
			t.Fatal(err)
		}
		resR, err := stepplan.Interpret(mutantRHS, m, st)
		if err != nil {
			t.Fatal(err)
		}
		if err := stepplan.EquivalentExec(resL, resR); err == nil {
			t.Fatal("EquivalentExec succeeded on Mutant (a) chunk split that dropped one KV append")
		}
		// Also verify middle-position drop where second chunk reads unpopulated KV pos 1.
		gapRHS := &egraph.Expr{
			Op: "seq",
			Children: []*egraph.Expr{
				{Op: "prefill:req=2:start=0:len=1"}, // drops pos 1 KV append
				{Op: "prefill:req=2:start=2:len=2"},
			},
		}
		if _, err := stepplan.Interpret(gapRHS, m, st); err == nil {
			t.Fatal("Interpret succeeded on Mutant (a) chunk split with unpopulated KV gap at pos 1")
		}
	})

	// Planted Mutant (b): spatial partition that drops one decode row
	// (seq(decode(M=2), prefill) rewritten to par(part(14), decode(M=1), part(42), prefill)).
	t.Run("PlantedMutantB_PartitionDropsDecodeRow", func(t *testing.T) {
		lhs := &egraph.Expr{
			Op: "seq",
			Children: []*egraph.Expr{
				{Op: "decode:M=2:ctx=2"},
				{Op: "prefill:req=2:start=0:len=2"},
			},
		}
		mutantRHS := &egraph.Expr{
			Op: "par",
			Children: []*egraph.Expr{
				{Op: "part:sms=14"},
				{Op: "decode:M=1:ctx=2"}, // drops decode row 1
				{Op: "part:sms=42"},
				{Op: "prefill:req=2:start=0:len=2"},
			},
		}
		m := stepplan.NewToyModel(13)
		st := stepplan.NewToyState(13, m)
		resL, err := stepplan.Interpret(lhs, m, st)
		if err != nil {
			t.Fatal(err)
		}
		resR, err := stepplan.Interpret(mutantRHS, m, st)
		if err != nil {
			t.Fatal(err)
		}
		if err := stepplan.EquivalentExec(resL, resR); err == nil {
			t.Fatal("EquivalentExec succeeded on Mutant (b) partition that dropped one decode row")
		}
	})

	// Planted Mutant (c): corrupting kvxfer byte count so 1 fewer KV position/block is transferred.
	t.Run("PlantedMutantC_CorruptKVXferBytes", func(t *testing.T) {
		// 2 positions need 2*64 = 128 bytes; corrupting to 64 bytes copies only 1 position,
		// so decode_slot at ctx=2 on decode1 misses position 1.
		mutantExpr := &egraph.Expr{
			Op: "seq",
			Children: []*egraph.Expr{
				{
					Op: "kvxfer:src=prefill0:dst=decode1:req=3:start=0:len=2:bytes=64",
					Children: []*egraph.Expr{
						{
							Op:       "place:group=prefill0:tp=1:ep=1:dp=1",
							Children: []*egraph.Expr{{Op: "prefill:req=3:start=0:len=2"}},
						},
					},
				},
				{
					Op:       "place:group=decode1:tp=1:ep=1:dp=1",
					Children: []*egraph.Expr{{Op: "decode_slot:req=3:ctx=2"}},
				},
			},
		}
		m := stepplan.NewToyModel(19)
		st := stepplan.NewToyState(19, m)
		if _, err := stepplan.Interpret(mutantExpr, m, st); err == nil {
			t.Fatal("Interpret succeeded on Mutant (c) with corrupted kvxfer byte count")
		}
	})

	// Planted Mutant (d): sharding rewrite that omits its AllReduce from an unfused TP=2 shard.
	t.Run("PlantedMutantD_DropTPAllReduce", func(t *testing.T) {
		mutantRule := egraph.MustRewrite("mutant-drop-tp-allreduce",
			"(layer_block ?w)",
			"(shard:axis=tp:ways=2:fusion=none ?w)")
		if err := stepplan.CheckShardingRewrite(mutantRule); !errors.Is(err, egraph.ErrCollectiveMismatch) {
			t.Fatalf("CheckShardingRewrite(mutantD) = %v, want wrapping ErrCollectiveMismatch", err)
		}
		m := stepplan.NewToyModel(7)
		st := stepplan.NewToyState(7, m)
		resL, err := stepplan.Interpret(nvl72.PatternExpr(mutantRule.LHS), m, st)
		if err != nil {
			t.Fatal(err)
		}
		resR, err := stepplan.Interpret(nvl72.PatternExpr(mutantRule.RHS), m, st)
		if err != nil {
			t.Fatal(err)
		}
		if err := stepplan.EquivalentExec(resL, resR); err == nil {
			t.Fatal("EquivalentExec succeeded on Mutant (d) that dropped TP=2 AllReduce")
		}
	})

	// Additional Mutant (e): swapping causal prefill chunk order ([2,4) before [0,2)).
	t.Run("PlantedMutantE_SwapCausalPrefillOrder", func(t *testing.T) {
		mutantRHS := &egraph.Expr{
			Op: "seq",
			Children: []*egraph.Expr{
				{Op: "prefill:req=2:start=2:len=2"},
				{Op: "prefill:req=2:start=0:len=2"},
			},
		}
		m := stepplan.NewToyModel(11)
		st := stepplan.NewToyState(11, m)
		if _, err := stepplan.Interpret(mutantRHS, m, st); err == nil {
			t.Fatal("Interpret succeeded on Mutant (e) with swapped non-causal prefill chunk order")
		}
	})

	// Additional Mutant (f): invalid partition part(0) or part(-4) where k <= 0.
	t.Run("PlantedMutantF_InvalidPartitionSMs", func(t *testing.T) {
		m := stepplan.NewToyModel(11)
		st := stepplan.NewToyState(11, m)
		for _, badOp := range []string{"part:sms=0", "part:sms=-4"} {
			badExpr := &egraph.Expr{
				Op: "par",
				Children: []*egraph.Expr{
					{Op: badOp},
					{Op: "decode:M=2:ctx=2"},
					{Op: "part:sms=56"},
					{Op: "prefill:req=2:start=0:len=2"},
				},
			}
			if _, err := stepplan.Interpret(badExpr, m, st); !errors.Is(err, stepplan.ErrUnsupported) {
				t.Fatalf("Interpret(%q) = %v, want wrapping ErrUnsupported", badOp, err)
			}
			badRule := egraph.MustRewrite("mutant-bad-part", "(seq ?d ?p)", fmt.Sprintf("(par %s ?d part:sms=56 ?p)", badOp))
			if err := stepplan.CheckShardingRewrite(badRule); !errors.Is(err, stepplan.ErrUnsupported) {
				t.Fatalf("CheckShardingRewrite(badRule %q) = %v, want wrapping ErrUnsupported", badOp, err)
			}
		}
	})
}

func randomDistEnv(rng *rand.Rand, ranks, rows, cols int) map[string][]nvl72.DistMatrix {
	mk := func(r, c int) []nvl72.DistMatrix {
		out := make([]nvl72.DistMatrix, ranks)
		for rk := range out {
			data := make([]float32, r*c)
			for i := range data {
				data[i] = float32(rng.Intn(7)-3) * 0.25
			}
			out[rk] = nvl72.DistMatrix{Rows: r, Cols: c, Data: data}
		}
		return out
	}
	return map[string][]nvl72.DistMatrix{
		"x": mk(rows, cols),
		"w": mk(cols, cols),
		"r": mk(rows, cols),
		"p": mk(rows, cols),
		"g": mk(1, cols),
	}
}

func TestSaturationBudget(t *testing.T) {
	b := stepplan.NewBuilder()
	// Construct a 64-bucket x 4-schedule x 3-placement step-plan graph with a
	// 16-layer segmented spine.
	placements := []struct {
		group      string
		tp, ep, dp int
	}{
		{"gpu0", 1, 1, 1},
		{"rack2xl4", 1, 1, 2},
		{"tp2", 2, 1, 1},
	}
	var bucketRoots []egraph.Id
	for bIdx := 0; bIdx < 64; bIdx++ {
		mRows := (bIdx % 16) + 1
		pRows := ((bIdx / 16) + 1) * 2
		dec := b.Decode(mRows, mRows)
		pref := b.Prefill(2, 0, pRows)

		// 4 schedule layouts in the same e-class: mixed, seq(d,p), seq(p,d), par.
		sMixed := b.Mixed(dec, pref)
		sSeqDP := b.Seq(dec, pref)
		sSeqPD := b.Seq(pref, dec)
		sPar := b.Par(b.Part(14), dec, b.Part(42), pref)
		b.G.Union(sMixed, sSeqDP)
		b.G.Union(sMixed, sSeqPD)
		b.G.Union(sMixed, sPar)

		// 3 placement options unified into the bucket class.
		var placed egraph.Id
		for pIdx, pl := range placements {
			pid := b.Place(pl.group, pl.tp, pl.ep, pl.dp, sMixed)
			if pIdx == 0 {
				placed = pid
			} else {
				b.G.Union(placed, pid)
			}
		}
		bucketRoots = append(bucketRoots, b.StepWithWork(mRows, pRows, 64, placed))
	}
	// Shared 16-layer residual spine over the 64-bucket x 4-schedule x 3-placement dispatch,
	// exercising segmented extraction boundary cuts and segment reuse across identical layers.
	cur := b.G.Add(egraph.ENode{Op: "plan_buckets", Children: bucketRoots})
	for l := 0; l < 16; l++ {
		lb := b.LayerBlock(cur)
		cur = b.G.Add(egraph.ENode{Op: "residual_add", Children: []egraph.Id{cur, lb}})
	}
	root := cur

	rules := stepplan.Rules(stepplan.DefaultRuleOptions())
	sched := stepplan.DefaultSaturationSchedule(rules, 2)
	cm := stepplan.DefaultLocalCostModel(stepplan.DefaultLlama1BModelDims())

	start := time.Now()
	expr, cost, satRes, extStats, err := stepplan.SaturateAndExtract(
		context.Background(),
		b.G,
		root,
		sched,
		egraph.SaturationOptions{
			MaxIterations: 4,
			MaxNodes:      50_000,
			MaxTuples:     100_000,
			MaxMatchWork:  5_000_000,
		},
		cm,
	)
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("SaturateAndExtract failed: %v", err)
	}
	if expr == nil || cost <= 0 {
		t.Fatalf("SaturateAndExtract returned expr=%v cost=%g", expr, cost)
	}
	if satRes.Nodes > 20_000 || satRes.Iterations > 2 {
		t.Fatalf("SaturateAndExtract structural budget exceeded: nodes=%d (want <=20000) iterations=%d (want <=2)",
			satRes.Nodes, satRes.Iterations)
	}
	if extStats.Segments < 1 || extStats.Distinct >= extStats.Segments {
		t.Fatalf("ExtractSegmented stats = %+v, want Segments>=1 and Distinct<Segments", extStats)
	}
	t.Logf("64x4x3 saturation: nodes=%d iterations=%d segments=%d distinct=%d elapsed=%v",
		satRes.Nodes, satRes.Iterations, extStats.Segments, extStats.Distinct, elapsed)

	// Mandatory negative control: halving MaxNodes below the graph's node count
	// must fail loudly with BudgetError wrapping ErrSaturationBudgetExceeded and
	// reason SaturationNodeLimit.
	_, currentNodes := b.G.Size()
	tightMaxNodes := max(1, currentNodes/2)
	_, _, _, _, err = stepplan.SaturateAndExtract(
		context.Background(),
		b.G,
		root,
		sched,
		egraph.SaturationOptions{
			MaxIterations: 6,
			MaxNodes:      tightMaxNodes,
		},
		cm,
	)
	if !errors.Is(err, stepplan.ErrSaturationBudgetExceeded) {
		t.Fatalf("halved MaxNodes (%d) error = %v, want wrapping ErrSaturationBudgetExceeded", tightMaxNodes, err)
	}
	var budgetErr *stepplan.BudgetError
	if !errors.As(err, &budgetErr) {
		t.Fatalf("error %T is not *stepplan.BudgetError", err)
	}
	if budgetErr.Reason() != egraph.SaturationNodeLimit {
		t.Fatalf("budgetErr.Reason() = %v, want %v", budgetErr.Reason(), egraph.SaturationNodeLimit)
	}
}

func TestDeterminismAndPlanHash(t *testing.T) {
	var firstHash [32]byte
	var firstFP string

	for run := 0; run < 100; run++ {
		plan, err := buildInventoryPlan("C08", stepplan.DefaultLlama1BModelDims())
		if err != nil {
			t.Fatalf("run %d buildInventoryPlan: %v", run, err)
		}
		fp := plan.Buckets[0].Expr.Fingerprint()
		if run == 0 {
			firstHash = plan.PlanHash
			firstFP = fp
		} else {
			if plan.PlanHash != firstHash {
				t.Fatalf("run %d PlanHash = %x, want %x", run, plan.PlanHash, firstHash)
			}
			if fp != firstFP {
				t.Fatalf("run %d Expr.Fingerprint = %q, want %q", run, fp, firstFP)
			}
		}
	}

	// Verify PlanHash sensitivity to every structural field on Plan.
	base, err := buildInventoryPlan("C01", stepplan.DefaultLlama1BModelDims())
	if err != nil {
		t.Fatal(err)
	}
	baseHash := base.ComputeHash()

	mutations := []struct {
		name   string
		mutate func(p *stepplan.Plan)
	}{
		{"Name", func(p *stepplan.Plan) { p.Name = "changed-name" }},
		{"ConfigID", func(p *stepplan.Plan) { p.ConfigID = "C99" }},
		{"Model.Layers", func(p *stepplan.Plan) { p.Model.Layers++ }},
		{"Model.DType", func(p *stepplan.Plan) { p.Model.DType = "fp8" }},
		{"Schedule.Kind", func(p *stepplan.Plan) { p.Schedule.Kind = stepplan.ScheduleSeqDecodePrefill }},
		{"Schedule.PrefillChunk", func(p *stepplan.Plan) { p.Schedule.PrefillChunk = 256 }},
		{"Schedule.IdlePrefillRows", func(p *stepplan.Plan) { p.Schedule.IdlePrefillRows = 4096 }},
		{"Schedule.LayerSlice", func(p *stepplan.Plan) { p.Schedule.LayerSlice = 4 }},
		{"Schedule.CUDAGraph", func(p *stepplan.Plan) { p.Schedule.CUDAGraph = !p.Schedule.CUDAGraph }},
		{"Partition.TotalSMs", func(p *stepplan.Plan) { p.Partition.TotalSMs = 108 }},
		{"Partition.DecodeSMs", func(p *stepplan.Plan) { p.Partition.DecodeSMs = 28 }},
		{"Partition.PrefillSMs", func(p *stepplan.Plan) { p.Partition.PrefillSMs = 28 }},
		{"Partition.GreenContext", func(p *stepplan.Plan) { p.Partition.GreenContext = !p.Partition.GreenContext }},
		{"Placement.Group", func(p *stepplan.Plan) { p.Placement.Group = "other-gpu" }},
		{"Placement.TP", func(p *stepplan.Plan) { p.Placement.TP = 2; p.Placement.Ranks = 2 }},
		{"Placement.EP", func(p *stepplan.Plan) { p.Placement.EP = 2; p.Placement.Ranks = 2 }},
		{"Placement.DP", func(p *stepplan.Plan) { p.Placement.DP = 2; p.Placement.Ranks = 2 }},
		{"Placement.Fusion", func(p *stepplan.Plan) { p.Placement.Fusion = tensorparallel.FuseReduceAdd }},
		{"Placement.Disaggregated", func(p *stepplan.Plan) { p.Placement.Disaggregated = true }},
		{"Theta.StepBudgetNSRef", func(p *stepplan.Plan) { p.Theta.StepBudgetNSRef = "theta.budget" }},
		{"Theta.PDRoleThresholdRef", func(p *stepplan.Plan) { p.Theta.PDRoleThresholdRef = "theta.pd" }},
		{"WarmSet.SliceLen", func(p *stepplan.Plan) { p.WarmSet = p.WarmSet[:1] }},
		{"WarmSet.ElementInPlace", func(p *stepplan.Plan) { p.WarmSet[0].PaddedRows = 999 }},
		{"BucketKey.PaddedRows", func(p *stepplan.Plan) { p.Buckets[0].Key.PaddedRows = 999 }},
		{"Substep.SMs", func(p *stepplan.Plan) { p.Buckets[0].Substeps[0].SMs = 12 }},
		{"Kernel.Name", func(p *stepplan.Plan) { p.Buckets[0].Kernels[0].Kernel = "MutatedKernel" }},
		{"Kernel.Block", func(p *stepplan.Plan) { p.Buckets[0].Kernels[0].Block = [3]uint32{512, 1, 1} }},
	}

	for _, tc := range mutations {
		clone, err := buildInventoryPlan("C01", stepplan.DefaultLlama1BModelDims())
		if err != nil {
			t.Fatal(err)
		}
		tc.mutate(clone)
		if got := clone.ComputeHash(); got == baseHash {
			t.Errorf("mutation %s did not change Plan.ComputeHash()", tc.name)
		}
	}
}

func TestLowerStepAndWireDescriptor(t *testing.T) {
	// 1. DP=2 token partitioning (C09), DeadlineNS computation, and binary wire round-trip.
	c09, err := buildInventoryPlan("C09", stepplan.DefaultLlama1BModelDims())
	if err != nil {
		t.Fatal(err)
	}
	descs, _, err := stepplan.LowerStep(c09, stepplan.StepInput{
		Epoch:        5,
		StepID:       99,
		NowNS:        10_000_000,
		DecodeRows:   6,
		PromptRows:   0,
		PaddedRows:   8,
		OutputRows:   6,
		SingleRows:   6,
		DPRankTokens: []int{4, 2},
		Theta:        stepplan.ThetaValues{StepBudgetNS: 2_500_000},
		Correlate:    true,
		Trace:        true,
	})
	if err != nil {
		t.Fatalf("LowerStep(C09) failed: %v", err)
	}
	if len(descs) != 1 {
		t.Fatalf("len(descs) = %d, want 1", len(descs))
	}
	if descs[0].DeadlineNs != 12_500_000 {
		t.Fatalf("C09 DeadlineNs = %d, want 12500000", descs[0].DeadlineNs)
	}
	d := &descs[0].Descriptor
	if !d.Active(0) || !d.Active(1) || d.Active(2) {
		t.Fatalf("C09 active ranks = (%t,%t,%t), want (true,true,false)", d.Active(0), d.Active(1), d.Active(2))
	}
	if d.RankTokens[0] != 4 || d.RankTokens[1] != 2 {
		t.Fatalf("C09 RankTokens = [%d, %d], want [4, 2]", d.RankTokens[0], d.RankTokens[1])
	}
	var buf bytes.Buffer
	if err := stepdesc.Encode(&buf, d); err != nil {
		t.Fatalf("stepdesc.Encode(C09) failed: %v", err)
	}
	decoded, err := stepdesc.Decode(&buf)
	if err != nil {
		t.Fatalf("stepdesc.Decode(C09) failed: %v", err)
	}
	if decoded.Epoch != 5 || decoded.StepID != 99 || decoded.DeadlineNs != 12_500_000 || len(decoded.Rows) != 6 || decoded.RankTokens[0] != 4 || decoded.RankTokens[1] != 2 {
		t.Fatalf("decoded C09 descriptor mismatch: %+v", decoded)
	}

	// 2. Odd row count default DP=2 split (3 rows -> [2, 1], remainder assigned to earlier ranks)
	// and validation error when caller-supplied DPRankTokens does not sum to len(Rows).
	descsOdd, _, err := stepplan.LowerStep(c09, stepplan.StepInput{
		Epoch:      5,
		StepID:     100,
		DecodeRows: 3,
		PromptRows: 0,
		PaddedRows: 4,
		OutputRows: 3,
		SingleRows: 3,
	})
	if err != nil {
		t.Fatalf("LowerStep(C09 odd rows) failed: %v", err)
	}
	if descsOdd[0].RankTokens[0] != 2 || descsOdd[0].RankTokens[1] != 1 {
		t.Fatalf("C09 odd rows RankTokens = [%d %d], want [2 1]",
			descsOdd[0].RankTokens[0], descsOdd[0].RankTokens[1])
	}
	if _, _, err := stepplan.LowerStep(c09, stepplan.StepInput{
		Epoch:        5,
		StepID:       101,
		DecodeRows:   6,
		PaddedRows:   8,
		OutputRows:   6,
		SingleRows:   6,
		DPRankTokens: []int{2, 2}, // sum 4 != 6
	}); !errors.Is(err, stepplan.ErrUnsupported) {
		t.Fatalf("LowerStep(C09 mismatched DPRankTokens) err = %v, want wrapping ErrUnsupported", err)
	}

	// 3. The wire graph key is the stepdesc geometry of the descriptor's own
	// rows: whole-device (SMs 0) for an unpartitioned plan, and carrying the
	// partition's SMs for a spatial split, so 14 and 28 decode SMs differ.
	if got, want := stepdesc.GeometryOf(d.GraphKey), stepdesc.Layout(d.Rows, len(d.Outputs), 16); got != want {
		t.Fatalf("C09 graph key geometry = %+v, want %+v", got, want)
	}
	parKey := func(decodeSMs int) uint64 {
		t.Helper()
		key := stepplan.BucketKey{DecodeRows: 4, PromptRows: 64, PaddedRows: 68, OutputRows: 5, SingleRows: 4, Tiles: true}
		plan, err := stepplan.LowerPlan(stepplan.PlanConfig{
			Name:      "par-split",
			ConfigID:  "C08",
			Model:     stepplan.DefaultLlama1BModelDims(),
			Schedule:  stepplan.ScheduleSpec{Kind: stepplan.ScheduleParSplit, PrefillChunk: 512, CUDAGraph: true},
			Partition: stepplan.PartitionSpec{TotalSMs: 56, DecodeSMs: decodeSMs, PrefillSMs: 56 - decodeSMs, GreenContext: true},
			Placement: stepplan.PlacementSpec{Group: "gpu0", Ranks: 1, TP: 1, EP: 1, DP: 1},
			Buckets:   []stepplan.BucketKey{key},
		})
		if err != nil {
			t.Fatal(err)
		}
		descs, _, err := stepplan.LowerStep(plan, stepplan.StepInput{
			DecodeRows: 4, PromptRows: 64, PaddedRows: 68, OutputRows: 5, SingleRows: 4, Tiles: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		g := stepdesc.GeometryOf(descs[0].GraphKey)
		if g.SMs != decodeSMs || g.SMs != descs[0].Partition.SMs {
			t.Fatalf("par split decode key SMs = %d, want %d (partition %d)", g.SMs, decodeSMs, descs[0].Partition.SMs)
		}
		return descs[0].GraphKey
	}
	if k14, k28 := parKey(14), parKey(28); k14 == k28 {
		t.Fatalf("par split decode graph key %#x did not change when its SMs changed from 14 to 28", k14)
	}

	// 4. Dynamic PD role switching (C11) via ThetaValues.PendingPrompts.
	c11, err := buildInventoryPlan("C11", stepplan.DefaultLlama1BModelDims())
	if err != nil {
		t.Fatal(err)
	}
	descsLow, _, err := stepplan.LowerStep(c11, stepplan.StepInput{
		Epoch:      1,
		StepID:     1,
		DecodeRows: 1,
		PromptRows: 64,
		PaddedRows: 68,
		OutputRows: 2,
		SingleRows: 1,
		Tiles:      true,
		Theta:      stepplan.ThetaValues{PendingPrompts: 1, PDRoleThreshold: 4},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(descsLow) != 1 {
		t.Fatalf("C11 below threshold substeps = %d, want 1 (colocated mixed)", len(descsLow))
	}
	descsHigh, _, err := stepplan.LowerStep(c11, stepplan.StepInput{
		Epoch:      1,
		StepID:     2,
		DecodeRows: 1,
		PromptRows: 64,
		PaddedRows: 68,
		OutputRows: 2,
		SingleRows: 1,
		Tiles:      true,
		Theta:      stepplan.ThetaValues{PendingPrompts: 6, PDRoleThreshold: 4},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(descsHigh) != 3 || len(descsHigh[1].KVTransfers) != 1 {
		t.Fatalf("C11 above threshold substeps = %d (kvxfers=%d), want 3 (prefill, kvxfer, decode)",
			len(descsHigh), len(descsHigh[1].KVTransfers))
	}

	// 5. LayerSlice lowers into [0,8) and [8,16) substeps for seq and par schedules as well as mixed,
	// preserving substep kind order and per-kind concatenated kernel sequences.
	for _, kind := range []stepplan.ScheduleKind{stepplan.ScheduleSeqDecodePrefill, stepplan.ScheduleSeqPrefillDecode, stepplan.ScheduleParSplit} {
		bucket := stepplan.BucketKey{DecodeRows: 2, PromptRows: 4, PaddedRows: 8, OutputRows: 3, SingleRows: 2, Tiles: true}
		unsliced, err := stepplan.LowerPlan(stepplan.PlanConfig{
			Name:      "unsliced-" + string(kind),
			ConfigID:  string(kind),
			Model:     stepplan.DefaultLlama1BModelDims(),
			Schedule:  stepplan.ScheduleSpec{Kind: kind, LayerSlice: 0},
			Partition: stepplan.PartitionSpec{TotalSMs: 56, DecodeSMs: 14, PrefillSMs: 42, GreenContext: true},
			Placement: stepplan.PlacementSpec{Group: "gpu0", Ranks: 1, TP: 1, EP: 1, DP: 1},
			Buckets:   []stepplan.BucketKey{bucket},
		})
		if err != nil {
			t.Fatalf("LowerPlan(%s, LayerSlice=0) failed: %v", kind, err)
		}
		sp, err := stepplan.LowerPlan(stepplan.PlanConfig{
			Name:      "slice-" + string(kind),
			ConfigID:  string(kind),
			Model:     stepplan.DefaultLlama1BModelDims(),
			Schedule:  stepplan.ScheduleSpec{Kind: kind, LayerSlice: 8},
			Partition: stepplan.PartitionSpec{TotalSMs: 56, DecodeSMs: 14, PrefillSMs: 42, GreenContext: true},
			Placement: stepplan.PlacementSpec{Group: "gpu0", Ranks: 1, TP: 1, EP: 1, DP: 1},
			Buckets:   []stepplan.BucketKey{bucket},
		})
		if err != nil {
			t.Fatalf("LowerPlan(%s, LayerSlice=8) failed: %v", kind, err)
		}
		subs := sp.Buckets[0].Substeps
		if len(subs) != 4 {
			t.Fatalf("LowerPlan(%s, LayerSlice=8) substeps = %d, want 4", kind, len(subs))
		}
		if subs[0].LayerLo != 0 || subs[0].LayerHi != 8 || subs[1].LayerLo != 0 || subs[1].LayerHi != 8 ||
			subs[2].LayerLo != 8 || subs[2].LayerHi != 16 || subs[3].LayerLo != 8 || subs[3].LayerHi != 16 {
			t.Fatalf("LowerPlan(%s, LayerSlice=8) substep layer ranges = [%d,%d), [%d,%d), [%d,%d), [%d,%d), want [0,8), [0,8), [8,16), [8,16)",
				kind, subs[0].LayerLo, subs[0].LayerHi, subs[1].LayerLo, subs[1].LayerHi, subs[2].LayerLo, subs[2].LayerHi, subs[3].LayerLo, subs[3].LayerHi)
		}
		wantKinds := [4]string{"decode", "prefill", "decode", "prefill"}
		if kind == stepplan.ScheduleSeqPrefillDecode {
			wantKinds = [4]string{"prefill", "decode", "prefill", "decode"}
		}
		gotKinds := [4]string{subs[0].Kind, subs[1].Kind, subs[2].Kind, subs[3].Kind}
		if gotKinds != wantKinds {
			t.Fatalf("LowerPlan(%s, LayerSlice=8) substep kinds = %v, want %v", kind, gotKinds, wantKinds)
		}
		wantByKind := make(map[string][]stepplan.LaunchOp)
		for _, us := range unsliced.Buckets[0].Substeps {
			wantByKind[us.Kind] = append(wantByKind[us.Kind], us.Kernels...)
		}
		gotByKind := make(map[string][]stepplan.LaunchOp)
		for _, ss := range subs {
			gotByKind[ss.Kind] = append(gotByKind[ss.Kind], ss.Kernels...)
		}
		for _, k := range []string{"decode", "prefill"} {
			if diffs := stepplan.DiffLaunchOps(gotByKind[k], wantByKind[k]); len(diffs) > 0 {
				t.Fatalf("LowerPlan(%s, LayerSlice=8) joined %s kernels mismatch unsliced plan: %+v", kind, k, diffs[0])
			}
		}
	}
}

func TestGoodputScorerAndSelection(t *testing.T) {
	cell := stepplan.SLOCell{
		CellID:                 "c16-p512-d128",
		Concurrency:            16,
		PromptLen:              512,
		DecodeLen:              128,
		TTFTMaxMS:              150.0,
		ITLP99MaxMS:            11.0,
		OursGoodputTokPerSec:   1850.0,
		SGLangGoodputTokPerSec: 2100.0,
	}
	if got := cell.BarTokPerSec(); got != 2100.0 {
		t.Fatalf("cell.BarTokPerSec() = %g, want 2100.0", got)
	}

	c01, err := buildInventoryPlan("C01", stepplan.DefaultLlama1BModelDims())
	if err != nil {
		t.Fatal(err)
	}
	c03, err := buildInventoryPlan("C03", stepplan.DefaultLlama1BModelDims())
	if err != nil {
		t.Fatal(err)
	}
	c08, err := buildInventoryPlan("C08", stepplan.DefaultLlama1BModelDims())
	if err != nil {
		t.Fatal(err)
	}
	c10, err := buildInventoryPlan("C10", stepplan.DefaultLlama1BModelDims())
	if err != nil {
		t.Fatal(err)
	}

	candidates := []*stepplan.Plan{c01, c03, c08, c10}
	best, score, err := stepplan.SelectBestPlan(candidates, cell, nil)
	if err != nil {
		t.Fatalf("SelectBestPlan failed: %v", err)
	}
	if !score.MeetsSLO {
		t.Fatalf("SelectBestPlan selected SLO-violating plan %s: %+v", best.ConfigID, score)
	}
	if best.ConfigID == "C01" {
		t.Fatalf("SelectBestPlan picked unpartitioned C01 under tight 11ms ITL p99 SLO; got %+v", score)
	}

	// Verify that SelectBestPlan chose the maximum EstGoodputTokPerSec among all SLO-meeting candidates.
	var maxSLO2Goodput float64
	var maxSLO2Config string
	scorer := stepplan.GoodputScorer{}
	for _, cand := range candidates {
		sc, err := scorer.Score(cand, cell)
		if err != nil {
			t.Fatal(err)
		}
		if sc.MeetsSLO && sc.EstGoodputTokPerSec > maxSLO2Goodput {
			maxSLO2Goodput = sc.EstGoodputTokPerSec
			maxSLO2Config = cand.ConfigID
		}
	}
	if best.ConfigID != maxSLO2Config || score.EstGoodputTokPerSec != maxSLO2Goodput {
		t.Fatalf("SelectBestPlan picked (%s, %g tok/s), want maximum SLO-meeting (%s, %g tok/s)",
			best.ConfigID, score.EstGoodputTokPerSec, maxSLO2Config, maxSLO2Goodput)
	}
}

// TestLowerStepSubsteps checks the fields StepDescriptor adds to the wire
// descriptor, and that each substep carries its own rows unchanged.
func TestLowerStepSubsteps(t *testing.T) {
	bucket := stepplan.BucketKey{DecodeRows: 2, PromptRows: 4, PaddedRows: 8, OutputRows: 3, SingleRows: 2, Tiles: true}
	plan, err := stepplan.LowerPlan(stepplan.PlanConfig{
		Name:      "substeps",
		ConfigID:  "substeps",
		Model:     stepplan.DefaultLlama1BModelDims(),
		Schedule:  stepplan.ScheduleSpec{Kind: stepplan.ScheduleSeqDecodePrefill, LayerSlice: 8},
		Placement: stepplan.PlacementSpec{Group: "gpu0", Ranks: 1, TP: 1, EP: 1, DP: 1},
		Buckets:   []stepplan.BucketKey{bucket},
	})
	if err != nil {
		t.Fatal(err)
	}
	decode := []stepplan.RowDescriptor{
		{Row: stepdesc.Row{Token: 11, Pos: 30, Slot: 0, Seq: 7}, EmitOutput: true},
		{Row: stepdesc.Row{Token: 12, Pos: 5, Slot: 1, Seq: 8}, EmitOutput: true},
	}
	var prompt []stepplan.RowDescriptor
	for i := range 4 {
		prompt = append(prompt, stepplan.RowDescriptor{Row: stepdesc.Row{Token: int32(20 + i), Pos: int32(i), Slot: 2, Seq: 9}, IsPrompt: true, EmitOutput: i == 3})
	}
	descs, _, err := stepplan.LowerStep(plan, stepplan.StepInput{
		DecodeRows: 2, PromptRows: 4, PaddedRows: 8, OutputRows: 3, SingleRows: 2, Tiles: true,
		Rows: append(append([]stepplan.RowDescriptor(nil), decode...), prompt...),
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(descs) != 4 {
		t.Fatalf("LowerStep returned %d substeps, want 4", len(descs))
	}
	wire := func(rows []stepplan.RowDescriptor) []stepdesc.Row {
		var out []stepdesc.Row
		for _, r := range rows {
			out = append(out, r.Row)
		}
		return out
	}
	wantRows := [][]stepdesc.Row{wire(decode), wire(prompt), wire(decode), wire(prompt)}
	for i, sd := range descs {
		if sd.SubstepIndex != i || sd.SubstepCount != 4 || sd.LayerLo != i/2*8 || sd.LayerHi != i/2*8+8 {
			t.Errorf("substep %d: index %d of %d, layers [%d,%d); want %d of 4, layers [%d,%d)",
				i, sd.SubstepIndex, sd.SubstepCount, sd.LayerLo, sd.LayerHi, i, i/2*8, i/2*8+8)
		}
		if !slices.Equal(sd.Rows, wantRows[i]) {
			t.Errorf("substep %d rows = %+v, want %+v", i, sd.Rows, wantRows[i])
		}
	}

	for _, tt := range []struct{ tp, ep int }{{2, 1}, {1, 2}} {
		plan, err := stepplan.LowerPlan(stepplan.PlanConfig{
			Name:      "ranks",
			ConfigID:  "ranks",
			Model:     stepplan.DefaultLlama1BModelDims(),
			Schedule:  stepplan.ScheduleSpec{Kind: stepplan.ScheduleMixed},
			Placement: stepplan.PlacementSpec{Group: "gpu0", Ranks: 2, TP: tt.tp, EP: tt.ep, DP: 1},
			Buckets:   []stepplan.BucketKey{bucket},
		})
		if err != nil {
			t.Fatal(err)
		}
		descs, _, err := stepplan.LowerStep(plan, stepplan.StepInput{DecodeRows: 2, PromptRows: 4, PaddedRows: 8, OutputRows: 3, SingleRows: 2, Tiles: true})
		if err != nil {
			t.Fatal(err)
		}
		for i, sd := range descs {
			if sd.TPRanks != tt.tp || sd.EPRanks != tt.ep || sd.RankTokens[0] != uint32(len(sd.Rows)) {
				t.Errorf("TP %d EP %d substep %d: TP %d, EP %d, rank 0 tokens %d of %d rows",
					tt.tp, tt.ep, i, sd.TPRanks, sd.EPRanks, sd.RankTokens[0], len(sd.Rows))
			}
		}
	}
}
