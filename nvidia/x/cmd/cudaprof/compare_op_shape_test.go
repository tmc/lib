package main

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func TestCompareLaunchShape(t *testing.T) {
	pack := &LaunchConfig{Grid: [3]uint32{8, 1, 6}, Block: [3]uint32{256, 1, 1}}
	other := &LaunchConfig{Grid: [3]uint32{8, 1, 6}, Block: [3]uint32{128, 1, 1}}
	base := compareCapture([]rec{
		{subtype: "kernel", name: "quantize_q8_1", start: 1100, end: 1200, config: pack},
		{subtype: "kernel", name: "quantize_q8_1", start: 1200, end: 1260, config: pack},
		{subtype: "kernel", name: "quantize_q8_1", start: 1260, end: 1500, config: other},
		{subtype: "kernel", name: "quantize_q8_1", start: 1500, end: 1540},
	}, phaseStatus(1000, 2000))
	target := compareCapture([]rec{
		{subtype: "kernel", name: "fused", start: 1100, end: 1300, config: other},
	}, phaseStatus(1000, 2000))
	rules, combines, err := parseOpsFile(strings.NewReader(
		"@launch 8,1,6 256,1,1 ^quantize_q8_1$ mid\n" +
			"^quantize_q8_1$ other\n" +
			"^fused$ mid\n" +
			"@launch 8,1,6 128,1,1 ^quantize_q8_1$ shadowed\n"))
	if err != nil {
		t.Fatal(err)
	}
	c, err := compareCaptures(base, target, rules, nil, compareOptions{phase: -1, combines: combines, opsCheck: true})
	if err != nil {
		t.Fatal(err)
	}
	totals := make(map[string][2]int64)
	for _, op := range c.Ops {
		totals[op.Op] = [2]int64{op.BaseExclusiveNanos, op.TargetExclusiveNanos}
	}
	if totals["mid"] != [2]int64{160, 200} || totals["other"] != [2]int64{280, 0} {
		t.Fatalf("op totals = %v", totals)
	}
	checks := c.OpsCheck.Rules
	if checks[0].Shape == nil || checks[0].BaseKernels != 1 || checks[0].BaseLaunches != 2 ||
		checks[1].BaseKernels != 1 || checks[1].BaseLaunches != 2 || checks[1].BaseShadowedKernels != 1 ||
		checks[3].BaseLaunches != 0 || checks[3].BaseShadowedKernels != 1 {
		t.Fatalf("operation checks = %+v", checks)
	}
	if c.Registers == nil {
		t.Fatal("missing register comparison")
	}
	for _, op := range c.Registers.Ops {
		if op.Op == "mid" {
			got := op.Base.ThreadsPerBlock
			wantTarget := op.Target.ThreadsPerBlock
			if !got.Known || got.Varies || got.Value != 256 || !wantTarget.Known || wantTarget.Varies || wantTarget.Value != 128 {
				t.Fatalf("mid resources base = %+v, target = %+v, want 256 and 128 threads", got, wantTarget)
			}
			return
		}
	}
	t.Fatal("missing mid resource comparison")
}

func TestLaunchShapeRuleNeedsBothTriples(t *testing.T) {
	rules, _, err := parseOpsFile(strings.NewReader("@launch 8,1,6 256,1,1 `quantize kernel` mid\n"))
	if err != nil {
		t.Fatal(err)
	}
	a := timeline.Activity{Grid: [3]int{8, 1, 6}, Block: [3]int{256, 1, 1}}
	if op, _ := rules.kernelOpShape("quantize kernel", shapeOf(a)); op != "mid" {
		t.Fatalf("op = %s, want mid with known dimensions", op)
	}
	a.Grid[2] = 0
	if op, _ := rules.kernelOpShape("quantize kernel", shapeOf(a)); op != unmatchedOp {
		t.Fatalf("op = %s, want unmatched with missing grid dimension", op)
	}
	for _, line := range []string{
		"@launch 8,1 256,1,1 x mid",
		"@launch 0,1,6 256,1,1 x mid",
		"@launch 8,1,6 2147483648,1,1 x mid",
		"@launch 8,1,6 256,1,1 x",
	} {
		if _, _, err := parseOpsFile(strings.NewReader(line)); err == nil {
			t.Errorf("accepted malformed geometry %q", line)
		}
	}
	if _, err := parseOpRules(strings.NewReader("@launch 8,1,6 256,1,1 x mid")); err == nil {
		t.Fatal("name-only parser accepted a shape rule")
	}
}
