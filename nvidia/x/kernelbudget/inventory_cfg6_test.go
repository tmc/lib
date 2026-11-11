package kernelbudget

import (
	"fmt"
	"go/constant"
	"go/token"
	"go/types"
	"regexp"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

// cfg6Units are the raw-route MoE G1 NVFP4 kernels of
// nvidia/x/egraph/cudalower/mma_cfg6_source.go, one unit per schedule
// MMACfg6 accepts, at the largest M the schedule admits, which asks for
// the most shared memory. They are written for the moe8 model on H200, so
// sm_90a. No code in the tree compiles them yet; MMACfg6.Launcher is the
// launch they would get.
func cfg6Units() []unit {
	type sched struct {
		name string
		s    cudalower.MMACfg6Schedule
		m    int
	}
	var us []unit
	for _, c := range []sched{
		{"cfg6-hand-m8192", cudalower.MMACfg6HandSchedule(), 8192},
		{"cfg6-stage3-m256", cudalower.MMACfg6Stage3Schedule(), 256},
		{"cfg12-m32", cudalower.MMACfg12HandSchedule(), 32},
		{"cfg20-m1", cudalower.MMACfg20HandSchedule(), 1},
		{"cfg21-m8", cudalower.MMACfg21HandSchedule(), 8},
		{"cfg22-m16", cudalower.MMACfg22HandSchedule(), 16},
	} {
		us = append(us, cfg6Unit("cudalower/mma-"+c.name, cudalower.MMACfg6{Name: "kb_" + strings.ReplaceAll(c.name, "-", "_"), Schedule: c.s, FastScales: true}, c.m))
	}
	// The M1 schedule (2 units, 2 K partitions, 6 stages, 3 producer
	// warps) spills at 56 registers, far below the 255 its 224-thread
	// launch bound allows, so not for register pressure; the cause is
	// not investigated here.
	m1 := &us[3]
	m1.exceptions = map[string]exception{
		sm90a + " " + m1.kernels[0].entry: {frame: 16, stores: 16, loads: 24, why: "M1 schedule spills at 56 registers, below its cap; cause not investigated, not fixed in this lane"},
	}
	return us
}

// cfg6Unit returns the unit of g at M tokens: its kernel row's smem is
// what the emitted C launcher computes for M, and declared is
// MMACfg6.SharedBytes(M).
func cfg6Unit(name string, g cudalower.MMACfg6, m int) unit {
	u := unit{name: name, archs: []string{sm90a}, flags: cxx20}
	fail := func(err error) unit {
		u.source = func() (string, error) { return "", fmt.Errorf("%s: %w", name, err) }
		return u
	}
	src, err := g.Source()
	if err != nil {
		return fail(err)
	}
	launcher, err := g.Launcher()
	if err != nil {
		return fail(err)
	}
	smem, err := cfg6LauncherSmem(launcher, m)
	if err != nil {
		return fail(err)
	}
	declared, err := g.SharedBytes(m)
	if err != nil {
		return fail(err)
	}
	geo, err := g.Geometry(m, 1, 1)
	if err != nil {
		return fail(err)
	}
	u.source = text(src)
	u.kernels = []kernel{{
		entry:    cfg6Entry(g),
		block:    geo.Block[0],
		smem:     smem,
		declared: declared,
		launcher: "nvidia/x/egraph/cudalower/mma_cfg6.go MMACfg6.Launcher",
	}}
	return u
}

var cfg6BytesRE = regexp.MustCompile(`const size_t bytes = ([^;]+);`)

// cfg6LauncherSmem evaluates the dynamic shared memory the emitted C
// launcher requests for M tokens: the expression it assigns to bytes in
// both its configure and launch functions, which must agree.
func cfg6LauncherSmem(launcher string, m int) (int, error) {
	all := cfg6BytesRE.FindAllStringSubmatch(launcher, -1)
	if len(all) != 2 || all[0][1] != all[1][1] {
		return 0, fmt.Errorf("launcher computes its shared memory %d ways, want one expression twice", len(all))
	}
	expr := strings.ReplaceAll(all[0][1], "(size_t)M", strconv.Itoa(m))
	tv, err := types.Eval(token.NewFileSet(), nil, token.NoPos, expr)
	if err != nil {
		return 0, fmt.Errorf("launcher shared memory %q: %w", expr, err)
	}
	n, ok := constant.Int64Val(tv.Value)
	if !ok {
		return 0, fmt.Errorf("launcher shared memory %q is not an integer", expr)
	}
	return int(n), nil
}

// cfg6Entry returns the mangled name of g's kernel, the instantiation
// MMACfg6.Launcher launches: <name>_detail::moe_gemm<NTN, true,
// FastScales, Units, KPartitions, Stages, 5, ProducerWarps>.
func cfg6Entry(g cudalower.MMACfg6) string {
	s := g.Schedule
	ns := g.Name + "_detail"
	b := func(v bool) int {
		if v {
			return 1
		}
		return 0
	}
	return fmt.Sprintf("_ZN%d%s8moe_gemmILi%dELb1ELb%dELi%dELi%dELi%dELi5ELi%dEEEvPKhPKfPK13__nv_bfloat16PKiiiPS5_NS_4NormE",
		len(ns), ns, s.NTN, b(g.FastScales), s.Units, s.KPartitions, s.Stages, s.ProducerWarps)
}
