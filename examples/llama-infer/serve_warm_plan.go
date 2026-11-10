//go:build !tpu

package main

import (
	"cmp"
	"fmt"
	"slices"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// A serveLoadPoint is one state of an expected load: decode rows active,
// their mean context length, prompt tokens waiting, and the share of steps
// the scheduler spends in that state.
type serveLoadPoint struct {
	decode, context, pending int
	weight                   float64
}

// A serveWarmChoice is a warm set chosen from a cost model and a load.
type serveWarmChoice struct {
	// warm lists the shapes to capture at startup, most-weighted first.
	warm []serveShape
	// weight is the load weight of steps that need each shape the
	// planner picked, warm or not.
	weight map[serveShape]float64
	// total is the load's weight, and uncovered the weight of its points
	// needing a shape outside warm.
	total, uncovered float64
}

// serveCostWarmSet chooses the warm set of a load: it asks planner, which
// prices steps with the cost model, for the step it would run at each load
// point, and captures the shapes those steps lay out as, the shapes needed
// by the most load weight first, up to maxGraphs of them. tiled and tile
// are the step's attention layout. A step that runs its prompt rows
// separately needs two shapes; a prompt chunk that may or may not finish
// its sequence needs the shapes of both.
func serveCostWarmSet(planner *continuousbatch.StepPlanner, load []serveLoadPoint, tiled bool, tile, maxGraphs int) (serveWarmChoice, error) {
	c := serveWarmChoice{weight: make(map[serveShape]float64)}
	needs := make([][]serveShape, len(load))
	for i, lp := range load {
		if lp.weight < 0 {
			return serveWarmChoice{}, fmt.Errorf("warm set: load point %d: weight %g", i, lp.weight)
		}
		plan, err := planner.Plan(lp.decode, lp.context, lp.pending)
		if err != nil {
			return serveWarmChoice{}, fmt.Errorf("warm set: %w", err)
		}
		needs[i] = serveStepShapes(plan.StepShape, tiled, tile)
		for _, sh := range needs[i] {
			c.weight[sh] += lp.weight
		}
		c.total += lp.weight
	}
	shapes := make([]serveShape, 0, len(c.weight))
	for sh := range c.weight {
		shapes = append(shapes, sh)
	}
	slices.SortFunc(shapes, func(a, b serveShape) int {
		if d := cmp.Compare(c.weight[b], c.weight[a]); d != 0 {
			return d
		}
		return cmpServeShape(a, b)
	})
	c.warm = shapes[:min(len(shapes), max(0, maxGraphs))]
	warm := make(map[serveShape]bool, len(c.warm))
	for _, sh := range c.warm {
		warm[sh] = true
	}
	for i, lp := range load {
		for _, sh := range needs[i] {
			if !warm[sh] {
				c.uncovered += lp.weight
				break
			}
		}
	}
	return c, nil
}

func cmpServeShape(a, b serveShape) int {
	return cmp.Or(
		cmp.Compare(a.rows, b.rows),
		cmp.Compare(a.outputs, b.outputs),
		cmp.Compare(a.singles, b.singles),
		boolCompare(a.tiles, b.tiles),
	)
}

func boolCompare(a, b bool) int {
	switch {
	case a == b:
		return 0
	case !a:
		return -1
	}
	return 1
}

// serveStepShapes returns the shapes a planned step lays out as: one
// decode row per slot and the prompt rows as one sequence's contiguous
// chunk in the next slot. A chunk that finishes its prompt adds an output
// row and one that does not adds none, so each prompt-carrying step has
// two shapes. The shapes come from servePlanGraphKey, the executor's own
// graph key of a step's rows.
func serveStepShapes(s continuousbatch.StepShape, tiled bool, tile int) []serveShape {
	decode := func(n int) []stepdesc.Row {
		rows := make([]stepdesc.Row, n)
		for i := range rows {
			rows[i] = stepdesc.Row{Slot: int32(i), Pos: 100}
		}
		return rows
	}
	prompt := func(rows []stepdesc.Row, n int) []stepdesc.Row {
		slot := int32(len(rows))
		for i := 0; i < n; i++ {
			rows = append(rows, stepdesc.Row{Slot: slot, Pos: int32(i)})
		}
		return rows
	}
	var shapes []serveShape
	add := func(rows []stepdesc.Row, outputs int) {
		sh := serveShapeOfGraphKey(servePlanGraphKey(rows, outputs, tiled, tile))
		if !slices.Contains(shapes, sh) {
			shapes = append(shapes, sh)
		}
	}
	d, p := s.DecodeRows, s.PromptRows
	switch {
	case d == 0 && p == 0:
		// A held prefill-only step runs nothing.
	case p == 0:
		add(decode(d), d)
	case s.Separate || d == 0:
		if d > 0 {
			add(decode(d), d)
		}
		add(prompt(nil, p), 0)
		add(prompt(nil, p), 1)
	default:
		add(prompt(decode(d), p), d)
		add(prompt(decode(d), p), d+1)
	}
	return shapes
}

// serveShapeOfGraphKey returns the shape serveGraphKey packed into k.
func serveShapeOfGraphKey(k uint64) serveShape {
	return serveShape{
		rows:    int(uint16(k)),
		outputs: int(uint16(k >> 16)),
		singles: int(uint16(k >> 32)),
		tiles:   k&(1<<48) != 0,
	}
}
