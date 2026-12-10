package egraph

import (
	"fmt"
	mega "github.com/tmc/lib/nvidia/x/tile/mega"
	"sort"
	"strings"
)

// PDLBarrierWait is the PTX inline assembly barrier that synchronizes
// CTA execution with predecessor grid completion.
const PDLBarrierWait = `asm volatile("griddepcontrol.wait;":::"memory");`

// PDLBarrierLaunch is the PTX inline assembly trigger that unblocks
// dependent grid CTAs.
const PDLBarrierLaunch = `asm volatile("griddepcontrol.launch_dependents;":::"memory");`

// KernelSplit represents a kernel partitioned into an independent preamble,
// a synchronization barrier, and a dependent body.
type KernelSplit struct {
	// Preamble contains independent sub-expressions that do not depend on
	// predecessor kernel output (e.g. weight loads, bias additions, constants, unpacks).
	Preamble []*Expr

	// Barrier is the synchronization barrier emitted between preamble and body.
	// Defaults to griddepcontrol.wait;.
	Barrier string

	// Body is the dependent computation consuming predecessor output.
	Body *Expr

	// IndependentInputs lists leaf variable names loaded or transformed during the preamble.
	IndependentInputs []string

	// DependentInputs lists variable names that depend on predecessor kernel completion.
	DependentInputs []string
}

// AST converts the split kernel into an AST Expr representation with Op "pdl_split"
// structured around the griddepcontrol_wait barrier.
func (ks *KernelSplit) AST() *Expr {
	var preambleNode *Expr
	switch len(ks.Preamble) {
	case 0:
		preambleNode = &Expr{Op: "pdl_nop"}
	case 1:
		preambleNode = ks.Preamble[0]
	default:
		preambleNode = &Expr{
			Op:       "pdl_preamble",
			Children: ks.Preamble,
		}
	}

	return &Expr{
		Op: "pdl_split",
		Children: []*Expr{
			preambleNode,
			&Expr{Op: "griddepcontrol_wait"},
			ks.Body,
		},
	}
}

// GenerateCUDA generates a complete CUDA C++ kernel partitioned into preamble,
// barrier (griddepcontrol.wait;), and dependent body.
func (ks *KernelSplit) GenerateCUDA(opts CodegenOptions) (string, error) {
	opts.EnablePDL = true
	return GenerateCUDA(ks.AST(), opts)
}

// GeneratePDLCUDA generates a complete, compilable CUDA C++ kernel partitioned into:
// (a) Preamble: executes independent loads/computations (weights, biases, constants).
// (b) Barrier: emits egraph_grid_dependency_synchronize() / griddepcontrol.wait;.
// (c) Dependent Body: consumes predecessor kernel output.
func GeneratePDLCUDA(expr *Expr, opts CodegenOptions) (string, error) {
	opts.EnablePDL = true
	return GenerateCUDA(expr, opts)
}

// SplitKernel partitions expr into an independent preamble and a dependent body.
// Variables matching depInputs (default: "x", "in", "input", "prev") are treated
// as arriving from the predecessor kernel.
//
// Independent inputs (e.g. weight loads, bias additions, constants, unpacks)
// are isolated into the Preamble so they execute concurrently before the
// griddepcontrol.wait barrier.
func SplitKernel(expr *Expr, depInputs ...string) (*KernelSplit, error) {
	if expr == nil {
		return nil, fmt.Errorf("egraph: nil expr passed to SplitKernel")
	}

	depSet := make(map[string]bool)
	if len(depInputs) == 0 {
		depSet["x"] = true
		depSet["in"] = true
		depSet["input"] = true
		depSet["prev"] = true
	} else {
		for _, d := range depInputs {
			depSet[d] = true
		}
	}

	// Handle existing pdl_split expression
	if expr.Op == "pdl_split" && len(expr.Children) >= 2 {
		preamble := []*Expr{expr.Children[0]}
		if expr.Children[0].Op == "pdl_preamble" {
			preamble = expr.Children[0].Children
		}
		body := expr.Children[len(expr.Children)-1]
		return &KernelSplit{
			Preamble:          preamble,
			Barrier:           PDLBarrierWait,
			Body:              body,
			IndependentInputs: collectLeafNames(&Expr{Children: preamble}),
			DependentInputs:   collectDependentLeaves(body, depSet),
		}, nil
	}

	// Handle pipeline expressions (e.g. pdl_gemv_pipeline ?x ?w1 ?w2)
	if expr.Op == "pdl_gemv_pipeline" && len(expr.Children) >= 3 {
		preamble := []*Expr{expr.Children[2]}
		body := &Expr{
			Op:       "gemv",
			Children: []*Expr{{Op: "prev"}, expr.Children[2]},
		}
		return &KernelSplit{
			Preamble:          preamble,
			Barrier:           PDLBarrierWait,
			Body:              body,
			IndependentInputs: collectLeafNames(expr.Children[2]),
			DependentInputs:   []string{"prev"},
		}, nil
	}

	preamble, deps, indeps := collectSplitExprs(expr, depSet)

	ks := &KernelSplit{
		Preamble:          preamble,
		Barrier:           PDLBarrierWait,
		Body:              expr,
		IndependentInputs: indeps,
		DependentInputs:   deps,
	}
	return ks, nil
}

// SplitPreambleBody is a convenience wrapper around SplitKernel returning
// the AST representation with Op "pdl_split".
func SplitPreambleBody(expr *Expr, depInputs ...string) (*Expr, error) {
	ks, err := SplitKernel(expr, depInputs...)
	if err != nil {
		return nil, err
	}
	return ks.AST(), nil
}

// isExprDependent reports whether expr or any of its descendants references
// any variable in depSet.
func isExprDependent(expr *Expr, depSet map[string]bool) bool {
	if expr == nil {
		return false
	}
	if len(expr.Children) == 0 {
		return depSet[expr.Op]
	}
	for _, c := range expr.Children {
		if isExprDependent(c, depSet) {
			return true
		}
	}
	return false
}

// collectSplitExprs extracts independent subtrees and leaf variable categories.
func collectSplitExprs(expr *Expr, depSet map[string]bool) (preamble []*Expr, deps []string, indeps []string) {
	if expr == nil {
		return nil, nil, nil
	}

	// If the entire expression does not depend on predecessor output,
	// it can execute in the preamble.
	if !isExprDependent(expr, depSet) {
		return []*Expr{expr}, nil, collectLeafNames(expr)
	}

	// Leaf dependent node
	if len(expr.Children) == 0 {
		return nil, []string{expr.Op}, nil
	}

	for _, c := range expr.Children {
		if !isExprDependent(c, depSet) {
			preamble = append(preamble, c)
			indeps = append(indeps, collectLeafNames(c)...)
		} else {
			p, d, ind := collectSplitExprs(c, depSet)
			preamble = append(preamble, p...)
			deps = append(deps, d...)
			indeps = append(indeps, ind...)
		}
	}

	return preamble, uniqueStrings(deps), uniqueStrings(indeps)
}

func collectLeafNames(expr *Expr) []string {
	if expr == nil {
		return nil
	}
	var leaves []string
	var walk func(e *Expr)
	walk = func(e *Expr) {
		if e == nil {
			return
		}
		if len(e.Children) == 0 {
			leaves = append(leaves, e.Op)
			return
		}
		for _, c := range e.Children {
			walk(c)
		}
	}
	walk(expr)
	return uniqueStrings(leaves)
}

func collectDependentLeaves(expr *Expr, depSet map[string]bool) []string {
	leaves := collectLeafNames(expr)
	var deps []string
	for _, l := range leaves {
		if depSet[l] {
			deps = append(deps, l)
		}
	}
	return uniqueStrings(deps)
}

func uniqueStrings(s []string) []string {
	if len(s) == 0 {
		return nil
	}
	seen := make(map[string]bool, len(s))
	var result []string
	for _, v := range s {
		if !seen[v] {
			seen[v] = true
			result = append(result, v)
		}
	}
	sort.Strings(result)
	return result
}

// PDLRules returns equality saturation rewrite rules for Programmatic
// Dependent Launch (PDL) pipelines and preamble/body splitting.
func PDLRules() []*Rewrite {
	return []*Rewrite{
		// 1. Sequential GEMVs with independent weight load preamble
		MustRewrite("pdl_overlap_gemv",
			"(gemv (gemv ?x ?w1) ?w2)",
			"(pdl_gemv_pipeline ?x ?w1 ?w2)"),

		// 2. Sequential GEMVs with quantized Q8_0 unpacking preamble
		MustRewrite("pdl_overlap_gemv_q8_0",
			"(gemv (gemv ?x ?w1) (ptx_unpack_q8_0 ?w2 ?scale))",
			"(pdl_gemv_pipeline ?x ?w1 (ptx_unpack_q8_0 ?w2 ?scale))"),

		// 3. Sequential GEMV with bias addition preamble
		MustRewrite("pdl_overlap_gemv_bias",
			"(add (gemv (gemv ?x ?w1) ?w2) ?bias)",
			"(pdl_pipeline (gemv ?x ?w1) (add ?w2 ?bias))"),

		// 4. RMSNorm followed by GEMV projection with weight fetch preamble
		MustRewrite("pdl_overlap_rmsnorm_gemv",
			"(gemv (rmsnorm ?x ?w_norm ?eps) ?w_proj)",
			"(pdl_pipeline (rmsnorm ?x ?w_norm ?eps) ?w_proj)"),
	}
}

// hasPDLPreambleWork reports whether a PDL node has independent preamble work
// (such as weight fetches, bias loads, unpacking, or dequantization) available
// to overlap before the grid dependency synchronization barrier.
func hasPDLPreambleWork(n ENode, childCosts []float64) bool {
	// Explicitly tagged as having no preamble or entry-syncing
	if strings.Contains(n.Op, "nopreamble") || strings.Contains(n.Op, "entry_sync") {
		return false
	}

	// For explicit split nodes: child 0 is the preamble
	if strings.HasPrefix(n.Op, "pdl_split") {
		return len(childCosts) >= 2 && childCosts[0] > 0
	}

	// For pipeline nodes: at least one operand after the primary input represents
	// independent preamble work (weight matrix, bias, constants, unpacking)
	// that can be preloaded/precomputed before waiting on the predecessor.
	if strings.HasPrefix(n.Op, "pdl_") {
		if len(n.Children) >= 2 {
			for i := 1; i < len(childCosts); i++ {
				if childCosts[i] > 0 {
					return true
				}
			}
		}
	}
	return false
}

// generatePDLKernel produces CUDA C++ source code partitioned into:
// (a) Preamble: executes independent loads / computations.
// (b) Barrier: emits egraph_grid_dependency_synchronize() / griddepcontrol.wait;.
// (c) Dependent Body: consumes predecessor output.
func generatePDLKernel(expr *Expr, opts CodegenOptions) string {
	return mega.EmitEGraphPDLKernel(expr.Op, opts.KernelName, opts.Precision)
}
