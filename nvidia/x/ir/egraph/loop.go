package egraph

import "fmt"

const (
	// OpFor is the canonical loop-region operator:
	// (for iv lo hi step (init v0 v1 ... tok) body).
	OpFor = "for"

	// OpLoopInit groups the initial loop-carried values (accumulators and
	// memory tokens) of a loop region: (init v0 v1 ... tok).
	OpLoopInit = "init"

	// OpContinue terminates a loop-region body with the next iteration's
	// carried values: (continue v0' v1' ... tok').
	OpContinue = "continue"
)

// LoopRegion is the parsed view of a canonical loop-region expression:
// (for iv lo hi step (init v0 v1 ... tok) body) where body ends in
// (continue v0' v1' ... tok').
type LoopRegion struct {
	IV       *Expr
	Lo       *Expr
	Hi       *Expr
	Step     *Expr
	Init     []*Expr
	Body     *Expr
	Continue []*Expr
}

// NewLoopInitNode constructs an ENode grouping initial loop-carried values.
func NewLoopInitNode(values ...Id) ENode {
	return NewNode(OpLoopInit, values...)
}

// NewContinueNode constructs an ENode terminating a loop-region body with the
// next iteration's carried values.
func NewContinueNode(values ...Id) ENode {
	return NewNode(OpContinue, values...)
}

// NewForNode constructs a canonical loop-region ENode:
// (for iv lo hi step init body).
func NewForNode(iv, lo, hi, step, init, body Id) ENode {
	return NewNode(OpFor, iv, lo, hi, step, init, body)
}

// NewLoopInitExpr constructs an Expr grouping initial loop-carried values.
func NewLoopInitExpr(values ...*Expr) *Expr {
	return NewNodeExpr(OpLoopInit, values...)
}

// NewContinueExpr constructs an Expr terminating a loop-region body.
func NewContinueExpr(values ...*Expr) *Expr {
	return NewNodeExpr(OpContinue, values...)
}

// NewForExpr constructs a canonical loop-region Expr:
// (for iv lo hi step (init ...) body).
func NewForExpr(iv, lo, hi, step *Expr, init []*Expr, body *Expr) *Expr {
	return NewNodeExpr(OpFor, iv, lo, hi, step, NewLoopInitExpr(init...), body)
}

// AddFor inserts a canonical (for iv lo hi step (init ...) body) region into g
// and returns its canonical e-class Id. If body's e-class contains a continue
// node, its carried-value arity must match len(init).
func AddFor(g *EGraph, iv, lo, hi, step Id, init []Id, body Id) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	if cls := g.Class(body); cls != nil {
		for _, n := range cls.Nodes {
			if !n.Subsumed && n.Op == OpContinue && len(n.Children) != len(init) {
				return 0, fmt.Errorf("egraph: loop init has %d values but continue has %d", len(init), len(n.Children))
			}
		}
	}
	initID := g.Add(NewLoopInitNode(init...))
	return g.Add(NewForNode(iv, lo, hi, step, initID, body)), nil
}

// AddLoopExpr validates any loop regions in expr and inserts expr into g,
// preserving leaf and node payloads.
func AddLoopExpr(g *EGraph, expr *Expr) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	if expr == nil {
		return 0, fmt.Errorf("egraph: nil expr")
	}
	if expr.Op == OpFor {
		if _, err := ParseLoopRegion(expr); err != nil {
			return 0, err
		}
	}
	if len(expr.Children) == 0 {
		if expr.Data != nil {
			return g.Add(ENode{Op: expr.Op, Data: expr.Data}), nil
		}
		return g.Add(NewLeaf(expr.Op)), nil
	}
	children := make([]Id, len(expr.Children))
	for i, ch := range expr.Children {
		id, err := AddLoopExpr(g, ch)
		if err != nil {
			return 0, err
		}
		children[i] = id
	}
	return g.Add(ENode{Op: expr.Op, Children: children, Data: expr.Data}), nil
}

// ParseLoopRegion validates and decomposes a canonical loop-region expression
// of the form (for iv lo hi step (init v0 ... tok) body) whose body ends in
// (continue v0' ... tok') with matching carried-value arity.
func ParseLoopRegion(expr *Expr) (*LoopRegion, error) {
	if expr == nil {
		return nil, fmt.Errorf("egraph: nil loop expression")
	}
	if expr.Op != OpFor {
		return nil, fmt.Errorf("egraph: expected %q op, got %q", OpFor, expr.Op)
	}
	if len(expr.Children) != 6 {
		return nil, fmt.Errorf("egraph: %q requires 6 children (iv, lo, hi, step, init, body), got %d", OpFor, len(expr.Children))
	}
	for i, ch := range expr.Children {
		if ch == nil {
			return nil, fmt.Errorf("egraph: %q child %d is nil", OpFor, i)
		}
	}
	initNode := expr.Children[4]
	if initNode.Op != OpLoopInit {
		return nil, fmt.Errorf("egraph: %q child 4 must be %q, got %q", OpFor, OpLoopInit, initNode.Op)
	}
	body := expr.Children[5]
	cont, ok := loopContinueExpr(body)
	if !ok {
		return nil, fmt.Errorf("egraph: %q body must end in %q", OpFor, OpContinue)
	}
	if len(cont.Children) != len(initNode.Children) {
		return nil, fmt.Errorf("egraph: %q init has %d carried values, %q has %d", OpFor, len(initNode.Children), OpContinue, len(cont.Children))
	}
	return &LoopRegion{
		IV:       expr.Children[0],
		Lo:       expr.Children[1],
		Hi:       expr.Children[2],
		Step:     expr.Children[3],
		Init:     initNode.Children,
		Body:     body,
		Continue: cont.Children,
	}, nil
}

func loopContinueExpr(body *Expr) (*Expr, bool) {
	for body != nil {
		if body.Op == OpContinue {
			return body, true
		}
		switch body.Op {
		case "seq", "block", "let":
			if len(body.Children) == 0 {
				return nil, false
			}
			body = body.Children[len(body.Children)-1]
		default:
			return nil, false
		}
	}
	return nil, false
}

// CheckLoopRegionLegality verifies that each loop-carried value pair
// (initIDs[i], continueIDs[i]) satisfies LegalAdapter's typed metadata
// contract when metadata is recorded on both classes.
func CheckLoopRegionLegality(a *LegalAdapter, initIDs, continueIDs []Id) error {
	if a == nil {
		return fmt.Errorf("egraph: nil legal adapter")
	}
	if len(initIDs) != len(continueIDs) {
		return fmt.Errorf("egraph: loop init arity %d differs from continue arity %d", len(initIDs), len(continueIDs))
	}
	for i := range initIDs {
		initMeta, okInit, err := a.GetMetadataChecked(initIDs[i])
		if err != nil {
			return err
		}
		contMeta, okCont, err := a.GetMetadataChecked(continueIDs[i])
		if err != nil {
			return err
		}
		if okInit && okCont {
			if err := CheckLegality(initMeta, contMeta); err != nil {
				return fmt.Errorf("egraph: loop-carried value %d: %w", i, err)
			}
		}
	}
	return nil
}
