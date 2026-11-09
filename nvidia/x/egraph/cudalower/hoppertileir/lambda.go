package hoppertileir

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

// A lambda is a scalar FP32 function of operands $0, $1, ..., written as an
// S-expression such as "(mul $0 (sigmoid $1))" or "(add $0 1.5)".
type lambda struct {
	root *lambdaNode
}

type lambdaNode struct {
	op    string
	arg   int
	value float32
	kids  []*lambdaNode
}

var lambdaArity = map[string]int{
	"add": 2, "sub": 2, "mul": 2, "div": 2, "max": 2, "min": 2,
	"neg": 1, "abs": 1, "exp": 1, "log": 1, "sqrt": 1, "rsqrt": 1, "recip": 1,
	"sigmoid": 1, "silu": 1, "cos": 1, "sin": 1, "bf16": 1, "e4m3": 1,
}

// parseLambda parses the source of a lambda, normally from
// [cudalower.Lambda.String].
func parseLambda(s string) (lambda, error) {
	toks := strings.Fields(strings.NewReplacer("(", " ( ", ")", " ) ").Replace(s))
	var l lambda
	pos := 0
	root, err := l.parse(toks, &pos, 0)
	if err != nil {
		return lambda{}, fmt.Errorf("parse lambda %q: %w", s, err)
	}
	if pos != len(toks) {
		return lambda{}, fmt.Errorf("parse lambda %q: trailing %q", s, toks[pos])
	}
	l.root = root
	return l, nil
}

func (l *lambda) parse(toks []string, pos *int, depth int) (*lambdaNode, error) {
	if depth > 64 {
		return nil, fmt.Errorf("too deep")
	}
	if *pos >= len(toks) {
		return nil, fmt.Errorf("unexpected end")
	}
	tok := toks[*pos]
	*pos++
	switch {
	case tok == "(":
		if *pos >= len(toks) {
			return nil, fmt.Errorf("unexpected end")
		}
		op := toks[*pos]
		*pos++
		n, ok := lambdaArity[op]
		if !ok {
			return nil, fmt.Errorf("unknown operator %q", op)
		}
		node := &lambdaNode{op: op}
		for i := 0; i < n; i++ {
			kid, err := l.parse(toks, pos, depth+1)
			if err != nil {
				return nil, err
			}
			node.kids = append(node.kids, kid)
		}
		if *pos >= len(toks) || toks[*pos] != ")" {
			return nil, fmt.Errorf("%s takes %d operands", op, n)
		}
		*pos++
		return node, nil
	case tok == ")":
		return nil, fmt.Errorf("unexpected )")
	case strings.HasPrefix(tok, "$"):
		i, err := strconv.Atoi(tok[1:])
		if err != nil || i < 0 || i > 31 {
			return nil, fmt.Errorf("bad operand %q", tok)
		}
		return &lambdaNode{op: "$", arg: i}, nil
	default:
		f, err := strconv.ParseFloat(tok, 32)
		if err != nil || math.IsInf(f, 0) || math.IsNaN(f) {
			return nil, fmt.Errorf("bad constant %q", tok)
		}
		return &lambdaNode{op: "#", value: float32(f)}, nil
	}
}
