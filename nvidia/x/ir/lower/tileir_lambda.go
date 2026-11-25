package lower

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
	"math"
	"strconv"
	"strings"
)

// A lambda is a scalar FP32 function of operands $0, $1, ..., written as an
// S-expression such as "(mul $0 (sigmoid $1))" or "(add $0 1.5)".
type lambda struct {
	root *tileLambdaNode
}

type tileLambdaNode struct {
	op        string
	arg       int
	tileValue float32
	kids      []*tileLambdaNode
}

var tileLambdaArity = map[string]int{
	"add": 2, "sub": 2, "mul": 2, "div": 2, "max": 2, "min": 2,
	"neg": 1, "abs": 1, "exp": 1, "log": 1, "sqrt": 1, "rsqrt": 1, "recip": 1,
	"sigmoid": 1, "silu": 1, "cos": 1, "sin": 1, "bf16": 1, "e4m3": 1, "e5m2": 1,
}

// parseTileLambda parses the source of a lambda, normally from
// [Lambda.String].
func parseTileLambda(s string) (lambda, error) {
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

func (l *lambda) parse(toks []string, pos *int, depth int) (*tileLambdaNode, error) {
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
		n, ok := tileLambdaArity[op]
		if !ok {
			return nil, fmt.Errorf("unknown operator %q", op)
		}
		node := &tileLambdaNode{op: op}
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
		return &tileLambdaNode{op: "$", arg: i}, nil
	default:
		f, err := strconv.ParseFloat(tok, 32)
		if err != nil || math.IsInf(f, 0) || math.IsNaN(f) {
			return nil, fmt.Errorf("bad constant %q", tok)
		}
		return &tileLambdaNode{op: "#", tileValue: float32(f)}, nil
	}
}

// emitLambda emits l applied to args, f32 tiles of the given shape.
func emitLambda(b *tilebuild.Builder, l lambda, args []string, shape []int64) (string, error) {
	if l.root == nil {
		if len(args) == 0 {
			return b.ConstF32("zero", 0, shape), nil
		}
		return args[0], nil
	}
	ty := tileir.NewTile(shape, tileir.Float32)
	var walk func(n *tileLambdaNode) (string, error)
	walk = func(n *tileLambdaNode) (string, error) {
		switch n.op {
		case "$":
			if n.arg < 0 || n.arg >= len(args) {
				return "", fmt.Errorf("tileirlower: lambda arg $%d out of range (have %d)", n.arg, len(args))
			}
			return args[n.arg], nil
		case "#":
			return b.ConstF32("lit", n.tileValue, shape), nil
		}
		var kids []string
		for _, k := range n.kids {
			kv, err := walk(k)
			if err != nil {
				return "", err
			}
			kids = append(kids, kv)
		}
		switch n.op {
		case "add":
			return b.BinaryF("addf", kids[0], kids[1], ty), nil
		case "sub":
			return b.BinaryF("subf", kids[0], kids[1], ty), nil
		case "mul":
			return b.BinaryF("mulf", kids[0], kids[1], ty), nil
		case "div":
			return b.BinaryF("divf", kids[0], kids[1], ty), nil
		case "max":
			return b.MaxF(kids[0], kids[1], ty), nil
		case "min":
			return b.MinF(kids[0], kids[1], ty), nil
		case "neg":
			return b.NegF(kids[0], ty), nil
		case "abs":
			return b.AbsF(kids[0], ty), nil
		case "recip":
			one := b.ConstF32("one", 1.0, shape)
			return b.BinaryF("divf", one, kids[0], ty), nil
		case "rsqrt":
			return b.Rsqrt(kids[0], shape), nil
		case "sqrt":
			rs := b.Rsqrt(kids[0], shape)
			return b.BinaryF("mulf", kids[0], rs, ty), nil
		case "exp":
			return b.Exp(kids[0], shape), nil
		case "sigmoid":
			return b.Sigmoid(kids[0], shape), nil
		case "silu":
			return b.SiLU(kids[0], shape), nil
		case "bf16":
			return b.FToF(b.FToF(kids[0], tileir.NewTile(shape, tileir.BFloat16)), ty), nil
		case "e4m3":
			return b.FToF(b.FToF(kids[0], tileir.NewTile(shape, tileir.Float8E4M3)), ty), nil
		case "e5m2":
			return b.FToF(b.FToF(kids[0], tileir.NewTile(shape, tileir.Float8E5M2)), ty), nil
		default:
			return "", fmt.Errorf("tileirlower: unsupported lambda op %q in TileIR lowering", n.op)
		}
	}
	return walk(l.root)
}
