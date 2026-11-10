package tileirlower

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/tileir"
)

// referenceRow evaluates k in float64 from its description alone. It never
// sees CUDA source or a Tile IR module, so it can judge both. It returns
// each output, rows by D, by name.
func referenceRow(k cudalower.RowKernel, inputs map[string][]float32, rows int) (map[string][]float64, error) {
	if len(k.Outputs) == 0 {
		return nil, fmt.Errorf("tileirlower: row kernel %s has no outputs", k.Name)
	}
	d := k.D
	outs := make(map[string][]float64, len(k.Outputs))
	for _, o := range k.Outputs {
		outs[o.Name] = make([]float64, rows*d)
	}
	for r := range rows {
		env := make(map[string][]float64)
		for _, in := range k.Inputs {
			buf, ok := inputs[in.BufferName()]
			if !ok {
				return nil, fmt.Errorf("tileirlower: reference: missing input %s", in.BufferName())
			}
			col := make([]float64, d)
			for c := range col {
				var i int
				switch in.Kind {
				case cudalower.RowData:
					i = r*d + c + in.Offset
				case cudalower.ColVector:
					i = c + in.Offset
				case cudalower.RowScalar:
					i = r + in.Offset
				case cudalower.Scalar:
					i = in.Offset
				default:
					return nil, fmt.Errorf("tileirlower: reference: input %s has kind %d", in.Name, in.Kind)
				}
				if i < 0 || i >= len(buf) {
					return nil, fmt.Errorf("tileirlower: reference: input %s index %d out of range", in.Name, i)
				}
				col[c] = float64(buf[i])
			}
			env[in.Name] = col
		}
		for _, v := range k.Values {
			body, err := parseLambda(v.Body.String())
			if err != nil {
				return nil, fmt.Errorf("tileirlower: reference: value %s: %w", v.Name, err)
			}
			col := make([]float64, d)
			args := make([]float64, len(v.Args))
			for c := range col {
				for i, a := range v.Args {
					x, ok := env[a]
					if !ok {
						return nil, fmt.Errorf("tileirlower: reference: unbound argument %q", a)
					}
					args[i] = x[c]
				}
				col[c] = body.eval64(args)
			}
			switch v.Reduce {
			case "":
			case "sum":
				s := 0.0
				for _, x := range col {
					s += x
				}
				fill(col, s)
			case "max":
				m := math.Inf(-1)
				for _, x := range col {
					m = math.Max(m, x)
				}
				fill(col, m)
			default:
				return nil, fmt.Errorf("tileirlower: reference: unsupported reduction %q", v.Reduce)
			}
			env[v.Name] = col
		}
		for _, o := range k.Outputs {
			col, ok := env[o.Value]
			if !ok {
				return nil, fmt.Errorf("tileirlower: reference: unbound output %q", o.Value)
			}
			copy(outs[o.Name][r*d:], col)
		}
	}
	return outs, nil
}

func fill(s []float64, v float64) {
	for i := range s {
		s[i] = v
	}
}

// eval64 evaluates l in float64. The bf16 and e4m3 operators still round to
// their formats.
func (l lambda) eval64(args []float64) float64 {
	if l.root == nil {
		return args[0]
	}
	return l.root.eval64(args)
}

func (n *lambdaNode) eval64(args []float64) float64 {
	switch n.op {
	case "$":
		return args[n.arg]
	case "#":
		return float64(n.value)
	}
	a := n.kids[0].eval64(args)
	var b float64
	if len(n.kids) > 1 {
		b = n.kids[1].eval64(args)
	}
	switch n.op {
	case "add":
		return a + b
	case "sub":
		return a - b
	case "mul":
		return a * b
	case "div":
		return a / b
	case "max":
		return math.Max(a, b)
	case "min":
		return math.Min(a, b)
	case "neg":
		return -a
	case "abs":
		return math.Abs(a)
	case "exp":
		return math.Exp(a)
	case "log":
		return math.Log(a)
	case "sqrt":
		return math.Sqrt(a)
	case "rsqrt":
		return 1 / math.Sqrt(a)
	case "recip":
		return 1 / a
	case "sigmoid":
		return 1 / (1 + math.Exp(-a))
	case "silu":
		return a / (1 + math.Exp(-a))
	case "cos":
		return math.Cos(a)
	case "sin":
		return math.Sin(a)
	case "bf16":
		return float64(cudalower.BF16.Round(float32(a)))
	case "e4m3":
		return float64(cudalower.E4M3.Round(float32(a)))
	}
	panic("unreachable: lambda operator " + n.op)
}

// Eval runs mod's entry function on bufs, one tile block per row for
// k.Rows rows. bufs maps parameter names, without the leading %, to FP32
// buffers, and stores write into them; a scalar f32 parameter takes its
// value from a one-element buffer.
//
// Eval first strips mod's comments, encodes it and decodes the bytecode,
// and runs the decoded module, so it sees only what tileiras would see. It
// is an executor of the lowering, not an oracle.
func Eval(mod *tileir.Module, k cudalower.PlanKernel, bufs map[string][]float32) error {
	if k.Rows <= 0 {
		return fmt.Errorf("tileirlower: %d rows", k.Rows)
	}
	return evalModule(mod, [3]int{k.Rows, 1, 1}, bufs)
}

// EvalGrid is like [Eval] but runs one tile block per element of grid,
// such as a [Matmul]'s Grid.
func EvalGrid(mod *tileir.Module, grid [3]int, bufs map[string][]float32) error {
	for _, n := range grid {
		if n <= 0 {
			return fmt.Errorf("tileirlower: grid %v", grid)
		}
	}
	return evalModule(mod, grid, bufs)
}
