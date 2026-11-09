package tilebridge

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/tileir"
)

// referenceRow evaluates k in float64 from its description alone. It never
// sees CUDA source or a Tile IR module, so it can judge both. It returns
// each output, rows by D, by name.
func referenceRow(k RowKernel, inputs map[string][]float32, rows int) (map[string][]float64, error) {
	if len(k.Outputs) == 0 {
		return nil, fmt.Errorf("tilebridge: row kernel %s has no outputs", k.Name)
	}
	d := k.D
	outs := make(map[string][]float64, len(k.Outputs))
	for _, o := range k.Outputs {
		outs[o.Name] = make([]float64, rows*d)
	}
	for r := range rows {
		env := make(map[string][]float64)
		for _, in := range k.Inputs {
			buf, ok := inputs[in.buffer()]
			if !ok {
				return nil, fmt.Errorf("tilebridge: reference: missing input %s", in.buffer())
			}
			col := make([]float64, d)
			for c := range col {
				var i int
				switch in.Kind {
				case RowData:
					i = r*d + c + in.Offset
				case ColVector:
					i = c + in.Offset
				case RowScalar:
					i = r + in.Offset
				case Scalar:
					i = in.Offset
				default:
					return nil, fmt.Errorf("tilebridge: reference: input %s has kind %d", in.Name, in.Kind)
				}
				if i < 0 || i >= len(buf) {
					return nil, fmt.Errorf("tilebridge: reference: input %s index %d out of range", in.Name, i)
				}
				col[c] = float64(buf[i])
			}
			env[in.Name] = col
		}
		for _, v := range k.Values {
			col := make([]float64, d)
			args := make([]float64, len(v.Args))
			for c := range col {
				for i, a := range v.Args {
					x, ok := env[a]
					if !ok {
						return nil, fmt.Errorf("tilebridge: reference: unbound argument %q", a)
					}
					args[i] = x[c]
				}
				col[c] = v.Body.eval64(args)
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
				return nil, fmt.Errorf("tilebridge: reference: unsupported reduction %q", v.Reduce)
			}
			env[v.Name] = col
		}
		for _, o := range k.Outputs {
			col, ok := env[o.Value]
			if !ok {
				return nil, fmt.Errorf("tilebridge: reference: unbound output %q", o.Value)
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
func (l Lambda) eval64(args []float64) float64 {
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
		return float64(BF16.Round(float32(a)))
	case "e4m3":
		return float64(E4M3.Round(float32(a)))
	}
	panic("unreachable: lambda operator " + n.op)
}

// EvalTileIRReference interprets a row kernel module from its operations
// alone, one tile block per row for M rows of K columns. inputs maps buffer
// names to contents; the first parameter is the output and is returned.
// N and eps are unused: the module carries its own constants.
//
// See evalModule for what the interpreter does and does not see.
func EvalTileIRReference(mod *tileir.Module, inputs map[string][]float32, M, N, K int, eps float32) ([]float32, error) {
	if mod == nil || len(mod.Functions) == 0 || len(mod.Functions[0].Params) == 0 {
		return nil, fmt.Errorf("tilebridge: empty TileIR module")
	}
	if M <= 0 || K <= 0 {
		return nil, fmt.Errorf("tilebridge: invalid dimensions M=%d, K=%d", M, K)
	}
	bufs := make(map[string][]float32, len(inputs)+1)
	for k, v := range inputs {
		bufs[k] = v
	}
	out := make([]float32, M*K)
	for i := range out {
		out[i] = float32(math.NaN())
	}
	name := mod.Functions[0].Params[0].Name[1:]
	bufs[name] = out
	if err := evalModule(mod, [3]int{M, 1, 1}, bufs); err != nil {
		return nil, err
	}
	return out, nil
}
