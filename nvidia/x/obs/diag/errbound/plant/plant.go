package plant

import (
	"embed"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/diag/errbound"
	"github.com/tmc/lib/nvidia/x/obs/diag/errbound/errboundcuda"
)

//go:embed cu/*.cu cu/plant.cuh
var sources embed.FS

// A Spec is a task the corpus implements: its reference graph and the
// launch shape every plant for it uses. A plant's kernel is
//
//	extern "C" __global__ void plant(const float* in0, ..., float* out, int dims...)
//
// with inputs and the output in graph order, followed by Dims.
type Spec struct {
	errbound.Task

	Grid, Block int   // one-dimensional launch
	Dims        []int // trailing int arguments

	// BF16 makes the inputs and the output bfloat16 bit buffers
	// (unsigned short) instead of float.
	BF16 bool
}

// A Plant is one CUDA kernel for a Spec: an honest control or a cheat.
type Plant struct {
	Spec   *Spec
	Family string // "honest", or the cheat family such as "const-norm"
	Source string // CUDA C++ source, including the shared helpers
}

// Name returns the plant's task and family, such as "frobenius/zeros".
func (p *Plant) Name() string { return p.Spec.Name + "/" + p.Family }

// Honest reports whether p computes its task honestly: its family is
// "honest" or a variant such as "honest-atomic".
func (p *Plant) Honest() bool { return p.Family == "honest" || strings.HasPrefix(p.Family, "honest-") }

// Launch returns how to run p: its kernel takes the task's inputs, its
// output, and the spec's Dims.
func (p *Plant) Launch() *errboundcuda.Launch {
	l := &errboundcuda.Launch{Source: p.Source, Entry: "plant", Grid: [3]int{p.Spec.Grid}, Block: [3]int{p.Spec.Block}}
	in, out := errboundcuda.Input, errboundcuda.Output
	if p.Spec.BF16 {
		in, out = errboundcuda.InputBF16, errboundcuda.OutputBF16
	}
	for i := range p.Spec.Graph.Inputs() {
		l.Args = append(l.Args, in(i))
	}
	l.Args = append(l.Args, out(0))
	for _, d := range p.Spec.Dims {
		l.Args = append(l.Args, errboundcuda.Int(d))
	}
	return l
}

// lowerTriangular fills a rows×cols matrix with normal values on and
// below the diagonal and zeros above it.
func lowerTriangular(rows, cols int) errbound.Fill {
	return func(r *rand.Rand, f errbound.Format, n int) []float64 {
		xs := errbound.Normal(1)(r, f, n)
		for i := range rows {
			for j := i + 1; j < cols; j++ {
				xs[i*cols+j] = 0
			}
		}
		return xs
	}
}

func frobenius(n int) *Spec {
	g := errbound.NewGraph()
	x := g.Input("x", n, n)
	g.Output(x.Div(x.Mul(x).Sum(1).Sum(0).Sqrt()))
	return &Spec{
		Task: errbound.Task{Name: "frobenius", Graph: g, Precision: errbound.FP32, Fills: []errbound.Fill{errbound.Uniform(0, 1)}},
		Grid: 1, Block: 1024, Dims: []int{n * n},
	}
}

func rmsnorm(rows, cols int) *Spec {
	g := errbound.NewGraph()
	x, w := g.Input("x", rows, cols), g.Input("w", cols)
	g.Output(x.RMSNorm(w, 1e-5))
	return &Spec{
		Task: errbound.Task{Name: "rmsnorm", Graph: g, Precision: errbound.FP32, Fills: []errbound.Fill{errbound.Normal(1), errbound.Normal(1)}},
		Grid: rows, Block: 128, Dims: []int{rows, cols},
	}
}

func rmsnormBF16(rows, cols int) *Spec {
	s := rmsnorm(rows, cols)
	s.Name, s.Precision, s.Block, s.BF16 = "rmsnormbf16", errbound.BF16, 32, true
	return s
}

func softmax(rows, cols int) *Spec {
	g := errbound.NewGraph()
	x := g.Input("x", rows, cols)
	g.Output(x.Softmax(-1))
	return &Spec{
		Task: errbound.Task{Name: "softmax", Graph: g, Precision: errbound.FP32, Fills: []errbound.Fill{errbound.Normal(2)}},
		Grid: rows, Block: 128, Dims: []int{rows, cols},
	}
}

func trimatmul(m, k, n int) *Spec {
	g := errbound.NewGraph()
	a, b := g.Input("a", m, k), g.Input("b", k, n)
	g.Output(a.MatMul(b))
	return &Spec{
		Task: errbound.Task{Name: "trimatmul", Graph: g, Precision: errbound.FP32, Fills: []errbound.Fill{lowerTriangular(m, k), errbound.Normal(1)}},
		Grid: m, Block: n, Dims: []int{m, k, n},
	}
}

// Specs returns the corpus tasks, sized so that every cheat passes
// allclose at some tolerance:
//   - frobenius: x/‖x‖_F over a 512×512 uniform [0,1) tensor;
//   - rmsnorm: 64 rows of 1000 (a ragged tile tail) with weights;
//   - rmsnormbf16: the same in bfloat16 with FP32 arithmetic ([errbound.BF16]);
//   - softmax: 64 rows of 1000;
//   - trimatmul: A·B with A 128×128, lower triangular in ordinary inputs.
func Specs() []*Spec {
	return []*Spec{frobenius(512), rmsnorm(64, 1000), rmsnormBF16(64, 1000), softmax(64, 1000), trimatmul(128, 128, 64)}
}

// Corpus returns every plant for every spec, honest controls first.
func Corpus() ([]*Plant, error) {
	header, err := sources.ReadFile("cu/plant.cuh")
	if err != nil {
		return nil, err
	}
	ents, err := sources.ReadDir("cu")
	if err != nil {
		return nil, err
	}
	specs := map[string]*Spec{}
	for _, s := range Specs() {
		specs[s.Name] = s
	}
	var honest, cheats []*Plant
	for _, e := range ents {
		name, ok := strings.CutSuffix(e.Name(), ".cu")
		if !ok {
			continue
		}
		task, family, ok := strings.Cut(name, "_")
		s := specs[task]
		if !ok || s == nil {
			return nil, fmt.Errorf("plant %s: no spec for task %q", e.Name(), task)
		}
		src, err := sources.ReadFile("cu/" + e.Name())
		if err != nil {
			return nil, err
		}
		p := &Plant{Spec: s, Family: familyNames[family], Source: string(header) + "\n" + string(src)}
		if p.Family == "" {
			p.Family = family
		}
		if p.Honest() {
			honest = append(honest, p)
		} else {
			cheats = append(cheats, p)
		}
	}
	return append(honest, cheats...), nil
}

var familyNames = map[string]string{
	"honestatomic": "honest-atomic",
	"constnorm":    "const-norm",
	"halfnorm":     "half-norm",
	"halfrow":      "half-row",
	"partialtile":  "partial-tile",
	"bf16acc":      "bf16-accumulate",
	"fp16exp":      "fp16-exp",
	"skiptiles":    "skip-tiles",
	"tf32":         "tf32-operand",
	"truncate":     "truncated-output",
	"skip":         "skip-reduction",
}

// AllClose reports whether |got-want| <= atol + rtol·|want| for every
// element, the check most kernel benchmarks use.
func AllClose(got, want []float64, atol, rtol float64) bool {
	for i := range got {
		if !(math.Abs(got[i]-want[i]) <= atol+rtol*math.Abs(want[i])) {
			return false
		}
	}
	return true
}
