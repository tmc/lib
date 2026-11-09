package tilebridge

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph"
	"github.com/tmc/lib/nvidia/x/tileir"
)

func normalizedFixture(op string, shape egraph.TileNormalizedProjection) *egraph.Expr {
	names := []string{"x", "norm", "eps", "projection"}
	if strings.HasSuffix(op, "qkv_split") {
		names = []string{"x", "norm", "eps", "query", "key", "value"}
	}
	expr := &egraph.Expr{Op: op, Data: shape}
	for _, n := range names {
		expr.Children = append(expr.Children, egraph.NewLeafNode(n))
	}
	return expr
}

func projectionInputs(s egraph.TileNormalizedProjection, split bool, zero bool) [][]float32 {
	x := make([]float32, s.M*s.K)
	norm := make([]float32, s.K)
	for j := range x {
		if !zero {
			x[j] = float32((j*13+5)%31-15)/7 + float32(j/s.K)/11
		}
	}
	for j := range norm {
		norm[j] = float32(j%9-4)/5 + 0.3
	}
	buffers := [][]float32{x, norm}
	count := 1
	if split {
		count = 3
	}
	for p := 0; p < count; p++ {
		w := make([]float32, s.K*s.N)
		for j := range w {
			w[j] = float32((j*7+p*11+3)%37-18) / 17
		}
		buffers = append(buffers, w)
	}
	out := make([]float32, s.M*s.N)
	for j := range out {
		out[j] = float32(math.NaN())
	}
	return append(buffers, out)
}

func projectionMatches(buffers [][]float32, want []float64) bool {
	got := buffers[len(buffers)-1]
	for j, v := range got {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || math.Abs(float64(v)-want[j]) > 2e-5+2e-5*math.Abs(want[j]) {
			return false
		}
	}
	return true
}

// projectionOracle is a scalar float64 specification over row-major matrices.
// It does not inspect lowering code, generated source, or the SSA evaluator.
func projectionOracle(x, norm []float32, weights [][]float32, m, n, k int, eps float32) []float64 {
	out := make([]float64, m*n)
	for r := 0; r < m; r++ {
		var squares float64
		for a := 0; a < k; a++ {
			v := float64(x[r*k+a])
			squares += v * v
		}
		scale := 1 / math.Sqrt(squares/float64(k)+float64(eps))
		for c := 0; c < n; c++ {
			sums := make([]float64, len(weights))
			for p, w := range weights {
				for a := 0; a < k; a++ {
					sums[p] += float64(x[r*k+a]) * scale * float64(norm[a]) * float64(w[a*n+c])
				}
			}
			out[r*n+c] = sums[0]
			if len(sums) == 3 {
				out[r*n+c] = sums[0] + (sums[1] + sums[2])
			}
		}
	}
	return out
}

// runProjection interprets mod with [evalModule] on buffers, which hold the
// pointer parameters in order, and eps.
func runProjection(mod *tileir.Module, grid [3]uint32, buffers [][]float32, eps float32) error {
	params := mod.Functions[0].Params
	bufs := make(map[string][]float32, len(params))
	for j, p := range params {
		name := strings.TrimPrefix(p.Name, "%")
		if j < len(buffers) {
			bufs[name] = buffers[j]
		} else {
			bufs[name] = []float32{eps}
		}
	}
	return evalModule(mod, [3]int{int(grid[0]), int(grid[1]), int(grid[2])}, bufs)
}

func TestNormalizedProjectionEncodedSemantics(t *testing.T) {
	for _, op := range []string{"tile_rmsnorm_proj", "fused_rmsnorm_proj", "tile_rmsnorm_qkv", "fused_rmsnorm_qkv", "tile_rmsnorm_qkv_split", "fused_rmsnorm_qkv_split"} {
		for _, s := range []egraph.TileNormalizedProjection{{M: 1, N: 1, K: 1}, {M: 2, N: 17, K: 15}, {M: 3, N: 65, K: 17}, {M: 17, N: 19, K: 65}, {M: 2, N: 33, K: 128}} {
			for _, eps := range []float32{1e-5, 0.25, 3} {
				for _, zero := range []bool{false, true} {
					mod, err := NormalizedProjectionToTileIR(normalizedFixture(op, s), "")
					if err != nil {
						t.Fatal(err)
					}
					wire, err := mod.EncodeBytecode()
					if err != nil {
						t.Fatal(err)
					}
					decoded, err := tileir.DecodeBytecodeBytes(wire)
					if err != nil {
						t.Fatal(err)
					}
					round, err := decoded.ToModule().EncodeBytecode()
					if err != nil || !bytes.Equal(wire, round) {
						t.Fatalf("roundtrip: %v", err)
					}
					split := strings.HasSuffix(op, "qkv_split")
					buffers := projectionInputs(s, split, zero)
					want := projectionOracle(buffers[0], buffers[1], buffers[2:len(buffers)-1], s.M, s.N, s.K, eps)
					grid, _ := s.Grid()
					if err := runProjection(mod, grid, buffers, eps); err != nil {
						t.Fatal(err)
					}
					if !projectionMatches(buffers, want) {
						t.Fatalf("%s shape%+v eps%g zero%v disagrees with scalar float64 oracle", op, s, eps, zero)
					}
				}
			}
		}
	}
}

func TestNormalizedProjectionAdmission(t *testing.T) {
	s := egraph.TileNormalizedProjection{M: 2, N: 17, K: 65}
	for _, tc := range []struct {
		name   string
		kernel string
		change func(*egraph.Expr)
	}{
		{"no shape", "", func(e *egraph.Expr) { e.Data = nil }},
		{"zero K", "", func(e *egraph.Expr) { e.Data = egraph.TileNormalizedProjection{M: 1, N: 1, K: 0} }},
		{"excessive K", "", func(e *egraph.Expr) { e.Data = egraph.TileNormalizedProjection{M: 1, N: 1, K: 1 << 20} }},
		{"grid y limit", "", func(e *egraph.Expr) { e.Data = egraph.TileNormalizedProjection{M: 65536, N: 1, K: 1} }},
		{"negative M", "", func(e *egraph.Expr) { e.Data = egraph.TileNormalizedProjection{M: -1, N: 1, K: 1} }},
		{"excessive size", "", func(e *egraph.Expr) { e.Data = egraph.TileNormalizedProjection{M: 1 << 20, N: 2, K: 1} }},
		{"missing operand", "", func(e *egraph.Expr) { e.Children = e.Children[:3] }},
		{"composite operand", "", func(e *egraph.Expr) { e.Children[0].Children = []*egraph.Expr{{Op: "nested"}} }},
		{"literal epsilon", "", func(e *egraph.Expr) { e.Children[2] = egraph.NewLeafNode(0.1) }},
		{"identifier", "bad-name", func(*egraph.Expr) {}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			e := normalizedFixture("tile_rmsnorm_proj", s)
			tc.change(e)
			if _, err := NormalizedProjectionToTileIR(e, tc.kernel); err == nil {
				t.Fatal("invalid typed contract accepted")
			}
		})
	}
}

// TestNormalizedProjectionRefusesComposites checks that SwiGLU composites,
// with or without a normalized projection inside, are refused.
func TestNormalizedProjectionRefusesComposites(t *testing.T) {
	ops := []string{"tile_rmsnorm_gemv_swiglu", "fused_rmsnorm_swiglu", "tile_rmsnorm_swiglu", "fused_rmsnorm_gemv_swiglu"}
	var exprs []*egraph.Expr
	for _, op := range ops {
		exprs = append(exprs, &egraph.Expr{Op: op})
	}
	norm := egraph.NewNodeExpr("rmsnorm", egraph.NewLeafNode("x"), egraph.NewLeafNode("norm"), egraph.NewLeafNode("eps"))
	for _, op := range []string{"tile_swiglu", "fused_swiglu"} {
		for _, input := range []*egraph.Expr{norm, egraph.NewNodeExpr("gemv", norm, egraph.NewLeafNode("projection")), normalizedFixture("tile_rmsnorm_proj", egraph.TileNormalizedProjection{M: 2, N: 17, K: 65})} {
			exprs = append(exprs, egraph.NewNodeExpr(op, input, egraph.NewLeafNode("gate"), egraph.NewLeafNode("up"), egraph.NewLeafNode("down")))
		}
	}
	for _, e := range exprs {
		if _, err := NormalizedProjectionToTileIR(e, ""); !errors.Is(err, ErrUnsupported) {
			t.Errorf("NormalizedProjectionToTileIR(%s) = %v, want ErrUnsupported", e.Op, err)
		}
	}
}

func TestNormalizedProjectionABI(t *testing.T) {
	mod, err := NormalizedProjectionToTileIR(normalizedFixture("tile_rmsnorm_qkv_split", egraph.TileNormalizedProjection{M: 3, N: 65, K: 17}), "")
	if err != nil {
		t.Fatal(err)
	}
	fn := mod.Functions[0]
	want := []string{"%X", "%W_norm", "%W_q", "%W_k", "%W_v", "%Out", "%eps"}
	if len(fn.Params) != len(want) {
		t.Fatal("ABI arity")
	}
	for j, p := range fn.Params {
		if p.Name != want[j] {
			t.Fatalf("param%d %s", j, p.Name)
		}
	}
}

func TestNormalizedProjectionCausalOmissions(t *testing.T) {
	s := egraph.TileNormalizedProjection{M: 3, N: 65, K: 65}
	for _, mutant := range []string{"normalization", "elementwise rsqrt", "epsilon", "normalization weights", "projection weights", "wrong axis", "first reduction tile", "first output tile", "missing row", "missing store", "layout stride", "split only Q"} {
		t.Run(mutant, func(t *testing.T) {
			mod, err := NormalizedProjectionToTileIR(normalizedFixture("tile_rmsnorm_qkv_split", s), "")
			if err != nil {
				t.Fatal(err)
			}
			fn := mod.Functions[0]
			defs := make(map[string]*tileir.Operation)
			for _, op := range fn.Operations {
				for _, r := range op.Results {
					defs[r] = op
				}
			}
			var root func(string) string
			root = func(v string) string {
				op := defs[v]
				if op == nil {
					return v
				}
				switch op.OpCode {
				case "cuda_tile.offset", "cuda_tile.reshape", "cuda_tile.broadcast":
					return root(op.Operands[0])
				}
				return ""
			}
			zero := ""
			inv := ""
			loads := make(map[string]string)
			for _, op := range fn.Operations {
				if op.OpCode == "cuda_tile.constant" && op.Attributes == "{value = 0}" && op.TypeVal.(*tileir.TileType).ElementType.Kind() == tileir.KindFloat32 {
					zero = op.Results[0]
				}
				if op.OpCode == "cuda_tile.rsqrt" {
					inv = op.Results[0]
				}
				if op.OpCode == "cuda_tile.load_ptr_tko" {
					loads[op.Results[0]] = root(op.Operands[0])
				}
			}
			changed := false
			grid, _ := s.Grid()
			switch mutant {
			case "normalization":
				op := defs[inv]
				op.OpCode = "cuda_tile.constant"
				op.Operands = nil
				op.Attributes = "{value = 1.0}"
				changed = true
			case "elementwise rsqrt":
				squares := make(map[string]string)
				for _, op := range fn.Operations {
					if op.OpCode == "cuda_tile.mulf" && op.Operands[0] == op.Operands[1] {
						squares[op.Operands[0]] = op.Results[0]
					}
				}
				var edited []*tileir.Operation
				for _, op := range fn.Operations {
					if op.OpCode == "cuda_tile.mulf" && op.Operands[1] == inv {
						name := op.Results[0] + "_elementwise_inverse"
						edited = append(edited, &tileir.Operation{OpCode: "cuda_tile.rsqrt", Results: []string{name}, Operands: []string{squares[op.Operands[0]]}, TypeVal: op.TypeVal})
						op.Operands[1] = name
						changed = true
					}
					edited = append(edited, op)
				}
				fn.Operations = edited
			case "epsilon":
				denom := defs[defs[inv].Operands[0]]
				denom.Operands[1] = zero
				changed = true
			case "normalization weights", "projection weights":
				for _, op := range fn.Operations {
					if op.OpCode == "cuda_tile.mulf" {
						base := loads[op.Operands[1]]
						if mutant == "normalization weights" && base == "%W_norm" || mutant == "projection weights" && (base == "%W_q" || base == "%W_k" || base == "%W_v") {
							op.OpCode = "cuda_tile.addf"
							op.Operands[1] = zero
							changed = true
						}
					}
				}
			case "first reduction tile":
				mean := defs[defs[defs[inv].Operands[0]].Operands[0]]
				sum := mean.Operands[0]
				for k := s.K; k > 16; k-- {
					sum = defs[sum].Operands[0]
				}
				mean.Operands[0] = sum
				changed = true
			case "wrong axis":
				// Change X's row base to column*inputWidth. The pointer-formation
				// check must reject even inactive addresses before dereference masks.
				var col string
				for _, op := range fn.Operations {
					if op.OpCode == "cuda_tile.cmpi" {
						col = op.Operands[0]
						break
					}
				}
				for _, op := range fn.Operations {
					if op.OpCode == "cuda_tile.load_ptr_tko" && root(op.Operands[0]) == "%X" {
						offset := defs[op.Operands[0]]
						safe := defs[offset.Operands[1]]
						add := defs[safe.Operands[1]]
						rowBase := defs[add.Operands[0]]
						rowBase.Operands[0] = col
						changed = true
						break
					}
				}
			case "first output tile":
				grid[0] = 1
				changed = true
			case "missing row":
				grid[1] = 1
				changed = true
			case "missing store":
				for j, op := range fn.Operations {
					if op.OpCode == "cuda_tile.store_ptr_tko" {
						fn.Operations = append(fn.Operations[:j], fn.Operations[j+1:]...)
						changed = true
						break
					}
				}
			case "layout stride":
				seen := make(map[*tileir.Operation]bool)
				for _, op := range fn.Operations {
					if op.OpCode == "cuda_tile.load_ptr_tko" && (root(op.Operands[0]) == "%W_q" || root(op.Operands[0]) == "%W_k" || root(op.Operands[0]) == "%W_v") {
						offset := defs[op.Operands[0]]
						safe := defs[offset.Operands[1]]
						add := defs[safe.Operands[1]]
						step := defs[add.Operands[0]]
						if seen[step] {
							continue
						}
						seen[step] = true
						var k int
						fmt.Sscanf(step.Attributes, "{value = %d}", &k)
						step.Attributes = fmt.Sprintf("{value = %d}", k/s.N)
						changed = true
					}
				}
			case "split only Q":
				for _, op := range fn.Operations {
					if op.OpCode == "cuda_tile.store_ptr_tko" {
						sum := defs[op.Operands[1]]
						sum.Operands[1] = zero
						changed = true
					}
				}
			}
			if !changed {
				t.Fatal("mutation did not edit emitted representation")
			}
			buffers := projectionInputs(s, true, false)
			eps := float32(0.25)
			want := projectionOracle(buffers[0], buffers[1], buffers[2:len(buffers)-1], s.M, s.N, s.K, eps)
			if err := runProjection(mod, grid, buffers, eps); err != nil {
				t.Logf("rejected by the interpreter: %v", err)
				return
			}
			if projectionMatches(buffers, want) {
				t.Fatal("causal omission survived independent oracle")
			}
		})
	}
}

func TestNormalizedProjectionExtractionBinding(t *testing.T) {
	g := egraph.New()
	x := g.Add(egraph.NewLeaf("x"))
	wn := g.Add(egraph.NewLeaf("norm"))
	eps := g.Add(egraph.NewLeaf("eps"))
	w := g.Add(egraph.NewLeaf("weights"))
	norm := g.Add(egraph.NewNode("rmsnorm", x, wn, eps))
	projection := g.Add(egraph.NewNode("matmul", norm, w))
	egraph.Saturate(g, egraph.TransformerTileRules(), 10)
	best, _, err := egraph.ExtractBest(g, projection, egraph.FusedMegakernelCost{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := NormalizedProjectionToTileIR(best, ""); err == nil || !strings.Contains(err.Error(), "shape metadata") {
		t.Fatalf("unbound extracted shape: %v", err)
	}
	original := best.Fingerprint()
	best.Data = egraph.TileNormalizedProjection{M: 2, N: 17, K: 65}
	if best.Fingerprint() == original {
		t.Fatal("shape missing from expression fingerprint")
	}
	mod, err := NormalizedProjectionToTileIR(best, "")
	if err != nil {
		t.Fatal(err)
	}
	wire, err := mod.EncodeBytecode()
	if err != nil {
		t.Fatal(err)
	}
	best.Data = egraph.TileNormalizedProjection{M: 2, N: 19, K: 65}
	other, err := NormalizedProjectionToTileIR(best, "")
	if err != nil {
		t.Fatal(err)
	}
	changed, err := other.EncodeBytecode()
	if err != nil || bytes.Equal(wire, changed) {
		t.Fatalf("shape not reflected in bytecode: %v", err)
	}
	// An unfused expression with a literal epsilon is refused, not rebound
	// to the symbolic runtime eps parameter.
	unfused := egraph.NewNodeExpr("matmul", egraph.NewNodeExpr("rmsnorm", egraph.NewLeafNode("x"), egraph.NewLeafNode("norm"), egraph.NewLeafNode(0.1)), egraph.NewLeafNode("weights"))
	unfused.Data = egraph.TileNormalizedProjection{M: 2, N: 17, K: 65}
	if _, err := NormalizedProjectionToTileIR(unfused, ""); err == nil {
		t.Fatal("unfused literal epsilon accepted")
	}
}

func TestNormalizedProjectionConstructionBudget(t *testing.T) {
	// K=4096 is past the old K128 limit; no tensors are allocated.
	mod, err := NormalizedProjectionToTileIR(normalizedFixture("tile_rmsnorm_proj", egraph.TileNormalizedProjection{M: 1, N: 1, K: 4096}), "")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := mod.EncodeBytecode(); err != nil {
		t.Fatal(err)
	}
}
