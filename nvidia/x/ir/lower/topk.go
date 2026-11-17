package lower

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/nn/moe"
	"math"
	"slices"
	"sort"
	"strings"
)

// RowTopK selects, for each row of D values, the K columns with the largest
// keys and writes their indices (I32 [rows, K], best first, ties to the
// lower column) and weights (F32 [rows, K]). One warp owns a row.
//
// A key of -inf masks its column, and a NaN key is never selected either.
// When a row has fewer than K other keys, the slots past them get id -1
// and weight 0 and do not count toward Normalize's sum; [ExpertAlign]
// routes id -1 to no expert.
//
// With x the row and b the optional per-column bias:
//
//	score = Score(x)            e.g. (sigmoid (mul $0 0.1767766952966369))
//	key   = Key(score, b)       e.g. (add $0 $1)
//	weight = score at the chosen columns, then, with Normalize,
//	         weight / (Σ weights + Eps) · Scale
//
// which is Moe8's biased sigmoid top-8 routing
// (moe8_decode_layer/reference.py:418-424, 462-463): the bias picks experts
// but the weights come from the unbiased scores.
type RowTopK struct {
	Name      string
	D, K      int
	X         DType  // F32 or BF16 rows of D values, contiguous
	Bias      DType  // 0 for none, else F32 or BF16 [D]
	Score     Lambda // $0 = x; zero value means $0
	Key       Lambda // $0 = score, $1 = bias; zero value means $0
	Normalize bool
	Eps       float32
	Scale     float32 // 0 means 1
}

func (k RowTopK) norm() (RowTopK, error) {
	if !cIdent(k.Name) {
		return k, fmt.Errorf("row topk: bad name %q", k.Name)
	}
	if k.D < 32 || k.D > 1024 || k.D%32 != 0 || k.K < 1 || k.K > 32 || k.K > k.D {
		return k, fmt.Errorf("row topk %s: unsupported D %d, K %d", k.Name, k.D, k.K)
	}
	if k.X != F32 && k.X != BF16 || k.Bias != 0 && k.Bias != F32 && k.Bias != BF16 {
		return k, fmt.Errorf("row topk %s: bad dtypes", k.Name)
	}
	if k.Score.root == nil {
		k.Score = Identity
	}
	if k.Key.root == nil {
		k.Key = Identity
	}
	if k.Score.Arity() > 1 || k.Key.Arity() > 2 || k.Key.Arity() == 2 && k.Bias == 0 {
		return k, fmt.Errorf("row topk %s: score takes $0, key takes $0 and the bias $1", k.Name)
	}
	if k.Scale == 0 {
		k.Scale = 1
	}
	return k, nil
}

func (k RowTopK) params() []string {
	p := []string{"int rows", "const " + k.X.cType() + "* __restrict__ x"}
	if k.Bias != 0 {
		p = append(p, "const "+k.Bias.cType()+"* __restrict__ bias")
	}
	return append(p, "int32_t* __restrict__ ids", "float* __restrict__ weights")
}

// Grid returns the launch grid and block for rows rows (8 rows per block).
func (k RowTopK) Grid(rows int) (grid, block [3]int) {
	return [3]int{(rows + 7) / 8, 1, 1}, [3]int{256, 1, 1}
}

// CUDA returns the kernel source.
func (k RowTopK) CUDA() (string, error) {
	k, err := k.norm()
	if err != nil {
		return "", err
	}
	return moe.CUDALowerTopKOpts{
		Name:      k.Name,
		D:         k.D,
		K:         k.K,
		X:         moe.CUDALowerDType(k.X),
		Bias:      moe.CUDALowerDType(k.Bias),
		Score:     k.Score.String(),
		Key:       k.Key.String(),
		ScoreCUDA: func(a0 string) (string, error) { return k.Score.CUDA(a0) },
		KeyCUDA:   func(a0, a1 string) (string, error) { return k.Key.CUDA(a0, a1) },
		Normalize: k.Normalize,
		Eps:       k.Eps,
		Scale:     k.Scale,
		Params:    k.params(),
	}.CUDA()
}

// Launcher returns void Name_launch(<params...>, cudaStream_t stream).
func (k RowTopK) Launcher() (string, error) {
	if _, err := k.norm(); err != nil {
		return "", err
	}
	return launcher(k.Name, k.params(), func(b *strings.Builder) {
		b.WriteString("    const dim3 grid((rows + 7) / 8), block(256);\n")
	}), nil
}

// Source returns [Prelude], the kernel and its launcher.
func (k RowTopK) Source() (string, error) {
	src, err := k.CUDA()
	if err != nil {
		return "", err
	}
	l, err := k.Launcher()
	if err != nil {
		return "", err
	}
	return Prelude + "\n" + src + "\n" + l, nil
}

// Reference computes ids and weights for rows rows of x (values as FP32).
func (k RowTopK) Reference(rows int, x, bias []float32) (ids []int32, weights []float32, err error) {
	k, err = k.norm()
	if err != nil {
		return nil, nil, err
	}
	if len(x) != rows*k.D || k.Bias != 0 && len(bias) != k.D {
		return nil, nil, fmt.Errorf("row topk %s reference: bad inputs", k.Name)
	}
	for r := 0; r < rows; r++ {
		cols := make([]int, k.D)
		sc := make([]float32, k.D)
		key := make([]float32, k.D)
		for c := range cols {
			cols[c] = c
			sc[c] = k.Score.Eval(x[r*k.D+c])
			b := float32(0)
			if k.Bias != 0 {
				b = bias[c]
			}
			key[c] = k.Key.Eval(sc[c], b)
		}
		// -inf and NaN keys are never selected.
		cols = slices.DeleteFunc(cols, func(c int) bool { return !(key[c] > float32(math.Inf(-1))) })
		sort.SliceStable(cols, func(i, j int) bool { return key[cols[i]] > key[cols[j]] })
		cols = cols[:min(k.K, len(cols))]
		var total float32
		for _, c := range cols {
			total += sc[c]
		}
		for _, c := range cols {
			w := sc[c]
			if k.Normalize {
				w = w / (total + k.Eps) * k.Scale
			}
			ids = append(ids, int32(c))
			weights = append(weights, w)
		}
		for range k.K - len(cols) {
			ids = append(ids, -1)
			weights = append(weights, 0)
		}
	}
	return ids, weights, nil
}
