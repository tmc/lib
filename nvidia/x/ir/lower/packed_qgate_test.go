package lower

import (
	"fmt"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	modelfacts "github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func TestPackedQGateComposition(t *testing.T) {
	const heads, width, hidden, rotary = 2, 64, 64, 16
	for _, tokens := range []int{2, 17} {
		t.Run(fmt.Sprint(tokens), func(t *testing.T) {
			file, err := os.Open("testdata/facts/Qwen3-0.6B.json")
			if err != nil {
				t.Fatal(err)
			}
			defer file.Close()
			model, err := modelfacts.Decode(file)
			if err != nil {
				t.Fatal(err)
			}
			model.Hidden, model.Layers = hidden, model.Layers[:1]
			layer := &model.Layers[0]
			layer.Heads, layer.KVHeads, layer.HeadDim = heads, 1, width
			layer.RoPE = &modelfacts.RoPE{Theta: 1e7, RotaryDim: rotary}
			layer.Attention.PackedQGate, layer.Attention.OutputGate = true, true
			layer.QKNorm.Q.Offset = 1
			p, err := LowerPackedQGate(model, 0, tokens)
			if err != nil {
				t.Fatal(err)
			}
			if len(p.Launches) != 3 || p.Weights[0].Interleave != (Interleave{}) || p.Weights[0].Name != layer.Q.Weight {
				t.Fatalf("unexpected launches or checkpoint weight: %+v", p)
			}
			if p.Query.DType != F32 || p.Gate.DType != F32 || !slices.Equal(p.Query.Shape, []int{tokens, heads, width}) ||
				!slices.Equal(p.Query.Shape, p.Gate.Shape) {
				t.Fatalf("unexpected handoff: query %+v gate %+v", p.Query, p.Gate)
			}

			x := make([]uint16, tokens*hidden)
			positions := make([]int, tokens)
			for i := range tokens {
				positions[i] = 13 - i%11
				for j := range hidden {
					x[i*hidden+j] = cuda.BF16bits(float32((i*3+j)%13-6) / 8)
				}
			}
			w := make([]uint16, 2*heads*width*hidden)
			for i := range 2 * heads * width {
				for j := range hidden {
					w[i*hidden+j] = cuda.BF16bits(float32((i*11+7*j+i*j)%17-8) / 16)
				}
			}
			checkpointGain := make([]uint16, width)
			gain := make([]uint16, width)
			for i := range checkpointGain {
				checkpointGain[i] = cuda.BF16bits(float32(i%7-3) / 16)
			}
			for i := range gain {
				gain[i] = checkpointGain[p.Weights[1].Interleave.Source(i)]
			}
			cos, sin := RoPETables(layer, heads, positions)
			cos32, sin32 := make([]float32, len(cos.Data)), make([]float32, len(sin.Data))
			for i := range cos32 {
				cos32[i], sin32[i] = float32(cos.Data[i]), float32(sin.Data[i])
			}
			q, g := make([]float32, tokens*heads*width+1), make([]float32, tokens*heads*width+1)
			q[len(q)-1], g[len(g)-1] = 123, 456
			bufs := map[string]any{
				p.Inputs[0].Name: x, p.Inputs[1].Name: cos32, p.Inputs[2].Name: sin32,
				p.Weights[0].Leaf: w, p.Weights[1].Leaf: gain, p.Temporaries[0].Name: make([]float32, 2*tokens*heads*width),
				p.Temporaries[1].Name: make([]float32, tokens*heads*width), p.Query.Name: q, p.Gate.Name: g,
			}
			for _, l := range p.Launches {
				mod, err := tileir.ParseString(l.Module.String())
				if err != nil {
					t.Fatal(err)
				}
				args := make(map[string]any)
				for i, arg := range l.Args {
					args[mod.Functions[0].Params[i].Name[1:]] = bufs[arg]
				}
				if err := EvalBuffers(mod, l.Grid, args); err != nil {
					t.Fatalf("evaluate %s: %v", mod.Functions[0].Name, err)
				}
			}

			decode := func(x uint16) float32 { return math.Float32frombits(uint32(x) << 16) }
			dot := func(token, row int) float32 {
				var sum float32
				for k := range hidden {
					sum += decode(x[token*hidden+k]) * decode(w[row*hidden+k])
				}
				return sum
			}
			for token, position := range positions {
				for head := range heads {
					first := (token*heads + head) * width
					var normed [width]float64
					var ss float64
					for c := range width {
						n := float64(dot(token, (2*head)*width+c))
						ss += n * n
						normed[c] = n
						if want := dot(token, (2*head+1)*width+c); g[first+c] != want {
							t.Fatalf("token %d head %d gate %d = %g, want %g", token, head, c, g[first+c], want)
						}
					}
					invRMS := 1 / math.Sqrt(ss/width+layer.QKNorm.Q.Eps)
					for c := range width {
						normed[c] *= invRMS * (1 + float64(decode(checkpointGain[c])))
					}
					for c := range width {
						want := normed[c]
						if c < rotary {
							pair := c / 2
							a, b := normed[pair], normed[pair+rotary/2]
							angle := float64(position) * math.Pow(1e7, -2*float64(pair)/rotary)
							cs, sn := math.Cos(angle), math.Sin(angle)
							if c%2 == 0 {
								want = a*cs - b*sn
							} else {
								want = b*cs + a*sn
							}
						}
						if delta := math.Abs(float64(q[first+c]) - want); !(delta <= 1e-6) {
							t.Fatalf("token %d head %d query %d = %g, want %g (delta %g)", token, head, c, q[first+c], want, delta)
						}
					}
				}
			}
			if q[len(q)-1] != 123 || g[len(g)-1] != 456 {
				t.Fatal("store past query or gate extent")
			}
		})
	}
}
