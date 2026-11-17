package main

import (
	"strings"
	"testing"

	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
	tensorparallel "github.com/tmc/lib/nvidia/x/ir/lower"
)

// TestTPPlansBindable checks that Llama-3-8B's sharded decode plans use
// only the kernels tpDecoder.bindPlan launches: skinny gemms without a
// split-K workspace and row kernels, for every TP degree and fusion.
// TP=8 shards because SwiGLU runs in the gate·up gemm's epilogue: as a
// row kernel over 14336/8 = 1792 columns it would need a width the
// generator's row kernels do not support (above 1024, a multiple of 512).
func TestTPPlansBindable(t *testing.T) {
	l := llama8B()
	for _, tp := range []int{1, 2, 4, 8} {
		for _, fusion := range []tensorparallel.Fusion{tensorparallel.FuseNone, tensorparallel.FuseReduceAdd} {
			p, err := tensorparallel.Shard(l, tensorparallel.Options{TP: tp, Fusion: fusion})
			if err != nil {
				t.Fatal(err)
			}
			for _, rp := range p.Ranks {
				for _, pl := range []*cudalower.Plan{rp.AttnIn, rp.OProj, rp.FFN} {
					for _, k := range pl.Kernels {
						switch {
						case k.GEMM != nil:
							if k.GEMM.WorkspaceBytes() > 0 {
								t.Errorf("tp %d %s: %s needs a split-k workspace", tp, pl.Name, k.GEMM.Name)
							}
						case k.Row != nil:
						default:
							t.Errorf("tp %d %s: kernel %+v is neither a skinny gemm nor a row kernel", tp, pl.Name, k)
						}
					}
				}
			}
		}
	}
}

func llama8B() tensorparallel.Layer {
	return tensorparallel.Layer{Hidden: 4096, Heads: 32, KVHeads: 8, HeadDim: 128, Intermediate: 14336, Eps: 1e-5,
		QKVOut: cudalower.BF16, AttnDType: cudalower.F32}
}

func TestTPBenchVariant(t *testing.T) {
	for _, tt := range []struct {
		ranks, devices int
		mode, ar       string
		want           string
	}{
		{2, 1, "serial", "device", "/tp=2/devices=1/mode=serial/allreduce=device"},
		{2, 1, "serial", "fused", "/tp=2/devices=1/mode=serial/allreduce=fused"},
		{2, 2, "serial", "nccl", "/tp=2/devices=2/mode=serial/allreduce=nccl"},
		{4, 1, "green", "device", "/tp=4/devices=1/mode=green/allreduce=device"},
	} {
		if got := tpBenchVariant(tt.ranks, tt.devices, tt.mode, tt.ar); got != tt.want {
			t.Errorf("tpBenchVariant(%d, %d, %q, %q) = %q, want %q", tt.ranks, tt.devices, tt.mode, tt.ar, got, tt.want)
		}
	}
	var out strings.Builder
	err := runBenchmark(&out, weightBF16, tpBenchVariant(2, 1, "serial", "device"), []int32{1, 2}, 2, 1, 16, func() {}, func(int32, int) (int32, error) { return 1, nil })
	if err != nil {
		t.Fatal(err)
	}
	for _, line := range strings.Split(strings.TrimSpace(out.String()), "\n") {
		if !strings.HasPrefix(line, "BenchmarkLlama32_1B/backend=cuda/weights=bf16/tp=2/devices=1/mode=serial/allreduce=device/gen_tokens=") {
			t.Errorf("benchmark line %q lacks the TP keys", line)
		}
	}
}
