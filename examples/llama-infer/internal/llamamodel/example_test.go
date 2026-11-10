package llamamodel_test

import (
	"fmt"
	"log"

	"github.com/tmc/lib/examples/llama-infer/internal/llamamodel"
)

func ExampleLoad() {
	arch, _, err := llamamodel.Load("testdata/llama-3.2-1b")
	if err != nil {
		log.Fatal(err)
	}
	l := arch.Layers[0]
	fmt.Println(arch.Family, len(arch.Layers), "layers")
	fmt.Println(l.Heads, "heads,", l.KVHeads, "kv heads,", l.HeadDim, "per head")
	fmt.Println(arch.Norm, arch.NormEps, arch.MLP, arch.Activation)
	fmt.Println("eos", arch.EOS)
	// Output:
	// llama 16 layers
	// 32 heads, 8 kv heads, 64 per head
	// rmsnorm 1e-05 swiglu silu
	// eos [128001 128008 128009]
}

func ExampleCheckpointQKNorm() {
	for _, dir := range []string{"testdata/llama-3.2-1b", "testdata/qwen3-0.6b"} {
		arch, _, err := llamamodel.Load(dir)
		if err != nil {
			log.Fatal(err)
		}
		qk, err := llamamodel.CheckpointQKNorm(dir, len(arch.Layers))
		if err != nil {
			log.Fatal(err)
		}
		l := arch.Layers[0]
		fmt.Printf("%s: q width %d, hidden %d, qk_norm %v, tied %v\n", arch.Family, l.Heads*l.HeadDim, arch.Hidden, qk, arch.TieEmbed)
	}
	// Output:
	// llama: q width 2048, hidden 2048, qk_norm false, tied true
	// qwen3: q width 2048, hidden 1024, qk_norm true, tied true
}
