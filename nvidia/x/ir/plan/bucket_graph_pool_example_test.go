package plan_test

import (
	"fmt"
	cudaplan "github.com/tmc/lib/nvidia/x/ir/plan"
	"log"
)

func ExampleBucketGraphPool() {
	pool, err := cudaplan.NewBucketGraphPool([]string{"decode_1", "decode_2_4"})
	if err != nil {
		log.Fatal(err)
	}
	defer func() {
		if closeErr := pool.Close(); closeErr != nil {
			log.Fatal(closeErr)
		}
	}()

	spec := cudaplan.BucketGraphSpec{
		Bucket:         "decode_1",
		ArtifactDigest: "sha256:v1",
		MaxTokens:      1,
		HiddenDim:      2048,
		VocabSize:      128256,
	}

	for step := 1; step <= 3; step++ {
		replayed, err := pool.ExecuteOrReplay(spec, func() error {
			return pool.RegisterCleanup(spec.Bucket, func() error { return nil })
		}, func() error {
			return nil
		})
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("step=%d replayed=%v\n", step, replayed)
	}

	st, _ := pool.Stats("decode_1")
	fmt.Printf("captures=%d replays=%d invalidations=%d\n", st.Captures, st.Replays, st.Invalidations)
	// Output:
	// step=1 replayed=false
	// step=2 replayed=true
	// step=3 replayed=true
	// captures=1 replays=2 invalidations=0
}
