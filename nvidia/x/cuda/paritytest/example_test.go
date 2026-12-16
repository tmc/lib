package paritytest_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda/paritytest"
	cudaprofparity "github.com/tmc/lib/nvidia/x/obs/cudaprof/parity"
)

func ExampleCompareOutputs() {
	ref := []float32{1.0, 2.0, 3.0, 4.0}
	cand := []float32{1.0, 2.0, 3.0, 4.0}
	repeats := [][]float32{
		{1.0, 2.0, 3.0, 4.0},
		{1.0, 2.0, 3.0, 4.0},
	}
	srcSHA := strings.Repeat("1", 64)
	inSHA := strings.Repeat("2", 64)
	capSHA := strings.Repeat("3", 64)

	res, rec := paritytest.CompareOutputs(ref, cand, repeats, paritytest.CompareOpts{
		MaxULP:        1,
		SourceSHA256:  srcSHA,
		InputSHA256:   inSHA,
		CaptureSHA256: capSHA,
	})
	pi := cudaprofparity.ValidateReceipt(rec, srcSHA, inSHA, capSHA, true)
	fmt.Printf("passed=%v repeat=%v hashes=%d receipt_ok=%v\n",
		res.Passed, res.RepeatBitIdentical, res.UniqueRunHashes, pi.Passed)
	// Output:
	// passed=true repeat=true hashes=1 receipt_ok=true
}

func ExampleVerifyTailCanary() {
	const logical = 4
	const tail = paritytest.DefaultTailRows * 2
	buf := make([]float32, logical+tail)
	if err := paritytest.FillTailCanary(buf, logical, tail); err != nil {
		fmt.Println("error:", err)
		return
	}
	buf[0], buf[1], buf[2], buf[3] = 10, 20, 30, 40
	fmt.Println("clean:", paritytest.VerifyTailCanary(buf, logical, tail))
	buf[logical+tail-1] = 0
	fmt.Println("clobbered:", paritytest.VerifyTailCanary(buf, logical, tail) != nil)
	// Output:
	// clean: <nil>
	// clobbered: true
}
