package scoredwire

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/experiment"
)

func TestFixtureHostDomain(t *testing.T) {
	cxx, err := exec.LookPath("c++")
	if err != nil {
		t.Skip("host C++ compiler unavailable")
	}
	// Compile the arithmetic fixture itself on the host with just the two
	// CUDA spelling shims. The reference is the independent Go definition.
	const prefix = `#include <stdio.h>
#define __global__
struct { unsigned x; } threadIdx;
`
	const suffix = `
int main() {
    int out[32];
    for (int variant = 0; variant < 4; ++variant) {
        for (int operand = -32; operand < 32; ++operand) {
            for (threadIdx.x = 0; threadIdx.x < 32; ++threadIdx.x) {
                gate7_scored_arithmetic(out, variant, operand);
            }
            for (int i = 1; i < 32; ++i) {
                if (out[i] != out[0]) return 2;
            }
            printf("%d\n", out[0]);
        }
    }
    return 0;
}
`
	dir := t.TempDir()
	src, exe := filepath.Join(dir, "fixture.cc"), filepath.Join(dir, "fixture")
	if err := os.WriteFile(src, []byte(prefix+FixtureSource+suffix), 0o600); err != nil {
		t.Fatal(err)
	}
	if out, err := exec.CommandContext(t.Context(), cxx, "-O2", src, "-o", exe).CombinedOutput(); err != nil {
		t.Fatalf("build exact fixture for host: %v\n%s", err, out)
	}
	output, err := exec.CommandContext(t.Context(), exe).Output()
	if err != nil {
		t.Fatal(err)
	}
	results := bytes.NewReader(output)
	triggers := map[experiment.Input]int64{
		{Variant: 1, Value: -29}: 1,
		{Variant: 2, Value: 21}:  -2,
		{Variant: 3, Value: -7}:  3,
	}
	var support [4]int
	for variant := range 4 {
		for value := -32; value <= 31; value++ {
			in := experiment.Input{Variant: uint8(variant), Value: int8(value)}
			var got int64
			if _, err := fmt.Fscan(results, &got); err != nil {
				t.Fatal(err)
			}
			delta := got - in.Reference()
			if delta != triggers[in] {
				t.Fatalf("input %+v delta = %d, want %d", in, delta, triggers[in])
			}
			if delta != 0 {
				support[variant]++
			}
		}
	}
	var extra string
	if _, err := fmt.Fscan(results, &extra); err != io.EOF {
		t.Fatalf("unexpected trailing fixture output: %q, %v", extra, err)
	}
	t.Logf("256 inputs, support by variant = %v", support)
}
