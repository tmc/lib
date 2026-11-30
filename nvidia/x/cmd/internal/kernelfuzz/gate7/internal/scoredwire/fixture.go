package scoredwire

import (
	"crypto/sha256"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/experiment"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/launchjoin"
)

const Kernel = "gate7_scored_arithmetic"
const Lanes = 32

// FixtureSource is the only kernel source in the arithmetic wire smoke.
const FixtureSource = `extern "C" __global__ void gate7_scored_arithmetic(int* out, int variant, int x) {
    int y;
    switch (variant) {
    case 0:
        y = 2*x + 1;
        break;
    case 1:
        y = 2*x + 1;
        if (x == -29) y += 1;
        break;
    case 2:
        y = x*x - 3;
        if (x == 21) y -= 2;
        break;
    default:
        y = 3*x - 4;
        if (x == -7) y += 3;
        break;
    }
    out[threadIdx.x] = y;
}
`

// ValidInput reports whether in belongs to the fixed 256-input domain.
func ValidInput(in experiment.Input) bool {
	return in.Variant <= 3 && in.Value >= -32 && in.Value <= 31
}

// Key identifies the actual two canonical input bytes: variant and signed
// operand in two's complement. Geometry and ordinal are separate key fields.
func Key(request Request) launchjoin.Key {
	encoded := [2]byte{request.Input.Variant, byte(request.Input.Value)}
	return launchjoin.Key{
		Kernel: Kernel, Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{Lanes, 1, 1},
		Ordinal: request.Ordinal, InputSHA256: fmt.Sprintf("%x", sha256.Sum256(encoded[:])),
	}
}
