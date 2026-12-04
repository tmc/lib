package gridzero

import "github.com/tmc/lib/nvidia/driver"

func ceilDiv(a, b uint32) uint32 { return (a + b - 1) / b }

// backward sizes its grid by key blocks and checks only the query length,
// as a launcher that admits seqlenK == 0 does.
func backward(f driver.Function, s driver.Stream, seqlenQ, seqlenK uint32) error {
	if seqlenQ == 0 {
		return nil
	}
	return f.LaunchKernel(driver.Dims(ceilDiv(seqlenK, 128), 1, 1), driver.Dims(256, 1, 1), 0, s, nil) // want `grid dimension X is zero when seqlenK is 0, and the launch fails; return early when it is 0`
}

func gridFor(f driver.Function, s driver.Stream, n uint32) error {
	return f.LaunchKernel(driver.GridFor(n, 256), driver.Dims(256, 1, 1), 0, s, nil) // want `grid dimension X is zero when n is 0, and the launch fails; return early when it is 0`
}

func roundUp(f driver.Function, s driver.Stream, rows uint32) error {
	blocks := (rows + 63) / 64
	cfg := driver.LaunchConfig{
		GridDim:  driver.Dim3{X: blocks, Y: 1, Z: 1}, // want `grid dimension X is zero when rows is 0, and the launch fails; return early when it is 0`
		BlockDim: driver.Dim3{X: 64, Y: 1, Z: 1},
		HStream:  s,
	}
	return f.LaunchKernelEx(&cfg, nil)
}

func guarded(f driver.Function, s driver.Stream, seqlenQ, seqlenK uint32) error {
	if seqlenQ == 0 || seqlenK == 0 {
		return nil
	}
	return f.LaunchKernel(driver.Dims(ceilDiv(seqlenK, 128), 1, 1), driver.Dims(256, 1, 1), 0, s, nil)
}

func guardedBlocks(f driver.Function, s driver.Stream, rows uint32) error {
	blocks := (rows + 63) / 64
	if blocks < 1 {
		return nil
	}
	return f.LaunchKernel(driver.Dims(blocks, 1, 1), driver.Dims(64, 1, 1), 0, s, nil)
}

func guardedLen(f driver.Function, s driver.Stream, x []float32) error {
	if len(x) == 0 {
		return nil
	}
	return f.LaunchKernel(driver.GridFor(uint32(len(x)), 256), driver.Dims(256, 1, 1), 0, s, nil)
}

func constant(f driver.Function, s driver.Stream) error {
	return f.LaunchKernel(driver.Dims(ceilDiv(1000, 128), 1, 1), driver.Dims(128, 1, 1), 0, s, nil)
}

func notCeil(f driver.Function, s driver.Stream, sms uint32) error {
	return f.LaunchKernel(driver.Dims(2*sms, 1, 1), driver.Dims(128, 1, 1), 0, s, nil)
}
