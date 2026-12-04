package gridyz

import "github.com/tmc/lib/nvidia/driver"

// combine puts the batch in grid Z, as a launcher that admits any batch
// size does.
func combine(f driver.Function, s driver.Stream, tiles, heads, batch uint32) error {
	return f.LaunchKernel(driver.Dims(tiles, heads, batch), driver.Dims(256, 1, 1), 0, s, nil) // want `grid dimension Y = heads is not checked against the limit of 65535` `grid dimension Z = batch is not checked against the limit of 65535`
}

func viaConfig(f driver.Function, s driver.Stream, batch uint32) error {
	cfg := driver.LaunchConfig{
		GridDim:  driver.Dim3{X: 1, Y: 1, Z: batch}, // want `grid dimension Z = batch is not checked against the limit of 65535`
		BlockDim: driver.Dim3{X: 128, Y: 1, Z: 1},
		HStream:  s,
	}
	return f.LaunchKernelEx(&cfg, nil)
}

func checked(f driver.Function, s driver.Stream, tiles, heads, batch uint32) error {
	if heads > 65535 || batch > 65535 {
		return errLimit
	}
	return f.LaunchKernel(driver.Dims(tiles, heads, batch), driver.Dims(256, 1, 1), 0, s, nil)
}

const maxGridZ = 65535

func named(f driver.Function, s driver.Stream, batch uint32) error {
	if batch > maxGridZ {
		return errLimit
	}
	return f.LaunchKernel(driver.Dims(1, 1, batch), driver.Dims(256, 1, 1), 0, s, nil)
}

func constant(f driver.Function, s driver.Stream, n uint32) error {
	return f.LaunchKernel(driver.Dims(n, 2, 3), driver.Dims(256, 1, 1), 0, s, nil)
}

type limitError struct{}

func (limitError) Error() string { return "grid too large" }

var errLimit error = limitError{}

// forward passes on the caller's grid; bounding it is the caller's task.
func forward(f driver.Function, s driver.Stream, grid [3]uint32, y uint32) error {
	if err := f.LaunchKernel(driver.Dims(grid[0], grid[1], grid[2]), driver.Dims(256, 1, 1), 0, s, nil); err != nil {
		return err
	}
	return f.LaunchKernel(driver.Dims(1, y, 1), driver.Dims(256, 1, 1), 0, s, nil)
}
