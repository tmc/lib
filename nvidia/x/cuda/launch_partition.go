package cuda

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/host/shape"
)

var (
	// ErrGridMismatch is returned when inferred partition grids or explicit grids do not match.
	ErrGridMismatch = errors.New("cudalaunch: grid dimension mismatch")
	// ErrClusterGridMismatch is returned when the inferred grid is not divisible by the cluster dimension.
	ErrClusterGridMismatch = errors.New("cudalaunch: grid is not divisible by cluster dimension")
)

// PartitionArg is implemented by tile partitions (such as cudalayout.Partition
// and cudalayout.PartitionMut) that infer grid dimensions and bind base
// pointers, non-unit strides, and tile extents into kernel arguments.
type PartitionArg interface {
	Ptr() driver.DevicePtr
	Strides() []int
	PartitionShape() shape.Shape
	ValidateDisjoint() error
	Grid() (shape.Grid3D, error)
}

// Config defines execution configuration for a kernel launch, including
// grid and block dimensions, dynamic shared memory, and stream.
type Config struct {
	Grid      shape.Grid3D
	Block     driver.Dim3
	SharedMem uint32
	Stream    *Stream
}

// AutoGrid infers and sets the launch grid from one or more partitions.
// It verifies that all partitions agree and sets c.Grid to the inferred grid.
func (c *Config) AutoGrid(partitions ...PartitionArg) error {
	grid, err := InferPartitionGrid(c.Grid, partitions)
	if err != nil {
		return err
	}
	c.Grid = grid
	return nil
}

// NewConfig creates a Config with launch grid inferred from the provided partitions.
func NewConfig(partitions ...PartitionArg) (Config, error) {
	var c Config
	if err := c.AutoGrid(partitions...); err != nil {
		return Config{}, err
	}
	c.Block = driver.Dims(1, 1, 1)
	return c, nil
}

// InferPartitionGrid reconciles an optional caller-specified explicit grid with grids
// inferred from one or more tensor partitions.
func InferPartitionGrid(explicit shape.Grid3D, partitions []PartitionArg) (shape.Grid3D, error) {
	return inferLaunchGrid(explicit, partitions)
}

func inferLaunchGrid(explicit shape.Grid3D, partitions []PartitionArg) (shape.Grid3D, error) {
	if len(partitions) == 0 {
		if !explicit.IsZero() {
			return explicit, nil
		}
		return shape.Grid3D{X: 1, Y: 1, Z: 1}, nil
	}

	var inferred shape.Grid3D
	for i, p := range partitions {
		if err := p.ValidateDisjoint(); err != nil {
			return shape.Grid3D{}, fmt.Errorf("cudalaunch: partition %d validation failed: %w", i, err)
		}
		g, err := p.Grid()
		if err != nil {
			return shape.Grid3D{}, fmt.Errorf("cudalaunch: partition %d grid inference failed: %w", i, err)
		}
		if i == 0 {
			inferred = g
		} else if !g.Equal(inferred) {
			return shape.Grid3D{}, fmt.Errorf("%w: partition 0 grid %v does not match partition %d grid %v", ErrGridMismatch, inferred, i, g)
		}
	}

	if !explicit.IsZero() && !explicit.Equal(inferred) {
		return shape.Grid3D{}, fmt.Errorf("%w: explicit grid %v does not match inferred partition grid %v", ErrGridMismatch, explicit, inferred)
	}

	return inferred, nil
}

// BindPartitionArg returns the pointer, all non-innermost strides in axis
// order, then every partition extent in axis order.
func BindPartitionArg(p PartitionArg) []any {
	return partitionArgs(p)
}

// BindPartitionArg32 returns the same arguments as BindPartitionArg using
// int32 strides and extents. It errors if any value does not fit.
func BindPartitionArg32(p PartitionArg) ([]any, error) {
	return partitionArgs32(p)
}

func partitionArgs(p PartitionArg) []any {
	args := []any{p.Ptr()}
	strides := p.Strides()
	inner := -1
	for i := range strides {
		if strides[i] == 1 && (inner < 0 || strides[i] < strides[inner]) {
			inner = i
		}
	}
	for i, stride := range strides {
		if i != inner {
			args = append(args, stride)
		}
	}
	for i := 0; i < p.PartitionShape().Rank(); i++ {
		args = append(args, p.PartitionShape().Dim(i))
	}
	return args
}

func partitionArgs32(p PartitionArg) ([]any, error) {
	args := []any{p.Ptr()}
	strides := p.Strides()
	inner := -1
	for i := range strides {
		if strides[i] == 1 && (inner < 0 || strides[i] < strides[inner]) {
			inner = i
		}
	}
	for i, stride := range strides {
		if i != inner {
			if uint64(stride) > 1<<31-1 {
				return nil, fmt.Errorf("cudalaunch: stride %d exceeds int32", stride)
			}
			args = append(args, int32(stride))
		}
	}
	for i := 0; i < p.PartitionShape().Rank(); i++ {
		d := p.PartitionShape().Dim(i)
		if uint64(d) > 1<<31-1 {
			return nil, fmt.Errorf("cudalaunch: partition extent %d exceeds int32", d)
		}
		args = append(args, int32(d))
	}
	return args, nil
}

func expandPartitionArgs(args []any) ([]any, []PartitionArg) {
	var out []any
	var partitions []PartitionArg
	for _, arg := range args {
		if p, ok := arg.(PartitionArg); ok {
			partitions = append(partitions, p)
			out = append(out, partitionArgs(p)...)
		} else {
			out = append(out, arg)
		}
	}
	return out, partitions
}
