package layout

import (
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/shape"
)

var (
	// ErrGridMismatch is returned when inferred partition grids or explicit grids do not match.
	ErrGridMismatch = cuda.ErrGridMismatch
	// ErrClusterGridMismatch is returned when the inferred grid is not divisible by the cluster dimension.
	ErrClusterGridMismatch = cuda.ErrClusterGridMismatch
)

// InferLaunchGrid reconciles an optional caller-specified explicit grid with grids
// inferred from one or more tensor partitions.
func InferLaunchGrid(explicit shape.Grid3D, partitions []Partition) (shape.Grid3D, error) {
	args := make([]cuda.PartitionArg, len(partitions))
	for i, p := range partitions {
		args[i] = p
	}
	return cuda.InferPartitionGrid(explicit, args)
}

// BindPartitionArgs returns the pointer, all non-innermost strides in axis
// order, then every partition extent in axis order.
func BindPartitionArgs(p Partition) []any {
	return cuda.BindPartitionArg(p)
}

// BindPartitionArgs32 returns the same arguments as BindPartitionArgs using
// int32 strides and extents. It errors if any value does not fit.
func BindPartitionArgs32(p Partition) ([]any, error) {
	return cuda.BindPartitionArg32(p)
}

// BindPartitionMutArgs returns the pointer, non-innermost strides, and tile extents.
func BindPartitionMutArgs(p PartitionMut) []any {
	return cuda.BindPartitionArg(p.Partition)
}

// BindPartitionMutArgs32 returns the same arguments using int32 values and errors
// if any stride or extent does not fit.
func BindPartitionMutArgs32(p PartitionMut) ([]any, error) {
	return cuda.BindPartitionArg32(p.Partition)
}
