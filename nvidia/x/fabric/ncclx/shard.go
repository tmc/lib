package ncclx

// ShardRange is the half-open index interval [Start, End) owned by one tensor-parallel rank.
type ShardRange struct {
	Start, End int
}

// Len returns End - Start.
func (r ShardRange) Len() int { return r.End - r.Start }

// PartitionShardRange splits [0, total) evenly across world ranks and returns rank's slice.
func PartitionShardRange(total, rank, world int) ShardRange {
	chunk := total / world
	return ShardRange{Start: rank * chunk, End: (rank + 1) * chunk}
}

// ShardRows extracts rows [r.Start, r.End) from row-major matrix w with row width k.
func ShardRows[T any](w []T, k int, r ShardRange) []T {
	out := make([]T, r.Len()*k)
	copy(out, w[r.Start*k:r.End*k])
	return out
}

// ShardCols extracts columns [r.Start, r.End) from each row of row-major matrix w with row width k.
func ShardCols[T any](w []T, k int, r ShardRange) []T {
	rows := len(w) / k
	wCols := r.Len()
	out := make([]T, rows*wCols)
	for row := range rows {
		copy(out[row*wCols:(row+1)*wCols], w[row*k+r.Start:row*k+r.End])
	}
	return out
}
