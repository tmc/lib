package mmap

import (
	"fmt"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
	ckptbind "github.com/tmc/lib/nvidia/x/nn/ckpt"
)

// BoundRanges returns one Range for each tensor bind accounts for as
// [ckptbind.Bound], in the receipt's order, reading from the checkpoint ck
// opened from dir. Each range is named for its tensor, and dst gives its
// device offset. BoundRanges refuses a receipt that is not accepted, one
// with an entry that is neither Bound nor Ignored, and a tensor whose size
// in ck differs from the receipt's.
func BoundRanges(dir string, ck *safetensors.Sharded, bind *ckptbind.Receipt, dst func(t ckptbind.Tensor) (int64, error)) ([]Range, error) {
	if err := accepted(bind); err != nil {
		return nil, err
	}
	var out []Range
	for _, e := range bind.Entries {
		if e.State != ckptbind.Bound {
			continue
		}
		r, err := ck.TensorReader(e.Name)
		if err != nil {
			return nil, fmt.Errorf("cudabulkload: %w", err)
		}
		_, off, n := r.Outer()
		if n != e.Size {
			return nil, fmt.Errorf("cudabulkload: tensor %q is %d bytes in the checkpoint and %d in the receipt", e.Name, n, e.Size)
		}
		d, err := dst(e.Tensor)
		if err != nil {
			return nil, fmt.Errorf("cudabulkload: place tensor %q: %w", e.Name, err)
		}
		out = append(out, Range{Name: e.Name, File: filepath.Join(dir, ck.Shard[e.Name]), Offset: off, Len: n, Dst: d})
	}
	return out, nil
}

// A Record is one account of a checkpoint brought to a device: which
// tensors were bound to slots, and how their bytes were loaded and checked.
type Record struct {
	Bind *ckptbind.Receipt `json:"bind"`
	Load *Result           `json:"load"`
}

// NewRecord joins a bind receipt and the result of loading its bound
// tensors. It fails unless the receipt is accepted and the load covers the
// bound tensors exactly: one range named for each, of the tensor's size,
// and no other range. It does not require the load to be verified;
// Load.Verify and Load.Verified say whether it was.
func NewRecord(bind *ckptbind.Receipt, load *Result) (*Record, error) {
	if err := accepted(bind); err != nil {
		return nil, err
	}
	if load == nil {
		return nil, fmt.Errorf("cudabulkload: no load result")
	}
	size := make(map[string]int64)
	for _, e := range bind.Entries {
		if e.State == ckptbind.Bound {
			size[e.Name] = e.Size
		}
	}
	seen := make(map[string]bool)
	for i, r := range load.Ranges {
		n, ok := size[r.Name]
		switch {
		case !ok:
			return nil, fmt.Errorf("cudabulkload: %s is not a bound tensor of the receipt", label(i, r.Range))
		case seen[r.Name]:
			return nil, fmt.Errorf("cudabulkload: tensor %q was loaded twice", r.Name)
		case n != r.Len:
			return nil, fmt.Errorf("cudabulkload: tensor %q is %d bytes in the receipt and %d were loaded", r.Name, n, r.Len)
		}
		seen[r.Name] = true
	}
	for _, e := range bind.Entries {
		if e.State == ckptbind.Bound && !seen[e.Name] {
			return nil, fmt.Errorf("cudabulkload: bound tensor %q was not loaded", e.Name)
		}
	}
	return &Record{Bind: bind, Load: load}, nil
}

func accepted(bind *ckptbind.Receipt) error {
	if bind == nil {
		return fmt.Errorf("cudabulkload: no bind receipt")
	}
	for _, e := range bind.Entries {
		if e.State != ckptbind.Bound && e.State != ckptbind.Ignored {
			return fmt.Errorf("cudabulkload: receipt is not accepted: tensor %q is %s", e.Name, e.State)
		}
	}
	return nil
}
