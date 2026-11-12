package safetensors

import (
	"bufio"
	"fmt"
	"io"
	"slices"
	"strings"
)

// WriteAligned writes every tensor of src to w as one safetensors file laid
// out for reading in place from a mapping: the header is padded so the data
// section starts on a multiple of align, and the tensors whose byte length
// is a multiple of align come first, so each of them starts on a multiple of
// align too. The other tensors follow, because the format requires the data
// to be contiguous. Tensor names, dtypes, shapes and bytes are unchanged;
// within each group tensors are ordered by name. align must be a positive
// multiple of 8.
//
// A mapping keeps file offsets modulo the page size, so a tensor's address
// in a mapping, and its device address once the mapping is registered, has
// the alignment of its file offset. Stock Hugging Face files pad the header
// only to 8 bytes, which leaves their tensors 8-byte aligned.
func WriteAligned(w io.Writer, src *Sharded, metadata map[string]string, align int) error {
	a := int64(align)
	infos := make([]TensorInfo, 0, len(src.Shard))
	for name := range src.Shard {
		info, ok := src.Info(name)
		if !ok {
			return fmt.Errorf("safetensors: no tensor %q", name)
		}
		infos = append(infos, info)
	}
	slices.SortFunc(infos, func(x, y TensorInfo) int {
		if xa, ya := a > 0 && x.Size%a == 0, a > 0 && y.Size%a == 0; xa != ya {
			if xa {
				return -1
			}
			return 1
		}
		return strings.Compare(x.Name, y.Name)
	})
	var off int64
	for i := range infos {
		infos[i].Offset = off
		off += infos[i].Size
	}
	header, err := EncodeHeader(infos, metadata, align)
	if err != nil {
		return err
	}
	bw := bufio.NewWriterSize(w, 4<<20)
	bw.Write(header)
	for _, info := range infos {
		r, err := src.TensorReader(info.Name)
		if err != nil {
			return err
		}
		if _, err := io.Copy(bw, r); err != nil {
			return fmt.Errorf("safetensors: copy %s: %w", info.Name, err)
		}
	}
	if err := bw.Flush(); err != nil {
		return fmt.Errorf("safetensors: write aligned: %w", err)
	}
	return nil
}
