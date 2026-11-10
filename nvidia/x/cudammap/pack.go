package cudammap

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/safetensors"
)

// WriteAlignedSafetensors writes every tensor of src to w as one .safetensors
// file laid out for zero-copy mapping: the header is padded with spaces so the
// data section starts on a multiple of align, and the tensors whose byte
// length is a multiple of align come first, so each of them starts on a
// multiple of align too. The other tensors follow, because the format requires
// the data to be contiguous. Tensor names, dtypes, shapes and bytes are
// unchanged; within each group tensors are ordered by name.
//
// A mapping preserves file offsets modulo the page size, so a tensor's device
// address after [MappedFile.Register] has the alignment of its file offset.
// Stock Hugging Face files pad the header only to 8 bytes, which leaves their
// tensors 8-byte aligned.
func WriteAlignedSafetensors(w io.Writer, src *safetensors.Sharded, metadata map[string]string, align int) error {
	if align <= 0 {
		return fmt.Errorf("cudammap: alignment %d is not positive", align)
	}
	a := int64(align)
	infos := make([]safetensors.TensorInfo, 0, len(src.Shard))
	for name := range src.Shard {
		info, ok := src.Info(name)
		if !ok {
			return fmt.Errorf("cudammap: no tensor %q", name)
		}
		infos = append(infos, info)
	}
	slices.SortFunc(infos, func(x, y safetensors.TensorInfo) int {
		xa, ya := x.Size%a == 0, y.Size%a == 0
		if xa != ya {
			if xa {
				return -1
			}
			return 1
		}
		return strings.Compare(x.Name, y.Name)
	})
	header, err := alignedHeader(infos, metadata, align)
	if err != nil {
		return err
	}
	bw := bufio.NewWriterSize(w, 4<<20)
	var n [8]byte
	binary.LittleEndian.PutUint64(n[:], uint64(len(header)))
	bw.Write(n[:])
	bw.Write(header)
	for _, info := range infos {
		r, err := src.TensorReader(info.Name)
		if err != nil {
			return fmt.Errorf("cudammap: %w", err)
		}
		if _, err := io.Copy(bw, r); err != nil {
			return fmt.Errorf("cudammap: copy %s: %w", info.Name, err)
		}
	}
	if err := bw.Flush(); err != nil {
		return fmt.Errorf("cudammap: write aligned safetensors: %w", err)
	}
	return nil
}

// alignedHeader encodes the header for infos laid out contiguously in order,
// padded so that 8 plus its length is a multiple of align.
func alignedHeader(infos []safetensors.TensorInfo, metadata map[string]string, align int) ([]byte, error) {
	var b strings.Builder
	b.WriteByte('{')
	if len(metadata) > 0 {
		m, err := json.Marshal(metadata)
		if err != nil {
			return nil, fmt.Errorf("cudammap: encode metadata: %w", err)
		}
		b.WriteString(`"__metadata__":`)
		b.Write(m)
	}
	var off int64
	for _, info := range infos {
		name, err := json.Marshal(info.Name)
		if err != nil {
			return nil, fmt.Errorf("cudammap: encode tensor name: %w", err)
		}
		shape, err := json.Marshal(append([]int{}, info.Shape...))
		if err != nil {
			return nil, fmt.Errorf("cudammap: encode shape of %s: %w", info.Name, err)
		}
		if b.Len() > 1 {
			b.WriteByte(',')
		}
		b.Write(name)
		b.WriteString(`:{"dtype":` + strconv.Quote(string(info.Dtype)) + `,"shape":`)
		b.Write(shape)
		b.WriteString(`,"data_offsets":[` + strconv.FormatInt(off, 10) + "," + strconv.FormatInt(off+info.Size, 10) + "]}")
		off += info.Size
	}
	b.WriteByte('}')
	for (8+b.Len())%align != 0 {
		b.WriteByte(' ')
	}
	return []byte(b.String()), nil
}
