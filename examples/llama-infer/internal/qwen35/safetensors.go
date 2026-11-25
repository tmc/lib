package qwen35

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
)

// SafetensorsEntry describes one tensor in a safetensors header.
type SafetensorsEntry struct {
	DType       string   `json:"dtype"`
	Shape       []int    `json:"shape"`
	DataOffsets [2]int64 `json:"data_offsets"`
}

// ByteLen returns the byte size of the tensor payload.
func (e SafetensorsEntry) ByteLen() int64 { return e.DataOffsets[1] - e.DataOffsets[0] }

// LocatedTensor identifies a tensor's shard file and byte offset.
type LocatedTensor struct {
	Name       string
	Shard      string
	DataOffset int64 // file offset where payload section starts (8 + headerLen)
	Entry      SafetensorsEntry
}

// SafetensorsIndex indexes all tensors across a single or sharded checkpoint.
type SafetensorsIndex struct {
	Dir     string
	Shards  []string
	Tensors map[string]LocatedTensor
}

// OpenSafetensorsIndex reads model.safetensors.index.json (or falls back to
// model.safetensors) and parses each shard header without reading tensor data.
func OpenSafetensorsIndex(dir string) (*SafetensorsIndex, error) {
	idxPath := filepath.Join(dir, "model.safetensors.index.json")
	var shards []string
	if b, err := os.ReadFile(idxPath); err == nil {
		var idx struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(b, &idx); err != nil {
			return nil, fmt.Errorf("qwen35: parse safetensors index: %w", err)
		}
		seen := make(map[string]bool)
		for _, s := range idx.WeightMap {
			if !seen[s] {
				seen[s] = true
				shards = append(shards, s)
			}
		}
		sort.Strings(shards)
	} else if os.IsNotExist(err) {
		shards = []string{"model.safetensors"}
	} else {
		return nil, fmt.Errorf("qwen35: read safetensors index: %w", err)
	}

	tensors := make(map[string]LocatedTensor)
	for _, s := range shards {
		ents, off, err := readSafetensorsHeader(filepath.Join(dir, s))
		if err != nil {
			return nil, fmt.Errorf("qwen35: read header %s: %w", s, err)
		}
		for name, entry := range ents {
			tensors[name] = LocatedTensor{
				Name:       name,
				Shard:      s,
				DataOffset: off,
				Entry:      entry,
			}
		}
	}
	return &SafetensorsIndex{
		Dir:     dir,
		Shards:  shards,
		Tensors: tensors,
	}, nil
}

func readSafetensorsHeader(path string) (map[string]SafetensorsEntry, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, err
	}
	defer f.Close()
	var hlen uint64
	if err := binary.Read(f, binary.LittleEndian, &hlen); err != nil {
		return nil, 0, err
	}
	hb := make([]byte, hlen)
	if _, err := io.ReadFull(f, hb); err != nil {
		return nil, 0, err
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(hb, &raw); err != nil {
		return nil, 0, err
	}
	out := make(map[string]SafetensorsEntry, len(raw))
	for k, v := range raw {
		if k == "__metadata__" {
			continue
		}
		var e SafetensorsEntry
		if err := json.Unmarshal(v, &e); err != nil {
			return nil, 0, err
		}
		out[k] = e
	}
	return out, 8 + int64(hlen), nil
}

// ReadTensor reads a single tensor payload into a newly allocated buffer.
func (idx *SafetensorsIndex) ReadTensor(name string) ([]byte, LocatedTensor, error) {
	loc, ok := idx.Tensors[name]
	if !ok {
		return nil, LocatedTensor{}, fmt.Errorf("qwen35: missing tensor %q", name)
	}
	f, err := os.Open(filepath.Join(idx.Dir, loc.Shard))
	if err != nil {
		return nil, LocatedTensor{}, err
	}
	defer f.Close()
	buf := make([]byte, loc.Entry.ByteLen())
	if _, err := f.ReadAt(buf, loc.DataOffset+loc.Entry.DataOffsets[0]); err != nil {
		return nil, LocatedTensor{}, fmt.Errorf("qwen35: read tensor %q: %w", name, err)
	}
	return buf, loc, nil
}

// ReadTensorFrom reads a tensor payload from an already-open shard file.
func ReadTensorFrom(f *os.File, loc LocatedTensor, dst []byte) ([]byte, error) {
	n := int(loc.Entry.ByteLen())
	if cap(dst) < n {
		dst = make([]byte, n)
	} else {
		dst = dst[:n]
	}
	if _, err := f.ReadAt(dst, loc.DataOffset+loc.Entry.DataOffsets[0]); err != nil {
		return nil, fmt.Errorf("qwen35: read tensor %q: %w", loc.Name, err)
	}
	return dst, nil
}
