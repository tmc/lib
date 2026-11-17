package main

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
	modelopt "github.com/tmc/lib/nvidia/x/nn/ckpt"
)

// qwen35Checkpoint reads tensors from the pinned snapshot by their header
// offsets, one tensor at a time, and drops each range from the page cache
// after reading it. It implements [modelopt.Tensors].
type qwen35Checkpoint struct {
	dir    string
	cfg    *qwen35Config
	quant  *modelopt.QuantConfig
	index  map[string]string // tensor -> shard
	shards map[string]*qwen35Shard
}

type qwen35Shard struct {
	f    *os.File
	st   *safetensors.File
	base int64 // file offset of the data section
}

// openQwen35Checkpoint opens the snapshot in dir: it checks the metadata
// files against their pinned hashes and reads every shard header. It reads
// no tensor data.
func openQwen35Checkpoint(dir string) (*qwen35Checkpoint, error) {
	read := func(name, sum string) ([]byte, error) {
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			return nil, fmt.Errorf("qwen35 checkpoint: %w", err)
		}
		if got := sha256.Sum256(data); hex.EncodeToString(got[:]) != sum {
			return nil, fmt.Errorf("qwen35 checkpoint: %s sha256 %x, want %s", name, got, sum)
		}
		return data, nil
	}
	data, err := read("config.json", qwen35ConfigSHA256)
	if err != nil {
		return nil, err
	}
	cfg, err := parseQwen35Config(data)
	if err != nil {
		return nil, err
	}
	if data, err = read(modelopt.QuantConfigFile, qwen35QuantConfigSHA256); err != nil {
		return nil, err
	}
	quant, err := modelopt.ParseQuantConfig(data)
	if err != nil {
		return nil, err
	}
	if data, err = read(safetensors.IndexFile, qwen35IndexSHA256); err != nil {
		return nil, err
	}
	var idx struct {
		Metadata  map[string]any    `json:"metadata"`
		WeightMap map[string]string `json:"weight_map"`
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&idx); err != nil {
		return nil, fmt.Errorf("qwen35 checkpoint: %s: %w", safetensors.IndexFile, err)
	}
	ck := &qwen35Checkpoint{dir: dir, cfg: cfg, quant: quant, index: idx.WeightMap, shards: make(map[string]*qwen35Shard)}
	for _, shard := range slices.Sorted(distinctValues(idx.WeightMap)) {
		if filepath.Base(shard) != shard {
			return nil, errors.Join(fmt.Errorf("qwen35 checkpoint: index names shard %q outside the snapshot", shard), ck.Close())
		}
		f, err := os.Open(filepath.Join(dir, shard))
		if err != nil {
			return nil, errors.Join(fmt.Errorf("qwen35 checkpoint: %w", err), ck.Close())
		}
		fi, err := f.Stat()
		if err != nil {
			return nil, errors.Join(fmt.Errorf("qwen35 checkpoint: %w", err), f.Close(), ck.Close())
		}
		st, err := safetensors.NewFile(f, fi.Size())
		if err != nil {
			return nil, errors.Join(fmt.Errorf("qwen35 checkpoint: %s: %w", shard, err), f.Close(), ck.Close())
		}
		var n [8]byte
		if _, err := f.ReadAt(n[:], 0); err != nil {
			return nil, errors.Join(fmt.Errorf("qwen35 checkpoint: %s: %w", shard, err), f.Close(), ck.Close())
		}
		ck.shards[shard] = &qwen35Shard{f: f, st: st, base: 8 + int64(binary.LittleEndian.Uint64(n[:]))}
	}
	return ck, nil
}

// distinctValues returns an iterator over the distinct values of m.
func distinctValues(m map[string]string) func(func(string) bool) {
	return func(yield func(string) bool) {
		seen := make(map[string]bool)
		for _, v := range m {
			if seen[v] {
				continue
			}
			seen[v] = true
			if !yield(v) {
				return
			}
		}
	}
}

// headers returns each shard's tensor list.
func (ck *qwen35Checkpoint) headers() map[string][]safetensors.TensorInfo {
	out := make(map[string][]safetensors.TensorInfo)
	for name, s := range ck.shards {
		out[name] = s.st.Tensors
	}
	return out
}

// audit audits the checkpoint's inventory.
func (ck *qwen35Checkpoint) audit() (*qwen35Inventory, error) {
	return auditQwen35(ck.cfg, ck.quant, ck.index, ck.headers())
}

// Tensor reads the named tensor and drops its bytes from the page cache.
func (ck *qwen35Checkpoint) Tensor(name string) (safetensors.Tensor, error) {
	s := ck.shards[ck.index[name]]
	if s == nil {
		return safetensors.Tensor{}, fmt.Errorf("qwen35 checkpoint: no tensor %q", name)
	}
	info, ok := s.st.Info(name)
	if !ok {
		return safetensors.Tensor{}, fmt.Errorf("qwen35 checkpoint: no tensor %q in %s", name, ck.index[name])
	}
	data, err := ck.readRange(s, info.Offset, info.Size)
	if err != nil {
		return safetensors.Tensor{}, fmt.Errorf("qwen35 checkpoint: read %s: %w", name, err)
	}
	return safetensors.Tensor{Name: name, Dtype: info.Dtype, Shape: info.Shape, Data: data}, nil
}

// rows reads rows [lo, hi) of a 2-D tensor.
func (ck *qwen35Checkpoint) rows(name string, lo, hi int) (safetensors.Tensor, error) {
	s := ck.shards[ck.index[name]]
	if s == nil {
		return safetensors.Tensor{}, fmt.Errorf("qwen35 checkpoint: no tensor %q", name)
	}
	info, ok := s.st.Info(name)
	if !ok {
		return safetensors.Tensor{}, fmt.Errorf("qwen35 checkpoint: no tensor %q in %s", name, ck.index[name])
	}
	if len(info.Shape) != 2 || lo < 0 || hi > info.Shape[0] || lo >= hi {
		return safetensors.Tensor{}, fmt.Errorf("qwen35 checkpoint: rows [%d, %d) of %s %v", lo, hi, name, info.Shape)
	}
	row := info.Size / int64(info.Shape[0])
	data, err := ck.readRange(s, info.Offset+int64(lo)*row, int64(hi-lo)*row)
	if err != nil {
		return safetensors.Tensor{}, fmt.Errorf("qwen35 checkpoint: read %s: %w", name, err)
	}
	return safetensors.Tensor{Name: name, Dtype: info.Dtype, Shape: []int{hi - lo, info.Shape[1]}, Data: data}, nil
}

func (ck *qwen35Checkpoint) readRange(s *qwen35Shard, off, n int64) ([]byte, error) {
	data := make([]byte, n)
	if _, err := s.f.ReadAt(data, s.base+off); err != nil {
		return nil, err
	}
	if err := dropPageCache(s.f, s.base+off, n); err != nil {
		return nil, fmt.Errorf("drop page cache: %w", err)
	}
	return data, nil
}

// float32s reads a BF16 or F32 tensor as float32, checking its shape.
func (ck *qwen35Checkpoint) float32s(name string, shape ...int) ([]float32, error) {
	t, err := ck.Tensor(name)
	if err != nil {
		return nil, err
	}
	if !slices.Equal(t.Shape, shape) {
		return nil, fmt.Errorf("qwen35 checkpoint: %s shape %v, want %v", name, t.Shape, shape)
	}
	return safetensors.DecodeFloat32(t.Dtype, t.Data)
}

func (ck *qwen35Checkpoint) Close() error {
	var first error
	for _, s := range ck.shards {
		if err := s.f.Close(); err != nil && first == nil {
			first = err
		}
	}
	return first
}

// qwen35ShardSum is one line of testdata/qwen35/shards.sha256.
type qwen35ShardSum struct {
	Name   string
	Size   int64
	SHA256 string
}

// parseQwen35Manifest parses lines of "sha256 size name"; # starts a comment.
func parseQwen35Manifest(data []byte) ([]qwen35ShardSum, error) {
	var out []qwen35ShardSum
	sc := bufio.NewScanner(bytes.NewReader(data))
	for line := 1; sc.Scan(); line++ {
		text := strings.TrimSpace(sc.Text())
		if text == "" || strings.HasPrefix(text, "#") {
			continue
		}
		f := strings.Fields(text)
		if len(f) != 3 || len(f[0]) != 64 {
			return nil, fmt.Errorf("qwen35 manifest: line %d: want \"sha256 size name\"", line)
		}
		if _, err := hex.DecodeString(f[0]); err != nil {
			return nil, fmt.Errorf("qwen35 manifest: line %d: %w", line, err)
		}
		size, err := strconv.ParseInt(f[1], 10, 64)
		if err != nil || size <= 0 {
			return nil, fmt.Errorf("qwen35 manifest: line %d: bad size %q", line, f[1])
		}
		out = append(out, qwen35ShardSum{Name: f[2], Size: size, SHA256: f[0]})
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("qwen35 manifest: no shards")
	}
	return out, sc.Err()
}

// verifyQwen35Shard hashes one shard in 64 MiB chunks, dropping each chunk
// from the page cache once it is hashed, and compares size and sha256.
func verifyQwen35Shard(dir string, want qwen35ShardSum) (rerr error) {
	f, err := os.Open(filepath.Join(dir, want.Name))
	if err != nil {
		return fmt.Errorf("qwen35 manifest: %w", err)
	}
	defer func() { rerr = errors.Join(rerr, f.Close()) }()
	h := sha256.New()
	buf := make([]byte, 64<<20)
	var off int64
	for {
		n, err := io.ReadFull(f, buf)
		h.Write(buf[:n])
		if derr := dropPageCache(f, off, int64(n)); derr != nil {
			return fmt.Errorf("qwen35 manifest: %s: drop page cache: %w", want.Name, derr)
		}
		off += int64(n)
		if err == io.EOF || err == io.ErrUnexpectedEOF {
			break
		}
		if err != nil {
			return fmt.Errorf("qwen35 manifest: %s: %w", want.Name, err)
		}
	}
	if off != want.Size {
		return fmt.Errorf("qwen35 manifest: %s has %d bytes, want %d", want.Name, off, want.Size)
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != want.SHA256 {
		return fmt.Errorf("qwen35 manifest: %s sha256 %s, want %s", want.Name, got, want.SHA256)
	}
	return nil
}
