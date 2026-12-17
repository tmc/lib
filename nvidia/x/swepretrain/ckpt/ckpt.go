// Copyright 2026 The Authors. All rights reserved.

package ckpt

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// FormatV1 is the manifest format identifier for SWE-PreTrain binary checkpoints.
const FormatV1 = "swepretrain-ckpt-v1"

// TensorInfo describes one tensor stored in the flat binary payload.
type TensorInfo struct {
	Name   string `json:"name"`
	DType  string `json:"dtype"`
	Shape  []int  `json:"shape"`
	Offset int64  `json:"offset"`
	NBytes int64  `json:"nbytes"`
}

// Numel returns the product of dimensions in Shape.
func (ti TensorInfo) Numel() (int64, error) {
	if len(ti.Shape) == 0 {
		return 1, nil
	}
	n := int64(1)
	for _, d := range ti.Shape {
		if d < 0 {
			return 0, fmt.Errorf("ckpt: negative dim %d in tensor %q", d, ti.Name)
		}
		n *= int64(d)
	}
	return n, nil
}

// Manifest describes a binary checkpoint directory (manifest.json + binary file).
type Manifest struct {
	Format   string         `json:"format"`
	File     string         `json:"file"`
	SHA256   string         `json:"sha256"`
	Metadata map[string]any `json:"metadata,omitempty"`
	Tensors  []TensorInfo   `json:"tensors"`
}

// Float32Tensor is an in-memory float32 tensor with its shape.
type Float32Tensor struct {
	Shape []int
	Data  []float32
}

// ReadManifest reads and validates a manifest.json file.
func ReadManifest(path string) (*Manifest, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("ckpt: read manifest %s: %w", path, err)
	}
	var m Manifest
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, fmt.Errorf("ckpt: parse manifest %s: %w", path, err)
	}
	if m.File == "" {
		m.File = "weights.bin"
	}
	return &m, nil
}

// SaveFloat32 writes tensors (sorted by name) into dir/<binName> as packed
// little-endian float32 and writes dir/manifest.json with the payload SHA-256.
// If binName is empty, "weights.bin" is used. The name "manifest.json"
// is reserved for the manifest.
func SaveFloat32(dir, binName string, tensors map[string]Float32Tensor, meta map[string]any) (*Manifest, error) {
	if binName == "" {
		binName = "weights.bin"
	}
	binPath := filepath.Join(dir, binName)
	manPath := filepath.Join(dir, "manifest.json")
	if strings.EqualFold(binPath, manPath) {
		return nil, fmt.Errorf("ckpt: %q names the manifest", binName)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, fmt.Errorf("ckpt: mkdir %s: %w", dir, err)
	}

	names := make([]string, 0, len(tensors))
	for k := range tensors {
		names = append(names, k)
	}
	sort.Strings(names)

	// Prepare both files before replacing either. Metadata can fail to
	// encode even after all the weights have been written.
	stage, err := os.MkdirTemp(dir, ".ckpt-")
	if err != nil {
		return nil, fmt.Errorf("ckpt: stage checkpoint: %w", err)
	}
	defer os.RemoveAll(stage)
	tmpBin := filepath.Join(stage, "weights.bin")
	tmpMan := filepath.Join(stage, "manifest.json")
	f, err := os.Create(tmpBin)
	if err != nil {
		return nil, fmt.Errorf("ckpt: create %s: %w", tmpBin, err)
	}
	h := sha256.New()

	infos := make([]TensorInfo, 0, len(names))
	var offset int64
	for _, name := range names {
		t := tensors[name]
		ti := TensorInfo{
			Name:   name,
			DType:  "float32",
			Shape:  append([]int{}, t.Shape...), // Encode a scalar as [] in JSON.
			Offset: offset,
		}
		numel, err := ti.Numel()
		if err != nil {
			f.Close()
			return nil, err
		}
		if int64(len(t.Data)) != numel {
			f.Close()
			return nil, fmt.Errorf("ckpt: tensor %q data len %d != shape numel %d", name, len(t.Data), numel)
		}
		buf := make([]byte, len(t.Data)*4)
		for i, v := range t.Data {
			binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
		}
		if _, err := f.Write(buf); err != nil {
			f.Close()
			return nil, fmt.Errorf("ckpt: write %s: %w", name, err)
		}
		h.Write(buf)
		ti.NBytes = int64(len(buf))
		offset += ti.NBytes
		infos = append(infos, ti)
	}
	if err := f.Close(); err != nil {
		return nil, fmt.Errorf("ckpt: close %s: %w", tmpBin, err)
	}

	m := &Manifest{
		Format:   FormatV1,
		File:     binName,
		SHA256:   hex.EncodeToString(h.Sum(nil)),
		Metadata: meta,
		Tensors:  infos,
	}
	mBytes, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("ckpt: marshal manifest: %w", err)
	}
	mBytes = append(mBytes, '\n')
	if err := os.WriteFile(tmpMan, mBytes, 0o644); err != nil {
		return nil, fmt.Errorf("ckpt: write %s: %w", tmpMan, err)
	}
	if err := os.Rename(tmpBin, binPath); err != nil {
		return nil, fmt.Errorf("ckpt: rename %s: %w", binPath, err)
	}
	if err := os.Rename(tmpMan, manPath); err != nil {
		return nil, fmt.Errorf("ckpt: rename %s: %w", manPath, err)
	}
	return m, nil
}

// LoadFloat32 loads dir/manifest.json and its binary weight file, verifying
// the SHA-256 digest (when present) and returning all tensors as float32.
// Both "float32" and "bfloat16" source dtypes are supported.
func LoadFloat32(dir string) (map[string]Float32Tensor, *Manifest, error) {
	m, err := ReadManifest(filepath.Join(dir, "manifest.json"))
	if err != nil {
		return nil, nil, err
	}
	binPath := filepath.Join(dir, m.File)
	raw, err := os.ReadFile(binPath)
	if err != nil {
		return nil, nil, fmt.Errorf("ckpt: read %s: %w", binPath, err)
	}
	if m.SHA256 != "" {
		sum := sha256.Sum256(raw)
		got := hex.EncodeToString(sum[:])
		if got != m.SHA256 {
			return nil, nil, fmt.Errorf("ckpt: %s sha256 mismatch: got %s, want %s", binPath, got, m.SHA256)
		}
	}

	out := make(map[string]Float32Tensor, len(m.Tensors))
	for _, ti := range m.Tensors {
		numel, err := ti.Numel()
		if err != nil {
			return nil, nil, err
		}
		var elemBytes int64
		switch ti.DType {
		case "float32", "f32", "":
			elemBytes = 4
		case "bfloat16", "bf16":
			elemBytes = 2
		default:
			return nil, nil, fmt.Errorf("ckpt: unsupported dtype %q for tensor %q", ti.DType, ti.Name)
		}
		wantBytes := numel * elemBytes
		if ti.NBytes != 0 && ti.NBytes != wantBytes {
			return nil, nil, fmt.Errorf("ckpt: tensor %q nbytes=%d, want %d", ti.Name, ti.NBytes, wantBytes)
		}
		if ti.Offset < 0 || ti.Offset+wantBytes > int64(len(raw)) {
			return nil, nil, fmt.Errorf("ckpt: tensor %q slice [%d:%d] out of range [0:%d]", ti.Name, ti.Offset, ti.Offset+wantBytes, len(raw))
		}
		slice := raw[ti.Offset : ti.Offset+wantBytes]
		data := make([]float32, numel)
		if elemBytes == 4 {
			for i := int64(0); i < numel; i++ {
				data[i] = math.Float32frombits(binary.LittleEndian.Uint32(slice[i*4 : i*4+4]))
			}
		} else {
			for i := int64(0); i < numel; i++ {
				bf := binary.LittleEndian.Uint16(slice[i*2 : i*2+2])
				data[i] = math.Float32frombits(uint32(bf) << 16)
			}
		}
		out[ti.Name] = Float32Tensor{
			Shape: append([]int(nil), ti.Shape...),
			Data:  data,
		}
	}
	return out, m, nil
}

// ReadInt32Bin reads a flat little-endian int32 binary file (such as
// PROTOCOL.md's batches.bin).
func ReadInt32Bin(path string) ([]int32, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("ckpt: read %s: %w", path, err)
	}
	if len(raw)%4 != 0 {
		return nil, fmt.Errorf("ckpt: %s size %d is not a multiple of 4", path, len(raw))
	}
	out := make([]int32, len(raw)/4)
	for i := range out {
		out[i] = int32(binary.LittleEndian.Uint32(raw[i*4 : i*4+4]))
	}
	return out, nil
}
