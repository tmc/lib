package llamamodel

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// CheckpointQKNorm reports whether the safetensors checkpoint in dir carries
// per-head query and key normalization weights: self_attn.q_norm.weight and
// self_attn.k_norm.weight in each of the layers decoder layers. A
// checkpoint with them in some layers but not others, or with a norm bias, is
// an error, since no architecture this package knows has either. A directory
// with no checkpoint, such as a configuration fixture, reports false.
//
// config.json says nothing about QK-norm, and modelir's config frontend
// resolves none, so the checkpoint is the record of it.
func CheckpointQKNorm(dir string, layers int) (bool, error) {
	names, err := checkpointTensorNames(dir)
	if err != nil {
		return false, err
	}
	var q, k int
	for _, name := range names {
		rest, ok := strings.CutPrefix(name, "model.layers.")
		if !ok {
			continue
		}
		i, suffix, ok := strings.Cut(rest, ".")
		if !ok {
			continue
		}
		if _, err := strconv.Atoi(i); err != nil {
			continue
		}
		switch suffix {
		case "self_attn.q_norm.weight":
			q++
		case "self_attn.k_norm.weight":
			k++
		case "self_attn.q_norm.bias", "self_attn.k_norm.bias":
			return false, fmt.Errorf("checkpoint: %s: qk_norm with a bias is unknown", name)
		}
	}
	switch {
	case q == 0 && k == 0:
		return false, nil
	case q == layers && k == layers:
		return true, nil
	}
	return false, fmt.Errorf("checkpoint: q_norm in %d and k_norm in %d of %d layers", q, k, layers)
}

// checkpointTensorNames lists the tensors in dir's safetensors checkpoint,
// from model.safetensors.index.json when present and from the headers of
// its .safetensors files otherwise.
func checkpointTensorNames(dir string) ([]string, error) {
	data, err := os.ReadFile(filepath.Join(dir, "model.safetensors.index.json"))
	if err == nil {
		var index struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(data, &index); err != nil {
			return nil, fmt.Errorf("parse model.safetensors.index.json: %w", err)
		}
		names := make([]string, 0, len(index.WeightMap))
		for name := range index.WeightMap {
			names = append(names, name)
		}
		sort.Strings(names)
		return names, nil
	}
	if !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	files, err := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if err != nil {
		return nil, err
	}
	var names []string
	for _, file := range files {
		n, err := safetensorsHeaderNames(file)
		if err != nil {
			return nil, fmt.Errorf("read %s: %w", filepath.Base(file), err)
		}
		names = append(names, n...)
	}
	sort.Strings(names)
	return names, nil
}

// maxHeader bounds a safetensors header; real ones are well under a megabyte.
const maxHeader = 100 << 20

func safetensorsHeaderNames(file string) ([]string, error) {
	f, err := os.Open(file)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var n uint64
	if err := binary.Read(f, binary.LittleEndian, &n); err != nil {
		return nil, fmt.Errorf("header length: %w", err)
	}
	if n > maxHeader {
		return nil, fmt.Errorf("header length %d is too large", n)
	}
	buf := make([]byte, n)
	if _, err := io.ReadFull(f, buf); err != nil {
		return nil, fmt.Errorf("header: %w", err)
	}
	var header map[string]json.RawMessage
	if err := json.Unmarshal(buf, &header); err != nil {
		return nil, fmt.Errorf("header: %w", err)
	}
	names := make([]string, 0, len(header))
	for name := range header {
		if name != "__metadata__" {
			names = append(names, name)
		}
	}
	return names, nil
}
