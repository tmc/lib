package ckpt

import (
	"encoding/json"
	"errors"
	"io"
	"path/filepath"
)

// WeightRule reports whether the named checkpoint tensor is needed for role
// (for example "main" or "draft").
type WeightRule func(tensorName, role string) bool

// SelectShards filters available shard paths using the weight_map in r
// (formatted as [safetensors.IndexFile]). It returns nil, nil when the index
// is unreadable, malformed, incomplete, contains unsafe shard paths, has
// ambiguous basenames, or selects no shards, so callers retain full-shard
// fallback. Rule panics are not suppressed.
func SelectShards(r io.Reader, available []string, role string, rule WeightRule) ([]string, error) {
	if rule == nil {
		return nil, errors.New("ckpt: SelectShards requires non-nil WeightRule")
	}
	if r == nil || len(available) == 0 {
		return nil, nil
	}
	var idx struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.NewDecoder(r).Decode(&idx); err != nil {
		return nil, nil
	}
	if len(idx.WeightMap) == 0 {
		return nil, nil
	}

	availableNames := make(map[string]struct{}, len(available))
	for _, p := range available {
		base := filepath.Base(p)
		if _, dup := availableNames[base]; dup {
			return nil, nil
		}
		availableNames[base] = struct{}{}
	}

	indexedNames := make(map[string]struct{})
	selectedNames := make(map[string]struct{})
	for tensorName, shard := range idx.WeightMap {
		if tensorName == "" || shard == "" || filepath.Base(shard) != shard || !filepath.IsLocal(shard) {
			return nil, nil
		}
		indexedNames[shard] = struct{}{}
		if rule(tensorName, role) {
			selectedNames[shard] = struct{}{}
		}
	}
	if len(selectedNames) == 0 {
		return nil, nil
	}
	if len(indexedNames) != len(availableNames) {
		return nil, nil
	}
	for name := range indexedNames {
		if _, ok := availableNames[name]; !ok {
			return nil, nil
		}
	}

	out := make([]string, 0, len(selectedNames))
	for _, p := range available {
		if _, ok := selectedNames[filepath.Base(p)]; ok {
			out = append(out, p)
		}
	}
	return out, nil
}
