// SPDX-License-Identifier: Apache-2.0

package modelopt

import (
	"bytes"
	"encoding/json"
	"fmt"
	"path"
)

// QuantConfigFile is the name of the file ModelOpt writes beside the shards.
const QuantConfigFile = "hf_quant_config.json"

// A QuantConfig is a decoded hf_quant_config.json.
type QuantConfig struct {
	Producer struct {
		Name    string `json:"name"`
		Version string `json:"version"`
	} `json:"producer"`
	Quantization struct {
		QuantAlgo        string   `json:"quant_algo"`
		KVCacheQuantAlgo string   `json:"kv_cache_quant_algo"`
		GroupSize        int      `json:"group_size"`
		ExcludeModules   []string `json:"exclude_modules"`
	} `json:"quantization"`
}

// ParseQuantConfig decodes an hf_quant_config.json. Unknown fields, trailing
// data and malformed exclude patterns are errors.
func ParseQuantConfig(data []byte) (*QuantConfig, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var c QuantConfig
	if err := dec.Decode(&c); err != nil {
		return nil, fmt.Errorf("modelopt: decode %s: %w", QuantConfigFile, err)
	}
	if dec.More() {
		return nil, fmt.Errorf("modelopt: decode %s: trailing data", QuantConfigFile)
	}
	if c.Producer.Name != "modelopt" {
		return nil, fmt.Errorf("modelopt: %s producer is %q, want modelopt", QuantConfigFile, c.Producer.Name)
	}
	if c.Quantization.QuantAlgo == "" {
		return nil, fmt.Errorf("modelopt: %s has no quant_algo", QuantConfigFile)
	}
	for _, p := range c.Quantization.ExcludeModules {
		if _, err := path.Match(p, ""); err != nil {
			return nil, fmt.Errorf("modelopt: exclude pattern %q: %w", p, err)
		}
	}
	return &c, nil
}

// Excluded reports whether module, a dotted module name such as
// "model.layers.0.self_attn.q_proj", matches one of the exclude_modules
// patterns. A pattern's * matches any run of characters, dots included, as
// the exporter's fnmatch does.
func (c *QuantConfig) Excluded(module string) bool {
	return len(c.ExcludedBy(module)) > 0
}

// ExcludedBy returns every exclude_modules pattern that matches module, in
// file order.
func (c *QuantConfig) ExcludedBy(module string) []string {
	var out []string
	for _, p := range c.Quantization.ExcludeModules {
		if ok, _ := path.Match(p, module); ok {
			out = append(out, p)
		}
	}
	return out
}
