package egcompilecmd

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"

	modelfacts "github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

// DeployConfig is the explicit deployment specification (deploy.yaml or JSON)
// consumed by deterministic AOT eg compile.
type DeployConfig struct {
	Version     int               `json:"version"`
	Device      string            `json:"device"`
	Parallelism DeployParallelism `json:"parallelism"`
	SGLang      DeploySGLang      `json:"sglang"`
	KVCache     DeployKVCache     `json:"kv_cache"`
}

// DeployParallelism records tensor- and expert-parallel degrees.
type DeployParallelism struct {
	TP int `json:"tp"`
	EP int `json:"ep"`
}

// DeploySGLang records SGLang CUDA graph bucket configuration.
type DeploySGLang struct {
	CUDAGraphBuckets []int `json:"cuda_graph_buckets"`
}

// DeployKVCache records the deployed KV cache storage dtype.
type DeployKVCache struct {
	DType string `json:"dtype"`
}

// ResolvedDevice holds deterministic hardware facts resolved solely from
// devicetable without any live CUDA device probes.
type ResolvedDevice struct {
	ID                  string          `json:"id"`
	Target              string          `json:"target"`
	Product             string          `json:"product,omitempty"`
	SMs                 int64           `json:"sms,omitempty"`
	SharedPerBlockOptin int64           `json:"shared_per_block_optin,omitempty"`
	SharedPerSM         int64           `json:"shared_per_sm,omitempty"`
	ThreadsPerSM        int64           `json:"threads_per_sm,omitempty"`
	BlocksPerSM         int64           `json:"blocks_per_sm,omitempty"`
	TMEMPerSM           int64           `json:"tmem_per_sm,omitempty"`
	Features            map[string]bool `json:"features,omitempty"`
}

// ParseDeploy parses and validates a deploy.yaml (minimal strict YAML subset)
// or JSON deployment specification and resolves its canonical devicetable facts.
func ParseDeploy(data []byte) (*DeployConfig, *ResolvedDevice, error) {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 {
		return nil, nil, errors.New("deploy: empty input")
	}
	var cfg DeployConfig
	var err error
	if trimmed[0] == '{' {
		err = parseDeployJSON(trimmed, &cfg)
	} else {
		err = parseDeployYAML(string(data), &cfg)
	}
	if err != nil {
		return nil, nil, err
	}
	dev, err := cfg.Validate()
	if err != nil {
		return nil, nil, err
	}
	return &cfg, dev, nil
}

func parseDeployJSON(data []byte, out *DeployConfig) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(out); err != nil {
		return fmt.Errorf("deploy: decode json: %w", err)
	}
	if dec.More() {
		return errors.New("deploy: trailing data after json object")
	}
	return nil
}

// parseDeployYAML parses the strict YAML subset used by deploy.yaml:
// top-level and 1-level-nested mappings, scalar ints/strings, flow lists
// ([1, 2, 4]) and block lists (- 1), and # comments. Unknown keys, duplicate
// keys, tabs, and malformed lines are rejected.
func parseDeployYAML(src string, out *DeployConfig) error {
	lines := strings.Split(strings.ReplaceAll(src, "\r\n", "\n"), "\n")
	seenTop := make(map[string]bool)
	seenSub := map[string]map[string]bool{
		"parallelism": {},
		"sglang":      {},
		"kv_cache":    {},
	}

	section := ""
	sectionIndent := 0
	inList := false
	listIndent := 0

	for idx, raw := range lines {
		lineNo := idx + 1
		line := stripYAMLComment(raw)
		if strings.TrimSpace(line) == "" {
			continue
		}
		if strings.Contains(line[:len(line)-len(strings.TrimLeft(line, " \t"))], "\t") {
			return fmt.Errorf("deploy:%d: tabs are not allowed for indentation", lineNo)
		}
		indent := len(line) - len(strings.TrimLeft(line, " "))
		body := strings.TrimSpace(line)

		// Block list item under sglang.cuda_graph_buckets.
		if inList && strings.HasPrefix(body, "-") && indent >= listIndent {
			itemStr := strings.TrimSpace(strings.TrimPrefix(body, "-"))
			v, err := parseStrictInt(itemStr)
			if err != nil {
				return fmt.Errorf("deploy:%d: cuda_graph_buckets item %q: %w", lineNo, itemStr, err)
			}
			out.SGLang.CUDAGraphBuckets = append(out.SGLang.CUDAGraphBuckets, v)
			continue
		}
		if indent == 0 {
			section = ""
			sectionIndent = 0
			inList = false
		} else if section == "" || indent < sectionIndent {
			return fmt.Errorf("deploy:%d: unexpected indentation", lineNo)
		}

		key, val, ok := strings.Cut(body, ":")
		if !ok {
			return fmt.Errorf("deploy:%d: expected key: value", lineNo)
		}
		key = strings.TrimSpace(key)
		val = strings.TrimSpace(val)
		if key == "" {
			return fmt.Errorf("deploy:%d: empty key", lineNo)
		}

		if indent == 0 {
			if seenTop[key] {
				return fmt.Errorf("deploy:%d: duplicate key %q", lineNo, key)
			}
			seenTop[key] = true
			switch key {
			case "version":
				v, err := parseStrictInt(val)
				if err != nil {
					return fmt.Errorf("deploy:%d: version %q: %w", lineNo, val, err)
				}
				out.Version = v
			case "device":
				s, err := parseYAMLString(val)
				if err != nil {
					return fmt.Errorf("deploy:%d: device: %w", lineNo, err)
				}
				out.Device = s
			case "parallelism", "sglang", "kv_cache":
				if val != "" {
					return fmt.Errorf("deploy:%d: %s must be a mapping", lineNo, key)
				}
				section = key
				sectionIndent = 1
			default:
				return fmt.Errorf("deploy:%d: unknown key %q", lineNo, key)
			}
			continue
		}

		// Nested section key.
		inList = false
		if sectionIndent == 1 {
			sectionIndent = indent
		} else if indent != sectionIndent {
			return fmt.Errorf("deploy:%d: inconsistent indentation in %s", lineNo, section)
		}
		if seenSub[section][key] {
			return fmt.Errorf("deploy:%d: duplicate key %s.%s", lineNo, section, key)
		}
		seenSub[section][key] = true

		switch section {
		case "parallelism":
			v, err := parseStrictInt(val)
			if err != nil {
				return fmt.Errorf("deploy:%d: parallelism.%s %q: %w", lineNo, key, val, err)
			}
			switch key {
			case "tp":
				out.Parallelism.TP = v
			case "ep":
				out.Parallelism.EP = v
			default:
				return fmt.Errorf("deploy:%d: unknown key parallelism.%s", lineNo, key)
			}
		case "sglang":
			if key != "cuda_graph_buckets" {
				return fmt.Errorf("deploy:%d: unknown key sglang.%s", lineNo, key)
			}
			if val == "" {
				inList = true
				listIndent = indent
				continue
			}
			buckets, err := parseFlowIntList(val)
			if err != nil {
				return fmt.Errorf("deploy:%d: sglang.cuda_graph_buckets: %w", lineNo, err)
			}
			out.SGLang.CUDAGraphBuckets = buckets
		case "kv_cache":
			if key != "dtype" {
				return fmt.Errorf("deploy:%d: unknown key kv_cache.%s", lineNo, key)
			}
			s, err := parseYAMLString(val)
			if err != nil {
				return fmt.Errorf("deploy:%d: kv_cache.dtype: %w", lineNo, err)
			}
			out.KVCache.DType = s
		}
	}
	return nil
}

func stripYAMLComment(line string) string {
	var inSingle, inDouble bool
	for i := 0; i < len(line); i++ {
		switch line[i] {
		case '\'':
			if !inDouble {
				inSingle = !inSingle
			}
		case '"':
			if !inSingle && (i == 0 || line[i-1] != '\\') {
				inDouble = !inDouble
			}
		case '#':
			if !inSingle && !inDouble {
				return line[:i]
			}
		}
	}
	return line
}

func parseYAMLString(s string) (string, error) {
	if s == "" {
		return "", errors.New("missing value")
	}
	if len(s) >= 2 && s[0] == '"' && s[len(s)-1] == '"' {
		u, err := strconv.Unquote(s)
		if err != nil {
			return "", err
		}
		return u, nil
	}
	if len(s) >= 2 && s[0] == '\'' && s[len(s)-1] == '\'' {
		return strings.ReplaceAll(s[1:len(s)-1], "''", "'"), nil
	}
	if strings.ContainsAny(s, "[]{}") {
		return "", fmt.Errorf("unexpected scalar %q", s)
	}
	return s, nil
}

func parseStrictInt(s string) (int, error) {
	if s == "" {
		return 0, errors.New("missing integer")
	}
	v, err := strconv.Atoi(s)
	if err != nil {
		return 0, fmt.Errorf("invalid integer %q", s)
	}
	return v, nil
}

func parseFlowIntList(s string) ([]int, error) {
	if !strings.HasPrefix(s, "[") || !strings.HasSuffix(s, "]") {
		return nil, fmt.Errorf("expected [...] list, got %q", s)
	}
	inner := strings.TrimSpace(s[1 : len(s)-1])
	if inner == "" {
		return nil, nil
	}
	parts := strings.Split(inner, ",")
	out := make([]int, 0, len(parts))
	for _, p := range parts {
		v, err := parseStrictInt(strings.TrimSpace(p))
		if err != nil {
			return nil, err
		}
		out = append(out, v)
	}
	return out, nil
}

// Validate checks d and resolves its canonical devicetable record without
// probing any CUDA hardware.
func (d *DeployConfig) Validate() (*ResolvedDevice, error) {
	if d.Version != 1 {
		return nil, fmt.Errorf("deploy: unsupported version %d (want 1)", d.Version)
	}
	if strings.TrimSpace(d.Device) == "" {
		return nil, errors.New("deploy: device is required")
	}
	prof, err := devicetable.LookupProfile(d.Device)
	if err != nil {
		return nil, fmt.Errorf("deploy: unknown device %q: %w", d.Device, err)
	}
	if !isCanonicalDeviceID(d.Device, prof) {
		return nil, fmt.Errorf("deploy: non-canonical device id %q (use %q)", d.Device, canonicalDeviceHint(prof))
	}
	if d.Parallelism.TP <= 0 {
		return nil, fmt.Errorf("deploy: parallelism.tp %d must be positive", d.Parallelism.TP)
	}
	if d.Parallelism.EP <= 0 {
		return nil, fmt.Errorf("deploy: parallelism.ep %d must be positive", d.Parallelism.EP)
	}
	if len(d.SGLang.CUDAGraphBuckets) == 0 {
		return nil, errors.New("deploy: sglang.cuda_graph_buckets must not be empty")
	}
	prev := 0
	for i, b := range d.SGLang.CUDAGraphBuckets {
		if b <= 0 {
			return nil, fmt.Errorf("deploy: sglang.cuda_graph_buckets[%d] = %d must be positive", i, b)
		}
		if b <= prev {
			return nil, fmt.Errorf("deploy: sglang.cuda_graph_buckets must be strictly increasing without duplicates (%d after %d)", b, prev)
		}
		prev = b
	}
	smNum, err := parseSMNumber(prof.Target)
	if err != nil {
		return nil, fmt.Errorf("deploy: target %q: %w", prof.Target, err)
	}
	switch d.KVCache.DType {
	case "bf16":
		if smNum < 80 {
			return nil, fmt.Errorf("deploy: kv_cache.dtype %q is unsupported on %s", d.KVCache.DType, prof.Target)
		}
	case "e4m3":
		if smNum < 89 {
			return nil, fmt.Errorf("deploy: kv_cache.dtype %q requires sm_89+ (unsupported on %s)", d.KVCache.DType, prof.Target)
		}
	default:
		return nil, fmt.Errorf("deploy: unsupported kv_cache.dtype %q (want bf16 or e4m3)", d.KVCache.DType)
	}

	resolved := &ResolvedDevice{
		ID:      d.Device,
		Target:  prof.Target,
		Product: prof.Product,
	}
	if prof.SMs.Known() {
		resolved.SMs = prof.SMs.Value
	}
	if prof.SharedPerBlockOptin.Known() {
		resolved.SharedPerBlockOptin = prof.SharedPerBlockOptin.Value
	}
	if prof.SharedPerSM.Known() {
		resolved.SharedPerSM = prof.SharedPerSM.Value
	}
	if prof.ThreadsPerSM.Known() {
		resolved.ThreadsPerSM = prof.ThreadsPerSM.Value
	}
	if prof.BlocksPerSM.Known() {
		resolved.BlocksPerSM = prof.BlocksPerSM.Value
	}
	if prof.TMEMPerSM.Known() {
		resolved.TMEMPerSM = prof.TMEMPerSM.Value
	}
	if tgt, ok := devicetable.LookupTarget(prof.Target); ok {
		feats := make(map[string]bool)
		for name, f := range tgt.Features {
			if f.Source == devicetable.Probed {
				feats[name] = f.Supported
			}
		}
		if len(feats) > 0 {
			resolved.Features = feats
		}
	}
	return resolved, nil
}

// ValidateWithModel checks that d's parallelism and target architecture are
// compatible with m, returning the KV head replication factor (1 when sharded,
// tp/kv_heads when replicated).
func (d *DeployConfig) ValidateWithModel(m *modelfacts.Model, dev *ResolvedDevice) (int, error) {
	smNum, err := parseSMNumber(dev.Target)
	if err != nil {
		return 0, fmt.Errorf("deploy: target %q: %w", dev.Target, err)
	}
	switch m.Weights {
	case "e4m3":
		if smNum < 89 {
			return 0, fmt.Errorf("deploy: model weights %q require sm_89+ (unsupported on %s)", m.Weights, dev.Target)
		}
	case "nvfp4", "mxfp8":
		if smNum < 100 {
			return 0, fmt.Errorf("deploy: model weights %q require sm_100+ (unsupported on %s)", m.Weights, dev.Target)
		}
	}

	kvRepl := 1
	for i, l := range m.Layers {
		if l.Heads%d.Parallelism.TP != 0 {
			return 0, fmt.Errorf("deploy: layer %d heads %d not divisible by tp %d", i, l.Heads, d.Parallelism.TP)
		}
		if l.KVHeads%d.Parallelism.TP != 0 {
			if d.Parallelism.TP%l.KVHeads != 0 {
				return 0, fmt.Errorf("deploy: layer %d kv_heads %d incompatible with tp %d", i, l.KVHeads, d.Parallelism.TP)
			}
			repl := d.Parallelism.TP / l.KVHeads
			if repl > kvRepl {
				kvRepl = repl
			}
		}
		if e := l.MLP.Experts; e != nil {
			if e.Count%d.Parallelism.EP != 0 {
				return 0, fmt.Errorf("deploy: layer %d experts %d not divisible by ep %d", i, e.Count, d.Parallelism.EP)
			}
		}
	}
	return kvRepl, nil
}

func isCanonicalDeviceID(id string, prof devicetable.Profile) bool {
	if id == prof.Target {
		return true
	}
	if prof.Product != "" && (id == prof.Product || id == "NVIDIA "+prof.Product) {
		return true
	}
	return false
}

func canonicalDeviceHint(prof devicetable.Profile) string {
	if prof.Product != "" {
		return prof.Product
	}
	return prof.Target
}

func parseSMNumber(target string) (int, error) {
	norm := devicetable.Normalize(target)
	numStr, ok := strings.CutPrefix(norm, "sm_")
	if !ok || numStr == "" {
		return 0, fmt.Errorf("unrecognized sm target %q", target)
	}
	return strconv.Atoi(numStr)
}
