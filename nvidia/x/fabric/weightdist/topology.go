package weightdist

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// GroveTopologyDomains is the canonical Grove ClusterTopology domain order
// from broadest to narrowest.
var GroveTopologyDomains = []string{
	"region",
	"zone",
	"datacenter",
	"block",
	"rack",
	"host",
	"numa",
}

// TopologyPolicy defines a transfer-domain constraint between a pulling target
// and its P2P source candidates. When Required is true, candidates outside
// LocalValue (or any candidate when LocalValue is empty) are filtered out.
// When Required is false ("preferred"), same-domain candidates are stably
// partitioned ahead of the rest.
type TopologyPolicy struct {
	Domain     string
	Required   bool
	LocalValue string
}

// ResolveLevels parses a comma-separated list of topology levels (broad to
// narrow). An empty or whitespace-only string defaults to a copy of
// [GroveTopologyDomains].
func ResolveLevels(raw string) []string {
	if strings.TrimSpace(raw) == "" {
		out := make([]string, len(GroveTopologyDomains))
		copy(out, GroveTopologyDomains)
		return out
	}
	var levels []string
	for _, part := range strings.Split(raw, ",") {
		if lvl := strings.TrimSpace(part); lvl != "" {
			levels = append(levels, lvl)
		}
	}
	if len(levels) == 0 {
		out := make([]string, len(GroveTopologyDomains))
		copy(out, GroveTopologyDomains)
		return out
	}
	return levels
}

// LocalTopology resolves this node's {domain: value} map. If rawJSON is
// non-empty it is parsed as a JSON object of string values; otherwise mountDir
// is scanned for regular non-dotfile entries whose trimmed contents provide
// each domain's value.
func LocalTopology(rawJSON, mountDir string) (map[string]string, error) {
	if strings.TrimSpace(rawJSON) != "" {
		var parsed map[string]any
		if err := json.Unmarshal([]byte(rawJSON), &parsed); err != nil {
			return nil, fmt.Errorf("parse local topology json: %w", err)
		}
		out := make(map[string]string, len(parsed))
		for k, v := range parsed {
			s, ok := v.(string)
			if !ok {
				continue
			}
			if strings.TrimSpace(s) != "" {
				out[k] = s
			}
		}
		return out, nil
	}

	if mountDir == "" {
		return map[string]string{}, nil
	}
	entries, err := os.ReadDir(mountDir)
	if err != nil {
		if os.IsNotExist(err) {
			return map[string]string{}, nil
		}
		return nil, fmt.Errorf("read topology mount dir %s: %w", mountDir, err)
	}
	out := make(map[string]string)
	for _, e := range entries {
		name := e.Name()
		if strings.HasPrefix(name, ".") || e.IsDir() {
			continue
		}
		data, err := os.ReadFile(filepath.Join(mountDir, name))
		if err != nil {
			continue
		}
		if val := strings.TrimSpace(string(data)); val != "" {
			out[name] = val
		}
	}
	return out, nil
}

// ParseTopologyPolicy constructs a [TopologyPolicy] from a configured domain,
// enforcement string ("required" or "preferred"), and local topology map.
// Returns nil when domain is empty. Any unrecognized enforcement value fails
// closed to Required: true.
func ParseTopologyPolicy(domain, enforcement string, local map[string]string) *TopologyPolicy {
	d := strings.TrimSpace(domain)
	if d == "" {
		return nil
	}
	enf := strings.ToLower(strings.TrimSpace(enforcement))
	required := enf != "preferred"
	var localVal string
	if local != nil {
		if v := strings.TrimSpace(local[d]); v != "" {
			localVal = local[d]
		}
	}
	return &TopologyPolicy{
		Domain:     d,
		Required:   required,
		LocalValue: localVal,
	}
}

// BlocksSelection reports whether policy forbids P2P selection because
// policy.Required is true and this node has no known value for policy.Domain.
func BlocksSelection(policy *TopologyPolicy) bool {
	return policy != nil && policy.Required && strings.TrimSpace(policy.LocalValue) == ""
}

// InDomain reports whether candidate published policy.LocalValue for policy.Domain.
func InDomain(candidate SourceInstanceRef, policy *TopologyPolicy) bool {
	if policy == nil || strings.TrimSpace(policy.LocalValue) == "" || len(candidate.Topology) == 0 {
		return false
	}
	v, ok := candidate.Topology[policy.Domain]
	if !ok || strings.TrimSpace(v) == "" {
		return false
	}
	return v == policy.LocalValue
}

// ApplyTopologyPolicy filters (when policy.Required is true) or stably
// partitions (when policy.Required is false) candidates according to policy.
// A nil policy returns a shallow copy of candidates unchanged.
func ApplyTopologyPolicy(candidates []SourceInstanceRef, policy *TopologyPolicy) []SourceInstanceRef {
	if policy == nil {
		out := make([]SourceInstanceRef, len(candidates))
		copy(out, candidates)
		return out
	}
	matched := make([]SourceInstanceRef, 0, len(candidates))
	var rest []SourceInstanceRef
	for _, c := range candidates {
		if InDomain(c, policy) {
			matched = append(matched, c)
		} else if !policy.Required {
			rest = append(rest, c)
		}
	}
	if policy.Required {
		return matched
	}
	return append(matched, rest...)
}
