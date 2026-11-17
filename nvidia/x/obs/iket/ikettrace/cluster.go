package ikettrace

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strconv"
	"strings"
)

// EnabledClusterRule specifies the cluster-selection rule for a kernel-name
// pattern in an --enabled-cluster-config JSON object.
//
// When All is true (parsed from JSON null or "all"), the full grid is dumped
// for matching kernels. Otherwise Cluster holds the target [X, Y, Z] cluster
// coordinate.
type EnabledClusterRule struct {
	Cluster [3]int
	All     bool
}

// UnmarshalJSON decodes a JSON rule value of the form [x, y, z], null, or "all".
func (r *EnabledClusterRule) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if bytes.Equal(trimmed, []byte("null")) {
		*r = EnabledClusterRule{All: true}
		return nil
	}
	if len(trimmed) > 0 && trimmed[0] == '"' {
		var s string
		if err := json.Unmarshal(trimmed, &s); err != nil {
			return fmt.Errorf("iket: invalid enabled-cluster string rule: %w", err)
		}
		if s == "all" {
			*r = EnabledClusterRule{All: true}
			return nil
		}
		c, err := ParseEnabledCluster(s)
		if err != nil {
			return fmt.Errorf("iket: invalid enabled-cluster rule %q (want \"all\" or [x, y, z]): %w", s, err)
		}
		*r = EnabledClusterRule{Cluster: c}
		return nil
	}
	var coords []int
	if err := json.Unmarshal(trimmed, &coords); err != nil {
		return fmt.Errorf("iket: enabled-cluster rule must be [x, y, z], \"all\", or null: %w", err)
	}
	if len(coords) != 3 {
		return fmt.Errorf("iket: enabled-cluster array must have 3 coordinates, got %d", len(coords))
	}
	if coords[0] < 0 || coords[1] < 0 || coords[2] < 0 {
		return fmt.Errorf("iket: negative enabled-cluster coordinate %v", coords)
	}
	*r = EnabledClusterRule{Cluster: [3]int{coords[0], coords[1], coords[2]}}
	return nil
}

// MarshalJSON encodes r as "all" when r.All is true, or as [x, y, z].
func (r EnabledClusterRule) MarshalJSON() ([]byte, error) {
	if r.All {
		return json.Marshal("all")
	}
	return json.Marshal(r.Cluster)
}

// ParseEnabledCluster parses an "X,Y,Z" cluster coordinate string as accepted
// by CUTLASS run-iket --enabled-cluster.
func ParseEnabledCluster(s string) ([3]int, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return [3]int{}, errors.New("iket: empty enabled-cluster coordinate string")
	}
	parts := strings.Split(s, ",")
	if len(parts) != 3 {
		return [3]int{}, fmt.Errorf("iket: enabled-cluster %q must have 3 comma-separated coordinates X,Y,Z", s)
	}
	var out [3]int
	for i, p := range parts {
		v, err := strconv.Atoi(strings.TrimSpace(p))
		if err != nil {
			return [3]int{}, fmt.Errorf("iket: invalid coordinate %q in enabled-cluster %q: %w", p, s, err)
		}
		if v < 0 {
			return [3]int{}, fmt.Errorf("iket: negative coordinate %d in enabled-cluster %q", v, s)
		}
		out[i] = v
	}
	return out, nil
}

// ParseEnabledClusterConfig parses a JSON object mapping kernel-name patterns
// to [x, y, z], null, or "all", as accepted by CUTLASS run-iket
// --enabled-cluster-config.
func ParseEnabledClusterConfig(r io.Reader) (map[string]EnabledClusterRule, error) {
	if r == nil {
		return nil, errors.New("iket: nil enabled-cluster-config reader")
	}
	var raw map[string]json.RawMessage
	dec := json.NewDecoder(r)
	if err := dec.Decode(&raw); err != nil {
		return nil, fmt.Errorf("iket: decode enabled-cluster-config: %w", err)
	}
	if raw == nil {
		return nil, errors.New("iket: enabled-cluster-config must be a JSON object")
	}
	rules := make(map[string]EnabledClusterRule, len(raw))
	for pattern, msg := range raw {
		if pattern == "" {
			return nil, errors.New("iket: empty kernel pattern in enabled-cluster-config")
		}
		var rule EnabledClusterRule
		if err := json.Unmarshal(msg, &rule); err != nil {
			return nil, fmt.Errorf("iket: pattern %q: %w", pattern, err)
		}
		rules[pattern] = rule
	}
	return rules, nil
}

// ResolveEnabledCluster resolves the enabled cluster for kernelName against
// per-kernel rules and a fallback global --enabled-cluster setting, matching
// CUTLASS run-iket semantics:
//   - An exact key match in rules wins first.
//   - Otherwise, the longest pattern in rules that is a substring of
//     kernelName wins (breaking length ties lexicographically by pattern).
//   - If the winning rule has All == true (from null or "all"), fullDump is
//     true and cluster is [3]int{0, 0, 0}.
//   - If no rule matches, global is used when non-nil (fullDump = false);
//     when global is nil, fullDump is true.
func ResolveEnabledCluster(rules map[string]EnabledClusterRule, global *[3]int, kernelName string) (cluster [3]int, fullDump bool) {
	if rule, ok := rules[kernelName]; ok {
		if rule.All {
			return [3]int{}, true
		}
		return rule.Cluster, false
	}

	bestPattern := ""
	var bestRule EnabledClusterRule
	found := false
	for pattern, rule := range rules {
		if pattern == "" || !strings.Contains(kernelName, pattern) {
			continue
		}
		if !found || len(pattern) > len(bestPattern) || (len(pattern) == len(bestPattern) && pattern < bestPattern) {
			bestPattern = pattern
			bestRule = rule
			found = true
		}
	}
	if found {
		if bestRule.All {
			return [3]int{}, true
		}
		return bestRule.Cluster, false
	}

	if global != nil {
		return *global, false
	}
	return [3]int{}, true
}

// ClampEnabledCluster returns target if target is within the grid's cluster
// dimensions, or (0, 0, 0) when any coordinate of target is out of range,
// matching CUTLASS --enabled-cluster fallback semantics.
func ClampEnabledCluster(target, gridClusters [3]int) [3]int {
	for i := range 3 {
		n := max(1, gridClusters[i])
		if target[i] < 0 || target[i] >= n {
			return [3]int{0, 0, 0}
		}
	}
	return target
}
