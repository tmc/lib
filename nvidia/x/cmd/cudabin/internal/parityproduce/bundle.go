package parityproduce

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/parityrun"
)

// Bundle kinds (SLICE1 §16.2).
const (
	BundleFull          = "full"
	BundleMinimal       = "minimal"
	BundleMinimalOracle = "minimal+oracle"
)

// WriteBundle copies receipt.json and the blobs a bundle of the given
// kind needs from the full bundle in src to a new bundle in dst.
//
// A minimal bundle holds the input blobs of every case in parity.refutes
// and of every case on their derived_from chains, the candidate's and
// controls' output blobs (every call) for the refuted cases, and every
// oracle program whose source is "bundle". minimal+oracle adds the
// oracle outputs for the refuted cases. A full bundle holds every blob
// the receipt names. It is an error if src lacks any of them.
func WriteBundle(src, dst, kind string) ([]string, error) {
	data, err := os.ReadFile(filepath.Join(src, "receipt.json"))
	if err != nil {
		return nil, err
	}
	var r map[string]any
	if err := json.Unmarshal(data, &r); err != nil {
		return nil, fmt.Errorf("receipt.json: %w", err)
	}
	var need []string
	switch kind {
	case BundleFull, BundleMinimal, BundleMinimalOracle:
		need, err = blobDigests(r, kind)
		if err != nil {
			return nil, err
		}
	default:
		return nil, fmt.Errorf("unknown bundle kind %q", kind)
	}
	env := environmentDigests(r)
	in := parityrun.BlobDir(filepath.Join(src, "blobs"))
	out := blobStore(filepath.Join(dst, "blobs"))
	var wrote []string
	for _, d := range need {
		if env[d] {
			continue
		}
		b, err := in.Open(d)
		if err != nil {
			return nil, fmt.Errorf("%s bundle: %w", kind, err)
		}
		if parityrun.Digest(b) != d {
			return nil, fmt.Errorf("%s bundle: blob %s is corrupt", kind, d)
		}
		if err := out.put(b); err != nil {
			return nil, err
		}
		wrote = append(wrote, d)
	}
	if err := os.WriteFile(filepath.Join(dst, "receipt.json"), data, 0o644); err != nil {
		return nil, err
	}
	return wrote, nil
}

// digests returns every "sha256:" string under v, sorted and unique.
func digests(v any) []string {
	set := make(map[string]bool)
	var walk func(v any)
	walk = func(v any) {
		switch v := v.(type) {
		case string:
			if strings.HasPrefix(v, "sha256:") && len(v) == 71 {
				set[v] = true
			}
		case []any:
			for _, e := range v {
				walk(e)
			}
		case map[string]any:
			for _, e := range v {
				walk(e)
			}
		}
	}
	walk(v)
	out := make([]string, 0, len(set))
	for d := range set {
		out = append(out, d)
	}
	sort.Strings(out)
	return out
}

// environmentDigests returns the digests of programs the verifier's
// environment supplies, which no bundle holds.
func environmentDigests(r map[string]any) map[string]bool {
	env := make(map[string]bool)
	ref := func(m any) {
		if m, ok := m.(map[string]any); ok && m["source"] == "environment" {
			if d, ok := m["sha256"].(string); ok {
				env[d] = true
			}
		}
	}
	subject := func(s any) {
		if s, ok := s.(map[string]any); ok {
			ref(s["original"])
			// A ported subject's file is rebuilt from its original.
			if s["original"] != nil {
				if d, ok := s["sha256"].(string); ok {
					env[d] = true
				}
			}
			if d, ok := s["driver_sha256"].(string); ok {
				env[d] = true
			}
		}
	}
	subject(r["candidate"])
	for _, c := range asList(r["controls"]) {
		if c, ok := c.(map[string]any); ok {
			subject(c["subject"])
		}
	}
	for _, o := range asList(r["oracles"]) {
		if o, ok := o.(map[string]any); ok {
			ref(o["program"])
		}
	}
	return env
}

func asList(v any) []any {
	l, _ := v.([]any)
	return l
}

func asMap(v any) map[string]any {
	m, _ := v.(map[string]any)
	return m
}

// blobDigests lists the blobs a bundle of the given kind holds: input
// values, subject outputs (every call), oracle outputs, and oracle
// programs shipped in the bundle, for every case (full) or for the cases
// in parity.refutes and their derived_from chains (minimal).
func blobDigests(r map[string]any, kind string) ([]string, error) {
	parity := asMap(r["parity"])
	cases := make(map[string]map[string]any)
	var all []string
	for _, c := range asList(asMap(r["inputs"])["cases"]) {
		cm := asMap(c)
		if id, ok := cm["id"].(string); ok {
			cases[id] = cm
			all = append(all, id)
		}
	}
	refutes, withOracle := all, true
	if kind != BundleFull {
		refutes, withOracle = nil, kind == BundleMinimalOracle
		for _, c := range asList(parity["refutes"]) {
			if s, ok := c.(string); ok {
				refutes = append(refutes, s)
			}
		}
		if len(refutes) == 0 {
			return nil, fmt.Errorf("%s bundle: parity.refutes is empty", kind)
		}
	}
	var keep []any
	chain := make(map[string]bool)
	for _, id := range refutes {
		for cur := id; cur != "" && !chain[cur]; {
			c, ok := cases[cur]
			if !ok {
				return nil, fmt.Errorf("%s bundle: case %s is not in inputs", kind, cur)
			}
			chain[cur] = true
			keep = append(keep, c["values"])
			cur, _ = c["derived_from"].(string)
		}
	}
	for _, id := range refutes {
		keep = append(keep, asMap(parity["candidate_outputs"])[id])
		for _, byCase := range asMap(parity["control_outputs"]) {
			keep = append(keep, asMap(byCase)[id])
		}
		for _, c := range asList(parity["cases"]) {
			if cm := asMap(c); cm["id"] == id {
				keep = append(keep, cm["calls"])
			}
		}
		for _, byCase := range asMap(parity["calls"]) {
			keep = append(keep, asMap(byCase)[id])
		}
		if withOracle {
			for _, o := range asList(r["oracles"]) {
				keep = append(keep, asMap(asMap(o)["outputs"])[id])
			}
		}
	}
	for _, o := range asList(r["oracles"]) {
		if p := asMap(asMap(o)["program"]); p["source"] == "bundle" {
			keep = append(keep, p["sha256"])
		}
	}
	return digests(keep), nil
}
