package egcompilecmd

import (
	"bufio"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

type deployment struct {
	facts, device, buckets string
	seq                    int
	tileIR                 bool
}

// readDeployment reads a deliberately small, flat YAML mapping. Values are
// plain or double-quoted strings, integers, booleans, and a flow list of ints.
// No YAML aliases, nested objects or implicit conversions are supported.
func readDeployment(path string) (deployment, error) {
	d := deployment{buckets: "1,16,128", seq: 1024}
	f, err := os.Open(path)
	if err != nil {
		return d, fmt.Errorf("open deployment: %w", err)
	}
	defer f.Close()

	seen := make(map[string]bool)
	s := bufio.NewScanner(f)
	for line := 1; s.Scan(); line++ {
		raw := s.Text()
		trim := strings.TrimSpace(raw)
		if trim == "" || strings.HasPrefix(trim, "#") {
			continue
		}
		key, value, ok := strings.Cut(raw, ":")
		value = strings.TrimSpace(value)
		if !ok || seen[key] || value == "" {
			return d, fmt.Errorf("%s:%d: expected a unique deployment key and value", path, line)
		}
		seen[key] = true
		if key == "facts" || key == "device" {
			if strings.HasPrefix(value, `"`) {
				value, err = strconv.Unquote(value)
			} else if strings.ContainsAny(value, "#{}[]\"'&*!|>") || strings.Contains(value, ": ") {
				err = fmt.Errorf("expected a plain or double-quoted scalar")
			}
			if err == nil {
				if key == "facts" {
					d.facts = value
				} else {
					d.device = value
				}
			}
		} else {
			switch key {
			case "buckets":
				var bracket bool
				value, bracket = strings.CutPrefix(value, "[")
				if !bracket || !strings.HasSuffix(value, "]") {
					err = fmt.Errorf("buckets must be a list such as [1, 16]")
				} else {
					d.buckets = strings.TrimSuffix(value, "]")
					err = checkDeploymentBuckets(d.buckets)
				}
			case "sequence_length":
				d.seq, err = strconv.Atoi(value)
				if err == nil && d.seq <= 0 {
					err = fmt.Errorf("sequence length must be positive")
				}
			case "tileir":
				switch value {
				case "true":
					d.tileIR = true
				case "false":
					d.tileIR = false
				default:
					err = fmt.Errorf("tileir must be true or false")
				}
			default:
				err = fmt.Errorf("unknown deployment key %q", key)
			}
		}
		if err != nil {
			return d, fmt.Errorf("%s:%d: %s: %w", path, line, key, err)
		}
	}
	if err := s.Err(); err != nil {
		return d, fmt.Errorf("read deployment %s: %w", path, err)
	}
	if strings.TrimSpace(d.facts) == "" || strings.TrimSpace(d.device) == "" {
		return d, fmt.Errorf("%s: facts and device are required", path)
	}
	if !filepath.IsAbs(d.facts) {
		d.facts = filepath.Join(filepath.Dir(path), d.facts)
	}
	return d, nil
}

func checkDeploymentBuckets(spec string) error {
	buckets, err := parseBuckets(spec)
	if err != nil {
		return err
	}
	if len(buckets) != 1+strings.Count(spec, ",") {
		return fmt.Errorf("empty bucket in list")
	}
	seen := make(map[int]bool, len(buckets))
	for _, m := range buckets {
		if seen[m] {
			return fmt.Errorf("duplicate M bucket %d", m)
		}
		seen[m] = true
	}
	return nil
}
