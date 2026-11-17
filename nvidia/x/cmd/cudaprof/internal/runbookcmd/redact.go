package runbookcmd

import (
	"bytes"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/host/sys"
)

// Redaction is redaction.json.
type Redaction struct {
	Verdict    string         `json:"verdict"`
	Files      int            `json:"files"`
	Replaced   map[string]int `json:"replaced"`
	Hits       []sys.Hit      `json:"hits"`
	SiteValues int            `json:"site_values"`
	DenyTerms  int            `json:"deny_terms"`
	Key        string         `json:"key"`
}

type redactConfig struct {
	results string
	bundle  string
	deny    string
	key     string
}

// redactResults rewrites the results in place and writes redaction.json.
func redactResults(c redactConfig) (*Redaction, error) {
	rep := &Redaction{Key: "ephemeral"}
	if c.key != "" {
		rep.Key = "file"
	}
	key, err := sys.LoadKey(c.key)
	if err != nil {
		return nil, err
	}
	var deny []string
	if c.deny != "" {
		if deny, err = sys.ReadDenyFile(c.deny); err != nil {
			return nil, err
		}
	}
	r := sys.NewRedactor(key, siteValues(c.results, c.bundle), deny)
	os.Remove(filepath.Join(c.results, "redaction.json"))
	err = filepath.WalkDir(c.results, func(p string, d fs.DirEntry, err error) error {
		if err != nil || !d.Type().IsRegular() {
			return err
		}
		data, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		if out := r.Replace(data); !bytes.Equal(out, data) {
			return os.WriteFile(p, out, 0o644)
		}
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("redact: %w", err)
	}
	rep.Replaced = r.Replaced()
	rep.SiteValues, rep.DenyTerms = len(r.SiteValues()), len(deny)
	if rep.Hits, rep.Files, err = r.ScanTree(c.results); err != nil {
		return nil, fmt.Errorf("scan: %w", err)
	}
	rep.Verdict = "pass"
	if len(rep.Hits) > 0 {
		rep.Verdict = "fail"
	}
	if rep.Hits == nil {
		rep.Hits = []sys.Hit{}
	}
	if err := writeJSON(filepath.Join(c.results, "redaction.json"), rep); err != nil {
		return nil, err
	}
	return rep, nil
}

// siteValues returns the literal values of this host that must not leave
// it: host name, user, home, the results and bundle paths, and the run-time
// weights directory and launcher template.
func siteValues(results, bundle string) []string {
	vs := sys.HostValues()
	for _, k := range []string{"RUNBOOK_WEIGHTS", "RUNBOOK_LAUNCHER"} {
		vs = append(vs, os.Getenv(k))
	}
	for _, p := range []string{results, bundle} {
		if p == "" {
			continue
		}
		if abs, err := filepath.Abs(p); err == nil {
			vs = append(vs, abs)
		}
		if real, err := filepath.EvalSymlinks(p); err == nil {
			if abs, err := filepath.Abs(real); err == nil {
				vs = append(vs, abs)
			}
		}
	}
	return vs
}
