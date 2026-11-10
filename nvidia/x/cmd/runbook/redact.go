package main

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/nvidia/x/redact"
)

// Redaction is redaction.json.
type Redaction struct {
	Verdict    string         `json:"verdict"`
	Files      int            `json:"files"`
	Replaced   map[string]int `json:"replaced"`
	Hits       []redact.Hit   `json:"hits"`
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
	key, err := loadKey(c.key)
	if err != nil {
		return nil, err
	}
	var deny []string
	if c.deny != "" {
		data, err := os.ReadFile(c.deny)
		if err != nil {
			return nil, fmt.Errorf("read deny list: %w", err)
		}
		for _, line := range strings.Split(string(data), "\n") {
			if line = strings.TrimSpace(line); line != "" && !strings.HasPrefix(line, "#") {
				deny = append(deny, line)
			}
		}
	}
	r := redact.New(key, siteValues(c.results, c.bundle), deny)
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
		rep.Hits = []redact.Hit{}
	}
	if err := writeJSON(filepath.Join(c.results, "redaction.json"), rep); err != nil {
		return nil, err
	}
	return rep, nil
}

func loadKey(file string) ([]byte, error) {
	if file != "" {
		data, err := os.ReadFile(file)
		if err == nil {
			key, err := hex.DecodeString(strings.TrimSpace(string(data)))
			if err != nil || len(key) < 16 {
				return nil, fmt.Errorf("key file: want at least 16 hex bytes")
			}
			return key, nil
		}
		if !errors.Is(err, fs.ErrNotExist) {
			return nil, fmt.Errorf("read key: %w", err)
		}
	}
	key := make([]byte, 32)
	rand.Read(key)
	if file != "" {
		if err := os.WriteFile(file, []byte(hex.EncodeToString(key)+"\n"), 0o600); err != nil {
			return nil, fmt.Errorf("write key: %w", err)
		}
	}
	return key, nil
}

// siteValues returns the literal values of this host that must not leave
// it: host name, user, home, the results and bundle paths, and the run-time
// weights directory and launcher template.
func siteValues(results, bundle string) []string {
	vs := redact.HostValues()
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
