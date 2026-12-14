// Copyright 2026 The Authors. All rights reserved.
// Ported from wenhaochai/swe-pretrain (MIT License, commit 5e2639e).

package data

import (
	"compress/gzip"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/swepretrain/score"
)

// ReadSessions reads evaluation sessions from a .jsonl or .jsonl.gz file.
// If limit > 0, at most limit sessions are returned.
func ReadSessions(path string, limit int) ([]score.Session, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("data: open %s: %w", path, err)
	}
	defer f.Close()

	var r io.Reader = f
	if strings.HasSuffix(path, ".gz") {
		gz, err := gzip.NewReader(f)
		if err != nil {
			return nil, fmt.Errorf("data: gzip %s: %w", path, err)
		}
		defer gz.Close()
		r = gz
	}

	dec := json.NewDecoder(r)
	var out []score.Session
	for {
		var s score.Session
		if err := dec.Decode(&s); err != nil {
			if err == io.EOF {
				break
			}
			return nil, fmt.Errorf("data: decode %s record %d: %w", path, len(out), err)
		}
		out = append(out, s)
		if limit > 0 && len(out) >= limit {
			break
		}
	}
	return out, nil
}
