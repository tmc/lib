package servebenchcmd

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
)

// The Mooncake FAST'25 traces servebench trace -mooncake downloads, at a
// pinned commit of github.com/kvcache-ai/Mooncake, with their SHA-256.
// They are fetched at run time, not vendored.
const mooncakeCommit = "49c8cde89a13f84a87384061fdefc9879cba5777"

var mooncakeTraces = map[string]struct{ path, sha256 string }{
	"toolagent": {"FAST25-release/traces/toolagent_trace.jsonl", "48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71"},
}

// mooncakeBase is the URL the traces are fetched from; tests replace it.
var mooncakeBase = "https://raw.githubusercontent.com/kvcache-ai/Mooncake/" + mooncakeCommit + "/"

// mooncakeTrace returns the path of the Mooncake trace name: a file, or
// the name of a pinned trace, which it downloads into dir unless a copy
// with the pinned SHA-256 is already there.
func mooncakeTrace(name, dir string) (string, error) {
	t, ok := mooncakeTraces[name]
	if !ok {
		if strings.ContainsAny(name, `/\`) || strings.HasSuffix(name, ".jsonl") {
			return name, nil
		}
		return "", fmt.Errorf("unknown Mooncake trace %q (want toolagent or a file)", name)
	}
	path := filepath.Join(dir, filepath.Base(t.path))
	if sum, err := fileSHA256(path); err == nil {
		if sum != t.sha256 {
			return "", fmt.Errorf("%s: SHA-256 %s, want %s; remove it to download it again", path, sum, t.sha256)
		}
		return path, nil
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	url := mooncakeBase + t.path
	resp, err := http.Get(url)
	if err != nil {
		return "", fmt.Errorf("download Mooncake trace: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("download %s: %s", url, resp.Status)
	}
	f, err := os.CreateTemp(dir, ".mooncake-*")
	if err != nil {
		return "", err
	}
	defer os.Remove(f.Name())
	h := sha256.New()
	if _, err := io.Copy(io.MultiWriter(f, h), resp.Body); err != nil {
		f.Close()
		return "", fmt.Errorf("download %s: %w", url, err)
	}
	if err := f.Close(); err != nil {
		return "", err
	}
	if sum := hex.EncodeToString(h.Sum(nil)); sum != t.sha256 {
		return "", fmt.Errorf("download %s: SHA-256 %s, want %s", url, sum, t.sha256)
	}
	if err := os.Rename(f.Name(), path); err != nil {
		return "", err
	}
	return path, nil
}

func fileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
