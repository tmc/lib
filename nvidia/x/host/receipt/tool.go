package receipt

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

// ToolDigest returns the canonical digest of the executable at path, or of
// the running executable when path is empty. A producer records it as a
// check's tool_sha256; [Verify] reports its own in [VerifyReport.Verifier].
func ToolDigest(path string) (string, error) {
	if path == "" {
		exe, err := os.Executable()
		if err != nil {
			return "", fmt.Errorf("locate tool binary: %w", err)
		}
		path = exe
	}
	f, err := os.Open(path)
	if err != nil {
		return "", fmt.Errorf("hash tool binary: %w", err)
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", fmt.Errorf("hash tool binary: %w", err)
	}
	return "sha256:" + hex.EncodeToString(h.Sum(nil)), nil
}

// A ToolIdentity names a program and the digest of its executable.
type ToolIdentity struct {
	Tool       string `json:"tool"`
	ToolSHA256 string `json:"tool_sha256"`
}

// verifierIdentity is the running program's identity, hashed once.
var verifierIdentity = sync.OnceValue(func() *ToolIdentity {
	exe, err := os.Executable()
	if err != nil {
		return nil
	}
	d, err := ToolDigest(exe)
	if err != nil {
		return nil
	}
	name := SanitizeSourceHint(strings.TrimSuffix(filepath.Base(exe), ".exe"))
	return &ToolIdentity{Tool: name, ToolSHA256: d}
})

// toolInfo returns one informational line per distinct tool_sha256 the
// checks record, comparing it with the verifier's own digest. The recorded
// digests are the producer's word: no field, status or note depends on them.
func toolInfo(r *Receipt, self *ToolIdentity) []string {
	var order []string
	at := map[string][]string{}
	for i, c := range r.Checks {
		if _, ok := at[c.ToolSHA256]; !ok {
			order = append(order, c.ToolSHA256)
		}
		at[c.ToolSHA256] = append(at[c.ToolSHA256], fmt.Sprint(i))
	}
	var info []string
	for _, d := range order {
		field := "checks[" + strings.Join(at[d], ",") + "].tool_sha256 " + d
		switch {
		case self == nil:
			info = append(info, field+" recorded by producer, not checked; this verifier's digest is unknown")
		case d == self.ToolSHA256:
			info = append(info, field+" matches this verifier (not a check)")
		default:
			info = append(info, field+" recorded by producer, not checked; this verify ran "+self.Tool+" "+self.ToolSHA256)
		}
	}
	return info
}
