package nvrtc

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestProveMapping(t *testing.T) {
	const line = "7f3a00000000-7f3a00200000 r-xp 00000000 00:2a 1234 /usr/local/cuda/lib64/libnvrtc.so.13"
	same := fileNode{0, 0x2a, 1234}
	overlayDev := fileNode{0, 0x45, 1234} // overlayfs: the overlay's device, the layer's inode
	replaced := fileNode{0, 0x2a, 9999}
	tests := []struct {
		name              string
		line              string
		node              fileNode
		overlay, mapFiles bool
		want              mapProof
		wantErr           bool
	}{
		{"same file", line, same, false, false, proofInode, false},
		{"same file on overlay", line, same, true, true, proofInode, false},
		{"overlay dev mismatch, same file", line, overlayDev, true, true, proofContent, false},
		{"overlay dev mismatch without map_files", line, overlayDev, true, false, proofNone, false},
		{"dev mismatch off overlay", line, overlayDev, false, true, proofNone, true},
		{"replaced file", line, replaced, false, true, proofNone, true},
		{"replaced file on overlay", line, replaced, true, true, proofContent, false},
		{"deleted file", line + " (deleted)", same, false, true, proofNone, true},
		{"deleted file on overlay", line + " (deleted)", overlayDev, true, true, proofNone, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m, ok := parseMapsLine(tt.line)
			if !ok {
				t.Fatalf("parseMapsLine(%q) failed", tt.line)
			}
			got, err := proveMapping(m, tt.node, tt.overlay, tt.mapFiles)
			if got != tt.want || (err != nil) != tt.wantErr {
				t.Fatalf("proveMapping = %d, %v; want %d, error %t", got, err, tt.want, tt.wantErr)
			}
			if err != nil && !errors.Is(err, ErrToolIdentityChanged) {
				t.Fatalf("error %v does not wrap ErrToolIdentityChanged", err)
			}
		})
	}
}

func TestMappingRange(t *testing.T) {
	maps := []byte("1000-2000 r--p 00000000 08:01 7 /lib/libnvrtc.so.13\n2000-3000 r-xp 00001000 08:01 7 /lib/libnvrtc.so.13\n")
	m, _ := parseMapsLine("1000-2000 r--p 00000000 08:01 7 /lib/libnvrtc.so.13")
	if got := mappingRange(maps, m); got != "1000-2000" {
		t.Fatalf("mappingRange = %q, want 1000-2000", got)
	}
}

// TestCompilerIdentityOverlay drives compilerIdentity through the outcomes
// bindMapping reports on overlayfs. A copy of the library stands in for its
// /proc/self/map_files entry, which holds the bytes the process mapped.
func TestCompilerIdentityOverlay(t *testing.T) {
	original := []byte("compiler original")
	tests := []struct {
		name    string
		proof   mapProof
		change  func(path string) error // applied to the library's path after the first call
		bindErr error
		stale   bool // the path held other bytes than the mapped file from the start
		wantID  bool
		wantErr bool // from the call after change
	}{
		{name: "overlay same file", proof: proofContent, wantID: true},
		{name: "overlay replaced file", proof: proofContent, wantID: true, change: replaceFile, wantErr: true},
		{name: "overlay replaced before first use", proof: proofContent, stale: true},
		{name: "overlay rewritten in place", proof: proofContent, wantID: true, change: rewriteFile, wantErr: true},
		{name: "unproven", proof: proofNone},
		{name: "unproven replaced file", proof: proofNone, change: replaceFile, wantErr: true},
		{name: "deleted file", bindErr: fmt.Errorf("deleted after it was mapped: %w", ErrToolIdentityChanged), wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			path := filepath.Join(dir, "libnvrtc.so.13")
			mapped := filepath.Join(dir, "map_files-entry")
			for _, p := range []string{path, mapped} {
				if err := os.WriteFile(p, original, 0o600); err != nil {
					t.Fatal(err)
				}
			}
			bind := func(string) (boundMapping, error) {
				if tt.bindErr != nil {
					return boundMapping{}, tt.bindErr
				}
				b := boundMapping{mapping: mapping{path: path}, proof: tt.proof, mapped: mapped}
				if tt.proof == proofNone {
					b.reason = path + " is on overlayfs and map_files is unavailable"
				}
				return b, nil
			}
			if tt.stale {
				if err := replaceFile(path); err != nil {
					t.Fatal(err)
				}
			}
			name := t.Name() // compilerIdentity remembers the first identity per name
			id, reason, err := compilerIdentity(name, bind)
			if tt.stale {
				if !errors.Is(err, ErrToolIdentityChanged) {
					t.Fatalf("compilerIdentity = %q, %v; want ErrToolIdentityChanged", id, err)
				}
				return
			}
			if tt.bindErr != nil {
				if !errors.Is(err, ErrToolIdentityChanged) {
					t.Fatalf("compilerIdentity = %v, want ErrToolIdentityChanged", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if tt.wantID {
				if reason != "" || !strings.Contains(id, fmt.Sprintf("sha256=%x", sha256.Sum256(original))) {
					t.Fatalf("compilerIdentity = %q, %q; want the mapped file's digest", id, reason)
				}
			} else if id != "" || reason == "" {
				t.Fatalf("compilerIdentity = %q, %q; want no identity and a reason", id, reason)
			}
			if tt.change != nil {
				if err := tt.change(path); err != nil {
					t.Fatal(err)
				}
			}
			again, _, err := compilerIdentity(name, bind)
			if (err != nil) != tt.wantErr {
				t.Fatalf("second compilerIdentity error = %v, want error %t", err, tt.wantErr)
			}
			if err == nil && again != id {
				t.Fatalf("second compilerIdentity = %q, want %q", again, id)
			}
		})
	}
}

func replaceFile(path string) error {
	if err := os.WriteFile(path+".new", []byte("replacement bytes"), 0o600); err != nil {
		return err
	}
	return os.Rename(path+".new", path)
}

func rewriteFile(path string) error {
	return os.WriteFile(path, []byte("compiler rewritten"), 0o600)
}
