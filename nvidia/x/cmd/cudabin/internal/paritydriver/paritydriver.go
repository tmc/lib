// Package paritydriver holds the verifier-owned parity driver, a small
// Python program that runs a KernelBench-style subject or oracle on one
// case directory.
//
// The driver is embedded in cudabin. A receipt records the digest of the
// driver its producer used, and verify requires that digest to equal
// [Digest] of its own embedded copy. See driver.py for the protocol.
package paritydriver

import (
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
)

//go:embed driver.py
var source []byte

// Version is the driver version string driver.py writes to run.json.
const Version = "paritydriver/1"

// Source returns the embedded driver bytes.
func Source() []byte {
	return append([]byte(nil), source...)
}

// Digest returns "sha256:" followed by the lowercase hex SHA-256 of the
// embedded driver.
func Digest() string {
	sum := sha256.Sum256(source)
	return "sha256:" + hex.EncodeToString(sum[:])
}

// Install writes the driver to a new private directory under dir, or under
// the default temporary directory if dir is empty. It returns the path of
// driver.py and a function that removes the directory.
func Install(dir string) (path string, cleanup func(), err error) {
	d, err := os.MkdirTemp(dir, "paritydriver-")
	if err != nil {
		return "", nil, fmt.Errorf("install parity driver: %w", err)
	}
	cleanup = func() { os.RemoveAll(d) }
	path = filepath.Join(d, "driver.py")
	if err := os.WriteFile(path, source, 0o444); err != nil {
		cleanup()
		return "", nil, fmt.Errorf("install parity driver: %w", err)
	}
	return path, cleanup, nil
}
