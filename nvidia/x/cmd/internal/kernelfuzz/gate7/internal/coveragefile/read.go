// Package coveragefile reads the raw and parsed coverage from the same snapshot.
package coveragefile

import (
	"bytes"
	"fmt"
	"os"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/nvbitcov"
)

// Read returns a snapshot and its exact bytes from one read of path.
func Read(path string) ([]byte, *nvbitcov.CoverageMap, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, fmt.Errorf("read snapshot: %w", err)
	}
	coverage, err := nvbitcov.Parse(bytes.NewReader(raw))
	if err != nil {
		return nil, nil, fmt.Errorf("decode snapshot: %w", err)
	}
	return raw, coverage, nil
}
