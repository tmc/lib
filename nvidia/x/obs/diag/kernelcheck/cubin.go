package kernelcheck

import (
	"bytes"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

const maxCubinInputBytes = 64 << 20

// LaunchParams holds the 1D launch configuration parsed from CLI flags or a
// .launch sidecar file.
type LaunchParams struct {
	ElemsPerProgram int
	Threads         int
	Offset          int
}

// DefaultLaunchParams returns the default Triton vector-add launch parameters
// (512 elements per program, 128 threads per block, 0 byte offset).
func DefaultLaunchParams() LaunchParams {
	return LaunchParams{
		ElemsPerProgram: 512,
		Threads:         128,
		Offset:          0,
	}
}

// LaunchContract converts lp into a vendor-neutral [receipt.LaunchContract].
func (lp LaunchParams) LaunchContract() receipt.LaunchContract {
	return receipt.LaunchContract{
		Grid:        receipt.CeilDiv1DGrid(lp.ElemsPerProgram),
		Block:       [3]uint32{uint32(lp.Threads), 1, 1},
		ParamOffset: lp.Offset,
	}
}

// ReadCubin reads a raw .cubin ELF binary or whitespace-tolerant hex-encoded
// .cubin.hex file up to 64 MiB.
func ReadCubin(path string) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	limit := int64(maxCubinInputBytes)
	isHex := strings.HasSuffix(strings.ToLower(path), ".hex")
	if isHex {
		limit = maxCubinInputBytes*2 + 4096
	}
	raw, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", filepath.Base(path), err)
	}
	if int64(len(raw)) > limit {
		return nil, fmt.Errorf("read %s: exceeds %d-byte limit", filepath.Base(path), maxCubinInputBytes)
	}
	if isHex {
		compact := strings.Join(strings.Fields(string(raw)), "")
		out, err := hex.DecodeString(compact)
		if err != nil {
			return nil, fmt.Errorf("decode %s: %w", filepath.Base(path), err)
		}
		if len(out) > maxCubinInputBytes {
			return nil, fmt.Errorf("decode %s: exceeds %d-byte limit", filepath.Base(path), maxCubinInputBytes)
		}
		return out, nil
	}
	if !bytes.HasPrefix(raw, []byte("\x7fELF")) {
		compact := strings.Join(strings.Fields(string(raw)), "")
		if len(compact) >= 8 && len(compact)%2 == 0 {
			if out, err := hex.DecodeString(compact); err == nil && bytes.HasPrefix(out, []byte("\x7fELF")) {
				return out, nil
			}
		}
	}
	return raw, nil
}

// ReadLaunchFile parses key=value lines (elems_per_program, threads, offset)
// from a .launch file, starting from [DefaultLaunchParams].
func ReadLaunchFile(path string) (LaunchParams, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return LaunchParams{}, err
	}
	lp := DefaultLaunchParams()
	for lineno, rawLine := range strings.Split(string(data), "\n") {
		line, _, _ := strings.Cut(rawLine, "#")
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		k, v, ok := strings.Cut(line, "=")
		if !ok {
			return LaunchParams{}, fmt.Errorf("%s:%d: expected key=value, got %q", filepath.Base(path), lineno+1, line)
		}
		k = strings.TrimSpace(k)
		v = strings.TrimSpace(v)
		n, err := strconv.Atoi(v)
		if err != nil {
			return LaunchParams{}, fmt.Errorf("%s:%d: invalid integer for %s: %w", filepath.Base(path), lineno+1, k, err)
		}
		switch k {
		case "elems_per_program":
			if n <= 0 {
				return LaunchParams{}, fmt.Errorf("%s:%d: elems_per_program=%d must be positive", filepath.Base(path), lineno+1, n)
			}
			lp.ElemsPerProgram = n
		case "threads":
			if n <= 0 {
				return LaunchParams{}, fmt.Errorf("%s:%d: threads=%d must be positive", filepath.Base(path), lineno+1, n)
			}
			lp.Threads = n
		case "offset":
			if n < 0 {
				return LaunchParams{}, fmt.Errorf("%s:%d: offset=%d must be non-negative", filepath.Base(path), lineno+1, n)
			}
			lp.Offset = n
		default:
			return LaunchParams{}, fmt.Errorf("%s:%d: unknown launch key %q", filepath.Base(path), lineno+1, k)
		}
	}
	return lp, nil
}

// ResolveSASSSidecar returns sassFlag if non-empty, or the path of an adjacent
// <stem>.sass file next to cubinPath when present on disk, or "" otherwise.
func ResolveSASSSidecar(cubinPath, sassFlag string) string {
	if sassFlag != "" {
		return sassFlag
	}
	base := cubinPath
	if strings.HasSuffix(strings.ToLower(base), ".hex") {
		base = base[:len(base)-len(".hex")]
	}
	if strings.HasSuffix(strings.ToLower(base), ".cubin") {
		base = base[:len(base)-len(".cubin")]
	}
	cand := base + ".sass"
	if _, err := os.Stat(cand); err == nil {
		return cand
	}
	return ""
}
