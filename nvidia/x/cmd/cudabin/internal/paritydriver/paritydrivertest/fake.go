// Package paritydrivertest provides a fake parity driver, written in Go,
// for testing runners without Python or a GPU. Every declared output is
// the case's first input with the call number added to each byte (plus
// 100 in oracle mode).
package paritydrivertest

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/paritydriver"
)

type caseFile struct {
	Inputs []struct {
		Name  string  `json:"name"`
		DType string  `json:"dtype"`
		Shape []int64 `json:"shape"`
	} `json:"inputs"`
	Outputs []struct {
		Name string `json:"name"`
	} `json:"outputs"`
}

func digest(data []byte) string {
	sum := sha256.Sum256(data)
	return "sha256:" + hex.EncodeToString(sum[:])
}

// Main runs the fake driver on args, which are the interpreter's
// arguments: -I DRIVER MODE flags.... The driver path's base name
// selects a behavior; any name not listed below behaves correctly.
func Main(args []string) int {
	// args: -I DRIVER MODE flags...
	behavior := filepath.Base(args[1])
	mode := args[2]
	fs := flag.NewFlagSet("fake", flag.ContinueOnError)
	file := fs.String("file", "", "")
	fs.String("entry", "", "")
	fs.String("init", "", "")
	caseDir := fs.String("case", "", "")
	calls := fs.Int("calls", 1, "")
	fs.String("device", "", "")
	if err := fs.Parse(args[3:]); err != nil {
		return 2
	}
	if _, err := os.Stat(*file); err != nil {
		return 4
	}
	var cf caseFile
	data, _ := os.ReadFile(filepath.Join(*caseDir, "case.json"))
	if err := json.Unmarshal(data, &cf); err != nil {
		return 5
	}
	keys := make([]string, 0)
	for _, kv := range os.Environ() {
		k, _, _ := strings.Cut(kv, "=")
		keys = append(keys, k)
	}
	sort.Strings(keys)
	info := map[string]any{
		"driver_version": paritydriver.Version, "driver_sha256": driverDigest(args[1]), "mode": mode, "exit": 0,
		"device_name": "Fake GPU", "gpu_driver_version": "580.0", "python": "3.12.3", "torch": "2.14.0+cu130", "torch_cuda": "13.0",
		"cuda_toolkit": "13.5.0", "calls": *calls, "env_keys": keys,
	}
	switch behavior {
	case "crash":
		return 1
	case "sleep":
		time.Sleep(time.Minute)
	case "error":
		writeJSON(filepath.Join(*caseDir, "run.json"), map[string]any{"exit": 3, "error_type": "RuntimeError"})
		return 3
	case "badruntime":
		info["torch"] = "2.13.0"
	case "extraenv":
		info["env_keys"] = append(keys, "TORCH_CUDA_ARCH_LIST")
	case "badcalls":
		info["calls"] = *calls + 1
	case "baddriver":
		info["driver_sha256"] = digest(nil)
	case "badversion":
		info["driver_version"] = "paritydriver/0"
	case "norunjson":
		return 0
	}
	in, _ := os.ReadFile(filepath.Join(*caseDir, "in", cf.Inputs[0].Name+".bin"))
	outs := map[string]any{}
	for call := 1; call <= *calls; call++ {
		d := filepath.Join(*caseDir, "out", strconv.Itoa(call))
		os.MkdirAll(d, 0o755)
		var recs []map[string]any
		for _, o := range cf.Outputs {
			// Distinct bytes per mode and call: each input byte plus the
			// call number, plus 100 in oracle mode.
			b := make([]byte, len(in))
			for i, x := range in {
				b[i] = x + byte(call)
				if mode == "oracle" {
					b[i] += 100
				}
			}
			if behavior == "short" {
				b = in[:len(in)-1]
			}
			if behavior == "missing" && call == *calls {
				continue
			}
			os.WriteFile(filepath.Join(d, o.Name+".bin"), b, 0o644)
			sum := digest(b)
			if behavior == "baddigest" {
				sum = digest(nil)
			}
			recs = append(recs, map[string]any{"name": o.Name, "dtype": cf.Inputs[0].DType,
				"shape": cf.Inputs[0].Shape, "sha256": sum})
		}
		outs[strconv.Itoa(call)] = recs
	}
	info["outputs"] = outs
	writeJSON(filepath.Join(*caseDir, "run.json"), info)
	return 0
}

// driverDigest returns the digest of the driver file at path.
func driverDigest(path string) string {
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return digest(data)
}

func writeJSON(path string, v any) {
	data, _ := json.Marshal(v)
	os.WriteFile(path, data, 0o644)
}
