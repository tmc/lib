// Package parityrun runs parity subjects and oracles through the embedded
// parity driver, one fresh subprocess per case.
//
// A Runner turns a [Subject] or [Oracle] and a [Case] into output tensors.
// It never grades them. A crash, a non-zero exit, a timeout, a missing or
// malformed output, or a runtime-version mismatch is returned as an error,
// never as a result, so a caller can map it to ERROR rather than FAIL.
package parityrun

import (
	"encoding/json"
	"fmt"
	"strings"
)

// A Tensor is a named, dense, row-major tensor of little-endian elements.
type Tensor struct {
	Name   string  `json:"name"`
	DType  string  `json:"dtype"`
	Shape  []int64 `json:"shape"`
	SHA256 string  `json:"sha256"`
	Data   []byte  `json:"-"`
}

// An Output declares a tensor a run must produce. A zero DType or nil
// Shape is not checked.
type Output struct {
	Name  string
	DType string
	Shape []int64
}

// A Case is one set of input tensors with its named dims.
type Case struct {
	ID     string
	Dims   map[string]int64
	Inputs []Tensor
}

// Runtime pins the versions a run must observe. An empty field is not
// checked; a version matches if it is equal to the pin or extends it by
// further dot-separated components ("13.5" matches "13.5.0").
type Runtime struct {
	Python      string `json:"python,omitempty"`
	Torch       string `json:"torch,omitempty"`
	CUDAToolkit string `json:"cuda_toolkit,omitempty"`
}

// An Edit replaces line Line (1-based) of a program, which must equal Old,
// with New.
type Edit struct {
	Line int    `json:"line"`
	Old  string `json:"old"`
	New  string `json:"new"`
}

// A Subject is a program run in subject mode: a candidate or a control.
type Subject struct {
	ID string

	// SHA256 is the digest of the file that runs.
	SHA256 string
	// Original, if set, is the digest of the unported file, which the
	// runner fetches and ports with Edits. The result must have digest
	// SHA256.
	Original string
	Edits    []Edit
	// Hint is the program's file name, used only to name the file the
	// runner writes.
	Hint string

	Entry string
	// Init is a JSON list; a string element "$X" names case dim X.
	Init  json.RawMessage
	Env   map[string]string
	Calls int

	Runtime Runtime
	Outputs []Output
}

// An Oracle is a program run in oracle mode.
type Oracle struct {
	ID     string
	SHA256 string
	Hint   string
	Entry  string
	// Init, if non-nil, is passed as --init for a class entry.
	Init json.RawMessage
	// Device is "gpu" or "cpu".
	Device  string
	Runtime Runtime
	Outputs []Output
}

// Info is what a run observed, from the driver's run.json.
type Info struct {
	DriverVersion string              `json:"driver_version"`
	Mode          string              `json:"mode"`
	Status        string              `json:"status"`
	Error         string              `json:"error"`
	Traceback     string              `json:"traceback"`
	DeviceName    string              `json:"device_name"`
	GPUDriver     string              `json:"gpu_driver"`
	Python        string              `json:"python"`
	Torch         string              `json:"torch"`
	TorchCUDA     string              `json:"torch_cuda"`
	CUDAToolkit   string              `json:"cuda_toolkit"`
	NumPy         string              `json:"numpy"`
	Threads       int                 `json:"threads"`
	Calls         int                 `json:"calls"`
	EnvKeys       []string            `json:"env_keys"`
	Outputs       map[string][]Tensor `json:"outputs"`
}

// Runtime returns the versions the run observed.
func (i *Info) Runtime() Runtime {
	return Runtime{Python: i.Python, Torch: i.Torch, CUDAToolkit: i.CUDAToolkit}
}

// versionMatches reports whether got equals pin or extends it by
// dot-separated components.
func versionMatches(pin, got string) bool {
	return pin == "" || got == pin || strings.HasPrefix(got, pin+".")
}

func checkRuntime(pin Runtime, got Runtime) error {
	var bad []string
	for _, f := range []struct{ name, pin, got string }{
		{"python", pin.Python, got.Python},
		{"torch", pin.Torch, got.Torch},
		{"cuda_toolkit", pin.CUDAToolkit, got.CUDAToolkit},
	} {
		if !versionMatches(f.pin, f.got) {
			bad = append(bad, fmt.Sprintf("%s %q, receipt pins %q", f.name, f.got, f.pin))
		}
	}
	if len(bad) > 0 {
		return fmt.Errorf("runtime mismatch: %s", strings.Join(bad, "; "))
	}
	return nil
}

var dtypeSize = map[string]int64{
	"f64": 8, "f32": 4, "f16": 2, "bf16": 2, "f8e4m3": 1, "f8e5m2": 1,
	"i64": 8, "i32": 4, "i16": 2, "i8": 1,
	"u64": 8, "u32": 4, "u16": 2, "u8": 1, "bool": 1,
}

// byteSize returns the byte size of a dense tensor of the given dtype and
// shape.
func byteSize(dtype string, shape []int64) (int64, error) {
	size, ok := dtypeSize[dtype]
	if !ok {
		return 0, fmt.Errorf("unsupported dtype %q", dtype)
	}
	n := size
	for _, d := range shape {
		if d < 0 {
			return 0, fmt.Errorf("negative dim %d", d)
		}
		n *= d
	}
	return n, nil
}
