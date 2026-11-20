package nvjitlink

import (
	"bytes"
	"errors"
	"fmt"
	"strconv"
	"strings"

	rawnvjitlink "github.com/tmc/lib/nvidia/nvjitlink"
	"github.com/tmc/lib/nvidia/x/host/cubin"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

// LinkRelocatable links relocatable cubins, as nvcc -rdc writes them,
// into an executable cubin. It links them in Go with [cubin.Link] when
// every input is a cubin, the only option is -arch=sm_<N> naming the
// inputs' SM, and cubin.Link handles the inputs; otherwise it calls
// [Link]. The Result's InfoLog says which linker ran and, when Link ran,
// why cubin.Link did not.
//
// An error cubin.Link reports in inputs it handles, such as an
// undefined or duplicate symbol, is returned without calling Link.
func LinkRelocatable(inputs []Input, options ...string) (*Result, error) {
	b, err := linkGo(inputs, options)
	if err == nil {
		return &Result{CUBIN: b, InfoLog: "linked by cubin.Link\n"}, nil
	}
	var linkErr *linkError
	if errors.As(err, &linkErr) {
		return nil, linkErr.err
	}
	r, lerr := Link(inputs, options...)
	if r != nil {
		r.InfoLog = fmt.Sprintf("not linked by cubin.Link: %v\n%s", err, r.InfoLog)
	}
	return r, lerr
}

func linkGo(inputs []Input, options []string) ([]byte, error) {
	if len(options) != 1 {
		return nil, fmt.Errorf("options %q", options)
	}
	arch, ok := strings.CutPrefix(options[0], "-arch=sm_")
	n := len(arch) - len(strings.TrimLeft(arch, "0123456789"))
	sm, err := strconv.Atoi(arch[:n])
	if !ok || err != nil {
		return nil, fmt.Errorf("option %s", options[0])
	}
	if len(inputs) == 0 {
		return nil, errors.New("no inputs")
	}
	var objs []*cubin.File
	for _, in := range inputs {
		if in.Kind != rawnvjitlink.InputCubin {
			return nil, fmt.Errorf("input %s is not a cubin", in.Name)
		}
		got, err := elfinspect.Arch(bytes.NewReader(in.Data))
		if err != nil {
			return nil, fmt.Errorf("input %s: %w", in.Name, err)
		}
		if got != sm {
			return nil, fmt.Errorf("input %s is for sm_%d", in.Name, got)
		}
		f, err := cubin.Parse(in.Data)
		if err != nil {
			return nil, fmt.Errorf("input %s: %w", in.Name, err)
		}
		objs = append(objs, f)
	}
	f, err := cubin.Link(objs...)
	var u *cubin.UnsupportedError
	if err != nil && !errors.As(err, &u) {
		return nil, &linkError{err}
	}
	if err != nil {
		return nil, err
	}
	return f.Bytes()
}

// A linkError is an error cubin.Link found in inputs it handles, which
// nvJitLink would find too.
type linkError struct{ err error }

func (e *linkError) Error() string { return e.err.Error() }
func (e *linkError) Unwrap() error { return e.err }
