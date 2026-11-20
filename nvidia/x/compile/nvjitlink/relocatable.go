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
func LinkRelocatable(inputs []Input, options ...string) (*Result, error) {
	b, err := linkGo(inputs, options)
	if err == nil {
		return &Result{CUBIN: b, InfoLog: "linked by cubin.Link\n"}, nil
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
	if err != nil {
		return nil, err
	}
	return f.Bytes()
}
