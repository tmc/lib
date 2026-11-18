package kernelhub

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"fmt"
	"strconv"
	"strings"

	"github.com/ianlancetaylor/demangle"

	nvfatbinx "github.com/tmc/lib/nvidia/x/compile/fatbin"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

// An Image is one entry of a module's fatbin.
type Image struct {
	SM           int  // 121 for sm_121 and sm_121a
	ArchSpecific bool // an sm_NNNa image, which runs only on that SM
	PTX          bool
	Compressed   bool   // Data is nil; kernelhub does not decompress
	Data         []byte // the cubin, or PTX text
}

// Images reads the fatbin in the .nv_fatbin section of an extension module
// and returns its entries. It does not load the module.
func Images(module []byte) ([]Image, error) {
	f, err := elf.NewFile(bytes.NewReader(module))
	if err != nil {
		return nil, fmt.Errorf("images: %w", err)
	}
	defer f.Close()
	s := f.Section(".nv_fatbin")
	if s == nil {
		return nil, fmt.Errorf("images: module has no .nv_fatbin section")
	}
	data, err := s.Data()
	if err != nil {
		return nil, fmt.Errorf("images: read .nv_fatbin: %w", err)
	}
	entries, err := nvfatbinx.Inspect(containers(data))
	if err != nil {
		return nil, fmt.Errorf("images: %w", err)
	}
	imgs := make([]Image, len(entries))
	for i, e := range entries {
		arch, specific := strings.CutSuffix(e.Arch, "a")
		sm, err := strconv.Atoi(arch)
		if err != nil {
			return nil, fmt.Errorf("images: entry %d has architecture %q", i, e.Arch)
		}
		imgs[i] = Image{SM: sm, ArchSpecific: specific, PTX: e.Kind == nvfatbinx.PTX, Compressed: e.Compressed, Data: e.Data}
	}
	return imgs, nil
}

// containers returns the prefix of a .nv_fatbin section that holds fatbin
// containers, dropping zero padding after the last one.
func containers(data []byte) []byte {
	pos := 0
	for len(data)-pos >= 16 && binary.LittleEndian.Uint32(data[pos:]) != 0 {
		hsize := int(binary.LittleEndian.Uint16(data[pos+6:]))
		size := binary.LittleEndian.Uint64(data[pos+8:])
		if size > uint64(len(data)-pos-hsize) {
			return data // let Inspect report it
		}
		pos += hsize + int(size)
	}
	if len(bytes.Trim(data[pos:], "\x00")) != 0 {
		return data
	}
	return data[:pos]
}

// Select returns the cubin a device of compute capability sm (121 for 12.1)
// runs: an image for sm itself, or else the newest uncompressed cubin of the
// same major version and an older minor, which the device also runs. An
// arch-specific image runs only on its own SM.
func Select(imgs []Image, sm int) (Image, bool) {
	var best Image
	found := false
	for _, im := range imgs {
		if im.PTX || im.Compressed || im.SM/10 != sm/10 || im.SM > sm || (im.ArchSpecific && im.SM != sm) {
			continue
		}
		if !found || im.SM > best.SM {
			best, found = im, true
		}
	}
	return best, found
}

// A Kernel is one entry point of a cubin.
type Kernel struct {
	elfinspect.Kernel
	// Demangled is the C++ signature of Name, or Name if it does not
	// demangle.
	Demangled string
}

// Kernels lists the entry points of a cubin with their parameters.
func Kernels(cubin []byte) ([]Kernel, error) {
	f, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return nil, fmt.Errorf("kernels: %w", err)
	}
	defer f.Close()
	ks, err := elfinspect.Kernels(f)
	if err != nil {
		return nil, fmt.Errorf("kernels: %w", err)
	}
	out := make([]Kernel, len(ks))
	for i, k := range ks {
		out[i] = Kernel{Kernel: k, Demangled: demangle.Filter(k.Name)}
	}
	return out, nil
}
