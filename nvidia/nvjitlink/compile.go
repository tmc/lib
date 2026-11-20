package nvjitlink

import (
	"bytes"
	"errors"
	"fmt"
	"runtime"
	"strings"
	"unsafe"
)

// CompilePTX compiles PTX to native CUBIN in process using nvJitLink.
// Arch must name a physical target, such as sm_89 or sm_121a. Options are
// nvJitLink options; they must not replace the architecture or contain NUL.
// Info is the compiler info log. Call Version and Path separately for provenance.
// Compilation requires an installed nvJitLink shared library, but no device
// context, subprocess, or cgo. The caller must not close the library during
// compilation. On failure no CUBIN is returned.
func CompilePTX(ptx []byte, arch string, opts ...string) (cubin []byte, info string, err error) {
	if err := validatePTXInput(ptx, arch, opts); err != nil {
		return nil, "", err
	}
	options := append([]string{"-arch=" + arch}, opts...)
	// nvJitLink binds a handle to the thread that created it; a goroutine
	// that moves threads between calls crashes the library.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	h, err := Create(options...)
	if err != nil {
		return nil, info, fmt.Errorf("nvjitlink: create compiler: %w", err)
	}
	defer func() {
		if cleanup := h.Destroy(); cleanup != nil {
			cubin = nil
			err = errors.Join(err, fmt.Errorf("nvjitlink: destroy compiler: %w", cleanup))
		}
	}()
	input := append(append([]byte(nil), ptx...), 0)
	if err = h.AddData(InputPtx, unsafe.Pointer(&input[0]), uint(len(input)), "input.ptx"); err == nil {
		err = h.Complete()
	}
	runtime.KeepAlive(input)
	log, logErr := h.InfoLog()
	info += log
	if err != nil {
		detail, detailErr := h.ErrorLog()
		return nil, info, errors.Join(fmt.Errorf("nvjitlink: compile ptx: %w: %s", err, detail), detailErr, logErr)
	}
	if logErr != nil {
		return nil, info, fmt.Errorf("nvjitlink: compiler info log: %w", logErr)
	}
	cubin, err = h.LinkedCubin()
	if err != nil {
		return nil, info, fmt.Errorf("nvjitlink: read cubin: %w", err)
	}
	if len(cubin) == 0 {
		return nil, info, fmt.Errorf("nvjitlink: empty cubin")
	}
	return cubin, info, nil
}

func validatePTXInput(ptx []byte, arch string, opts []string) error {
	if len(bytes.TrimSpace(ptx)) == 0 {
		return fmt.Errorf("nvjitlink: empty ptx")
	}
	if bytes.IndexByte(ptx, 0) >= 0 {
		return fmt.Errorf("nvjitlink: ptx contains NUL")
	}
	if !strings.HasPrefix(arch, "sm_") {
		return fmt.Errorf("nvjitlink: physical architecture required")
	}
	number := strings.TrimPrefix(arch, "sm_")
	if strings.HasSuffix(number, "a") || strings.HasSuffix(number, "f") {
		number = number[:len(number)-1]
	}
	if number == "" {
		return fmt.Errorf("nvjitlink: invalid architecture %q", arch)
	}
	for _, c := range number {
		if c < '0' || c > '9' {
			return fmt.Errorf("nvjitlink: invalid architecture %q", arch)
		}
	}
	for _, opt := range opts {
		if opt == "" || strings.ContainsRune(opt, 0) || strings.HasPrefix(opt, "-arch") {
			return fmt.Errorf("nvjitlink: invalid compiler option %q", opt)
		}
	}
	return nil
}
