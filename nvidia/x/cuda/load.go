package cuda

import (
	"bytes"
	"errors"
	"fmt"
	"runtime"
	"strings"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

func init() {
	elfinspect.SetDriverVersionFunc(func() int {
		if !driver.Loaded() {
			return 0
		}
		v, err := driver.DriverGetVersion()
		if err != nil {
			return 0
		}
		return v
	})
}

// ErrFinalizationFailed is returned when cuModuleLoadDataEx returns
// CUDA_SUCCESS yet writes an error (such as "Finalization failed 'unsupported
// elf type'") into CU_JIT_ERROR_LOG_BUFFER.
//
// Caveat: even though [LoadModuleDataChecked] unloads the loaded module handle
// before returning ErrFinalizationFailed, the driver state is already poisoned
// by the failed finalization on CUDA 13.5 compat drivers (version 13050), so
// the next module load may still fail with CUDA_ERROR_UNKNOWN.
var ErrFinalizationFailed = errors.New("cuda: driver reported finalization error despite CUDA_SUCCESS")

// The driver calls LoadModuleDataChecked makes; tests replace them.
var (
	hasModuleLoadDataExFn = driver.HasModuleLoadDataEx
	moduleLoadDataFn      = driver.ModuleLoadData
	moduleLoadErrLogFn    = moduleLoadErrLog
	moduleCloseFn         = func(m driver.Module) error { return m.Close() }
)

// moduleLoadErrLog loads image with cuModuleLoadDataEx, which writes its
// NUL-terminated JIT error log into elog.
func moduleLoadErrLog(image, elog []byte) (driver.Module, error) {
	opts := [2]driver.JITOption{
		driver.JITErrorLogBuffer,
		driver.JITErrorLogBufferSizeBytes,
	}
	var pinner runtime.Pinner
	defer pinner.Unpin()
	pinner.Pin(&elog[0])
	if len(image) > 0 {
		pinner.Pin(&image[0])
	}
	vals := [2]uintptr{
		uintptr(unsafe.Pointer(&elog[0])),
		uintptr(len(elog)),
	}
	m, err := driver.ModuleLoadDataEx(image, uint32(len(opts)), &opts[0], &vals[0])
	runtime.KeepAlive(elog)
	runtime.KeepAlive(image)
	return m, err
}

// CheckJITErrorLog returns an error wrapping [ErrFinalizationFailed] if log
// is non-empty (for example, "error   : Finalization failed 'unsupported elf
// type'"), so callers do not hide a poisoned driver state behind CUDA_SUCCESS.
func CheckJITErrorLog(log string) error {
	trimmed := strings.TrimSpace(log)
	if trimmed == "" {
		return nil
	}
	return fmt.Errorf("%w: %s", ErrFinalizationFailed, trimmed)
}

// LoadModuleDataChecked loads image in the current CUDA context using
// cuModuleLoadDataEx with CU_JIT_ERROR_LOG_BUFFER when available, and fails
// with [ErrFinalizationFailed] if the driver returns CUDA_SUCCESS with a
// non-empty JIT error log. When CheckJITErrorLog fails, any module handle
// returned by the driver is unloaded in the current context before returning a
// zero handle and the error.
func LoadModuleDataChecked(image []byte) (driver.Module, string, error) {
	if !hasModuleLoadDataExFn() {
		raw, err := moduleLoadDataFn(image)
		return raw, "", err
	}
	errBuf := make([]byte, 16<<10)
	raw, err := moduleLoadErrLogFn(image, errBuf)
	errLog := jitErrLogString(errBuf)
	if err == nil {
		if jerr := CheckJITErrorLog(errLog); jerr != nil {
			if raw != 0 {
				if uerr := moduleCloseFn(raw); uerr != nil {
					jerr = errors.Join(jerr, fmt.Errorf("cuda: unload poisoned module: %w", uerr))
				}
			}
			return 0, errLog, jerr
		}
	}
	return raw, errLog, err
}

func jitErrLogString(b []byte) string {
	if i := bytes.IndexByte(b, 0); i >= 0 {
		b = b[:i]
	}
	return string(b)
}

// LoadModule loads image into dev's primary context. The image is a cubin,
// a fatbin, or PTX; the driver picks the best code in a fatbin for dev and
// compiles PTX if nothing else matches. The caller must close the returned
// module.
func LoadModule(dev *Device, image []byte) (*Module, error) {
	if len(image) == 0 {
		return nil, fmt.Errorf("cuda: empty module image")
	}
	var raw driver.Module
	err := dev.WithContext(func() error {
		var err error
		raw, _, err = LoadModuleDataChecked(image)
		return err
	})
	if err != nil {
		if raw != 0 {
			err = errors.Join(err, unloadIn(dev, raw))
		}
		return nil, fmt.Errorf("cuda: load module: %w", err)
	}
	m, err := OwnModule(dev, raw)
	if err != nil {
		return nil, errors.Join(err, unloadIn(dev, raw))
	}
	return m, nil
}

func unloadIn(dev *Device, raw driver.Module) error {
	if err := dev.WithContext(raw.Close); err != nil {
		return fmt.Errorf("cuda: unload module: %w", err)
	}
	return nil
}
