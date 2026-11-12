package tileir

import (
	"bytes"
	"errors"
	"fmt"
	"runtime"
	"strings"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// ErrDriverCannotJITTileIR reports that the CUDA driver cannot compile Tile
// IR bytecode itself. The 580 driver cannot; the cuda-compat 13.5 driver
// (cuDriverGetVersion 13050) can.
var ErrDriverCannotJITTileIR = errors.New("tileiras: driver cannot JIT Tile IR")

// ErrMalformedBytecode reports that [Load] refused bytecode before calling
// the driver, because it is not framed as a whole Tile IR module. An error
// the driver returns never matches it.
var ErrMalformedBytecode = errors.New("malformed Tile IR bytecode")

// A Loaded is the result of [Load]: the module the driver compiled, if it
// compiled one, and what the driver said. It is returned on failure too,
// if the driver was asked.
type Loaded struct {
	Module        driver.Module // zero if loading failed
	DriverVersion int           // cuDriverGetVersion, such as 13050; 0 if unknown
	InfoLog       string
	ErrorLog      string
}

// A DriverJITError is the error [Load] returns when the driver cannot JIT
// Tile IR. It matches [ErrDriverCannotJITTileIR] and the driver's error
// under [errors.Is].
type DriverJITError struct {
	DriverVersion int
	ErrorLog      string
	Err           error // the driver's error
}

func (e *DriverJITError) Error() string {
	return fmt.Sprintf("tileiras: CUDA driver version %d cannot JIT Tile IR: %v: %s", e.DriverVersion, e.Err, strings.TrimSpace(e.ErrorLog))
}

func (e *DriverJITError) Unwrap() []error { return []error{ErrDriverCannotJITTileIR, e.Err} }

// jitLogSize is the size of each driver log buffer.
const jitLogSize = 16 << 10

// Load passes Tile IR bytecode to the CUDA driver (cuModuleLoadDataEx) in
// dev's primary context, so that the driver compiles it for dev, and
// returns the module and the driver's logs. The caller unloads a nonzero
// Module with dev's context current, even when Load also returns an error.
//
// No tileiras process runs, and nothing is produced but the loaded module:
// there is no CUBIN to cache or inspect, and no remarks. Use [Assemble]
// for those, or for a driver that cannot JIT Tile IR, for which Load
// returns a [*DriverJITError].
//
// The driver takes a module without its length and finds the end itself,
// so Load first checks that bytecode is framed as a whole module: a header,
// sections that lie inside it, and the end marker last. It returns a nil
// Loaded and an error matching [ErrMalformedBytecode], without calling the
// driver, if it is not. The
// driver given a module cut short reads the memory after it, and its
// answer depends on what is there.
//
// Load returns a [*DriverJITError] only if the driver also fails [Probe]:
// a driver that compiles Tile IR answers some modules it rejects as one
// that does not would.
func Load(dev *cuda.Device, bytecode []byte) (*Loaded, error) {
	if dev == nil {
		return nil, errors.New("tileiras: nil device")
	}
	return load(cudaJIT{}, dev.WithContext, bytecode)
}

// LoadLineInfo is like [Load] but asks the driver for line-number
// information (CU_JIT_GENERATE_LINE_INFO), as tileiras --lineinfo does.
// If bytecode has a debug section the CUBIN the driver compiles then has
// a line table naming the files and lines of that section, and CUPTI
// delivers that CUBIN to a subscriber of module loads. Measured with
// cuda-compat 13.5 on a GB10: the instructions are those Load compiles;
// without the option the driver ignores the debug section, and with the
// option and no debug section the line table names the file "<unknown>".
func LoadLineInfo(dev *cuda.Device, bytecode []byte) (*Loaded, error) {
	if dev == nil {
		return nil, errors.New("tileiras: nil device")
	}
	return load(cudaJIT{lineInfo: true}, dev.WithContext, bytecode)
}

// A jitDriver is the part of the CUDA driver Load uses; tests replace it.
// load loads image, writing the driver's NUL-terminated info and error
// logs into info and elog; unload unloads what it returned. Both run with
// the device's context current.
type jitDriver interface {
	version() (int, error)
	load(image, info, elog []byte) (driver.Module, error)
	unload(driver.Module) error
}

type cudaJIT struct {
	lineInfo bool // pass CU_JIT_GENERATE_LINE_INFO
}

func (cudaJIT) version() (int, error) { return driver.DriverGetVersion() }

func (j cudaJIT) load(image, info, elog []byte) (driver.Module, error) {
	opts := []driver.JITOption{driver.JITInfoLogBuffer, driver.JITInfoLogBufferSizeBytes, driver.JITErrorLogBuffer, driver.JITErrorLogBufferSizeBytes, driver.JITLogVerbose}
	vals := []uintptr{uintptr(unsafe.Pointer(&info[0])), uintptr(len(info)), uintptr(unsafe.Pointer(&elog[0])), uintptr(len(elog)), 1}
	if j.lineInfo {
		opts, vals = append(opts, driver.JITGenerateLineInfo), append(vals, 1)
	}
	mod, err := driver.ModuleLoadDataEx(image, uint32(len(opts)), &opts[0], &vals[0])
	runtime.KeepAlive(info)
	runtime.KeepAlive(elog)
	runtime.KeepAlive(image)
	return mod, err
}

func (cudaJIT) unload(mod driver.Module) error { return mod.Close() }

func load(d jitDriver, withContext func(func() error) error, bytecode []byte) (*Loaded, error) {
	if err := checkFrame(bytecode); err != nil {
		return nil, fmt.Errorf("tileiras: load: %w", err)
	}
	res := &Loaded{}
	if v, err := d.version(); err == nil {
		res.DriverVersion = v
	}
	info, elog := make([]byte, jitLogSize), make([]byte, jitLogSize)
	err := withContext(func() error {
		var err error
		res.Module, err = d.load(bytecode, info, elog)
		return err
	})
	res.InfoLog, res.ErrorLog = cString(info), cString(elog)
	if err == nil {
		return res, nil
	}
	if !cannotJIT(err, res.ErrorLog) {
		return res, fmt.Errorf("tileiras: load (driver version %d): %w: %s", res.DriverVersion, err, strings.TrimSpace(res.ErrorLog))
	}
	// The driver says it has no Tile IR compiler. Believe it only if it
	// cannot compile the probe module either.
	perr := probe(d, withContext)
	var je *DriverJITError
	switch {
	case perr == nil:
		return res, fmt.Errorf("tileiras: load (driver version %d): driver compiles Tile IR but not this module: %w: %s", res.DriverVersion, err, strings.TrimSpace(res.ErrorLog))
	case errors.As(perr, &je):
		return res, &DriverJITError{DriverVersion: res.DriverVersion, ErrorLog: res.ErrorLog, Err: err}
	}
	return res, fmt.Errorf("tileiras: load (driver version %d): %w: %s (and %v)", res.DriverVersion, err, strings.TrimSpace(res.ErrorLog), perr)
}

// cannotJIT reports whether err and the driver's error log say that the
// driver has no Tile IR compiler, rather than that it rejected the
// bytecode. A driver of the 580 series says so in one of two ways: it
// fails to load the compiler, or it does not recognize bytecode as a
// module format at all (CUDA_ERROR_INVALID_IMAGE with a log ending
// "Binary format for key=... is not recognized"; seen with 580.173.02).
//
// What it says is true of the module only if the module is good. The
// cuda-compat 13.5 driver, which has a compiler, answers
// CUDA_ERROR_JIT_COMPILER_NOT_FOUND with the log "Can't JIT TileIR
// without libtileiras" for a module with a section it does not know or
// with a bytecode version it does not read, such as 13.9.
func cannotJIT(err error, errorLog string) bool {
	if errors.Is(err, driver.ErrJitCompilerNotFound) || strings.Contains(errorLog, "Failed to load TileIR compiler") {
		return true
	}
	return errors.Is(err, driver.ErrInvalidImage) && strings.Contains(errorLog, "Binary format") && strings.Contains(errorLog, "is not recognized")
}

func cString(b []byte) string {
	if i := bytes.IndexByte(b, 0); i >= 0 {
		b = b[:i]
	}
	return string(b)
}
