package tileiras

import (
	"bytes"
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
)

// fakeJIT is a driver that writes NUL-terminated logs into the buffers
// Load passes, as cuModuleLoadDataEx does, and returns a fixed result.
type fakeJIT struct {
	ver        int
	mod        driver.Module
	err        error
	info, elog string

	calls    int
	infoSize int
	elogSize int
	gotImage []byte
}

func (f *fakeJIT) version() (int, error) { return f.ver, nil }

func (f *fakeJIT) load(image, info, elog []byte) (driver.Module, error) {
	f.calls++
	f.gotImage, f.infoSize, f.elogSize = image, len(info), len(elog)
	for _, l := range []struct {
		buf []byte
		msg string
	}{{info, f.info}, {elog, f.elog}} {
		n := copy(l.buf[:len(l.buf)-1], l.msg)
		l.buf[n] = 0
	}
	return f.mod, f.err
}

func noContext(fn func() error) error { return fn() }

func TestLoad(t *testing.T) {
	bc := append(append([]byte(nil), bytecodeMagic...), 1, 2, 3)
	tests := []struct {
		name      string
		jit       fakeJIT
		input     []byte
		cannotJIT bool
		wantErr   bool
		wantLog   string
	}{
		{name: "compat", jit: fakeJIT{ver: 13050, mod: 7, info: "compiled for sm_121"}, input: bc},
		{name: "580 log", jit: fakeJIT{ver: 13000, err: driver.ErrInvalidImage, elog: "Failed to load TileIR compiler"}, input: bc, cannotJIT: true, wantErr: true, wantLog: "Failed to load TileIR compiler"},
		{name: "580 format", jit: fakeJIT{ver: 13000, err: driver.ErrInvalidImage, elog: "error   : Binary format for key='0', ident='' is not recognized"}, input: bc, cannotJIT: true, wantErr: true, wantLog: "is not recognized"},
		{name: "no compiler", jit: fakeJIT{ver: 13000, err: driver.ErrJitCompilerNotFound}, input: bc, cannotJIT: true, wantErr: true},
		{name: "bad bytecode", jit: fakeJIT{ver: 13050, err: driver.ErrInvalidImage, elog: "invalid opcode at offset 9"}, input: bc, wantErr: true, wantLog: "invalid opcode at offset 9"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			res, err := load(&tt.jit, noContext, tt.input)
			if (err != nil) != tt.wantErr {
				t.Fatalf("err = %v, want error %v", err, tt.wantErr)
			}
			if got := errors.Is(err, ErrDriverCannotJITTileIR); got != tt.cannotJIT {
				t.Fatalf("errors.Is(err, ErrDriverCannotJITTileIR) = %v, want %v: %v", got, tt.cannotJIT, err)
			}
			if tt.jit.err != nil && !errors.Is(err, tt.jit.err) {
				t.Errorf("err %v does not wrap the driver's %v", err, tt.jit.err)
			}
			var je *DriverJITError
			if errors.As(err, &je) && je.DriverVersion != tt.jit.ver {
				t.Errorf("DriverJITError.DriverVersion = %d, want %d", je.DriverVersion, tt.jit.ver)
			}
			if res.DriverVersion != tt.jit.ver || res.Module != tt.jit.mod {
				t.Errorf("Loaded = %+v, want version %d, module %d", res, tt.jit.ver, tt.jit.mod)
			}
			if res.InfoLog != tt.jit.info || res.ErrorLog != tt.jit.elog {
				t.Errorf("logs = %q, %q; want %q, %q", res.InfoLog, res.ErrorLog, tt.jit.info, tt.jit.elog)
			}
			if tt.wantLog != "" && !strings.Contains(err.Error(), tt.wantLog) {
				t.Errorf("error %q omits the error log %q", err, tt.wantLog)
			}
			if !bytes.Equal(tt.jit.gotImage, tt.input) || tt.jit.infoSize != jitLogSize || tt.jit.elogSize != jitLogSize {
				t.Errorf("driver given %d bytes and %d- and %d-byte logs", len(tt.jit.gotImage), tt.jit.infoSize, tt.jit.elogSize)
			}
		})
	}
}

// TestLoadRefusesNonBytecode checks that text or a CUBIN never reaches the
// driver, which would load it as PTX or machine code.
func TestLoadRefusesNonBytecode(t *testing.T) {
	for _, in := range [][]byte{nil, []byte("cuda_tile.module @m {}"), []byte("\x7fELF")} {
		var f fakeJIT
		if _, err := load(&f, noContext, in); err == nil || f.calls != 0 {
			t.Errorf("load(%q) = %v after %d driver calls, want an error and none", in, err, f.calls)
		}
	}
}
