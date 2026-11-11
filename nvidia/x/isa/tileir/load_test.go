package tileir

import (
	"bytes"
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
)

// An answer is what a fake driver says of one image.
type answer struct {
	mod        driver.Module
	err        error
	info, elog string
}

// fakeJIT is a driver that writes NUL-terminated logs into the buffers
// Load passes, as cuModuleLoadDataEx does. It answers the probe module
// with probe and every other image with answer.
type fakeJIT struct {
	ver int
	answer
	probe answer

	images   [][]byte // every image loaded, in order
	unloaded []driver.Module
	infoSize int
	elogSize int
}

func (f *fakeJIT) version() (int, error) { return f.ver, nil }

func (f *fakeJIT) load(image, info, elog []byte) (driver.Module, error) {
	f.images = append(f.images, image)
	f.infoSize, f.elogSize = len(info), len(elog)
	a := f.answer
	if string(image) == probeModule {
		a = f.probe
	}
	for _, l := range []struct {
		buf []byte
		msg string
	}{{info, a.info}, {elog, a.elog}} {
		n := copy(l.buf[:len(l.buf)-1], l.msg)
		l.buf[n] = 0
	}
	return a.mod, a.err
}

func (f *fakeJIT) unload(mod driver.Module) error {
	f.unloaded = append(f.unloaded, mod)
	return nil
}

func noContext(fn func() error) error { return fn() }

// framed is the smallest input Load passes to a driver: a header and the
// end marker.
var framed = append(append([]byte(nil), bytecodeMagic...), 13, 4, 0, 0, 0)

// sections is a framed module of a plain section and an aligned one.
var sections = string(framed[:12]) + "\x07\x01\x00" + "\x81\x02\x04\xcb\xcb\x01\x02" + "\x00"

// The answers of the two drivers seen: a 580, which has no Tile IR
// compiler, and cuda-compat 13.5, which has one.
var (
	no580      = answer{err: driver.ErrInvalidImage, elog: "error   : Binary format for key='0', ident='' is not recognized"}
	noCompiler = answer{err: driver.ErrJitCompilerNotFound, elog: "error   : Can't JIT TileIR without libtileiras"}
	compiled   = answer{mod: 9}
)

func TestLoad(t *testing.T) {
	tests := []struct {
		name      string
		jit       fakeJIT
		cannotJIT bool
		probed    bool
		wantErr   bool
		wantLog   string
	}{
		{name: "compat", jit: fakeJIT{ver: 13050, answer: answer{mod: 7, info: "compiled for sm_121"}}},
		{name: "580 log", jit: fakeJIT{ver: 13000, answer: answer{err: driver.ErrInvalidImage, elog: "Failed to load TileIR compiler"}, probe: no580}, cannotJIT: true, probed: true, wantErr: true, wantLog: "Failed to load TileIR compiler"},
		{name: "580 format", jit: fakeJIT{ver: 13000, answer: no580, probe: no580}, cannotJIT: true, probed: true, wantErr: true, wantLog: "is not recognized"},
		{name: "no compiler", jit: fakeJIT{ver: 13000, answer: answer{err: driver.ErrJitCompilerNotFound}, probe: noCompiler}, cannotJIT: true, probed: true, wantErr: true},
		{name: "bad bytecode", jit: fakeJIT{ver: 13050, answer: answer{err: driver.ErrInvalidImage, elog: "invalid opcode at offset 9"}}, wantErr: true, wantLog: "invalid opcode at offset 9"},
		// A driver that compiles Tile IR says of a module of a version it
		// does not read what a driver without a compiler says of any.
		{name: "bad bytecode, no compiler said", jit: fakeJIT{ver: 13050, answer: noCompiler, probe: compiled}, probed: true, wantErr: true, wantLog: "driver compiles Tile IR but not this module"},
		{name: "bad bytecode, format said", jit: fakeJIT{ver: 13050, answer: no580, probe: compiled}, probed: true, wantErr: true, wantLog: "is not recognized"},
		{name: "probe fails otherwise", jit: fakeJIT{ver: 13050, answer: noCompiler, probe: answer{err: driver.ErrOutOfMemory}}, probed: true, wantErr: true, wantLog: "tileiras: probe"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			res, err := load(&tt.jit, noContext, framed)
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
				t.Errorf("error %q omits %q", err, tt.wantLog)
			}
			want := [][]byte{framed}
			if tt.probed {
				want = append(want, []byte(probeModule))
			}
			if len(tt.jit.images) != len(want) {
				t.Fatalf("driver loaded %d images, want %d", len(tt.jit.images), len(want))
			}
			for i := range want {
				if !bytes.Equal(tt.jit.images[i], want[i]) {
					t.Errorf("image %d = %q, want %q", i, tt.jit.images[i], want[i])
				}
			}
			if tt.jit.infoSize != jitLogSize || tt.jit.elogSize != jitLogSize {
				t.Errorf("driver given %d- and %d-byte logs", tt.jit.infoSize, tt.jit.elogSize)
			}
			// Load unloads the probe module and nothing else.
			var unloaded []driver.Module
			if tt.probed && tt.jit.probe.err == nil {
				unloaded = []driver.Module{tt.jit.probe.mod}
			}
			if len(tt.jit.unloaded) != len(unloaded) || (len(unloaded) > 0 && tt.jit.unloaded[0] != unloaded[0]) {
				t.Errorf("unloaded modules %v, want %v", tt.jit.unloaded, unloaded)
			}
		})
	}
}

func TestProbe(t *testing.T) {
	tests := []struct {
		name      string
		probe     answer
		cannotJIT bool
		wantErr   bool
	}{
		{name: "compat", probe: compiled},
		{name: "580", probe: no580, cannotJIT: true, wantErr: true},
		{name: "no compiler", probe: noCompiler, cannotJIT: true, wantErr: true},
		{name: "other", probe: answer{err: driver.ErrOutOfMemory}, wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := &fakeJIT{ver: 13050, probe: tt.probe}
			err := probe(f, noContext)
			if (err != nil) != tt.wantErr {
				t.Fatalf("err = %v, want error %v", err, tt.wantErr)
			}
			if got := errors.Is(err, ErrDriverCannotJITTileIR); got != tt.cannotJIT {
				t.Errorf("errors.Is(err, ErrDriverCannotJITTileIR) = %v, want %v: %v", got, tt.cannotJIT, err)
			}
			if tt.probe.err != nil && !errors.Is(err, tt.probe.err) {
				t.Errorf("err %v does not wrap the driver's %v", err, tt.probe.err)
			}
			if len(f.images) != 1 || string(f.images[0]) != probeModule {
				t.Errorf("driver loaded %q, want the probe module", f.images)
			}
			if want := tt.probe.err == nil; (len(f.unloaded) == 1) != want {
				t.Errorf("unloaded %v, want the module unloaded: %v", f.unloaded, want)
			}
		})
	}
}

// TestLoadRefusesUnframed checks that nothing but a whole module reaches
// the driver: it would load text as PTX and a CUBIN as machine code, and
// past the end of a module cut short it reads whatever memory follows.
func TestLoadRefusesUnframed(t *testing.T) {
	inputs := [][]byte{nil, []byte("cuda_tile.module @m {}"), []byte("\x7fELF")}
	for n := range len(probeModule) {
		inputs = append(inputs, []byte(probeModule[:n]))
	}
	inputs = append(inputs, []byte(probeModule+"\x00"))
	for _, in := range inputs {
		var f fakeJIT
		if res, err := load(&f, noContext, in); !errors.Is(err, ErrMalformedBytecode) || res != nil || len(f.images) != 0 {
			t.Errorf("load(%q) = %v, %v after %d driver calls, want nil, ErrMalformedBytecode and none", in, res, err, len(f.images))
		}
	}
}

func TestCheckFrame(t *testing.T) {
	head := string(framed[:12])
	tests := []struct {
		name string
		in   string
		want string // substring of the error; empty for none
	}{
		{name: "probe module", in: probeModule},
		{name: "no sections", in: head + "\x00"},
		{name: "plain section", in: head + "\x07\x01\x00\x00"},
		{name: "unknown section", in: head + "\x08\x00\x00"},
		{name: "aligned section", in: head + "\x81\x02\x04\xcb\x01\x02\x00"},
		{name: "two-byte length", in: head + "\x07\x80\x01" + strings.Repeat("x", 128) + "\x00"},
		{name: "not bytecode", in: "\x7fELF", want: "no magic number"},
		{name: "short header", in: head[:10], want: "ends in its header"},
		{name: "no end marker", in: head, want: "without an end marker"},
		{name: "section then nothing", in: head + "\x07\x01\x00", want: "without an end marker"},
		{name: "section too long", in: head + "\x07\x03\x00\x00", want: "ends after the bytecode"},
		{name: "section far too long", in: head + "\x07\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01\x00", want: "ends after the bytecode"},
		{name: "length cut", in: head + "\x07\x80", want: "bad length"},
		{name: "length overlong", in: head + "\x07" + strings.Repeat("\x80", 11) + "\x00", want: "bad length"},
		{name: "alignment missing", in: head + "\x81\x00", want: "bad alignment"},
		{name: "alignment zero", in: head + "\x81\x00\x00\x00", want: "bad alignment"},
		{name: "alignment not a power of two", in: head + "\x81\x00\x03\x00\x00\x00\x00", want: "bad alignment"},
		{name: "alignment too large", in: head + "\x81\x00\x40\x00", want: "bad alignment"},
		{name: "padding past the end", in: head + "\x81\x00\x08", want: "ends after the bytecode"},
		{name: "bytes after the end marker", in: head + "\x00\x00", want: "after the end marker"},
		{name: "aligned end marker", in: head + "\x80", want: "bad end marker"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := checkFrame([]byte(tt.in))
			if tt.want == "" {
				if err != nil {
					t.Fatalf("checkFrame = %v, want nil", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("checkFrame = %v, want an error containing %q", err, tt.want)
			}
			if !errors.Is(err, ErrMalformedBytecode) || errors.Is(err, ErrDriverCannotJITTileIR) {
				t.Errorf("checkFrame = %v, want it to match ErrMalformedBytecode and not ErrDriverCannotJITTileIR", err)
			}
		})
	}
}

// TestLoadDriverRejectsFramed checks that a driver refusing well-framed
// bytecode is not reported as ErrMalformedBytecode: that error says Load
// refused the input, never that the driver did.
func TestLoadDriverRejectsFramed(t *testing.T) {
	for _, in := range []string{string(framed), sections} {
		f := fakeJIT{ver: 13050, err: driver.ErrInvalidImage, elog: "error   : invalid Tile IR module"}
		res, err := load(&f, noContext, []byte(in))
		if len(f.images) != 1 {
			t.Fatalf("load(%q) made %d driver calls, want 1", in, len(f.images))
		}
		if !errors.Is(err, driver.ErrInvalidImage) || errors.Is(err, ErrMalformedBytecode) || errors.Is(err, ErrDriverCannotJITTileIR) {
			t.Errorf("load(%q) = %v, want the driver's ErrInvalidImage, not ErrMalformedBytecode or ErrDriverCannotJITTileIR", in, err)
		}
		if res == nil || res.ErrorLog != f.elog {
			t.Errorf("load(%q) = %+v, want the driver's error log %q", in, res, f.elog)
		}
	}
}

// TestCannotJIT checks the answers TestLoad does not: logs and errors that
// resemble the 580 driver's but come from a driver rejecting the bytecode.
func TestCannotJIT(t *testing.T) {
	const log580 = "error   : Binary format for key='0', ident='' is not recognized"
	tests := []struct {
		name     string
		err      error
		errorLog string
	}{
		{"format log, other complaint", driver.ErrInvalidImage, "error   : Binary format for key='0', ident='' is malformed"},
		{"other thing not recognized", driver.ErrInvalidImage, "error   : option '-arch' is not recognized"},
		{"bare invalid image", driver.ErrInvalidImage, ""},
		{"580 log, other error", driver.ErrInvalidPtx, log580},
		{"580 log, no error", nil, log580},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if cannotJIT(tt.err, tt.errorLog) {
				t.Errorf("cannotJIT(%v, %q) = true, want false", tt.err, tt.errorLog)
			}
		})
	}
}
