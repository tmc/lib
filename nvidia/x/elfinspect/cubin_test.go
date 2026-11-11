package elfinspect

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"io"
	"testing"
)

// cudaHeader returns a 64-bit little-endian CUDA ELF header with no sections.
func cudaHeader(t *testing.T, osabi, abi byte, version uint32) []byte {
	return cudaHeaderFlags(t, osabi, abi, version, 0)
}

// cudaHeaderFlags is cudaHeader with e_flags set to flags.
func cudaHeaderFlags(t *testing.T, osabi, abi byte, version, flags uint32) []byte {
	t.Helper()
	var ident [16]byte
	copy(ident[:], elf.ELFMAG)
	ident[elf.EI_CLASS] = byte(elf.ELFCLASS64)
	ident[elf.EI_DATA] = byte(elf.ELFDATA2LSB)
	ident[elf.EI_VERSION] = byte(elf.EV_CURRENT)
	ident[elf.EI_OSABI] = osabi
	ident[elf.EI_ABIVERSION] = abi
	h := elf.Header64{Ident: ident, Type: uint16(elf.ET_EXEC), Machine: uint16(elf.EM_CUDA), Version: version, Flags: flags, Ehsize: 64}
	var b bytes.Buffer
	if err := binary.Write(&b, binary.LittleEndian, h); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func TestOpenCubin(t *testing.T) {
	tests := []struct {
		name    string
		osabi   byte
		abi     byte
		version uint32
		wantErr bool
	}{
		{"cuda 12.9 legacy", 0x33, 7, 129, false},
		{"cuda 12.6 legacy", 0x33, 7, 126, false},
		{"current", 0x41, 8, 1, false},
		{"abi 8 mismatched", 0x41, 8, 129, true},
		{"osabi 0x33 abi 8 mismatched", 0x33, 8, 129, true},
		{"osabi 0x41 abi 7 mismatched", 0x41, 7, 129, true},
		{"legacy zero version", 0x33, 7, 0, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b := cudaHeader(t, tt.osabi, tt.abi, tt.version)
			orig := bytes.Clone(b)
			f, err := OpenCubin(bytes.NewReader(b))
			if (err != nil) != tt.wantErr {
				t.Fatalf("OpenCubin: err = %v, wantErr %v", err, tt.wantErr)
			}
			if err == nil {
				if f.Machine != elf.EM_CUDA {
					t.Errorf("Machine = %v, want EM_CUDA", f.Machine)
				}
				f.Close()
			}
			if !bytes.Equal(b, orig) {
				t.Error("OpenCubin modified its input")
			}
		})
	}
}

// TestOpenCubinDebugELFRejects checks the premise: debug/elf alone rejects
// the legacy header OpenCubin accepts.
func TestOpenCubinDebugELFRejects(t *testing.T) {
	if _, err := elf.NewFile(bytes.NewReader(cudaHeader(t, 0x33, 7, 129))); err == nil {
		t.Fatal("debug/elf accepted e_version 129; OpenCubin is unnecessary")
	}
}

func TestCurrentVersionReadAt(t *testing.T) {
	b := cudaHeader(t, 0x33, 7, 129)
	r := &currentVersion{bytes.NewReader(b)}
	for off := int64(0); off < int64(len(b)); off++ {
		for n := 1; off+int64(n) <= int64(len(b)); n++ {
			p := make([]byte, n)
			if _, err := r.ReadAt(p, off); err != nil && err != io.EOF {
				t.Fatalf("ReadAt(%d, %d): %v", n, off, err)
			}
			want := bytes.Clone(b)
			binary.LittleEndian.PutUint32(want[versionOff:], uint32(elf.EV_CURRENT))
			if !bytes.Equal(p, want[off:off+int64(n)]) {
				t.Fatalf("ReadAt(%d, %d) = %x, want %x", n, off, p, want[off:off+int64(n)])
			}
		}
	}
}

func TestArch(t *testing.T) {
	tests := []struct {
		name  string
		hdr   func(t *testing.T) []byte
		want  int
		isErr bool
	}{
		// The ABI 8 e_flags are those nvcc 13.5 wrote for the fixtures in
		// testdata/cuobjdump. The ABI 7 one is built to the layout
		// cudaprof's advise reads (SM in bits 0-7); no CUDA 12 cubin is
		// checked in to confirm it.
		{"abi 7 sm_90", func(t *testing.T) []byte { return cudaHeaderFlags(t, 0x33, 7, 129, 0x5a005a) }, 90, false},
		{"abi 8 sm_121a", func(t *testing.T) []byte { return cudaHeaderFlags(t, 0x41, 8, 1, 0x6007902) }, 121, false},
		{"abi 8 sm_90a", func(t *testing.T) []byte { return cudaHeaderFlags(t, 0x41, 8, 1, 0x6005a04) }, 90, false},
		// nvcc 13.4 wrote these for sm_103 and sm_80.
		{"abi 8 sm_103", func(t *testing.T) []byte { return cudaHeaderFlags(t, 0x41, 8, 1, 0x6006702) }, 103, false},
		{"abi 8 sm_80", func(t *testing.T) []byte { return cudaHeaderFlags(t, 0x41, 8, 1, 0x6005004) }, 80, false},
		{"abi 8 low byte ignored", func(t *testing.T) []byte { return cudaHeaderFlags(t, 0x41, 8, 1, 0x5a5a) }, 90, false},
		{"no sm", func(t *testing.T) []byte { return cudaHeaderFlags(t, 0x41, 8, 1, 0x00ff) }, 0, true},
		{"not cuda", func(t *testing.T) []byte {
			b := cudaHeaderFlags(t, 0x41, 8, 1, 0x7900)
			binary.LittleEndian.PutUint16(b[18:], uint16(elf.EM_X86_64))
			return b
		}, 0, true},
		{"short", func(t *testing.T) []byte { return cudaHeader(t, 0x41, 8, 1)[:40] }, 0, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := Arch(bytes.NewReader(tt.hdr(t)))
			if (err != nil) != tt.isErr {
				t.Fatalf("Arch: err = %v, want error %v", err, tt.isErr)
			}
			if got != tt.want {
				t.Errorf("Arch = %d, want %d", got, tt.want)
			}
		})
	}
}
