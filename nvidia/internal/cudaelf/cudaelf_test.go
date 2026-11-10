package cudaelf

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"io"
	"testing"
)

// header returns a 64-bit little-endian CUDA ELF header with no sections.
func header(t *testing.T, osabi, abi byte, version uint32) []byte {
	t.Helper()
	var ident [16]byte
	copy(ident[:], elf.ELFMAG)
	ident[elf.EI_CLASS] = byte(elf.ELFCLASS64)
	ident[elf.EI_DATA] = byte(elf.ELFDATA2LSB)
	ident[elf.EI_VERSION] = byte(elf.EV_CURRENT)
	ident[elf.EI_OSABI] = osabi
	ident[elf.EI_ABIVERSION] = abi
	h := elf.Header64{Ident: ident, Type: uint16(elf.ET_EXEC), Machine: uint16(elf.EM_CUDA), Version: version, Ehsize: 64}
	var b bytes.Buffer
	if err := binary.Write(&b, binary.LittleEndian, h); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func TestNewFile(t *testing.T) {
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
			b := header(t, tt.osabi, tt.abi, tt.version)
			orig := bytes.Clone(b)
			f, err := NewFile(bytes.NewReader(b))
			if (err != nil) != tt.wantErr {
				t.Fatalf("NewFile: err = %v, wantErr %v", err, tt.wantErr)
			}
			if err == nil {
				if f.Machine != elf.EM_CUDA {
					t.Errorf("Machine = %v, want EM_CUDA", f.Machine)
				}
				f.Close()
			}
			if !bytes.Equal(b, orig) {
				t.Error("NewFile modified its input")
			}
		})
	}
}

// TestNewFileDebugELFRejects checks the premise: debug/elf alone rejects the
// legacy header NewFile accepts.
func TestNewFileDebugELFRejects(t *testing.T) {
	if _, err := elf.NewFile(bytes.NewReader(header(t, 0x33, 7, 129))); err == nil {
		t.Fatal("debug/elf accepted e_version 129; NewFile is unnecessary")
	}
}

func TestCurrentVersionReadAt(t *testing.T) {
	b := header(t, 0x33, 7, 129)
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
