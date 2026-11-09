package nvfatbinx

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// nvccFatbin reads a fatbin that nvcc 13.4 built from
// testdata/nvcc-fill/fill.cu with
//
//	nvcc -fatbin -arch=sm_121a --no-compress fill.cu           # nocompress
//	nvcc -fatbin -arch=sm_121a -Xfatbin -compress-all fill.cu  # compressall
//
// stored as xxd -p hex. testdata/nvcc-fill/cuobjdump.txt lists each.
func nvccFatbin(t testing.TB, name string) []byte {
	t.Helper()
	h, err := os.ReadFile(filepath.Join("testdata", "nvcc-fill", name+".fatbin.hex"))
	if err != nil {
		t.Fatal(err)
	}
	data, err := hex.DecodeString(strings.Join(strings.Fields(string(h)), ""))
	if err != nil {
		t.Fatal(err)
	}
	return data
}

// TestInspectNVCC checks the entry fields against fatbins from nvcc 13.4,
// which cuobjdump lists as PTX sm_121, ELF sm_121a and PTX sm_121a.
func TestInspectNVCC(t *testing.T) {
	type entry struct {
		kind         Kind
		arch         string
		major, minor int
		compressed   bool
		uncompressed int
		data         int
	}
	tests := []struct {
		name string
		want []entry
	}{
		{"nocompress", []entry{
			{PTX, "121", 9, 4, false, 0, 591},
			{CUBIN, "121a", 1, 8, false, 0, 5568},
			{PTX, "121a", 9, 4, false, 0, 592},
		}},
		{"compressall", []entry{
			{PTX, "121", 9, 4, true, 592, 0},
			{CUBIN, "121a", 1, 8, true, 5568, 0},
			{PTX, "121a", 9, 4, true, 593, 0},
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			entries, err := Inspect(nvccFatbin(t, tt.name))
			if err != nil {
				t.Fatal(err)
			}
			var got []entry
			for _, e := range entries {
				got = append(got, entry{e.Kind, e.Arch, e.Major, e.Minor, e.Compressed, e.UncompressedSize, len(e.Data)})
				switch {
				case e.Compressed:
				case e.Kind == CUBIN:
					if !bytes.HasPrefix(e.Data, []byte("\x7fELF")) {
						t.Errorf("cubin entry is not an ELF image")
					}
				case strings.HasSuffix(e.Arch, "a") != strings.Contains(string(e.Data), ".target sm_121a\n"):
					t.Errorf("PTX entry arch %q disagrees with its .target", e.Arch)
				}
			}
			if !slices.Equal(got, tt.want) {
				t.Fatalf("entries:\n got %v\nwant %v", got, tt.want)
			}
		})
	}
}

// container returns one fatbin container holding an uncompressed image of
// each kind and SM, the cubin arch-specific.
func container(ptxSM, cubinSM uint32) []byte {
	entry := func(kind uint16, sm uint32, flags uint64, payload string) []byte {
		h := make([]byte, fatbinEntrySize)
		binary.LittleEndian.PutUint16(h[0:], kind)
		binary.LittleEndian.PutUint32(h[4:], fatbinEntrySize)
		binary.LittleEndian.PutUint64(h[8:], uint64(len(payload)))
		binary.LittleEndian.PutUint32(h[28:], sm)
		binary.LittleEndian.PutUint64(h[40:], flags)
		return append(h, payload...)
	}
	body := append(entry(fatbinKindPTX, ptxSM, 0, ".version 9.0\x00\x00\x00\x00"), entry(fatbinKindCubin, cubinSM, fatbinFlagArchSpecific, "\x7fELF....")...)
	h := make([]byte, fatbinHeaderSize)
	binary.LittleEndian.PutUint32(h[0:], fatbinMagic)
	binary.LittleEndian.PutUint16(h[4:], 1)
	binary.LittleEndian.PutUint16(h[6:], fatbinHeaderSize)
	binary.LittleEndian.PutUint64(h[8:], uint64(len(body)))
	return append(h, body...)
}

func TestInspect(t *testing.T) {
	data := append(container(89, 90), container(100, 121)...)
	entries, err := Inspect(data)
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, e := range entries {
		got = append(got, map[Kind]string{PTX: "PTX", CUBIN: "CUBIN"}[e.Kind]+":"+e.Arch+":"+string(e.Data))
	}
	want := []string{"PTX:89:.version 9.0", "CUBIN:90a:\x7fELF....", "PTX:100:.version 9.0", "CUBIN:121a:\x7fELF...."}
	if !slices.Equal(got, want) {
		t.Fatalf("entries = %q, want %q", got, want)
	}

	one := container(89, 90)
	bad := []struct {
		name string
		data []byte
		want string
	}{
		{"empty", nil, "no entries"},
		{"magic", append([]byte{1, 2, 3, 4}, one[4:]...), "bad magic"},
		{"truncated", one[:len(one)-1], "overruns the data"},
		{"short", one[:10], "truncated container header at offset 0"},
		{"kind", func() []byte { d := bytes.Clone(one); d[16] = 7; return d }(), "entry at offset 16 has kind 7"},
		{"entry", func() []byte { d := bytes.Clone(one); d[16+8] = 0xff; return d }(), "entry at offset 16 overruns its container"},
		// Header sizes beyond the data once wrapped the overrun checks
		// and panicked; found by FuzzInspect.
		{"container header size", func() []byte {
			d := make([]byte, 16)
			binary.LittleEndian.PutUint32(d, fatbinMagic)
			binary.LittleEndian.PutUint16(d[6:], 0xffff)
			binary.LittleEndian.PutUint64(d[8:], 100)
			return d
		}(), "container at offset 0 overruns the data"},
		{"entry header size", func() []byte {
			e := make([]byte, 64)
			binary.LittleEndian.PutUint16(e, fatbinKindCubin)
			binary.LittleEndian.PutUint32(e[4:], 0xfffffff0)
			h := make([]byte, 16)
			binary.LittleEndian.PutUint32(h, fatbinMagic)
			binary.LittleEndian.PutUint16(h[6:], 16)
			binary.LittleEndian.PutUint64(h[8:], 64)
			return append(h, e...)
		}(), "entry at offset 16 overruns its container"},
	}
	for _, tt := range bad {
		if _, err := Inspect(tt.data); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: err = %v, want %q", tt.name, err, tt.want)
		}
	}
}

func FuzzInspect(f *testing.F) {
	f.Add(nvccFatbin(f, "nocompress"))
	f.Add(nvccFatbin(f, "compressall"))
	f.Add(container(89, 90))
	f.Fuzz(func(t *testing.T, data []byte) {
		entries, err := Inspect(data)
		if err == nil && len(entries) == 0 {
			t.Fatal("no error and no entries")
		}
		for _, e := range entries {
			if len(e.Data) > len(data) {
				t.Fatalf("entry data is %d bytes, input %d", len(e.Data), len(data))
			}
		}
	})
}
