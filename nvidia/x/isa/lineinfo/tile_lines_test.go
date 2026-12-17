package lineinfo

import (
	"debug/dwarf"
	"encoding/binary"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func TestTileProgram(t *testing.T) {
	// A v3 program with one file, two rows, and an explicit sequence end.
	header := []byte{1, 1, 251, 14, 13, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0}
	header = append(header, "source.tileir\x00\x00\x00\x00\x00"...)
	b := make([]byte, 10)
	binary.LittleEndian.PutUint16(b[4:], 3)
	binary.LittleEndian.PutUint32(b[6:], uint32(len(header)))
	b = append(b, header...)
	b = append(b, 0, 9, 2, 0x60, 0, 0, 0, 3, 0, 0, 0, 1, 2, 32, 3, 1, 1, 2, 16, 0, 1, 1)
	binary.LittleEndian.PutUint32(b, uint32(len(b)-4))
	var rows []tileSpan
	emit := func(e dwarf.LineEntry, end uint64) error {
		rows = append(rows, tileSpan{start: e.Address, end: end, file: e.File.Name, line: e.Line})
		return nil
	}
	if err := tileProgram(b, emit); err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		pc   uint64
		want int
	}{{0x50, 0}, {0x60, 1}, {0x7f, 1}, {0x80, 2}, {0x90, 0}} {
		row, ok := tileAt(rows, 3<<32|tt.pc)
		if row.line != tt.want || ok != (tt.want != 0) {
			t.Errorf("pc %#x: %+v, want line %d", tt.pc, row, tt.want)
		}
	}
	if err := tileProgram(b[:len(b)-3], emit); err == nil {
		t.Error("accepted truncated sequence")
	}
}

func TestTileNative(t *testing.T) {
	bin := os.Getenv("CUDA_TILE_LINE_BIN")
	if bin == "" {
		t.Skip("set CUDA_TILE_LINE_BIN to a CUDA 13.4+ bin directory")
	}
	out := filepath.Join(t.TempDir(), "scale.cubin")
	run := func(tool string, args ...string) []byte {
		b, err := exec.Command(filepath.Join(bin, tool), args...).CombinedOutput()
		if err != nil {
			t.Fatalf("%s: %v\n%s", tool, err, b)
		}
		return b
	}
	run("ptxas", "-arch=sm_121", "-lineinfo", "testdata/scale.ptx", "-o", out)
	b, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tileir.ExtractFromELF(b); err == nil {
		t.Error("debug metadata extracted as bytecode")
	}
	if _, err := ExtractTileIR(b); err == nil || !strings.Contains(err.Error(), "no Tile IR section") {
		t.Errorf("debug-only container: %v", err)
	}
	d, err := sass.ParseString(string(run("nvdisasm", "-g", "-gp", "-c", out)))
	if err != nil {
		t.Fatal(err)
	}
	r, err := NewResolver(Attribute(Unit{Name: "scale"}, "", d), b)
	if err != nil {
		t.Fatal(err)
	}
	seen := map[int64]bool{}
	for _, in := range d.Function("scale").Instructions {
		loc := r.ResolvePC(cuptix.ModuleID{}, "scale", in.Address)
		op := map[int64]string{19: "load_ptr_tko", 22: "addf", 25: "store_ptr_tko"}[loc.PTXLine]
		if op == "" {
			continue
		}
		if loc.TileFile != "example.org/kernels/scale.tileir" || loc.TileLine != (loc.PTXLine-16)/3 || loc.SourceLine != 30+loc.TileLine || !strings.Contains(loc.TileSource, op) {
			t.Errorf("pc %#x: %+v", in.Address, loc)
		}
		seen[loc.TileLine] = true
	}
	if len(seen) != 3 {
		t.Fatalf("missing rows: %v", seen)
	}
	if loc := r.ResolvePC(cuptix.ModuleID{}, "scale", 0x68); loc.Resolved || loc.TileLine != 0 {
		t.Errorf("off instruction: %+v", loc)
	}
}
