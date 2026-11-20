package sass_test

import (
	"encoding/binary"
	"errors"
	"strconv"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// decodeGaps are instruction words CUDA 13.5 ptxas emits for sm_121a that
// the native decoder has no class for. nvdisasm lists each as
// F2F.F64.F32; they come from the ds4-min kernels named. Each is written
// as nvdisasm and the decoder print it: the high 64 bits, then the low.
var decodeGaps = []struct {
	word   string
	kernel string
}{
	{"004e2400002018000000001400127310", "ds4_v41_compressed_norm+0x2a0"},
	{"000e2400002018000000001000107310", "ds4_v41_rope+0x380"},
	{"002e6200002018000000000800047310", "ds4_v41_raw_attend+0xf50"},
	{"000fe200002018000000000000087310", "ds4_compressor_indexer_batch+0x240"},
	{"000fe200002018000000000000047310", "ds4_compressor_indexer+0x1d0"},
}

func TestDecodeGaps(t *testing.T) {
	// TODO: classify F2F.F64.F32 for sm_121a; the words above have no
	// class (no class matches word). Remove the skip once they decode.
	t.Skip("sm_121a decoder has no class for F2F.F64.F32 (see decodeGaps)")
	for _, g := range decodeGaps {
		hi, err1 := strconv.ParseUint(g.word[:16], 16, 64)
		lo, err2 := strconv.ParseUint(g.word[16:], 16, 64)
		if err := errors.Join(err1, err2); err != nil {
			t.Fatal(err)
		}
		var w [16]byte
		binary.LittleEndian.PutUint64(w[:8], lo)
		binary.LittleEndian.PutUint64(w[8:], hi)
		inst, err := sass.Decode("sm_121a", w)
		if errors.Is(err, sass.ErrNoISATables) {
			t.Skip(err)
		}
		if err != nil {
			t.Errorf("%s (%s): %v", g.word, g.kernel, err)
			continue
		}
		if inst.Opcode != "F2F.F64.F32" {
			t.Errorf("%s (%s) = %s, want F2F.F64.F32", g.word, g.kernel, inst.Opcode)
		}
	}
}
