package hostemu

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/tmc/lib/nvidia/x/tile/tcgen05/mmaarith"
)

const (
	ummaArithOpBF16 byte = 0
	ummaArithOpF16  byte = 1
	ummaArithOpMXF8 byte = 2

	ummaArithRecSize = 72
)

// ummaArithDriverCC is a standalone C++20 subprocess driver compiled once per
// test/fuzz run (strictly zero cgo). It reads batched binary records from stdin:
//
//	[uint32_le count] [count * 72-byte records]
//
// and writes [count * uint32_le result] to stdout and flushes immediately.
const ummaArithDriverCC = `
#include <cstdint>
#include <cstdio>
#include <vector>

#include "umma_arith.h"

namespace {

inline uint16_t u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline void put_u32_le(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xffu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xffu);
}

inline bool read_exact(void* dst, size_t n) noexcept {
    return std::fread(dst, 1, n, stdin) == n;
}

inline uint32_t eval_record(const uint8_t* rec) noexcept {
    const uint8_t op = rec[0];
    const uint8_t flags = rec[1];
    const bool a_neg = (flags & 1u) != 0u;
    const bool b_neg = (flags & 2u) != 0u;
    const uint8_t sa = rec[2];
    const uint8_t sb = rec[3];
    const uint32_t c_bits = u32_le(rec + 4);

    if (op == 0u || op == 1u) {
        uint16_t a[16];
        uint16_t b[16];
        for (int i = 0; i < 16; ++i) {
            a[i] = u16_le(rec + 8 + i * 2);
            b[i] = u16_le(rec + 40 + i * 2);
        }
        if (op == 0u) {
            return eg_umma_dot_bf16(a, b, c_bits, a_neg, b_neg);
        }
        return eg_umma_dot_f16(a, b, c_bits, a_neg, b_neg);
    }
    if (op == 2u) {
        return eg_umma_dot_mxf8(rec + 8, rec + 40, sa, sb, c_bits, a_neg, b_neg);
    }
    return eg_umma_canonical_nan;
}

}  // namespace

int main() {
    std::vector<uint8_t> in_buf;
    std::vector<uint8_t> out_buf;
    uint8_t hdr[4];
    while (read_exact(hdr, sizeof(hdr))) {
        const uint32_t count = u32_le(hdr);
        if (count == 0u) {
            break;
        }
        in_buf.resize(static_cast<size_t>(count) * 72u);
        if (!read_exact(in_buf.data(), in_buf.size())) {
            return 2;
        }
        out_buf.resize(static_cast<size_t>(count) * 4u);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t res = eval_record(in_buf.data() + static_cast<size_t>(i) * 72u);
            put_u32_le(out_buf.data() + static_cast<size_t>(i) * 4u, res);
        }
        if (std::fwrite(out_buf.data(), 1, out_buf.size(), stdout) != out_buf.size()) {
            return 3;
        }
        if (std::fflush(stdout) != 0) {
            return 4;
        }
    }
    return 0;
}
`

type ummaArithReq struct {
	op     byte
	aNeg   bool
	bNeg   bool
	scaleA byte
	scaleB byte
	cBits  uint32
	a      [32]byte
	b      [32]byte
}

func (r *ummaArithReq) encode(dst []byte) {
	dst[0] = r.op
	var flags byte
	if r.aNeg {
		flags |= 1
	}
	if r.bNeg {
		flags |= 2
	}
	dst[1] = flags
	dst[2] = r.scaleA
	dst[3] = r.scaleB
	binary.LittleEndian.PutUint32(dst[4:8], r.cBits)
	copy(dst[8:40], r.a[:])
	copy(dst[40:72], r.b[:])
}

func makeU16Req(op byte, a, b *[16]uint16, c uint32, aNeg, bNeg bool) ummaArithReq {
	req := ummaArithReq{
		op:    op,
		aNeg:  aNeg,
		bNeg:  bNeg,
		cBits: c,
	}
	for i := 0; i < 16; i++ {
		binary.LittleEndian.PutUint16(req.a[i*2:i*2+2], a[i])
		binary.LittleEndian.PutUint16(req.b[i*2:i*2+2], b[i])
	}
	return req
}

func makeMXF8Req(a, b *[32]byte, sa, sb byte, c uint32, aNeg, bNeg bool) ummaArithReq {
	return ummaArithReq{
		op:     ummaArithOpMXF8,
		aNeg:   aNeg,
		bNeg:   bNeg,
		scaleA: sa,
		scaleB: sb,
		cBits:  c,
		a:      *a,
		b:      *b,
	}
}

func goRefBF16(a, b *[16]uint16, c uint32, aNeg, bNeg bool) uint32 {
	aa, bb := *a, *b
	if aNeg {
		for i := range aa {
			aa[i] ^= 0x8000
		}
	}
	if bNeg {
		for i := range bb {
			bb[i] ^= 0x8000
		}
	}
	return mmaarith.BF16Dot(&aa, &bb, c)
}

func goRefF16(a, b *[16]uint16, c uint32, aNeg, bNeg bool) uint32 {
	aa, bb := *a, *b
	if aNeg {
		for i := range aa {
			aa[i] ^= 0x8000
		}
	}
	if bNeg {
		for i := range bb {
			bb[i] ^= 0x8000
		}
	}
	return mmaarith.F16Dot(&aa, &bb, c)
}

func goRefMXF8(a, b *[32]byte, sa, sb byte, c uint32, aNeg, bNeg bool) uint32 {
	aa, bb := *a, *b
	if aNeg {
		for i := range aa {
			aa[i] ^= 0x80
		}
	}
	if bNeg {
		for i := range bb {
			bb[i] ^= 0x80
		}
	}
	return mmaarith.MXF8Dot(&aa, &bb, sa, sb, c)
}

type ummaArithWorker struct {
	mu     sync.Mutex
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	stdout io.ReadCloser
	errBuf bytes.Buffer
	oneReq [4 + ummaArithRecSize]byte
	oneRes [4]byte
}

var (
	ummaArithBinOnce sync.Once
	ummaArithBinPath string
	ummaArithBinErr  error

	ummaArithWorkerOnce sync.Once
	ummaArithWorkerInst *ummaArithWorker
	ummaArithWorkerErr  error
)

func buildUMMAArithBinary() (string, error) {
	ummaArithBinOnce.Do(func() {
		cxx, err := Compiler()
		if err != nil {
			ummaArithBinErr = err
			return
		}
		headerBytes, err := os.ReadFile("umma_arith.h")
		if err != nil {
			ummaArithBinErr = fmt.Errorf("read umma_arith.h: %w", err)
			return
		}
		h := sha256.New()
		h.Write([]byte(cxx))
		h.Write([]byte{0})
		h.Write([]byte(ummaArithDriverCC))
		h.Write([]byte{0})
		h.Write(headerBytes)
		key := hex.EncodeToString(h.Sum(nil))[:24]

		cacheBin := filepath.Join(os.TempDir(), "hostemu_umma_arith_driver_"+key)
		if info, err := os.Stat(cacheBin); err == nil && !info.IsDir() {
			ummaArithBinPath = cacheBin
			return
		}

		tmpDir, err := os.MkdirTemp("", "hostemu-umma-arith-build-*")
		if err != nil {
			ummaArithBinErr = fmt.Errorf("mkdirtemp: %w", err)
			return
		}
		defer os.RemoveAll(tmpDir)

		if err := os.WriteFile(filepath.Join(tmpDir, "umma_arith.h"), headerBytes, 0o644); err != nil {
			ummaArithBinErr = fmt.Errorf("write header: %w", err)
			return
		}
		driverPath := filepath.Join(tmpDir, "driver.cc")
		if err := os.WriteFile(driverPath, []byte(ummaArithDriverCC), 0o644); err != nil {
			ummaArithBinErr = fmt.Errorf("write driver.cc: %w", err)
			return
		}
		tmpBin := filepath.Join(tmpDir, "driver")
		logFile, err := os.Create(filepath.Join(tmpDir, "compile.log"))
		if err != nil {
			ummaArithBinErr = fmt.Errorf("create compile.log: %w", err)
			return
		}
		cmd := exec.Command(cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-I", tmpDir, "-o", tmpBin, driverPath)
		cmd.Stdout, cmd.Stderr = logFile, logFile
		err = cmd.Run()
		logFile.Close()
		if err != nil {
			out, _ := os.ReadFile(logFile.Name())
			ummaArithBinErr = fmt.Errorf("compile umma_arith driver: %v\n%s", err, out)
			return
		}

		// Atomically install into os.TempDir() so parallel go test -fuzz worker
		// processes reuse the same compiled binary without redundant builds.
		staged := fmt.Sprintf("%s.tmp.%d", cacheBin, os.Getpid())
		binBytes, err := os.ReadFile(tmpBin)
		if err != nil {
			ummaArithBinErr = fmt.Errorf("read built binary: %w", err)
			return
		}
		if err := os.WriteFile(staged, binBytes, 0o755); err != nil {
			ummaArithBinErr = fmt.Errorf("stage binary: %w", err)
			return
		}
		if err := os.Rename(staged, cacheBin); err != nil {
			_ = os.Remove(staged)
			if _, statErr := os.Stat(cacheBin); statErr != nil {
				ummaArithBinErr = fmt.Errorf("install binary: %w", err)
				return
			}
		}
		ummaArithBinPath = cacheBin
	})
	return ummaArithBinPath, ummaArithBinErr
}

func getUMMAArithWorker(tb testing.TB) *ummaArithWorker {
	tb.Helper()
	ummaArithWorkerOnce.Do(func() {
		bin, err := buildUMMAArithBinary()
		if err != nil {
			ummaArithWorkerErr = err
			return
		}
		cmd := exec.Command(bin)
		stdin, err := cmd.StdinPipe()
		if err != nil {
			ummaArithWorkerErr = fmt.Errorf("stdin pipe: %w", err)
			return
		}
		stdout, err := cmd.StdoutPipe()
		if err != nil {
			ummaArithWorkerErr = fmt.Errorf("stdout pipe: %w", err)
			return
		}
		w := &ummaArithWorker{
			cmd:    cmd,
			stdin:  stdin,
			stdout: stdout,
		}
		cmd.Stderr = &w.errBuf
		if err := cmd.Start(); err != nil {
			ummaArithWorkerErr = fmt.Errorf("start umma_arith driver: %w", err)
			return
		}
		ummaArithWorkerInst = w
	})
	if ummaArithWorkerErr != nil {
		if ummaArithWorkerErr == ErrNoCompiler {
			tb.Skip(ummaArithWorkerErr)
		}
		tb.Fatalf("umma_arith worker init: %v", ummaArithWorkerErr)
	}
	return ummaArithWorkerInst
}

func (w *ummaArithWorker) evalOne(req *ummaArithReq) (uint32, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	binary.LittleEndian.PutUint32(w.oneReq[0:4], 1)
	req.encode(w.oneReq[4:])
	if _, err := w.stdin.Write(w.oneReq[:]); err != nil {
		return 0, fmt.Errorf("write req: %w (stderr: %s)", err, w.errBuf.String())
	}
	if _, err := io.ReadFull(w.stdout, w.oneRes[:]); err != nil {
		return 0, fmt.Errorf("read res: %w (stderr: %s)", err, w.errBuf.String())
	}
	return binary.LittleEndian.Uint32(w.oneRes[:]), nil
}

func (w *ummaArithWorker) evalBatch(reqs []ummaArithReq) ([]uint32, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	out := make([]uint32, len(reqs))
	const maxChunk = 4096
	for off := 0; off < len(reqs); off += maxChunk {
		n := len(reqs) - off
		if n > maxChunk {
			n = maxChunk
		}
		buf := make([]byte, 4+n*ummaArithRecSize)
		binary.LittleEndian.PutUint32(buf[0:4], uint32(n))
		for i := 0; i < n; i++ {
			reqs[off+i].encode(buf[4+i*ummaArithRecSize : 4+(i+1)*ummaArithRecSize])
		}
		if _, err := w.stdin.Write(buf); err != nil {
			return nil, fmt.Errorf("write batch (%d): %w (stderr: %s)", n, err, w.errBuf.String())
		}
		resBuf := make([]byte, n*4)
		if _, err := io.ReadFull(w.stdout, resBuf); err != nil {
			return nil, fmt.Errorf("read batch (%d): %w (stderr: %s)", n, err, w.errBuf.String())
		}
		for i := 0; i < n; i++ {
			out[off+i] = binary.LittleEndian.Uint32(resBuf[i*4 : i*4+4])
		}
	}
	return out, nil
}

type ummaVectorFile struct {
	SchemaVersion int                 `json:"schema_version"`
	Provenance    string              `json:"provenance"`
	BF16          []ummaU16DotVector  `json:"bf16"`
	F16           []ummaU16DotVector  `json:"f16"`
	MXF8          []ummaMXF8DotVector `json:"mxf8"`
}

type ummaU16DotVector struct {
	Name       string   `json:"name"`
	Provenance string   `json:"provenance"`
	A          []string `json:"a"`
	B          []string `json:"b"`
	C          string   `json:"c"`
	Expected   string   `json:"expected"`
}

type ummaMXF8DotVector struct {
	Name       string   `json:"name"`
	Provenance string   `json:"provenance"`
	A          []string `json:"a"`
	B          []string `json:"b"`
	ScaleA     string   `json:"scale_a"`
	ScaleB     string   `json:"scale_b"`
	C          string   `json:"c"`
	Expected   string   `json:"expected"`
}

func loadMMAArithVectorFile(t *testing.T, filename, wantProvenance string) ummaVectorFile {
	t.Helper()
	p := filepath.Join("..", "..", "tile", "tcgen05", "mmaarith", "testdata", filename)
	raw, err := os.ReadFile(p)
	if err != nil {
		t.Fatalf("read %s: %v", p, err)
	}
	var vf ummaVectorFile
	if err := json.Unmarshal(raw, &vf); err != nil {
		t.Fatalf("unmarshal %s: %v", p, err)
	}
	if vf.Provenance != wantProvenance {
		t.Fatalf("%s provenance = %q, want %q", p, vf.Provenance, wantProvenance)
	}
	return vf
}

func mustParseU8(t *testing.T, s string) byte {
	t.Helper()
	v, err := strconv.ParseUint(s, 0, 8)
	if err != nil {
		t.Fatalf("parse uint8 %q: %v", s, err)
	}
	return byte(v)
}

func mustParseU16(t *testing.T, s string) uint16 {
	t.Helper()
	v, err := strconv.ParseUint(s, 0, 16)
	if err != nil {
		t.Fatalf("parse uint16 %q: %v", s, err)
	}
	return uint16(v)
}

func mustParseU32(t *testing.T, s string) uint32 {
	t.Helper()
	v, err := strconv.ParseUint(s, 0, 32)
	if err != nil {
		t.Fatalf("parse uint32 %q: %v", s, err)
	}
	return uint32(v)
}

func TestUMMAArithMatchesGoReference(t *testing.T) {
	w := getUMMAArithWorker(t)

	negCombos := [4][2]bool{
		{false, false},
		{true, false},
		{false, true},
		{true, true},
	}

	checkVectorFile := func(t *testing.T, filename, provenance string) {
		t.Helper()
		vf := loadMMAArithVectorFile(t, filename, provenance)

		var reqs []ummaArithReq
		var wants []uint32
		var labels []string

		addU16 := func(fmtName string, op byte, vecs []ummaU16DotVector, goFn func(*[16]uint16, *[16]uint16, uint32, bool, bool) uint32) {
			if len(vecs) == 0 {
				t.Fatalf("%s (%s): empty vector list", filename, fmtName)
			}
			for _, vec := range vecs {
				if len(vec.A) != 16 || len(vec.B) != 16 {
					t.Fatalf("%s: expected 16 elems, got %d/%d", vec.Name, len(vec.A), len(vec.B))
				}
				var a, b [16]uint16
				for i := 0; i < 16; i++ {
					a[i] = mustParseU16(t, vec.A[i])
					b[i] = mustParseU16(t, vec.B[i])
				}
				c := mustParseU32(t, vec.C)
				expected := mustParseU32(t, vec.Expected)
				for _, nc := range negCombos {
					goGot := goFn(&a, &b, c, nc[0], nc[1])
					if !nc[0] && !nc[1] && goGot != expected {
						t.Fatalf("%s/%s: Go reference 0x%08x != vector expected 0x%08x", fmtName, vec.Name, goGot, expected)
					}
					reqs = append(reqs, makeU16Req(op, &a, &b, c, nc[0], nc[1]))
					wants = append(wants, goGot)
					labels = append(labels, fmt.Sprintf("%s/%s(aNeg=%v,bNeg=%v)", fmtName, vec.Name, nc[0], nc[1]))
				}
			}
		}

		addU16("bf16", ummaArithOpBF16, vf.BF16, goRefBF16)
		addU16("f16", ummaArithOpF16, vf.F16, goRefF16)

		if len(vf.MXF8) == 0 {
			t.Fatalf("%s (mxf8): empty vector list", filename)
		}
		for _, vec := range vf.MXF8 {
			if len(vec.A) != 32 || len(vec.B) != 32 {
				t.Fatalf("%s: expected 32 elems, got %d/%d", vec.Name, len(vec.A), len(vec.B))
			}
			var a, b [32]byte
			for i := 0; i < 32; i++ {
				a[i] = mustParseU8(t, vec.A[i])
				b[i] = mustParseU8(t, vec.B[i])
			}
			sa := mustParseU8(t, vec.ScaleA)
			sb := mustParseU8(t, vec.ScaleB)
			c := mustParseU32(t, vec.C)
			expected := mustParseU32(t, vec.Expected)
			for _, nc := range negCombos {
				goGot := goRefMXF8(&a, &b, sa, sb, c, nc[0], nc[1])
				if !nc[0] && !nc[1] {
					want := expected
					if vec.Name == "mxf8-no-minus133-window-clamp" {
						// Known upstream sf-tensor/tcgen05@d96b821 model gap: real sm_103a
						// hardware applies a -133 subnormal window floor (yielding 0x00000001);
						// B200 is untested in max_raw_exp < -133.
						want = 0x00000001
					}
					if goGot != want {
						t.Fatalf("mxf8/%s: Go reference 0x%08x != expected 0x%08x", vec.Name, goGot, want)
					}
				}
				reqs = append(reqs, makeMXF8Req(&a, &b, sa, sb, c, nc[0], nc[1]))
				wants = append(wants, goGot)
				labels = append(labels, fmt.Sprintf("mxf8/%s(aNeg=%v,bNeg=%v)", vec.Name, nc[0], nc[1]))
			}
		}

		gots, err := w.evalBatch(reqs)
		if err != nil {
			t.Fatalf("%s evalBatch: %v", filename, err)
		}
		for i, got := range gots {
			if got != wants[i] {
				t.Fatalf("%s %s: C++ 0x%08x != Go 0x%08x", filename, labels[i], got, wants[i])
			}
		}
		t.Logf("%s: verified %d cases (BF16=%d, F16=%d, MXF8=%d x 4 neg combos) bit-exact",
			filename, len(reqs), len(vf.BF16), len(vf.F16), len(vf.MXF8))
	}

	t.Run("frozen_b200_hardware_vectors", func(t *testing.T) {
		checkVectorFile(t, "b200_hardware_vectors.json", "b200_hardware_frozen")
	})

	t.Run("sftensor_model_vectors", func(t *testing.T) {
		checkVectorFile(t, "sftensor_model_vectors.json", "sftensor_model_prediction")
	})

	t.Run("randomized_stress_6000_per_format", func(t *testing.T) {
		const perFormat = 6000
		rng := rand.New(rand.NewPCG(0x5eed1a1a, 0x20261125))

		specialF32 := []uint32{
			0x00000000, 0x80000000, 0x00000001, 0x80000001,
			0x007fffff, 0x807fffff, 0x00800000, 0x80800000,
			0x3f800000, 0xbf800000, 0x7f7fffff, 0xff7fffff,
			0x7f800000, 0xff800000, 0x7f800001, 0x7fc00000, 0x7fffffff, 0xffffffff,
		}
		specialBF16 := []uint16{
			0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x0080,
			0x3280, 0x3300, 0x3f80, 0xbf80, 0x7f7f, 0xff7f,
			0x7f80, 0xff80, 0x7f81, 0x7fc0, 0xffff,
		}
		specialF16 := []uint16{
			0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400,
			0x0800, 0x0c00, 0x3c00, 0xbc00, 0x7bff, 0xfbff,
			0x7c00, 0xfc00, 0x7c01, 0x7e00, 0xffff,
		}
		specialE4M3 := []byte{
			0x00, 0x80, 0x01, 0x81, 0x07, 0x08,
			0x18, 0x38, 0xb8, 0x70, 0xf0, 0x7e, 0xfe, 0x7f, 0xff,
		}
		specialScale := []byte{0x00, 0x01, 0x3f, 0x70, 0x71, 0x7e, 0x7f, 0x80, 0xfd, 0xfe, 0xff}

		randC := func() uint32 {
			switch rng.IntN(4) {
			case 0:
				return specialF32[rng.IntN(len(specialF32))]
			case 1:
				// Subnormal or small normal F32.
				return (rng.Uint32() & 0x80000000) | (uint32(rng.IntN(4)) << 23) | (rng.Uint32() & 0x007fffff)
			default:
				return rng.Uint32()
			}
		}

		reqs := make([]ummaArithReq, 0, perFormat*3)
		wants := make([]uint32, 0, perFormat*3)

		// BF16 randomized stress cases.
		for i := 0; i < perFormat; i++ {
			var a, b [16]uint16
			mode := i % 5
			for k := 0; k < 16; k++ {
				switch mode {
				case 0: // purely uniform random bits
					a[k] = uint16(rng.Uint32())
					b[k] = uint16(rng.Uint32())
				case 1: // finite values clustered near a random exponent (stresses cancellation & 25-bit window)
					baseExp := rng.IntN(254)
					ea := max(0, min(254, baseExp+rng.IntN(29)-14))
					eb := max(0, min(254, 127+rng.IntN(29)-14))
					a[k] = uint16((rng.IntN(2) << 15) | (ea << 7) | rng.IntN(128))
					b[k] = uint16((rng.IntN(2) << 15) | (eb << 7) | rng.IntN(128))
				case 2: // subnormals & -133 window floor
					a[k] = uint16((rng.IntN(2) << 15) | (rng.IntN(4) << 7) | rng.IntN(128))
					b[k] = uint16((rng.IntN(2) << 15) | (rng.IntN(4) << 7) | rng.IntN(128))
				case 3: // special values mix
					a[k] = specialBF16[rng.IntN(len(specialBF16))]
					b[k] = specialBF16[rng.IntN(len(specialBF16))]
				case 4: // sparse with cancellation
					if rng.IntN(4) == 0 {
						a[k] = uint16(rng.Uint32()) & 0xff7f // avoid excess NaNs
						b[k] = uint16(rng.Uint32()) & 0xff7f
					}
				}
			}
			c := randC()
			aNeg := (i & 1) != 0
			bNeg := (i & 2) != 0
			reqs = append(reqs, makeU16Req(ummaArithOpBF16, &a, &b, c, aNeg, bNeg))
			wants = append(wants, goRefBF16(&a, &b, c, aNeg, bNeg))
		}

		// F16 randomized stress cases.
		for i := 0; i < perFormat; i++ {
			var a, b [16]uint16
			mode := i % 5
			for k := 0; k < 16; k++ {
				switch mode {
				case 0:
					a[k] = uint16(rng.Uint32())
					b[k] = uint16(rng.Uint32())
				case 1: // finite clustered
					baseExp := rng.IntN(30)
					ea := max(0, min(30, baseExp+rng.IntN(15)-7))
					eb := max(0, min(30, 15+rng.IntN(15)-7))
					a[k] = uint16((rng.IntN(2) << 15) | (ea << 10) | rng.IntN(1024))
					b[k] = uint16((rng.IntN(2) << 15) | (eb << 10) | rng.IntN(1024))
				case 2: // subnormals
					a[k] = uint16((rng.IntN(2) << 15) | (rng.IntN(3) << 10) | rng.IntN(1024))
					b[k] = uint16((rng.IntN(2) << 15) | (rng.IntN(3) << 10) | rng.IntN(1024))
				case 3:
					a[k] = specialF16[rng.IntN(len(specialF16))]
					b[k] = specialF16[rng.IntN(len(specialF16))]
				case 4:
					if rng.IntN(4) == 0 {
						a[k] = uint16(rng.Uint32()) & 0xfbff
						b[k] = uint16(rng.Uint32()) & 0xfbff
					}
				}
			}
			c := randC()
			aNeg := (i & 1) != 0
			bNeg := (i & 2) != 0
			reqs = append(reqs, makeU16Req(ummaArithOpF16, &a, &b, c, aNeg, bNeg))
			wants = append(wants, goRefF16(&a, &b, c, aNeg, bNeg))
		}

		// MXF8 randomized stress cases.
		for i := 0; i < perFormat; i++ {
			var a, b [32]byte
			mode := i % 5
			for k := 0; k < 32; k++ {
				switch mode {
				case 0:
					a[k] = byte(rng.Uint32())
					b[k] = byte(rng.Uint32())
				case 1: // finite E4M3 (no 0x7f/0xff NaN)
					va := byte(rng.IntN(256))
					if va&0x7f == 0x7f {
						va ^= 1
					}
					vb := byte(rng.IntN(256))
					if vb&0x7f == 0x7f {
						vb ^= 1
					}
					a[k], b[k] = va, vb
				case 2: // all zero products (tests verbatim C preservation & -0 canonicalization)
					if rng.IntN(2) == 0 {
						a[k] = byte(rng.IntN(2) << 7) // +0 or -0
						b[k] = byte(rng.IntN(254))    // non-NaN
						if b[k]&0x7f == 0x7f {
							b[k] ^= 1
						}
					} else {
						a[k] = byte(rng.IntN(254))
						if a[k]&0x7f == 0x7f {
							a[k] ^= 1
						}
						b[k] = byte(rng.IntN(2) << 7)
					}
				case 3:
					a[k] = specialE4M3[rng.IntN(len(specialE4M3))]
					b[k] = specialE4M3[rng.IntN(len(specialE4M3))]
				case 4: // sparse finite
					if rng.IntN(4) == 0 {
						a[k] = byte(rng.IntN(256)) & 0xfe
						b[k] = byte(rng.IntN(256)) & 0xfe
					}
				}
			}
			var sa, sb byte
			if i%3 == 0 {
				sa = specialScale[rng.IntN(len(specialScale))]
				sb = specialScale[rng.IntN(len(specialScale))]
			} else {
				sa = byte(rng.IntN(255)) // finite UE8M0
				sb = byte(rng.IntN(255))
			}
			c := randC()
			aNeg := (i & 1) != 0
			bNeg := (i & 2) != 0
			reqs = append(reqs, makeMXF8Req(&a, &b, sa, sb, c, aNeg, bNeg))
			wants = append(wants, goRefMXF8(&a, &b, sa, sb, c, aNeg, bNeg))
		}

		gots, err := w.evalBatch(reqs)
		if err != nil {
			t.Fatalf("randomized evalBatch: %v", err)
		}
		for i, got := range gots {
			if got != wants[i] {
				t.Fatalf("case %d (op=%d): C++ 0x%08x != Go 0x%08x", i, reqs[i].op, got, wants[i])
			}
		}
		t.Logf("verified %d randomized stress cases (%d per format) bit-exact", len(reqs), perFormat)
	})

	t.Run("no_host_float_or_umma_h_dependency", func(t *testing.T) {
		raw, err := os.ReadFile("umma_arith.h")
		if err != nil {
			t.Fatalf("read umma_arith.h: %v", err)
		}
		// Strip C++ // and /* */ comments before scanning code tokens.
		src := string(raw)
		blockCommentRe := regexp.MustCompile(`(?s)/\*.*?\*/`)
		lineCommentRe := regexp.MustCompile(`//[^\n]*`)
		code := lineCommentRe.ReplaceAllString(blockCommentRe.ReplaceAllString(src, ""), "")

		forbidden := []struct {
			name string
			re   *regexp.Regexp
		}{
			{"float type", regexp.MustCompile(`\bfloat\b`)},
			{"double type", regexp.MustCompile(`\bdouble\b`)},
			{"cmath header", regexp.MustCompile(`<cmath>`)},
			{"math.h header", regexp.MustCompile(`<math\.h>`)},
			{"umma.h include", regexp.MustCompile(`"umma\.h"`)},
			{"cudahostemu.h include", regexp.MustCompile(`"cudahostemu\.h"`)},
		}
		for _, chk := range forbidden {
			if loc := chk.re.FindString(code); loc != "" {
				t.Errorf("umma_arith.h code contains forbidden %s (%q)", chk.name, loc)
			}
		}
		if !strings.Contains(code, "#include <cstdint>") {
			t.Errorf("umma_arith.h must include <cstdint>")
		}
	})
}

func unpackU16Pairs(raw []byte) ([16]uint16, [16]uint16) {
	var buf [64]byte
	copy(buf[:], raw)
	var a, b [16]uint16
	for i := 0; i < 16; i++ {
		a[i] = binary.LittleEndian.Uint16(buf[i*2 : i*2+2])
		b[i] = binary.LittleEndian.Uint16(buf[32+i*2 : 32+i*2+2])
	}
	return a, b
}

func packU16Pairs(a, b [16]uint16) []byte {
	buf := make([]byte, 64)
	for i := 0; i < 16; i++ {
		binary.LittleEndian.PutUint16(buf[i*2:i*2+2], a[i])
		binary.LittleEndian.PutUint16(buf[32+i*2:32+i*2+2], b[i])
	}
	return buf
}

func FuzzUMMABF16(f *testing.F) {
	// Seed edge cases: zeros, -0, 25/26-bit boundary, -133 floor, NaN, Inf, subnormals.
	f.Add(make([]byte, 64), uint32(0x80000000), uint8(0))
	f.Add(packU16Pairs([16]uint16{0x3f80, 0xbf80, 0x3300, 0x3280}, [16]uint16{0x3f80, 0x3f80, 0x3f80, 0x3f80}), uint32(0), uint8(0))
	f.Add(packU16Pairs([16]uint16{0x3f80, 0xbf80, 0x3300, 0x3280}, [16]uint16{0x3f80, 0x3f80, 0x3f80, 0x3f80}), uint32(0x33000000), uint8(1))
	f.Add(packU16Pairs([16]uint16{0x7f80, 0xff80}, [16]uint16{0x3f80, 0x3f80}), uint32(0), uint8(2))
	f.Add(packU16Pairs([16]uint16{0x7f80}, [16]uint16{0x8000}), uint32(0x7fc00001), uint8(3))
	f.Add(packU16Pairs([16]uint16{0x0001, 0x8001}, [16]uint16{0x0001, 0x3f80}), uint32(0x00000001), uint8(1))
	f.Add(packU16Pairs([16]uint16{0x7f7f, 0x7f7f}, [16]uint16{0x7f7f, 0x7f7f}), uint32(0xff7fffff), uint8(0))

	f.Fuzz(func(t *testing.T, raw []byte, c uint32, flags uint8) {
		w := getUMMAArithWorker(t)
		a, b := unpackU16Pairs(raw)
		aNeg := (flags & 1) != 0
		bNeg := (flags & 2) != 0

		req := makeU16Req(ummaArithOpBF16, &a, &b, c, aNeg, bNeg)
		got, err := w.evalOne(&req)
		if err != nil {
			t.Fatalf("evalOne: %v", err)
		}
		want := goRefBF16(&a, &b, c, aNeg, bNeg)
		if got != want {
			t.Fatalf("BF16 mismatch (aNeg=%v bNeg=%v c=0x%08x): C++ 0x%08x != Go 0x%08x\na=%x\nb=%x",
				aNeg, bNeg, c, got, want, a, b)
		}
	})
}

func FuzzUMMAF16(f *testing.F) {
	// Seed edge cases: zeros, -0, 25/26-bit boundary, subnormals, NaN, Inf.
	f.Add(make([]byte, 64), uint32(0x80000000), uint8(0))
	f.Add(packU16Pairs([16]uint16{0x3c00, 0xbc00, 0x0800, 0x0800}, [16]uint16{0x3c00, 0x3c00, 0x0c00, 0x0800}), uint32(0), uint8(0))
	f.Add(packU16Pairs([16]uint16{0x0001, 0x8001}, [16]uint16{0x0001, 0x3c00}), uint32(0x00000001), uint8(1))
	f.Add(packU16Pairs([16]uint16{0x7c00, 0xfc00}, [16]uint16{0x3c00, 0x3c00}), uint32(0x7f800000), uint8(2))
	f.Add(packU16Pairs([16]uint16{0x7e00}, [16]uint16{0x8000}), uint32(0xff800000), uint8(3))
	f.Add(packU16Pairs([16]uint16{0x7bff, 0x7bff}, [16]uint16{0x7bff, 0x7bff}), uint32(0x7f7fffff), uint8(0))

	f.Fuzz(func(t *testing.T, raw []byte, c uint32, flags uint8) {
		w := getUMMAArithWorker(t)
		a, b := unpackU16Pairs(raw)
		aNeg := (flags & 1) != 0
		bNeg := (flags & 2) != 0

		req := makeU16Req(ummaArithOpF16, &a, &b, c, aNeg, bNeg)
		got, err := w.evalOne(&req)
		if err != nil {
			t.Fatalf("evalOne: %v", err)
		}
		want := goRefF16(&a, &b, c, aNeg, bNeg)
		if got != want {
			t.Fatalf("F16 mismatch (aNeg=%v bNeg=%v c=0x%08x): C++ 0x%08x != Go 0x%08x\na=%x\nb=%x",
				aNeg, bNeg, c, got, want, a, b)
		}
	})
}

func FuzzUMMAMXF8(f *testing.F) {
	// Seed edge cases: extreme scales (0x00, 0x7f, 0xfe, 0xff), E4M3 NaN (0x7f/0xff),
	// all-zero products with subnormal/-0 C, no -133 clamp, overflow/underflow.
	f.Add(make([]byte, 64), uint8(0x7f), uint8(0x7f), uint32(0x80000000), uint8(0))
	f.Add(make([]byte, 64), uint8(0x00), uint8(0x00), uint32(0x80000001), uint8(1))
	f.Add(make([]byte, 64), uint8(0xff), uint8(0x7f), uint32(0x3f800000), uint8(2))
	allOne := bytes.Repeat([]byte{0x38}, 64)
	f.Add(allOne, uint8(0xfe), uint8(0xfe), uint32(0x00000001), uint8(0))
	f.Add(allOne, uint8(0x00), uint8(0x00), uint32(0x7f7fffff), uint8(3))
	below133 := make([]byte, 64)
	copy(below133[0:4], []byte{0x70, 0xf0, 0x18, 0x81})
	copy(below133[32:36], []byte{0x38, 0x38, 0x18, 0x01})
	f.Add(below133, uint8(0x00), uint8(0x71), uint32(0), uint8(0))
	withNaN := make([]byte, 64)
	withNaN[0] = 0x7f
	withNaN[32] = 0x38
	f.Add(withNaN, uint8(0x7f), uint8(0x7f), uint32(0), uint8(1))

	f.Fuzz(func(t *testing.T, raw []byte, scaleA, scaleB uint8, c uint32, flags uint8) {
		w := getUMMAArithWorker(t)
		var buf [64]byte
		copy(buf[:], raw)
		var a, b [32]byte
		copy(a[:], buf[0:32])
		copy(b[:], buf[32:64])
		aNeg := (flags & 1) != 0
		bNeg := (flags & 2) != 0

		req := makeMXF8Req(&a, &b, scaleA, scaleB, c, aNeg, bNeg)
		got, err := w.evalOne(&req)
		if err != nil {
			t.Fatalf("evalOne: %v", err)
		}
		want := goRefMXF8(&a, &b, scaleA, scaleB, c, aNeg, bNeg)
		if got != want {
			t.Fatalf("MXF8 mismatch (sa=0x%02x sb=0x%02x aNeg=%v bNeg=%v c=0x%08x): C++ 0x%08x != Go 0x%08x\na=%x\nb=%x",
				scaleA, scaleB, aNeg, bNeg, c, got, want, a, b)
		}
	})
}
