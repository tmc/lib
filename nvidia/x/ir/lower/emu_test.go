package lower

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	nvrtc "github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"math"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudahostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
)

func TestMain(m *testing.M) {
	code := m.Run()
	if emuCacheDir != "" {
		os.RemoveAll(emuCacheDir)
	}
	os.Exit(code)
}

var (
	emuOnce     sync.Once
	emuCacheDir string
	emuPCHArgs  []string // compiler flags that read the precompiled header, or nil
	emuPCHErr   error    // why there is no precompiled header
	emuCXX      string
	emuInitErr  error
	emuBinMu    sync.Map // map[string]*sync.Mutex
	emuParallel sync.Map // map[*testing.T]bool
)

func parallelTest(t *testing.T) {
	t.Helper()
	if _, loaded := emuParallel.LoadOrStore(t, true); !loaded {
		t.Parallel()
	}
}

func initEmuCache(ctx context.Context) {
	emuCXX, emuInitErr = cudahostemu.Compiler()
	if emuInitErr != nil {
		return
	}
	emuCacheDir, emuInitErr = os.MkdirTemp("", "hopper-emu-cache-*")
	if emuInitErr != nil {
		return
	}
	if emuInitErr = cudahostemu.WriteHeaders(emuCacheDir); emuInitErr != nil {
		return
	}
	hdrPath := filepath.Join(emuCacheDir, cudahostemu.Header)
	rawHdr, err := os.ReadFile(hdrPath)
	if err != nil {
		emuInitErr = err
		return
	}
	// Every program runs on cudahostemu's fiber engine, which the cached
	// header and its PCH select.
	patched := "#ifndef EG_CUDAHOSTEMU_H\n#define EG_CUDAHOSTEMU_H\n#define EG_EMU_FIBERS 1\n" + string(rawHdr) + "\n#endif\n"
	if err := os.WriteFile(hdrPath, []byte(patched), 0o644); err != nil {
		emuInitErr = err
		return
	}
	const anchorLine = "__attribute__((used)) __shared__ unsigned char eg_emu_shared_anchor;"
	if n := strings.Count(patched, anchorLine); n != 1 {
		emuInitErr = fmt.Errorf("cudahostemu header has %d shared-memory anchors, want 1", n)
		return
	}
	pchHdr := strings.Replace(patched, anchorLine, "// anchor in translation unit", 1)
	pchHdrPath := filepath.Join(emuCacheDir, "cudahostemu_pch.h")
	if err := os.WriteFile(pchHdrPath, []byte(pchHdr), 0o644); err != nil {
		emuInitErr = err
		return
	}
	// clang reads a precompiled header that -include-pch names; GCC reads
	// name.gch in place of a header that -include names. With any other
	// compiler, or if precompiling fails, programs include the header.
	var pchOut string
	var use []string
	family, _ := cudahostemu.CompilerFamily(emuCXX)
	switch family {
	case "clang":
		pchOut = pchHdrPath + ".pch"
		use = []string{"-include-pch", pchOut}
	case "gcc":
		pchOut = pchHdrPath + ".gch"
		use = []string{"-include", pchHdrPath}
	default:
		return
	}
	cmd := testdeadline.Command(ctx, emuCXX, "-c", "-std=c++20", "-O0", "-w", "-pthread", "-I", emuCacheDir, "-x", "c++-header", pchHdrPath, "-o", pchOut)
	out, err := cmd.CombinedOutput()
	if err != nil {
		emuPCHErr = fmt.Errorf("precompile %s: %w\n%s", pchHdrPath, testdeadline.Err(ctx, err), out)
		return
	}
	emuPCHArgs = use
}

// emuCompileArgs returns the flags that compile an emulated program, with
// the precompiled header if usePCH is set, ahead of its source and output.
func emuCompileArgs(usePCH bool, flags []string) []string {
	args := []string{"-std=c++20", "-O0", "-w", "-pthread", "-I", emuCacheDir}
	if usePCH {
		args = append(args, emuPCHArgs...)
	}
	return append(args, flags...)
}

func runProgram(t *testing.T, p cudahostemu.Program) (map[string][]byte, error) {
	t.Helper()
	if os.Getenv(emuNativeEnv) == "1" {
		return runProgramNative(t, p)
	}
	res, err := runProgramOnce(t, p)
	recordEmu(t, res, err)
	return res, err
}

// emuRecord holds the state of $EG_EMU_RECORD (see recordEmu).
var emuRecord struct {
	mu    sync.Mutex
	calls map[string]int
}

// recordEmu appends one line for an emulated run to the file
// $EG_EMU_RECORD names, if it is set: the test, the run's index within
// it, each buffer's SHA-256 in name order, and whether the run failed.
// Comparing two such files shows whether two emulators computed the same
// bits for every kernel of a suite.
func recordEmu(t *testing.T, res map[string][]byte, err error) {
	path := os.Getenv("EG_EMU_RECORD")
	if path == "" {
		return
	}
	emuRecord.mu.Lock()
	defer emuRecord.mu.Unlock()
	if emuRecord.calls == nil {
		emuRecord.calls = make(map[string]int)
	}
	n := emuRecord.calls[t.Name()]
	emuRecord.calls[t.Name()] = n + 1
	var b strings.Builder
	fmt.Fprintf(&b, "%s %d", t.Name(), n)
	names := make([]string, 0, len(res))
	for name := range res {
		names = append(names, name)
	}
	slices.Sort(names)
	for _, name := range names {
		fmt.Fprintf(&b, " %s=%x", name, sha256.Sum256(res[name]))
	}
	failed := 0
	if err != nil {
		failed = 1
	}
	fmt.Fprintf(&b, " err=%d\n", failed)
	f, ferr := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if ferr != nil {
		t.Errorf("EG_EMU_RECORD: %v", ferr)
		return
	}
	defer f.Close()
	if _, ferr := f.WriteString(b.String()); ferr != nil {
		t.Errorf("EG_EMU_RECORD: %v", ferr)
	}
}

// fastEmuSource has cudalower's warp reductions call cudahostemu's, which
// on the fiber engine reduce a warp in one exchange where a butterfly of
// shuffles takes five. It rewrites the source a test runs, not Prelude or
// the generated kernels, whose text the kernel census digests. Each
// rewrite applies when the source has the definition its marker names,
// and must then replace one target per marker; one that does not is an
// error naming it.
func fastEmuSource(src string) (string, error) {
	const oldWarp = `EG_DEV float eg_warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

EG_DEV float eg_warp_max(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}`
	const newWarp = `EG_DEV float eg_warp_sum(float v) {
    return eg_emu_warp_butterfly(v, [](float a, float b) { return a + b; });
}

EG_DEV float eg_warp_max(float v) {
    return eg_emu_warp_butterfly(v, [](float a, float b) { return fmaxf(a, b); });
}`
	const oldSkinnyLoop = `#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = eg_warp_sum(acc[r][m]);`
	const newSkinnyLoop = `    eg_emu_warp_sum_many(&acc[0][0], R * M);`
	for _, e := range []struct {
		name, marker, old, new string
	}{
		{"warp reductions", "EG_DEV float eg_warp_sum(float v) {\n", oldWarp, newWarp},
		{"skinny reduction loop", "acc[r][m] = eg_warp_sum(acc[r][m]);", oldSkinnyLoop, newSkinnyLoop},
	} {
		want := strings.Count(src, e.marker)
		if want == 0 {
			continue
		}
		if got := strings.Count(src, e.old); got != want {
			return "", fmt.Errorf("fastEmuSource rewrite %s: target matched %d times, want %d (one per %q)", e.name, got, want, e.marker)
		}
		src = strings.ReplaceAll(src, e.old, e.new)
	}
	return src, nil
}

func runProgramOnce(t *testing.T, p cudahostemu.Program) (map[string][]byte, error) {
	t.Helper()
	if !strings.Contains(t.Name(), "/") {
		parallelTest(t)
	}
	ctx := testdeadline.Context(t)
	emuOnce.Do(func() { initEmuCache(ctx) })
	if emuInitErr != nil {
		return nil, emuInitErr
	}

	// The schedule's flags select the block order, concurrency and clock
	// of the fiber engine as they do of cudahostemu.Run's.
	compileFlags := p.Schedule.Flags()
	syncMbar := false
	syncWGMMA := false
	for _, f := range p.Flags {
		switch f {
		case "-DEG_EMU_SYNC_MBAR", "-DEG_EMU_SYNC_MBAR=1":
			syncMbar = true
		case "-DEG_EMU_SYNC_WGMMA", "-DEG_EMU_SYNC_WGMMA=1":
			syncWGMMA = true
		default:
			compileFlags = append(compileFlags, f)
		}
	}

	usePCH := emuPCHArgs != nil && len(compileFlags) == 0
	var mainCC strings.Builder
	if usePCH {
		mainCC.WriteString("__attribute__((used)) __shared__ unsigned char eg_emu_shared_anchor;\n")
		if p.Mock {
			fmt.Fprintf(&mainCC, "#include %q\n", cudahostemu.SGLangMock)
		}
	} else {
		fmt.Fprintf(&mainCC, "#include %q\n", cudahostemu.Header)
		if p.Mock {
			fmt.Fprintf(&mainCC, "#include %q\n", cudahostemu.SGLangMock)
		}
	}
	mainCC.WriteString("#line 1 \"source\"\n")
	src, err := fastEmuSource(p.Source)
	if err != nil {
		return nil, err
	}
	mainCC.WriteString(src)
	mainCC.WriteString("\n#line 1 \"main\"\nint main() {\n")
	for _, b := range p.Buffers {
		fmt.Fprintf(&mainCC, "    auto cudahostemu_b_%s = eg_emu_read(%q);\n", b.Name, b.Name+".bin")
		fmt.Fprintf(&mainCC, "    auto* %s = reinterpret_cast<%s*>(cudahostemu_b_%s.data());\n", b.Name, b.CType, b.Name)
	}
	fmt.Fprintf(&mainCC, "    %s;\n", p.Launch)
	if p.CheckStatus {
		mainCC.WriteString(cudahostemu.StatusCheck)
	}
	for _, b := range p.Buffers {
		fmt.Fprintf(&mainCC, "    eg_emu_write(%q, %s, cudahostemu_b_%s.size() - 16);\n", b.Name+".out", b.Name, b.Name)
	}
	mainCC.WriteString("    return 0;\n}\n")
	ccText := mainCC.String()

	h := sha256.New()
	fmt.Fprintf(h, "pch=%v\nmock=%v\nflags=%q\n", usePCH, p.Mock, compileFlags)
	h.Write([]byte(ccText))
	key := hex.EncodeToString(h.Sum(nil)[:16])

	muAny, _ := emuBinMu.LoadOrStore(key, &sync.Mutex{})
	mu := muAny.(*sync.Mutex)
	mu.Lock()
	binPath := filepath.Join(emuCacheDir, "bin_"+key)
	if _, err := os.Stat(binPath); err != nil {
		ccPath := filepath.Join(emuCacheDir, "src_"+key+".cc")
		tmpBin := binPath + ".tmp"
		if err := os.WriteFile(ccPath, []byte(ccText), 0o644); err != nil {
			mu.Unlock()
			return nil, err
		}
		args := emuCompileArgs(usePCH, compileFlags)
		args = append(args, ccPath, "-o", tmpBin)
		if out, err := testdeadline.Command(ctx, emuCXX, args...).CombinedOutput(); err != nil {
			mu.Unlock()
			return nil, fmt.Errorf("compile emulated kernel (%s): %w\n%s", emuCXX, testdeadline.Err(ctx, err), out)
		}
		if err := os.Rename(tmpBin, binPath); err != nil {
			mu.Unlock()
			return nil, err
		}
	}
	mu.Unlock()

	runDir := t.TempDir()
	for _, b := range p.Buffers {
		if err := os.WriteFile(filepath.Join(runDir, b.Name+".bin"), b.Data, 0o644); err != nil {
			return nil, err
		}
	}
	var env []string
	if syncMbar || syncWGMMA {
		env = os.Environ()
		if syncMbar {
			env = append(env, "EG_EMU_SYNC_MBAR=1")
		}
		if syncWGMMA {
			env = append(env, "EG_EMU_SYNC_WGMMA=1")
		}
	}
	timeout, err := emuRunTimeout()
	if err != nil {
		return nil, err
	}
	if out, err := runEmuBinary(t.Context(), binPath, runDir, env, timeout); err != nil {
		return nil, fmt.Errorf("run emulated kernel: %w\n%s", err, out)
	}
	res := make(map[string][]byte, len(p.Buffers))
	for _, b := range p.Buffers {
		out, err := os.ReadFile(filepath.Join(runDir, b.Name+".out"))
		if err != nil {
			return nil, err
		}
		res[b.Name] = out
	}
	if vdata, err := os.ReadFile(filepath.Join(runDir, "pdl_violations.tsv")); err == nil && len(strings.TrimSpace(string(vdata))) > 0 {
		return res, fmt.Errorf("cudahostemu: PDL ordering violation: %s", strings.TrimSpace(string(vdata)))
	}
	return res, nil
}

// emuRunTimeout returns how long one run of an emulated kernel may take:
// 5 minutes, or $EG_EMU_TIMEOUT as a Go duration. A livelocked kernel, such
// as a mutant whose wait never ends, then fails its test instead of
// hanging the package until go test's own timeout.
func emuRunTimeout() (time.Duration, error) {
	s := os.Getenv("EG_EMU_TIMEOUT")
	if s == "" {
		return 5 * time.Minute, nil
	}
	d, err := time.ParseDuration(s)
	if err != nil || d <= 0 {
		return 0, fmt.Errorf("EG_EMU_TIMEOUT=%q is not a positive duration", s)
	}
	return d, nil
}

// runEmuBinary runs bin in dir with env (nil for the test's environment)
// and returns its combined output. It kills bin after timeout.
//
// The output goes to a file in dir, not a pipe, so that the run ends when
// bin does. With a pipe, Wait also waits for a goroutine to copy the
// output, which ends only once every holder of the pipe has closed it, and
// a WaitDelay that bounds that wait turns a run that exited 0 into
// [exec.ErrWaitDelay] whenever the copy ends later than the delay, as it
// does while a child of bin holds the pipe. Loaded gate runs have failed
// that way with no such child; why the copy ended late there is not known.
func runEmuBinary(ctx context.Context, bin, dir string, env []string, timeout time.Duration) ([]byte, error) {
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	f, err := os.CreateTemp(dir, "output-*.txt")
	if err != nil {
		return nil, err
	}
	defer f.Close()
	cmd := exec.CommandContext(ctx, bin)
	cmd.Dir, cmd.Env = dir, env
	cmd.Stdout, cmd.Stderr = f, f
	err = cmd.Run()
	out, readErr := os.ReadFile(f.Name())
	if err == nil {
		err = readErr
	}
	if err != nil && errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return out, fmt.Errorf("killed after %v (set EG_EMU_TIMEOUT to change): %w", timeout, err)
	}
	return out, err
}

// TestRunEmuBinaryTimeout runs a stub that hangs, through a shell that
// keeps its output open in a child, and requires runEmuBinary to kill it
// and return promptly.
func TestRunEmuBinaryTimeout(t *testing.T) {
	dir := t.TempDir()
	stub := filepath.Join(dir, "hang")
	if err := os.WriteFile(stub, []byte("#!/bin/sh\nsleep 20\necho finished\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	out, err := runEmuBinary(t.Context(), stub, dir, nil, 200*time.Millisecond)
	if err == nil || !strings.Contains(err.Error(), "killed after 200ms") {
		t.Errorf("runEmuBinary = %v, %q; want killed after 200ms", err, out)
	}
	if d := time.Since(start); d > 5*time.Second {
		t.Errorf("runEmuBinary returned after %v, want under 5s", d)
	}
	// The control: with time to finish, the stub succeeds.
	if testing.Short() {
		return
	}
	quick := filepath.Join(dir, "quick")
	if err := os.WriteFile(quick, []byte("#!/bin/sh\necho finished\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if out, err := runEmuBinary(t.Context(), quick, dir, nil, time.Minute); err != nil || string(out) != "finished\n" {
		t.Errorf("quick stub: %v, %q", err, out)
	}
}

// TestRunEmuBinaryOutputHeldOpen runs a stub that exits 0 while a child of
// it still holds its output open, and requires runEmuBinary to report the
// run as the success it was. Through a pipe with a WaitDelay the run fails
// with [exec.ErrWaitDelay], the error that loaded gate runs have reported
// for kernels that exited 0.
func TestRunEmuBinaryOutputHeldOpen(t *testing.T) {
	dir := t.TempDir()
	stub := filepath.Join(dir, "held")
	if err := os.WriteFile(stub, []byte("#!/bin/sh\nsleep 3 &\necho finished\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	out, err := runEmuBinary(t.Context(), stub, dir, nil, time.Minute)
	if err != nil || string(out) != "finished\n" {
		t.Errorf("runEmuBinary = %v, %q; want nil, %q", err, out, "finished\n")
	}
}

func TestEmuRunTimeout(t *testing.T) {
	for _, tt := range []struct {
		env  string
		want time.Duration
		ok   bool
	}{
		{"", 5 * time.Minute, true},
		{"90s", 90 * time.Second, true},
		{"0s", 0, false},
		{"soon", 0, false},
	} {
		t.Setenv("EG_EMU_TIMEOUT", tt.env)
		got, err := emuRunTimeout()
		if got != tt.want || (err == nil) != tt.ok {
			t.Errorf("EG_EMU_TIMEOUT=%q: %v, %v; want %v, ok %v", tt.env, got, err, tt.want, tt.ok)
		}
	}
}

// An emuBuf is one kernel buffer for runEmu. Every buffer is read back after
// the launch; out-only buffers start zeroed with len(data) bytes.
type emuBuf struct {
	name  string
	ctype string
	data  []byte
}

// runEmu compiles Prelude+src as host C++ against cudahostemu.Header, runs
// launch (a C++ statement that may name the buffers), and returns every
// buffer's final contents.
func runEmu(t *testing.T, src, launch string, bufs ...emuBuf) map[string][]byte {
	t.Helper()
	return runEmuWithFlags(t, nil, src, launch, bufs...)
}

func runEmuWithFlags(t *testing.T, flags []string, src, launch string, bufs ...emuBuf) map[string][]byte {
	t.Helper()
	res, err := runEmuErrWithFlags(t, flags, src, launch, bufs...)
	if err != nil {
		t.Fatalf("emulated kernel: %v\n--- source ---\n%s", err, numbered(Prelude+src))
	}
	return res
}

// runEmuErr is runEmu returning the compile or run error, for tests that
// expect the emulation to fail.
func runEmuErr(t *testing.T, src, launch string, bufs ...emuBuf) (map[string][]byte, error) {
	t.Helper()
	return runEmuErrWithFlags(t, nil, src, launch, bufs...)
}

func runEmuErrWithFlags(t *testing.T, flags []string, src, launch string, bufs ...emuBuf) (map[string][]byte, error) {
	t.Helper()
	cbufs := make([]cudahostemu.Buffer, len(bufs))
	for i, b := range bufs {
		cbufs[i] = cudahostemu.Buffer{Name: b.name, CType: b.ctype, Data: b.data}
	}
	if len(flags) == 0 {
		flags = strings.Fields(os.Getenv("EG_EMU_FLAGS"))
	}
	res, err := runProgram(t, cudahostemu.Program{
		Source:  Prelude + src,
		Launch:  launch,
		Buffers: cbufs,
		Flags:   flags,
		// The launchers return void: an error the runtime recorded is
		// otherwise dropped, and the run is judged by its output alone.
		CheckStatus: true,
	})
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip("no host C++ compiler; emulated kernel not run")
	}
	return res, err
}

func numbered(s string) string {
	var b strings.Builder
	for i, line := range strings.Split(s, "\n") {
		fmt.Fprintf(&b, "%4d %s\n", i+1, line)
	}
	return b.String()
}

func f32Bytes(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, f := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(f))
	}
	return b
}

func bytesF32(b []byte) []float32 {
	v := make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return v
}

func u16Bytes(v []uint16) []byte {
	b := make([]byte, 2*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint16(b[2*i:], x)
	}
	return b
}

func bytesU16(b []byte) []uint16 {
	v := make([]uint16, len(b)/2)
	for i := range v {
		v[i] = binary.LittleEndian.Uint16(b[2*i:])
	}
	return v
}

func i32Bytes(v []int32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], uint32(x))
	}
	return b
}

func i64Bytes(v []int64) []byte {
	b := make([]byte, 8*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint64(b[8*i:], uint64(x))
	}
	return b
}

// TestPreludeConversions checks the device conversions against the Go codecs
// for every E4M3 and E2M1 code and a spread of BF16 inputs.
func TestPreludeConversions(t *testing.T) {
	const kernel = (`
` + nvrtc.KernelAttr + ` void conv(const float* in, uint16_t* bf, uint8_t* e4, float* e4dec, uint16_t* e2, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        bf[i] = eg_f32_to_bf16(in[i]);
        uint16_t pair = eg_f32x2_to_e4m3x2(in[i], -in[i]);
        e4[2 * i] = pair & 0xff;
        e4[2 * i + 1] = pair >> 8;
    }
    if (i < 256) e4dec[i] = eg_e4m3_to_f32(i);
    if (i < 64) {
        // codes 4i .. 4i+3 (mod 16) in one 16-bit word
        uint32_t q = 0;
        for (int k = 0; k < 4; ++k) q |= ((4 * i + k) & 15u) << (4 * k);
        uint32_t out[2];
        eg_e2m1x4_to_bf16x4(q, out);
        e2[4 * i] = out[0] & 0xffff; e2[4 * i + 1] = out[0] >> 16;
        e2[4 * i + 2] = out[1] & 0xffff; e2[4 * i + 3] = out[1] >> 16;
    }
}
`)
	var in []float32
	for b := 0; b < 0x7f; b++ {
		v := cuda.E4M3frombits(uint8(b))
		in = append(in, v, math.Nextafter32(v, 1000), v*1.0625)
	}
	in = append(in, 1e6, 1+1.0/256, 1+3.0/256, -0.3333, 3e-39)
	n := len(in)
	res := runEmu(t, kernel, fmt.Sprintf("eg_emu_launch(dim3((%d+127)/128), dim3(128), 0, conv, in, bf, e4, e4dec, e2, %d)", n, n),
		emuBuf{"in", "float", f32Bytes(in)},
		emuBuf{"bf", "uint16_t", poison(2 * n)},
		emuBuf{"e4", "uint8_t", poison(2 * n)},
		emuBuf{"e4dec", "float", poison(4 * 256)},
		emuBuf{"e2", "uint16_t", poison(2 * 256)},
	)
	bf := bytesU16(res["bf"])
	for i, f := range in {
		if want := cuda.BF16bits(f); bf[i] != want {
			t.Errorf("bf16(%g) = %#x, want %#x", f, bf[i], want)
		}
		if got, want := res["e4"][2*i], cuda.E4M3bits(f); got != want {
			t.Errorf("e4m3(%g) = %#x, want %#x", f, got, want)
		}
		if got, want := res["e4"][2*i+1], cuda.E4M3bits(-f); got != want {
			t.Errorf("e4m3(%g) = %#x, want %#x", -f, got, want)
		}
	}
	for i, got := range bytesF32(res["e4dec"]) {
		want := cuda.E4M3frombits(uint8(i))
		if got != want && !(math.IsNaN(float64(got)) && math.IsNaN(float64(want))) {
			t.Errorf("decode e4m3 %#x = %g, want %g", i, got, want)
		}
	}
	for i, got := range bytesU16(res["e2"]) {
		if want := FromE2M1(uint8(i % 16)); cuda.BF16frombits(got) != want {
			t.Errorf("decode e2m1 %d = %g, want %g", i%16, cuda.BF16frombits(got), want)
		}
	}
}

// TestPreludeMMA multiplies one 16x16 by 16x8 BF16 tile through ldmatrix and
// mma.sync and compares with a direct product.
func TestPreludeMMA(t *testing.T) {
	const kernel = (`
` + nvrtc.KernelAttr + ` void mma(const uint16_t* a, const uint16_t* bt, float* d) {
    alignas(16) __shared__ uint16_t sa[16 * 16];
    alignas(16) __shared__ uint16_t sb[8 * 16];
    int lane = threadIdx.x;
    for (int i = lane; i < 256; i += 32) sa[i] = a[i];
    for (int i = lane; i < 128; i += 32) sb[i] = bt[i];
    __syncthreads();
    uint32_t fa[4], fb[4];
    // A row-major 16x16: matrices (rows 0-7, k 0-7), (rows 8-15, k 0-7), (rows 0-7, k 8-15), (rows 8-15, k 8-15).
    eg_ldmatrix_x4(fa, &sa[(lane % 16) * 16 + (lane / 16) * 8]);
    // B stored as [n][k] (k contiguous): matrices (n 0-7, k 0-7), (n 0-7, k 8-15).
    eg_ldmatrix_x4(fb, &sb[(lane % 8) * 16 + ((lane / 8) % 2) * 8]);
    float c[4] = {0, 0, 0, 0}, out[4];
    eg_mma_bf16(out, fa, fb, c);
    int g = lane / 4, t = lane % 4;
    d[g * 8 + 2 * t] = out[0];
    d[g * 8 + 2 * t + 1] = out[1];
    d[(g + 8) * 8 + 2 * t] = out[2];
    d[(g + 8) * 8 + 2 * t + 1] = out[3];
}
`)
	a := make([]uint16, 256)
	bt := make([]uint16, 128)
	for i := range a {
		a[i] = cuda.BF16bits(float32(i%7) - 3)
	}
	for i := range bt {
		bt[i] = cuda.BF16bits(float32(i%5)*0.5 - 1)
	}
	res := runEmu(t, kernel, "eg_emu_launch(dim3(1), dim3(32), 0, mma, a, bt, d)",
		emuBuf{"a", "uint16_t", u16Bytes(a)},
		emuBuf{"bt", "uint16_t", u16Bytes(bt)},
		emuBuf{"d", "float", poison(4 * 128)},
	)
	d := bytesF32(res["d"])
	for m := 0; m < 16; m++ {
		for n := 0; n < 8; n++ {
			var want float32
			for k := 0; k < 16; k++ {
				want += cuda.BF16frombits(a[m*16+k]) * cuda.BF16frombits(bt[n*16+k])
			}
			if d[m*8+n] != want {
				t.Fatalf("d[%d][%d] = %g, want %g", m, n, d[m*8+n], want)
			}
		}
	}
}

// TestPreludeMMAE4M3 multiplies one 16x32 by 32x8 E4M3 tile through
// ldmatrix (on the b16 view of the bytes) and eg_mma_e4m3, as
// PagedAttention's QKFP8 path addresses them.
func TestPreludeMMAE4M3(t *testing.T) {
	const kernel = (`
` + nvrtc.KernelAttr + ` void mma8(const uint8_t* a, const uint8_t* bt, float* d) {
    alignas(16) __shared__ uint16_t sa[16 * 16];
    alignas(16) __shared__ uint16_t sb[8 * 16];
    int lane = threadIdx.x;
    for (int i = lane; i < 256; i += 32) sa[i] = a[2 * i] | (uint16_t)(a[2 * i + 1] << 8);
    for (int i = lane; i < 128; i += 32) sb[i] = bt[2 * i] | (uint16_t)(bt[2 * i + 1] << 8);
    __syncthreads();
    uint32_t fa[4], fb[4];
    eg_ldmatrix_x4(fa, &sa[(lane % 16) * 16 + (lane / 16) * 8]);
    // B stored as [n][k] bytes: matrices (n 0-7, k 0-15), (n 0-7, k 16-31).
    eg_ldmatrix_x4(fb, &sb[(lane % 8) * 16 + ((lane / 8) % 2) * 8]);
    float c[4] = {0, 0, 0, 0}, out[4];
    eg_mma_e4m3(out, fa, fb, c);
    int g = lane / 4, t = lane % 4;
    d[g * 8 + 2 * t] = out[0];
    d[g * 8 + 2 * t + 1] = out[1];
    d[(g + 8) * 8 + 2 * t] = out[2];
    d[(g + 8) * 8 + 2 * t + 1] = out[3];
}
`)
	a := make([]uint8, 16*32)
	bt := make([]uint8, 8*32)
	for i := range a {
		a[i] = cuda.E4M3bits(float32(i%7) - 3.5)
	}
	for i := range bt {
		bt[i] = cuda.E4M3bits(float32(i%11)*0.25 - 1)
	}
	res := runEmu(t, kernel, "eg_emu_launch(dim3(1), dim3(32), 0, mma8, a, bt, d)",
		emuBuf{"a", "uint8_t", a},
		emuBuf{"bt", "uint8_t", bt},
		emuBuf{"d", "float", poison(4 * 128)},
	)
	d := bytesF32(res["d"])
	for m := 0; m < 16; m++ {
		for n := 0; n < 8; n++ {
			var want float64
			for k := 0; k < 32; k++ {
				want += float64(cuda.E4M3frombits(a[m*32+k])) * float64(cuda.E4M3frombits(bt[n*32+k]))
			}
			if float64(d[m*8+n]) != want {
				t.Fatalf("d[%d][%d] = %g, want %g", m, n, d[m*8+n], want)
			}
		}
	}
}

// poison returns n bytes of 0xff (NaN in every float format the kernels
// use), standing in for a fresh device allocation a kernel must overwrite.
func poison(n int) []byte { return bytes.Repeat([]byte{0xff}, n) }

// TestPreludeF16 widens every E4M3 pair to F16 and rounds FP32 values,
// halfway cases and subnormals included, to F16.
func TestPreludeF16(t *testing.T) {
	const kernel = (`
` + nvrtc.KernelAttr + ` void f16(const float* x, uint32_t* wide, uint32_t* packed) {
    for (int i = threadIdx.x; i < 256; i += 32) wide[i] = eg_e4m3x2_to_f16x2(i | (255 - i) << 8);
    for (int i = threadIdx.x; i < 64; i += 32) packed[i] = eg_pack_f16x2(x[2 * i], x[2 * i + 1]);
}
`)
	x := []float32{0, 1, -1, 65504, 65519, 65520, 1e-8, 3e-5, 6.1e-5, -2.9802322e-08, 2.9802326e-08}
	for _, b := range []uint32{0x3f800000, 0x3f801000, 0x3f802000, 0x3f803000, 0x3f800fff, 0x38800000, 0x387fe000} {
		x = append(x, math.Float32frombits(b))
	}
	r := rand.New(rand.NewPCG(1, 1))
	for len(x) < 128 {
		x = append(x, float32(r.NormFloat64()*math.Pow(2, float64(r.IntN(40)-20))))
	}
	res := runEmu(t, kernel, "eg_emu_launch(dim3(1), dim3(32), 0, f16, x, wide, packed)",
		emuBuf{"x", "float", f32Bytes(x)},
		emuBuf{"wide", "uint32_t", poison(4 * 256)},
		emuBuf{"packed", "uint32_t", poison(4 * 64)})
	wide, packed := i32s(res["wide"]), i32s(res["packed"])
	for i := range 256 {
		lo, hi := cuda.E4M3frombits(uint8(i)), cuda.E4M3frombits(uint8(255-i))
		want := uint32(cuda.F16bits(lo)) | uint32(cuda.F16bits(hi))<<16
		if i == 0x7f || i == 0xff || 255-i == 0x7f || 255-i == 0xff {
			continue // NaN payloads are not specified
		}
		if uint32(wide[i]) != want {
			t.Fatalf("e4m3x2 %#04x -> %#08x, want %#08x", i|(255-i)<<8, uint32(wide[i]), want)
		}
	}
	for i := range 64 {
		want := uint32(cuda.F16bits(x[2*i])) | uint32(cuda.F16bits(x[2*i+1]))<<16
		if uint32(packed[i]) != want {
			t.Fatalf("pack_f16x2(%g, %g) = %#08x, want %#08x", x[2*i], x[2*i+1], uint32(packed[i]), want)
		}
	}
}

// TestPreludeMMAF16 multiplies one 16x16 by 16x8 F16 tile with eg_mma_f16.
func TestPreludeMMAF16(t *testing.T) {
	const kernel = (`
` + nvrtc.KernelAttr + ` void mma16(const float* a, const float* bt, float* d) {
    const int lane = threadIdx.x, g = lane / 4, c = lane % 4;
    auto A = [&](int r, int k) { return a[r * 16 + k]; };
    auto B = [&](int k, int n) { return bt[n * 16 + k]; };
    const uint32_t fa[4] = {eg_pack_f16x2(A(g, 2 * c), A(g, 2 * c + 1)), eg_pack_f16x2(A(g + 8, 2 * c), A(g + 8, 2 * c + 1)),
                            eg_pack_f16x2(A(g, 2 * c + 8), A(g, 2 * c + 9)), eg_pack_f16x2(A(g + 8, 2 * c + 8), A(g + 8, 2 * c + 9))};
    const uint32_t fb[2] = {eg_pack_f16x2(B(2 * c, g), B(2 * c + 1, g)), eg_pack_f16x2(B(2 * c + 8, g), B(2 * c + 9, g))};
    float z[4] = {0, 0, 0, 0}, out[4];
    eg_mma_f16(out, fa, fb, z);
    d[g * 8 + 2 * c] = out[0];
    d[g * 8 + 2 * c + 1] = out[1];
    d[(g + 8) * 8 + 2 * c] = out[2];
    d[(g + 8) * 8 + 2 * c + 1] = out[3];
}
`)
	a := make([]float32, 16*16)
	bt := make([]float32, 8*16)
	for i := range a {
		a[i] = float32(i%9)*0.375 - 1.5
	}
	for i := range bt {
		bt[i] = float32(i%13)*0.0625 - 0.25
	}
	res := runEmu(t, kernel, "eg_emu_launch(dim3(1), dim3(32), 0, mma16, a, bt, d)",
		emuBuf{"a", "float", f32Bytes(a)},
		emuBuf{"bt", "float", f32Bytes(bt)},
		emuBuf{"d", "float", poison(4 * 128)})
	d := bytesF32(res["d"])
	for m := range 16 {
		for n := range 8 {
			var want float64
			for k := range 16 {
				want += float64(a[m*16+k]) * float64(bt[n*16+k])
			}
			if float64(d[m*8+n]) != want {
				t.Fatalf("d[%d][%d] = %g, want %g", m, n, d[m*8+n], want)
			}
		}
	}
}

// TestF16Bits pins f16Bits, the oracle of TestPreludeF16, to known encodings.
func TestF16Bits(t *testing.T) {
	tests := []struct {
		in   uint32 // float32 bits
		want uint16
	}{
		{0x3f800000, 0x3c00}, // 1
		{0x3f801000, 0x3c00}, // 1 + 2^-11, halfway, to even
		{0x3f803000, 0x3c02}, // 1 + 3·2^-11, halfway, to even
		{0x477fe000, 0x7bff}, // 65504
		{0x477ff000, 0x7c00}, // 65520 rounds to infinity
		{0x33800000, 0x0001}, // 2^-24
		{0x33000000, 0x0000}, // 2^-25, halfway, to even
		{0x38800000, 0x0400}, // 2^-14
		{0xc0000000, 0xc000}, // -2
	}
	for _, tt := range tests {
		if got := cuda.F16bits(math.Float32frombits(tt.in)); got != tt.want {
			t.Errorf("cuda.F16bits(%#x) = %#04x, want %#04x", tt.in, got, tt.want)
		}
	}
}

// TestEmuPoisonsSharedMemory checks that each block starts with static and
// dynamic shared memory holding 0xff bytes, whatever an earlier block wrote.
func TestEmuPoisonsSharedMemory(t *testing.T) {
	const kernel = (`
` + nvrtc.KernelAttr + ` void stale(uint32_t* out) {
    __shared__ uint32_t s[4];
    EG_DYNAMIC_SMEM(uint32_t, d);
    if (threadIdx.x == 0) {
        out[blockIdx.x * 2] = s[blockIdx.x];
        out[blockIdx.x * 2 + 1] = d[blockIdx.x];
        s[blockIdx.x + 1] = 7;
        d[blockIdx.x + 1] = 7;
    }
}
`)
	res := runEmu(t, kernel, "eg_emu_launch(dim3(3), dim3(32), 64, stale, out)",
		emuBuf{"out", "uint32_t", poison(4 * 6)})
	for i, v := range i32s(res["out"]) {
		if uint32(v) != 0xffffffff {
			t.Errorf("out[%d] = %#x, want 0xffffffff", i, uint32(v))
		}
	}
}

// TestEmuPCH checks that the emulator cache precompiles cudahostemu's
// header in the form its compiler reads, clang's or GCC's, and that a
// program compiles with it. It only compiles, so that a host where emulated
// programs do not run still checks the flags.
func TestEmuPCH(t *testing.T) {
	ctx := testdeadline.Context(t)
	emuOnce.Do(func() { initEmuCache(ctx) })
	if emuInitErr != nil {
		t.Fatal(emuInitErr)
	}
	family, err := cudahostemu.CompilerFamily(emuCXX)
	if err != nil {
		t.Fatal(err)
	}
	if family == "" {
		t.Skipf("%s is neither clang nor GCC; programs include the header", emuCXX)
	}
	if emuPCHArgs == nil {
		t.Fatalf("%s (%s) precompiled no header: %v", emuCXX, family, emuPCHErr)
	}
	src := filepath.Join(t.TempDir(), "pch.cc")
	const text = "__attribute__((used)) __shared__ unsigned char eg_emu_shared_anchor;\n" +
		(nvrtc.KernelAttr + " void k(uint32_t* out) { out[threadIdx.x] = threadIdx.x + 1; }\n") +
		"int main() { eg_emu_launch(dim3(1), dim3(4), 0, k, (uint32_t*)nullptr); }\n"
	if err := os.WriteFile(src, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	args := append(emuCompileArgs(true, nil), "-fsyntax-only", src)
	if out, err := testdeadline.Command(ctx, emuCXX, args...).CombinedOutput(); err != nil {
		t.Fatalf("%s %s: %v\n%s", emuCXX, strings.Join(args, " "), testdeadline.Err(ctx, err), out)
	}
}
