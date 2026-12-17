package lower

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// fp8NativeGitCommit is injected via -ldflags in device qualification runs.
var fp8NativeGitCommit = "uncommitted"

const fp8LowerNativeEnv = "TILEIR_FP8_DEVICE"

var errFP8LowerNativePending = fmt.Errorf("native qualification pending: %s=1 required: %w", fp8LowerNativeEnv, cuda.ErrHardwarePending)

func admitFP8LowerGate(getenv func(string) string) (lock.Owner, int, error) {
	v := getenv(fp8LowerNativeEnv)
	if v == "" {
		return lock.Owner{}, 0, errFP8LowerNativePending
	}
	if v != "1" {
		return lock.Owner{}, 0, fmt.Errorf("%s=%q, want 1", fp8LowerNativeEnv, v)
	}
	owner, err := lock.Inherited(getenv)
	if err != nil {
		return lock.Owner{}, 0, fmt.Errorf("native gate enabled without gpu-lock: %w", err)
	}
	ordinal := 0
	if raw := getenv("TILEIR_DEVICE"); raw != "" {
		n, err := strconv.Atoi(raw)
		if err != nil || n < 0 {
			return lock.Owner{}, 0, fmt.Errorf("invalid TILEIR_DEVICE=%q", raw)
		}
		ordinal = n
	}
	return owner, ordinal, nil
}

// TestFP8InterpreterNativeGateClosed verifies the closed-gate control and that
// spoofed GPU_LOCK_HELD=1 without a live lock owner is rejected.
func TestFP8InterpreterNativeGateClosed(t *testing.T) {
	if os.Getenv(fp8LowerNativeEnv) == "1" {
		t.Skip("closed-gate control skipped when gate is open")
	}
	_, _, err := admitFP8LowerGate(func(string) string { return "" })
	if !errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("closed gate returned %v, want ErrHardwarePending", err)
	}
	if _, _, err := admitFP8LowerGate(func(k string) string {
		if k == "GPU_LOCK_HELD" {
			return "1"
		}
		return ""
	}); !errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("closed gate with GPU_LOCK_HELD=1 returned %v, want ErrHardwarePending", err)
	}
	lockDir := t.TempDir()
	_, _, err = admitFP8LowerGate(func(k string) string {
		switch k {
		case fp8LowerNativeEnv:
			return "1"
		case "GPU_LOCK_HELD":
			return "1"
		case "GPU_LOCKDIR":
			return lockDir
		default:
			return ""
		}
	})
	if !errors.Is(err, lock.ErrNotInherited) {
		t.Fatalf("open gate with GPU_LOCK_HELD=1 returned %v, want ErrNotInherited", err)
	}
	if _, _, err := admitFP8LowerGate(func(k string) string {
		if k == fp8LowerNativeEnv {
			return "true"
		}
		return ""
	}); err == nil {
		t.Fatal("TILEIR_FP8_DEVICE=true succeeded, want error")
	}
}

type fp8RoundtripProbe struct {
	label string
	bits  uint32
}

func fp8E4M3RoundtripProbes() []fp8RoundtripProbe {
	return []fp8RoundtripProbe{
		{"pos_zero", 0x00000000},
		{"neg_zero", 0x80000000},
		{"min_subnormal", math.Float32bits(float32(math.Ldexp(1, -9)))},
		{"half_below_sub", math.Float32bits(float32(math.Ldexp(1, -10)))},
		{"above_half_sub", math.Float32bits(float32(math.Ldexp(1, -10) + math.Ldexp(1, -12)))},
		{"one", math.Float32bits(1.0)},
		{"neg_one", math.Float32bits(-1.0)},
		{"1.5", math.Float32bits(1.5)},
		{"240", math.Float32bits(240)},
		{"256", math.Float32bits(256)},
		{"320", math.Float32bits(320)},
		{"416", math.Float32bits(416)},
		{"448_max_finite", math.Float32bits(448)},
		{"neg_448_min_finite", math.Float32bits(-448)},
		{"448.01", math.Float32bits(448.01)},
		{"464_half_to_480", math.Float32bits(464)},
		{"464_minus_eps", math.Float32bits(463.99)},
		{"464_plus_eps", math.Float32bits(464.01)},
		{"480", math.Float32bits(480)},
		{"512", math.Float32bits(512)},
		{"1024", math.Float32bits(1024)},
		{"neg_464", math.Float32bits(-464)},
		{"neg_480", math.Float32bits(-480)},
		{"neg_512", math.Float32bits(-512)},
		{"max_f32", math.Float32bits(math.MaxFloat32)},
		{"neg_max_f32", math.Float32bits(-math.MaxFloat32)},
		{"pos_inf", 0x7f800000},
		{"neg_inf", 0xff800000},
		{"pos_qnan_canon", 0x7fc00000},
		{"neg_qnan_canon", 0xffc00000},
		{"pos_qnan_payload", 0x7fc00001},
		{"neg_qnan_payload", 0xffc00001},
		{"pos_snan_low", 0x7f800001},
		{"neg_snan_low", 0xff800001},
		{"pos_snan_mid", 0x7fa00000},
		{"neg_snan_mid", 0xffa00000},
	}
}

func fp8RoundtripLowerModule(negateBeforeConvert bool) *tileir.Module {
	const n int64 = 64
	shape := []int64{n}
	ptrF32 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))
	ptrF8 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float8E4M3))
	vPtrF32 := tileir.NewTile(shape, tileir.NewPointer(tileir.Float32))
	vPtrF8 := tileir.NewTile(shape, tileir.NewPointer(tileir.Float8E4M3))
	vi64 := tileir.NewTile(shape, tileir.Int64)
	vf32 := tileir.NewTile(shape, tileir.Float32)
	vf8 := tileir.NewTile(shape, tileir.Float8E4M3)
	const weak = "{memory_ordering_semantics = weak}"
	const nearest = "{rounding_mode = nearest_even}"

	fn := &tileir.Function{
		Name:  "fp8_roundtrip",
		Entry: true,
		Params: []*tileir.Param{
			{Name: "%in", TypeVal: ptrF32, Type: ptrF32.String()},
			{Name: "%out8", TypeVal: ptrF8, Type: ptrF8.String()},
			{Name: "%out32", TypeVal: ptrF32, Type: ptrF32.String()},
		},
	}
	op := func(code string, typ tileir.Type, res, ops []string, attrs string) {
		var ts string
		if typ != nil {
			ts = typ.String()
		}
		fn.Operations = append(fn.Operations, &tileir.Operation{
			OpCode:     "cuda_tile." + code,
			TypeVal:    typ,
			Type:       ts,
			Results:    res,
			Operands:   ops,
			Attributes: attrs,
		})
	}
	op("make_token", tileir.Token, []string{"%t0"}, nil, "")
	op("iota", vi64, []string{"%idx"}, nil, "")

	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(tileir.Float32)), []string{"%in1"}, []string{"%in"}, "")
	op("broadcast", vPtrF32, []string{"%inb"}, []string{"%in1"}, "")
	op("offset", vPtrF32, []string{"%inp"}, []string{"%inb", "%idx"}, "")

	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(tileir.Float8E4M3)), []string{"%o8_1"}, []string{"%out8"}, "")
	op("broadcast", vPtrF8, []string{"%o8_b"}, []string{"%o8_1"}, "")
	op("offset", vPtrF8, []string{"%o8_p"}, []string{"%o8_b", "%idx"}, "")

	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(tileir.Float32)), []string{"%o32_1"}, []string{"%out32"}, "")
	op("broadcast", vPtrF32, []string{"%o32_b"}, []string{"%o32_1"}, "")
	op("offset", vPtrF32, []string{"%o32_p"}, []string{"%o32_b", "%idx"}, "")

	op("load_ptr_tko", tileir.NewFunction(nil, []tileir.Type{vf32, tileir.Token}), []string{"%v", "%t1"}, []string{"%inp", "%t0"}, weak)
	src := "%v"
	if negateBeforeConvert {
		op("negf", vf32, []string{"%vneg"}, []string{"%v"}, "")
		src = "%vneg"
	}
	op("ftof", vf8, []string{"%f8"}, []string{src}, nearest)
	op("store_ptr_tko", tileir.Token, []string{"%t2"}, []string{"%o8_p", "%f8", "%t1"}, weak)
	op("ftof", vf32, []string{"%back"}, []string{"%f8"}, nearest)
	op("store_ptr_tko", tileir.Token, []string{"%t3"}, []string{"%o32_p", "%back", "%t2"}, weak)
	op("return", nil, nil, nil, "")
	return &tileir.Module{Name: "fp8_roundtrip_mod", Producer: "lib/nvidia/x/tileir", Functions: []*tileir.Function{fn}}
}

func fp8Decode256LowerModule() *tileir.Module {
	const n int64 = 256
	shape := []int64{n}
	ptrF8 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float8E4M3))
	ptrF32 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))
	vPtrF8 := tileir.NewTile(shape, tileir.NewPointer(tileir.Float8E4M3))
	vPtrF32 := tileir.NewTile(shape, tileir.NewPointer(tileir.Float32))
	vi64 := tileir.NewTile(shape, tileir.Int64)
	vf8 := tileir.NewTile(shape, tileir.Float8E4M3)
	vf32 := tileir.NewTile(shape, tileir.Float32)
	const weak = "{memory_ordering_semantics = weak}"
	const nearest = "{rounding_mode = nearest_even}"

	fn := &tileir.Function{
		Name:  "fp8_decode256",
		Entry: true,
		Params: []*tileir.Param{
			{Name: "%in8", TypeVal: ptrF8, Type: ptrF8.String()},
			{Name: "%out32", TypeVal: ptrF32, Type: ptrF32.String()},
		},
	}
	op := func(code string, typ tileir.Type, res, ops []string, attrs string) {
		var ts string
		if typ != nil {
			ts = typ.String()
		}
		fn.Operations = append(fn.Operations, &tileir.Operation{
			OpCode:     "cuda_tile." + code,
			TypeVal:    typ,
			Type:       ts,
			Results:    res,
			Operands:   ops,
			Attributes: attrs,
		})
	}
	op("make_token", tileir.Token, []string{"%t0"}, nil, "")
	op("iota", vi64, []string{"%idx"}, nil, "")

	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(tileir.Float8E4M3)), []string{"%i1"}, []string{"%in8"}, "")
	op("broadcast", vPtrF8, []string{"%ib"}, []string{"%i1"}, "")
	op("offset", vPtrF8, []string{"%ip"}, []string{"%ib", "%idx"}, "")

	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(tileir.Float32)), []string{"%o1"}, []string{"%out32"}, "")
	op("broadcast", vPtrF32, []string{"%ob"}, []string{"%o1"}, "")
	op("offset", vPtrF32, []string{"%op"}, []string{"%ob", "%idx"}, "")

	op("load_ptr_tko", tileir.NewFunction(nil, []tileir.Type{vf8, tileir.Token}), []string{"%f8", "%t1"}, []string{"%ip", "%t0"}, weak)
	op("ftof", vf32, []string{"%f32"}, []string{"%f8"}, nearest)
	op("store_ptr_tko", tileir.Token, []string{"%t2"}, []string{"%op", "%f32", "%t1"}, weak)
	op("return", nil, nil, nil, "")
	return &tileir.Module{Name: "fp8_decode256_mod", Producer: "lib/nvidia/x/tileir", Functions: []*tileir.Function{fn}}
}

func fp8RoundtripInputs() ([]fp8RoundtripProbe, []float32) {
	probes := fp8E4M3RoundtripProbes()
	const n = 64
	in32 := make([]float32, n)
	for i, p := range probes {
		in32[i] = math.Float32frombits(p.bits)
	}
	for i := len(probes); i < n; i++ {
		in32[i] = float32(i - len(probes) + 1)
	}
	return probes, in32
}

// TestFP8InterpreterRoundtripProbes evaluates the exact roundtrip and
// 256-code decode probe kernels in EvalBuffers on every host.
func TestFP8InterpreterRoundtripProbes(t *testing.T) {
	probes, in32 := fp8RoundtripInputs()
	const n = 64
	out8 := make([]uint8, n)
	out32 := make([]float32, n)
	if err := EvalBuffers(fp8RoundtripLowerModule(false), [3]int{1, 1, 1}, map[string]any{
		"in":    in32,
		"out8":  out8,
		"out32": out32,
	}); err != nil {
		t.Fatalf("EvalBuffers(fp8_roundtrip): %v", err)
	}
	for i, p := range probes {
		if math.IsNaN(float64(in32[i])) {
			if out8[i] != 0x7f {
				t.Errorf("PROBE[%02d] %s: interp out8=0x%02x, want canonical 0x7f", i, p.label, out8[i])
			}
			if !math.IsNaN(float64(out32[i])) || math.Signbit(float64(out32[i])) {
				t.Errorf("PROBE[%02d] %s: interp out32=0x%08x, want positive NaN", i, p.label, math.Float32bits(out32[i]))
			}
			continue
		}
		want8 := cuda.E4M3bits(in32[i])
		if out8[i] != want8 {
			t.Errorf("PROBE[%02d] %s: interp out8=0x%02x, want 0x%02x", i, p.label, out8[i], want8)
		}
		want32 := cuda.E4M3frombits(out8[i])
		if math.Float32bits(out32[i]) != math.Float32bits(want32) {
			t.Errorf("PROBE[%02d] %s: interp out32=0x%08x (%g), want 0x%08x (%g)",
				i, p.label, math.Float32bits(out32[i]), out32[i], math.Float32bits(want32), want32)
		}
	}

	mut8 := make([]uint8, n)
	mut32 := make([]float32, n)
	if err := EvalBuffers(fp8RoundtripLowerModule(true), [3]int{1, 1, 1}, map[string]any{
		"in":    in32,
		"out8":  mut8,
		"out32": mut32,
	}); err != nil {
		t.Fatalf("EvalBuffers(fp8_roundtrip negf): %v", err)
	}
	if mut8[5] != 0xb8 || mut32[5] != -1.0 {
		t.Fatalf("negf probe[5] = (0x%02x, %v), want (0xb8, -1.0)", mut8[5], mut32[5])
	}

	allCodes := make([]uint8, 256)
	for i := range allCodes {
		allCodes[i] = uint8(i)
	}
	dec32 := make([]float32, 256)
	if err := EvalBuffers(fp8Decode256LowerModule(), [3]int{1, 1, 1}, map[string]any{
		"in8":   allCodes,
		"out32": dec32,
	}); err != nil {
		t.Fatalf("EvalBuffers(fp8_decode256): %v", err)
	}
	for b := range 256 {
		if b == 0x7f || b == 0xff {
			if !math.IsNaN(float64(dec32[b])) || math.Signbit(float64(dec32[b])) {
				t.Errorf("DECODE256 code=0x%02x: interp out32=0x%08x, want positive NaN", b, math.Float32bits(dec32[b]))
			}
			continue
		}
		wantBits := math.Float32bits(cuda.E4M3frombits(uint8(b)))
		if gotBits := math.Float32bits(dec32[b]); gotBits != wantBits {
			t.Errorf("DECODE256 code=0x%02x: interp out32=0x%08x, want 0x%08x", b, gotBits, wantBits)
		}
	}
}

func fp8Float32sDigest(vals []float32) string {
	h := sha256.New()
	var buf [4]byte
	for _, v := range vals {
		binary.LittleEndian.PutUint32(buf[:], math.Float32bits(v))
		h.Write(buf[:])
	}
	return fmt.Sprintf("%x", h.Sum(nil))
}

// TestFP8InterpreterMatchesDevice runs EvalBuffers directly against the GB10
// device for all 36 E4M3 roundtrip probes and all 256 decode codes.
//
// NaN parity contract for E4M3 conversions: both EvalBuffers and GB10 must emit
// positive quiet NaN (math.IsNaN(x) && !math.Signbit(x)), with canonical 0x7f
// in f8E4M3FN, while payload bits in wider floats may differ (EvalBuffers emits
// Go math.NaN() = 0x7fc00000; GB10 emits 0x7fffffff).
func TestFP8InterpreterMatchesDevice(t *testing.T) {
	owner, ordinal, err := admitFP8LowerGate(os.Getenv)
	if errors.Is(err, errFP8LowerNativePending) {
		t.Skip(err.Error())
	}
	if err != nil {
		t.Fatal(err)
	}
	nvccPath, nvccVer := cudatest.NVCC(t)

	if err := driver.Load(""); err != nil {
		t.Fatalf("driver.Load: %v", err)
	}
	if err := cuda.Init(); err != nil {
		t.Fatalf("cuda.Init: %v", err)
	}
	drvVer, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatalf("DriverGetVersion: %v", err)
	}
	dev, err := cuda.NewDevice(ordinal)
	if err != nil {
		t.Fatalf("cuda.NewDevice(%d): %v", ordinal, err)
	}
	t.Cleanup(func() {
		if err := dev.Close(); err != nil {
			t.Errorf("dev.Close: %v", err)
		}
	})
	devName, err := dev.Name()
	if err != nil {
		t.Fatalf("dev.Name: %v", err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("dev.ComputeCapability: %v", err)
	}
	target := fmt.Sprintf("sm_%d%d", major, minor)

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	asPath, asVer, err := tileir.Version(ctx)
	if err != nil {
		t.Fatalf("tileiras.Version: %v", err)
	}
	readable, err := tileir.BytecodeVersions(ctx)
	if err != nil {
		t.Fatalf("tileiras.BytecodeVersions: %v", err)
	}
	chosen, err := tileir.ChooseBytecodeVersion(readable)
	if err != nil {
		t.Fatalf("ChooseBytecodeVersion(%v): %v", readable, err)
	}
	t.Logf("provenance: git_commit=%s device=%d name=%q arch=%s driver=%d nvcc=%s (%s) tileiras=%s (%q) chosen_bc=%s lease_pid=%d",
		fp8NativeGitCommit, ordinal, devName, target, drvVer, nvccPath, nvccVer, asPath, asVer, chosen, owner.PID)

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Errorf("stream.Close: %v", err)
		}
	})

	assemble := func(mod *tileir.Module, entry string) *cuda.Kernel {
		t.Helper()
		bc, err := mod.EncodeBytecodeVersion(chosen)
		if err != nil {
			t.Fatalf("encode %s: %v", entry, err)
		}
		res, err := tileir.Assemble(ctx, bc, tileir.WithGPUName(target))
		if err != nil {
			t.Fatalf("tileiras.Assemble(%s): %v", entry, err)
		}
		info, err := kernel.ParseCUBIN(res.CUBIN)
		if err != nil {
			t.Fatalf("ParseCUBIN(%s): %v", entry, err)
		}
		if info.Arch != target || !slices.Contains(info.Symbols, entry) {
			t.Fatalf("CUBIN(%s): arch=%q symbols=%v, want arch=%q entry=%q", entry, info.Arch, info.Symbols, target, entry)
		}
		cmod, err := cuda.LoadModule(dev, res.CUBIN)
		if err != nil {
			t.Fatalf("LoadModule(%s): %v", entry, err)
		}
		t.Cleanup(func() {
			if err := cmod.Close(); err != nil {
				t.Errorf("cmod.Close(%s): %v", entry, err)
			}
		})
		fn, err := cmod.Function(entry)
		if err != nil {
			t.Fatalf("Function(%s): %v", entry, err)
		}
		return fn
	}

	modOK := fp8RoundtripLowerModule(false)
	modMut := fp8RoundtripLowerModule(true)
	mod256 := fp8Decode256LowerModule()

	fnOK := assemble(modOK, "fp8_roundtrip")
	fnMut := assemble(modMut, "fp8_roundtrip")
	fn256 := assemble(mod256, "fp8_decode256")

	probes, in32 := fp8RoundtripInputs()
	const n = 64

	dIn, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = dIn.Close() })
	dOut8, err := cuda.Alloc[uint8](dev, n)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = dOut8.Close() })
	dOut32, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = dOut32.Close() })

	if err := dev.WithContext(func() error { return dIn.CopyFromHost(in32) }); err != nil {
		t.Fatal(err)
	}
	runRT := func(fn *cuda.Kernel) ([]uint8, []float32) {
		poison8 := make([]uint8, n)
		for i := range poison8 {
			poison8[i] = 0xaa
		}
		poison32 := make([]float32, n)
		for i := range poison32 {
			poison32[i] = math.Float32frombits(0x7fc0beef)
		}
		if err := dev.WithContext(func() error {
			if err := dOut8.CopyFromHost(poison8); err != nil {
				return err
			}
			return dOut32.CopyFromHost(poison32)
		}); err != nil {
			t.Fatal(err)
		}
		if err := cuda.OwnedKernel(fn).Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(dIn, dOut8, dOut32); err != nil {
			t.Fatalf("launch: %v", err)
		}
		syncCtx, stopSync := context.WithTimeout(ctx, 15*time.Second)
		err := stream.Synchronize(syncCtx)
		stopSync()
		if err != nil {
			t.Fatalf("synchronize: %v", err)
		}
		out8 := make([]uint8, n)
		out32 := make([]float32, n)
		if err := dev.WithContext(func() error {
			if err := dOut8.CopyToHost(out8); err != nil {
				return err
			}
			return dOut32.CopyToHost(out32)
		}); err != nil {
			t.Fatal(err)
		}
		return out8, out32
	}

	devOut8, devOut32 := runRT(fnOK)
	mut8, mut32 := runRT(fnMut)

	if err := cudatest.Assert(
		cudatest.Planted{
			Site: "fp8_roundtrip negf before ftof (tileirlower parity)",
			Reported: func() int {
				if devOut32[5] != mut32[5] {
					return 1
				}
				return 0
			}(),
			Ran: true,
		},
		cudatest.Adjacent{
			Site: "fp8_roundtrip normal pos_zero",
			Reported: func() int {
				if devOut8[0] != 0x00 {
					return 1
				}
				return 0
			}(),
			Ran: true,
		},
		cudatest.Executed{
			Site:      "fp8_roundtrip negf patch",
			Predicted: fp8Float32sDigest([]float32{-1.0}),
			Why:       "inserting negf before ftof negates input 1.0 (probe[5]) to -1.0 (0xb8 -> -1.0)",
			Unpatched: fp8Float32sDigest([]float32{devOut32[5]}),
			Patched:   fp8Float32sDigest([]float32{mut32[5]}),
			Ran:       true,
		},
	); err != nil {
		t.Fatalf("cudaliveness.Assert: %v (mut8[5]=0x%02x mut32[5]=%v)", err, mut8[5], mut32[5])
	}

	interpOut8 := make([]uint8, n)
	interpOut32 := make([]float32, n)
	if err := EvalBuffers(modOK, [3]int{1, 1, 1}, map[string]any{
		"in":    in32,
		"out8":  interpOut8,
		"out32": interpOut32,
	}); err != nil {
		t.Fatalf("EvalBuffers(fp8_roundtrip): %v", err)
	}

	var matched8, matched32 int
	for i := range n {
		label := fmt.Sprintf("pad_%d", i-len(probes)+1)
		if i < len(probes) {
			label = probes[i].label
		}
		if devOut8[i] != interpOut8[i] {
			t.Errorf("PARITY[%02d] %-18s in32=0x%08x: devOut8=0x%02x != interpOut8=0x%02x",
				i, label, math.Float32bits(in32[i]), devOut8[i], interpOut8[i])
		} else {
			matched8++
		}
		devBits := math.Float32bits(devOut32[i])
		interpBits := math.Float32bits(interpOut32[i])
		devNaN := math.IsNaN(float64(devOut32[i]))
		interpNaN := math.IsNaN(float64(interpOut32[i]))
		if devNaN || interpNaN {
			// Positive quiet NaN contract for E4M3 conversions: exact payload bits may differ (0x7fffffff vs 0x7fc00000),
			// while signbit must be false on both and out8 matches 0x7f == 0x7f above.
			if !devNaN || !interpNaN || math.Signbit(float64(devOut32[i])) || math.Signbit(float64(interpOut32[i])) {
				t.Errorf("PARITY[%02d] %-18s NaN mismatch: devOut32=0x%08x interpOut32=0x%08x, want positive quiet NaN on both",
					i, label, devBits, interpBits)
			} else {
				matched32++
			}
		} else if devBits != interpBits {
			t.Errorf("PARITY[%02d] %-18s in32=0x%08x: devOut32=0x%08x (%g) != interpOut32=0x%08x (%g)",
				i, label, math.Float32bits(in32[i]), devBits, devOut32[i], interpBits, interpOut32[i])
		} else {
			matched32++
		}
		if i < len(probes) {
			t.Logf("PARITY[%02d] %-18s in32=0x%08x dev=(0x%02x,0x%08x) interp=(0x%02x,0x%08x)",
				i, label, probes[i].bits, devOut8[i], devBits, interpOut8[i], interpBits)
		}
	}
	t.Logf("roundtrip EvalBuffers vs GB10 summary: probes=%d total_lanes=%d byte_matches=%d/%d f32_matches=%d/%d",
		len(probes), n, matched8, n, matched32, n)

	// Exhaustive 256-code decode parity: GB10 vs EvalBuffers.
	dAll8, err := cuda.Alloc[uint8](dev, 256)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = dAll8.Close() })
	dAll32, err := cuda.Alloc[float32](dev, 256)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = dAll32.Close() })
	allCodes := make([]uint8, 256)
	for i := range allCodes {
		allCodes[i] = uint8(i)
	}
	if err := dev.WithContext(func() error { return dAll8.CopyFromHost(allCodes) }); err != nil {
		t.Fatal(err)
	}
	if err := cuda.OwnedKernel(fn256).Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(dAll8, dAll32); err != nil {
		t.Fatalf("launch decode256: %v", err)
	}
	syncCtx, stopSync := context.WithTimeout(ctx, 15*time.Second)
	err = stream.Synchronize(syncCtx)
	stopSync()
	if err != nil {
		t.Fatalf("sync decode256: %v", err)
	}
	devDec := make([]float32, 256)
	if err := dev.WithContext(func() error { return dAll32.CopyToHost(devDec) }); err != nil {
		t.Fatal(err)
	}
	interpDec := make([]float32, 256)
	if err := EvalBuffers(mod256, [3]int{1, 1, 1}, map[string]any{
		"in8":   allCodes,
		"out32": interpDec,
	}); err != nil {
		t.Fatalf("EvalBuffers(fp8_decode256): %v", err)
	}
	finiteMatches := 0
	nanMatches := 0
	for b := range 256 {
		devBits := math.Float32bits(devDec[b])
		interpBits := math.Float32bits(interpDec[b])
		if b == 0x7f || b == 0xff {
			if !math.IsNaN(float64(devDec[b])) || !math.IsNaN(float64(interpDec[b])) ||
				math.Signbit(float64(devDec[b])) || math.Signbit(float64(interpDec[b])) {
				t.Errorf("DECODE256 code=0x%02x NaN mismatch: dev=0x%08x interp=0x%08x, want positive NaN", b, devBits, interpBits)
			} else {
				nanMatches++
			}
			continue
		}
		if devBits != interpBits {
			t.Errorf("DECODE256 code=0x%02x: dev=0x%08x (%g) != interp=0x%08x (%g)", b, devBits, devDec[b], interpBits, interpDec[b])
		} else {
			finiteMatches++
		}
	}
	t.Logf("DECODE256 EvalBuffers vs GB10 summary: finite_exact=%d/254 positive_nan=%d/2", finiteMatches, nanMatches)
	if strings.TrimSpace(asVer) == "" {
		t.Error("empty tileiras version")
	}
}

type lowerTypedLane struct {
	label string
	bits  uint64
}

type lowerCrossPairSpec struct {
	name     string
	src      tileir.PrimitiveType
	dst      tileir.PrimitiveType
	rounding string
	lanes    []lowerTypedLane
}

func lowerScalarForKind(k tileir.TypeKind) tileir.PrimitiveType {
	switch k {
	case tileir.KindFloat16:
		return tileir.Float16
	case tileir.KindBFloat16:
		return tileir.BFloat16
	case tileir.KindFloat32:
		return tileir.Float32
	case tileir.KindFloat64:
		return tileir.Float64
	case tileir.KindFloat8E4M3:
		return tileir.Float8E4M3
	case tileir.KindFloat8E5M2:
		return tileir.Float8E5M2
	case tileir.KindFloat8E8M0:
		return tileir.Float8E8M0
	default:
		panic(fmt.Sprintf("unsupported float kind %v", k))
	}
}

func buildLowerCrossPairModule(spec lowerCrossPairSpec, n int64) *tileir.Module {
	shape := []int64{n}
	ptrSrc := tileir.NewTile(nil, tileir.NewPointer(spec.src))
	ptrDst := tileir.NewTile(nil, tileir.NewPointer(spec.dst))
	vPtrSrc := tileir.NewTile(shape, tileir.NewPointer(spec.src))
	vPtrDst := tileir.NewTile(shape, tileir.NewPointer(spec.dst))
	vi64 := tileir.NewTile(shape, tileir.Int64)
	vSrc := tileir.NewTile(shape, spec.src)
	vDst := tileir.NewTile(shape, spec.dst)
	const weak = "{memory_ordering_semantics = weak}"
	rmAttr := fmt.Sprintf("{rounding_mode = %s}", spec.rounding)

	fn := &tileir.Function{
		Name:  spec.name,
		Entry: true,
		Params: []*tileir.Param{
			{Name: "%in", TypeVal: ptrSrc, Type: ptrSrc.String()},
			{Name: "%out", TypeVal: ptrDst, Type: ptrDst.String()},
		},
	}
	op := func(code string, typ tileir.Type, res, ops []string, attrs string) {
		var ts string
		if typ != nil {
			ts = typ.String()
		}
		fn.Operations = append(fn.Operations, &tileir.Operation{
			OpCode:     "cuda_tile." + code,
			TypeVal:    typ,
			Type:       ts,
			Results:    res,
			Operands:   ops,
			Attributes: attrs,
		})
	}
	op("make_token", tileir.Token, []string{"%t0"}, nil, "")
	op("iota", vi64, []string{"%idx"}, nil, "")

	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(spec.src)), []string{"%i1"}, []string{"%in"}, "")
	op("broadcast", vPtrSrc, []string{"%ib"}, []string{"%i1"}, "")
	op("offset", vPtrSrc, []string{"%ip"}, []string{"%ib", "%idx"}, "")

	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(spec.dst)), []string{"%o1"}, []string{"%out"}, "")
	op("broadcast", vPtrDst, []string{"%ob"}, []string{"%o1"}, "")
	op("offset", vPtrDst, []string{"%op"}, []string{"%ob", "%idx"}, "")

	op("load_ptr_tko", tileir.NewFunction(nil, []tileir.Type{vSrc, tileir.Token}), []string{"%in_tile", "%t1"}, []string{"%ip", "%t0"}, weak)
	op("ftof", vDst, []string{"%out_tile"}, []string{"%in_tile"}, rmAttr)
	op("store_ptr_tko", tileir.Token, []string{"%t2"}, []string{"%op", "%out_tile", "%t1"}, weak)
	op("return", nil, nil, nil, "")
	return &tileir.Module{Name: spec.name + "_mod", Producer: "lib/nvidia/x/tileir", Functions: []*tileir.Function{fn}}
}

func buildLowerRoundtripForKindModule(entry string, narrowKind tileir.TypeKind, negateBeforeConvert bool, n int64) *tileir.Module {
	narrow := lowerScalarForKind(narrowKind)
	shape := []int64{n}
	ptrF32 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))
	ptrF8 := tileir.NewTile(nil, tileir.NewPointer(narrow))
	vPtrF32 := tileir.NewTile(shape, tileir.NewPointer(tileir.Float32))
	vPtrF8 := tileir.NewTile(shape, tileir.NewPointer(narrow))
	vi64 := tileir.NewTile(shape, tileir.Int64)
	vf32 := tileir.NewTile(shape, tileir.Float32)
	vf8 := tileir.NewTile(shape, narrow)
	const weak = "{memory_ordering_semantics = weak}"
	const nearest = "{rounding_mode = nearest_even}"

	fn := &tileir.Function{
		Name:  entry,
		Entry: true,
		Params: []*tileir.Param{
			{Name: "%in", TypeVal: ptrF32, Type: ptrF32.String()},
			{Name: "%out8", TypeVal: ptrF8, Type: ptrF8.String()},
			{Name: "%out32", TypeVal: ptrF32, Type: ptrF32.String()},
		},
	}
	op := func(code string, typ tileir.Type, res, ops []string, attrs string) {
		var ts string
		if typ != nil {
			ts = typ.String()
		}
		fn.Operations = append(fn.Operations, &tileir.Operation{
			OpCode:     "cuda_tile." + code,
			TypeVal:    typ,
			Type:       ts,
			Results:    res,
			Operands:   ops,
			Attributes: attrs,
		})
	}
	op("make_token", tileir.Token, []string{"%t0"}, nil, "")
	op("iota", vi64, []string{"%idx"}, nil, "")

	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(tileir.Float32)), []string{"%in1"}, []string{"%in"}, "")
	op("broadcast", vPtrF32, []string{"%inb"}, []string{"%in1"}, "")
	op("offset", vPtrF32, []string{"%inp"}, []string{"%inb", "%idx"}, "")

	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(narrow)), []string{"%o8_1"}, []string{"%out8"}, "")
	op("broadcast", vPtrF8, []string{"%o8_b"}, []string{"%o8_1"}, "")
	op("offset", vPtrF8, []string{"%o8_p"}, []string{"%o8_b", "%idx"}, "")

	op("reshape", tileir.NewTile([]int64{1}, tileir.NewPointer(tileir.Float32)), []string{"%o32_1"}, []string{"%out32"}, "")
	op("broadcast", vPtrF32, []string{"%o32_b"}, []string{"%o32_1"}, "")
	op("offset", vPtrF32, []string{"%o32_p"}, []string{"%o32_b", "%idx"}, "")

	op("load_ptr_tko", tileir.NewFunction(nil, []tileir.Type{vf32, tileir.Token}), []string{"%v", "%t1"}, []string{"%inp", "%t0"}, weak)
	src := "%v"
	if negateBeforeConvert {
		op("negf", vf32, []string{"%vneg"}, []string{"%v"}, "")
		src = "%vneg"
	}
	op("ftof", vf8, []string{"%f8"}, []string{src}, nearest)
	op("store_ptr_tko", tileir.Token, []string{"%t2"}, []string{"%o8_p", "%f8", "%t1"}, weak)
	op("ftof", vf32, []string{"%back"}, []string{"%f8"}, nearest)
	op("store_ptr_tko", tileir.Token, []string{"%t3"}, []string{"%o32_p", "%back", "%t2"}, weak)
	op("return", nil, nil, nil, "")
	return &tileir.Module{Name: entry + "_mod", Producer: "lib/nvidia/x/tileir", Functions: []*tileir.Function{fn}}
}

func lowerE4M3CrossPairSpecs() []lowerCrossPairSpec {
	e4m3Lanes := []lowerTypedLane{
		{"pos_zero", 0x00},
		{"neg_zero", 0x80},
		{"min_sub", 0x01},
		{"neg_min_sub", 0x81},
		{"max_sub", 0x07},
		{"min_norm", 0x08},
		{"norm_1_125_low", 0x09},
		{"one", 0x38},
		{"1_125", 0x39},
		{"1_875", 0x3f},
		{"2_125", 0x41},
		{"neg_one", 0xb8},
		{"256", 0x78},
		{"288", 0x79},
		{"416", 0x7d},
		{"448", 0x7e},
		{"neg_448", 0xfe},
		{"pos_nan", 0x7f},
		{"neg_nan", 0xff},
	}
	return []lowerCrossPairSpec{
		{
			name:     "f16_to_f8E4M3FN",
			src:      tileir.Float16,
			dst:      tileir.Float8E4M3,
			rounding: "nearest_even",
			lanes: []lowerTypedLane{
				{"pos_zero", 0x0000},
				{"neg_zero", 0x8000},
				{"f16_min_sub", 0x0001},
				{"half_below_sub", uint64(cuda.F16bits(float32(math.Ldexp(1, -10))))},
				{"above_half_sub", uint64(cuda.F16bits(float32(math.Ldexp(1, -10) + math.Ldexp(1, -12))))},
				{"min_sub", uint64(cuda.F16bits(float32(math.Ldexp(1, -9))))},
				{"one", 0x3c00},
				{"neg_one", 0xbc00},
				{"1_5", 0x3e00},
				{"448", uint64(cuda.F16bits(448))},
				{"neg_448", uint64(cuda.F16bits(-448))},
				{"449", uint64(cuda.F16bits(449))},
				{"463_5", uint64(cuda.F16bits(463.5))},
				{"464", uint64(cuda.F16bits(464))},
				{"464_5", uint64(cuda.F16bits(464.5))},
				{"480", uint64(cuda.F16bits(480))},
				{"max_f16", 0x7bff},
				{"neg_max_f16", 0xfbff},
				{"pos_inf", 0x7c00},
				{"neg_inf", 0xfc00},
				{"pos_qnan", 0x7e00},
				{"neg_qnan", 0xfe00},
				{"pos_qnan_payload", 0x7e01},
				{"neg_qnan_payload", 0xfe01},
				{"pos_snan", 0x7c01},
				{"neg_snan", 0xfc01},
			},
		},
		{
			name:     "bf16_to_f8E4M3FN",
			src:      tileir.BFloat16,
			dst:      tileir.Float8E4M3,
			rounding: "nearest_even",
			lanes: []lowerTypedLane{
				{"pos_zero", 0x0000},
				{"neg_zero", 0x8000},
				{"bf16_min_sub", 0x0001},
				{"half_below_sub", uint64(cuda.BF16bits(float32(math.Ldexp(1, -10))))},
				{"above_half_sub", uint64(cuda.BF16bits(float32(math.Ldexp(1, -10) + math.Ldexp(1, -12))))},
				{"min_sub", uint64(cuda.BF16bits(float32(math.Ldexp(1, -9))))},
				{"one", 0x3f80},
				{"neg_one", 0xbf80},
				{"1_5", 0x3fc0},
				{"448", 0x43e0},
				{"neg_448", 0xc3e0},
				{"450", 0x43e1},
				{"462", 0x43e7},
				{"464", 0x43e8},
				{"466", 0x43e9},
				{"480", 0x43f0},
				{"512", 0x4400},
				{"max_bf16", 0x7f7f},
				{"neg_max_bf16", 0xff7f},
				{"pos_inf", 0x7f80},
				{"neg_inf", 0xff80},
				{"pos_qnan", 0x7fc0},
				{"neg_qnan", 0xffc0},
				{"pos_qnan_payload", 0x7fc1},
				{"neg_qnan_payload", 0xffc1},
				{"pos_snan", 0x7f81},
				{"neg_snan", 0xff81},
			},
		},
		{
			name:     "f64_to_f8E4M3FN",
			src:      tileir.Float64,
			dst:      tileir.Float8E4M3,
			rounding: "nearest_even",
			lanes: []lowerTypedLane{
				{"pos_zero", 0x0000000000000000},
				{"neg_zero", 0x8000000000000000},
				{"f64_min_sub", 0x0000000000000001},
				{"half_below_sub", math.Float64bits(math.Ldexp(1, -10))},
				{"above_half_sub_f64", math.Float64bits(math.Ldexp(1, -10) + math.Ldexp(1, -40))},
				{"min_sub", math.Float64bits(math.Ldexp(1, -9))},
				{"one", math.Float64bits(1.0)},
				{"neg_one", math.Float64bits(-1.0)},
				{"1_5", math.Float64bits(1.5)},
				{"448", math.Float64bits(448)},
				{"neg_448", math.Float64bits(-448)},
				{"448_plus_eps", math.Float64bits(448.0001)},
				{"464_minus_eps", math.Float64bits(464 - 1e-6)},
				{"464", math.Float64bits(464)},
				{"464_plus_eps", math.Float64bits(464 + 1e-6)},
				{"480", math.Float64bits(480)},
				{"max_f64", math.Float64bits(math.MaxFloat64)},
				{"neg_max_f64", math.Float64bits(-math.MaxFloat64)},
				{"pos_inf", math.Float64bits(math.Inf(1))},
				{"neg_inf", math.Float64bits(math.Inf(-1))},
				{"pos_qnan", 0x7ff8000000000000},
				{"neg_qnan", 0xfff8000000000000},
				{"pos_qnan_payload", 0x7ff8000000000001},
				{"neg_qnan_payload", 0xfff8000000000001},
				{"pos_snan", 0x7ff0000000000001},
				{"neg_snan", 0xfff0000000000001},
				{"half_next", math.Float64bits(math.Nextafter(0x1p-10, 1))},
				{"neg_half_next", math.Float64bits(-math.Nextafter(0x1p-10, 1))},
				{"even_tie_next", math.Float64bits(math.Nextafter(1.0625, 2))},
				{"odd_tie_prev", math.Float64bits(math.Nextafter(1.1875, 1))},
			},
		},
		{
			name:     "f64_to_f8E4M3FN_sticky",
			src:      tileir.Float64,
			dst:      tileir.Float8E4M3,
			rounding: "nearest_even",
			lanes: []lowerTypedLane{
				{"neg_above_half_sub", math.Float64bits(-(0x1p-10 + 0x1p-40))},
				{"neg_half_tie", math.Float64bits(-0x1p-10)},
				{"neg_even_tie_next", math.Float64bits(-math.Nextafter(1.0625, 2))},
				{"neg_odd_tie_prev", math.Float64bits(-math.Nextafter(1.1875, 1))},
				{"even_tie", math.Float64bits(1.0625)},
				{"odd_tie", math.Float64bits(1.1875)},
				{"neg_even_tie", math.Float64bits(-1.0625)},
				{"neg_odd_tie", math.Float64bits(-1.1875)},
			},
		},
		{
			name:     "f8E5M2_to_f8E4M3FN",
			src:      tileir.Float8E5M2,
			dst:      tileir.Float8E4M3,
			rounding: "nearest_even",
			lanes: []lowerTypedLane{
				{"pos_zero", 0x00},
				{"neg_zero", 0x80},
				{"e5m2_min_sub", 0x01},
				{"half_below_sub", uint64(cuda.E5M2bits(float32(math.Ldexp(1, -10))))},
				{"min_sub", uint64(cuda.E5M2bits(float32(math.Ldexp(1, -9))))},
				{"min_norm_e4m3", uint64(cuda.E5M2bits(float32(math.Ldexp(1, -6))))},
				{"one", 0x3c},
				{"neg_one", 0xbc},
				{"1_5", 0x3e},
				{"448", uint64(cuda.E5M2bits(448))},
				{"neg_448", uint64(cuda.E5M2bits(-448))},
				{"512", uint64(cuda.E5M2bits(512))},
				{"neg_512", uint64(cuda.E5M2bits(-512))},
				{"57344_max", 0x7b},
				{"neg_57344_min", 0xfb},
				{"pos_inf", 0x7c},
				{"neg_inf", 0xfc},
				{"pos_nan_7d", 0x7d},
				{"pos_nan_7e", 0x7e},
				{"pos_nan_7f", 0x7f},
				{"neg_nan_fd", 0xfd},
				{"neg_nan_fe", 0xfe},
				{"neg_nan_ff", 0xff},
			},
		},
		{
			name:     "f8E8M0FNU_to_f8E4M3FN",
			src:      tileir.Float8E8M0,
			dst:      tileir.Float8E4M3,
			rounding: "nearest_even",
			lanes: []lowerTypedLane{
				{"2_neg127", 0x00},
				{"2_neg11", 0x74},
				{"2_neg10_half", 0x75},
				{"2_neg9_sub", 0x76},
				{"2_neg6_norm", 0x79},
				{"0_5", 0x7e},
				{"1_0", 0x7f},
				{"2_0", 0x80},
				{"128", 0x86},
				{"256", 0x87},
				{"512_sat", 0x88},
				{"2_127_sat", 0xfe},
				{"nan_ff", 0xff},
			},
		},
		{name: "f8E4M3FN_to_f16", src: tileir.Float8E4M3, dst: tileir.Float16, rounding: "nearest_even", lanes: e4m3Lanes},
		{name: "f8E4M3FN_to_bf16", src: tileir.Float8E4M3, dst: tileir.BFloat16, rounding: "nearest_even", lanes: e4m3Lanes},
		{name: "f8E4M3FN_to_f64", src: tileir.Float8E4M3, dst: tileir.Float64, rounding: "nearest_even", lanes: e4m3Lanes},
		{name: "f8E4M3FN_to_f8E5M2", src: tileir.Float8E4M3, dst: tileir.Float8E5M2, rounding: "nearest_even", lanes: e4m3Lanes},
		{name: "f8E4M3FN_to_f8E8M0FNU_zero", src: tileir.Float8E4M3, dst: tileir.Float8E8M0, rounding: "zero", lanes: e4m3Lanes},
		{name: "f8E4M3FN_to_f8E8M0FNU_posinf", src: tileir.Float8E4M3, dst: tileir.Float8E8M0, rounding: "positive_inf", lanes: e4m3Lanes},
	}
}

func lowerE5M2E8M0CrossPairSpecs() []lowerCrossPairSpec {
	e5m2Lanes := []lowerTypedLane{
		{"pos_zero", 0x00},
		{"neg_zero", 0x80},
		{"min_sub", 0x01},
		{"neg_min_sub", 0x81},
		{"max_sub", 0x03},
		{"min_norm", 0x04},
		{"one", 0x3c},
		{"neg_one", 0xbc},
		{"1_5", 0x3e},
		{"49152", 0x7a},
		{"57344_max", 0x7b},
		{"pos_inf", 0x7c},
		{"pos_nan_7d", 0x7d},
		{"pos_nan_7e", 0x7e},
		{"pos_nan_7f", 0x7f},
		{"neg_57344_min", 0xfb},
		{"neg_inf", 0xfc},
		{"neg_nan_fd", 0xfd},
		{"neg_nan_fe", 0xfe},
		{"neg_nan_ff", 0xff},
	}
	e8m0Lanes := []lowerTypedLane{
		{"2_neg127", 0x00},
		{"2_neg25", 0x66},
		{"2_neg24_f16sub", 0x67},
		{"2_neg16_e5m2sub", 0x6f},
		{"2_neg14_norm", 0x71},
		{"0_5", 0x7e},
		{"1_0", 0x7f},
		{"2_0", 0x80},
		{"32768", 0x8e},
		{"65536_f16sat", 0x8f},
		{"2_127_max", 0xfe},
		{"nan_ff", 0xff},
	}
	f16ToE8M0Lanes := []lowerTypedLane{
		{"pos_zero", 0x0000},
		{"neg_zero", 0x8000},
		{"f16_min_sub", 0x0001},
		{"neg_f16_min_sub", 0x8001},
		{"one", 0x3c00},
		{"1_plus_ulp", 0x3c01},
		{"2_minus_ulp", 0x3fff},
		{"2_0", 0x4000},
		{"neg_one", 0xbc00},
		{"neg_1_5", 0xbe00},
		{"448", uint64(cuda.F16bits(448))},
		{"neg_448", uint64(cuda.F16bits(-448))},
		{"max_f16", 0x7bff},
		{"neg_max_f16", 0xfbff},
		{"pos_inf", 0x7c00},
		{"neg_inf", 0xfc00},
		{"pos_qnan", 0x7e00},
		{"neg_qnan", 0xfe00},
		{"pos_snan", 0x7c01},
		{"neg_snan", 0xfc01},
	}
	bf16ToE8M0Lanes := []lowerTypedLane{
		{"pos_zero", 0x0000},
		{"neg_zero", 0x8000},
		{"bf16_min_sub", 0x0001},
		{"neg_bf16_min_sub", 0x8001},
		{"2_neg127", 0x0040},
		{"neg_2_neg127", 0x8040},
		{"one", 0x3f80},
		{"1_plus_ulp", 0x3f81},
		{"2_minus_ulp", 0x3fff},
		{"2_0", 0x4000},
		{"neg_one", 0xbf80},
		{"neg_1_5", 0xbfc0},
		{"448", 0x43e0},
		{"neg_448", 0xc3e0},
		{"2_127", 0x7f00},
		{"max_bf16", 0x7f7f},
		{"neg_max_bf16", 0xff7f},
		{"pos_inf", 0x7f80},
		{"neg_inf", 0xff80},
		{"pos_qnan", 0x7fc0},
		{"neg_qnan", 0xffc0},
		{"pos_snan", 0x7f81},
		{"neg_snan", 0xff81},
	}
	f32ToE8M0Lanes := []lowerTypedLane{
		{"pos_zero", 0x00000000},
		{"neg_zero", 0x80000000},
		{"f32_min_sub", 0x00000001},
		{"neg_f32_min_sub", 0x80000001},
		{"2_neg127", 0x00200000},
		{"neg_2_neg127", 0x80200000},
		{"one", 0x3f800000},
		{"1_plus_ulp", 0x3f800001},
		{"2_minus_ulp", 0x3fffffff},
		{"2_0", 0x40000000},
		{"neg_one", 0xbf800000},
		{"neg_1_5", 0xbfc00000},
		{"neg_448", 0xc3e00000},
		{"2_127", 0x7f000000},
		{"max_f32", 0x7f7fffff},
		{"neg_max_f32", 0xff7fffff},
		{"pos_inf", 0x7f800000},
		{"neg_inf", 0xff800000},
		{"pos_qnan_canon", 0x7fc00000},
		{"neg_qnan_canon", 0xffc00000},
		{"pos_snan_low", 0x7f800001},
		{"neg_snan_low", 0xff800001},
	}
	f64ToE8M0Lanes := []lowerTypedLane{
		{"pos_zero", 0x0000000000000000},
		{"neg_zero", 0x8000000000000000},
		{"f64_min_sub", 0x0000000000000001},
		{"neg_f64_min_sub", 0x8000000000000001},
		{"2_neg127", math.Float64bits(math.Ldexp(1, -127))},
		{"neg_2_neg127", math.Float64bits(-math.Ldexp(1, -127))},
		{"one", math.Float64bits(1.0)},
		{"1_plus_eps", math.Float64bits(1.0 + 1e-12)},
		{"2_minus_eps", math.Float64bits(2.0 - 1e-12)},
		{"2_0", math.Float64bits(2.0)},
		{"neg_one", math.Float64bits(-1.0)},
		{"neg_1_5", math.Float64bits(-1.5)},
		{"neg_448", math.Float64bits(-448)},
		{"2_127", math.Float64bits(math.Ldexp(1, 127))},
		{"1_5_x_2_127", math.Float64bits(math.Ldexp(1.5, 127))},
		{"2_128", math.Float64bits(math.Ldexp(1, 128))},
		{"max_f64", math.Float64bits(math.MaxFloat64)},
		{"neg_max_f64", math.Float64bits(-math.MaxFloat64)},
		{"pos_inf", math.Float64bits(math.Inf(1))},
		{"neg_inf", math.Float64bits(math.Inf(-1))},
		{"pos_qnan", 0x7ff8000000000000},
		{"neg_qnan", 0xfff8000000000000},
		{"pos_snan", 0x7ff0000000000001},
		{"neg_snan", 0xfff0000000000001},
	}
	return []lowerCrossPairSpec{
		{
			name:     "f16_to_f8E5M2",
			src:      tileir.Float16,
			dst:      tileir.Float8E5M2,
			rounding: "nearest_even",
			lanes: []lowerTypedLane{
				{"pos_zero", 0x0000},
				{"neg_zero", 0x8000},
				{"f16_min_sub", 0x0001},
				{"half_below_sub", uint64(cuda.F16bits(float32(math.Ldexp(1, -17))))},
				{"above_half_sub", uint64(cuda.F16bits(float32(math.Ldexp(1, -17) + math.Ldexp(1, -20))))},
				{"min_sub", uint64(cuda.F16bits(float32(math.Ldexp(1, -16))))},
				{"min_norm", uint64(cuda.F16bits(float32(math.Ldexp(1, -14))))},
				{"one", 0x3c00},
				{"neg_one", 0xbc00},
				{"1_5", 0x3e00},
				{"49152", uint64(cuda.F16bits(49152))},
				{"57344", uint64(cuda.F16bits(57344))},
				{"neg_57344", uint64(cuda.F16bits(-57344))},
				{"61408", uint64(cuda.F16bits(61408))},
				{"61440", uint64(cuda.F16bits(61440))},
				{"neg_61440", uint64(cuda.F16bits(-61440))},
				{"max_f16", 0x7bff},
				{"neg_max_f16", 0xfbff},
				{"pos_inf", 0x7c00},
				{"neg_inf", 0xfc00},
				{"pos_qnan", 0x7e00},
				{"neg_qnan", 0xfe00},
				{"pos_qnan_payload", 0x7e01},
				{"neg_qnan_payload", 0xfe01},
				{"pos_snan", 0x7c01},
				{"neg_snan", 0xfc01},
			},
		},
		{
			name:     "bf16_to_f8E5M2",
			src:      tileir.BFloat16,
			dst:      tileir.Float8E5M2,
			rounding: "nearest_even",
			lanes: []lowerTypedLane{
				{"pos_zero", 0x0000},
				{"neg_zero", 0x8000},
				{"bf16_min_sub", 0x0001},
				{"half_below_sub", uint64(cuda.BF16bits(float32(math.Ldexp(1, -17))))},
				{"above_half_sub", uint64(cuda.BF16bits(float32(math.Ldexp(1, -17) + math.Ldexp(1, -20))))},
				{"min_sub", uint64(cuda.BF16bits(float32(math.Ldexp(1, -16))))},
				{"one", 0x3f80},
				{"neg_one", 0xbf80},
				{"1_5", 0x3fc0},
				{"49152", 0x4740},
				{"57344", 0x4760},
				{"neg_57344", 0xc760},
				{"61184", 0x476f},
				{"61440", 0x4770},
				{"neg_61440", 0xc770},
				{"65536", 0x4780},
				{"neg_65536", 0xc780},
				{"1e6", uint64(cuda.BF16bits(1e6))},
				{"max_bf16", 0x7f7f},
				{"neg_max_bf16", 0xff7f},
				{"pos_inf", 0x7f80},
				{"neg_inf", 0xff80},
				{"pos_qnan", 0x7fc0},
				{"neg_qnan", 0xffc0},
				{"pos_qnan_payload", 0x7fc1},
				{"neg_qnan_payload", 0xffc1},
				{"pos_snan", 0x7f81},
				{"neg_snan", 0xff81},
			},
		},
		{
			name:     "f64_to_f8E5M2",
			src:      tileir.Float64,
			dst:      tileir.Float8E5M2,
			rounding: "nearest_even",
			lanes: []lowerTypedLane{
				{"pos_zero", 0x0000000000000000},
				{"neg_zero", 0x8000000000000000},
				{"f64_min_sub", 0x0000000000000001},
				{"half_below_sub", math.Float64bits(math.Ldexp(1, -17))},
				{"above_half_sub_f64", math.Float64bits(math.Ldexp(1, -17) + math.Ldexp(1, -40))},
				{"min_sub", math.Float64bits(math.Ldexp(1, -16))},
				{"one", math.Float64bits(1.0)},
				{"neg_one", math.Float64bits(-1.0)},
				{"1_5", math.Float64bits(1.5)},
				{"57343", math.Float64bits(57343)},
				{"57344", math.Float64bits(57344)},
				{"57344_plus_eps", math.Float64bits(57344.1)},
				{"61440_minus_eps", math.Float64bits(61440.0 - 1e-6)},
				{"61440", math.Float64bits(61440)},
				{"61440_plus_eps", math.Float64bits(61440.0 + 1e-6)},
				{"neg_61440_m_eps", math.Float64bits(-(61440.0 - 1e-6))},
				{"neg_61440", math.Float64bits(-61440)},
				{"65536", math.Float64bits(65536)},
				{"max_f64", math.Float64bits(math.MaxFloat64)},
				{"neg_max_f64", math.Float64bits(-math.MaxFloat64)},
				{"pos_inf", math.Float64bits(math.Inf(1))},
				{"neg_inf", math.Float64bits(math.Inf(-1))},
				{"pos_qnan", 0x7ff8000000000000},
				{"neg_qnan", 0xfff8000000000000},
				{"pos_qnan_payload", 0x7ff8000000000001},
				{"neg_qnan_payload", 0xfff8000000000001},
				{"pos_snan", 0x7ff0000000000001},
				{"neg_snan", 0xfff0000000000001},
				{"half_next", math.Float64bits(math.Nextafter(0x1p-17, 1))},
				{"neg_half_next", math.Float64bits(-math.Nextafter(0x1p-17, 1))},
				{"even_tie_next", math.Float64bits(math.Nextafter(1.125, 2))},
				{"odd_tie_prev", math.Float64bits(math.Nextafter(1.375, 1))},
			},
		},
		{
			name:     "f64_to_f8E5M2_sticky",
			src:      tileir.Float64,
			dst:      tileir.Float8E5M2,
			rounding: "nearest_even",
			lanes: []lowerTypedLane{
				{"neg_above_half_sub", math.Float64bits(-(0x1p-17 + 0x1p-40))},
				{"neg_half_tie", math.Float64bits(-0x1p-17)},
				{"neg_even_tie_next", math.Float64bits(-math.Nextafter(1.125, 2))},
				{"neg_odd_tie_prev", math.Float64bits(-math.Nextafter(1.375, 1))},
				{"even_tie", math.Float64bits(1.125)},
				{"odd_tie", math.Float64bits(1.375)},
				{"neg_even_tie", math.Float64bits(-1.125)},
				{"neg_odd_tie", math.Float64bits(-1.375)},
			},
		},
		{name: "f8E8M0FNU_to_f8E5M2", src: tileir.Float8E8M0, dst: tileir.Float8E5M2, rounding: "nearest_even", lanes: e8m0Lanes},
		{name: "f8E5M2_to_f16", src: tileir.Float8E5M2, dst: tileir.Float16, rounding: "nearest_even", lanes: e5m2Lanes},
		{name: "f8E5M2_to_bf16", src: tileir.Float8E5M2, dst: tileir.BFloat16, rounding: "nearest_even", lanes: e5m2Lanes},
		{name: "f8E5M2_to_f64", src: tileir.Float8E5M2, dst: tileir.Float64, rounding: "nearest_even", lanes: e5m2Lanes},
		{name: "f8E5M2_to_f8E8M0FNU_zero", src: tileir.Float8E5M2, dst: tileir.Float8E8M0, rounding: "zero", lanes: e5m2Lanes},
		{name: "f8E5M2_to_f8E8M0FNU_posinf", src: tileir.Float8E5M2, dst: tileir.Float8E8M0, rounding: "positive_inf", lanes: e5m2Lanes},
		{name: "f16_to_f8E8M0FNU_zero", src: tileir.Float16, dst: tileir.Float8E8M0, rounding: "zero", lanes: f16ToE8M0Lanes},
		{name: "f16_to_f8E8M0FNU_posinf", src: tileir.Float16, dst: tileir.Float8E8M0, rounding: "positive_inf", lanes: f16ToE8M0Lanes},
		{name: "bf16_to_f8E8M0FNU_zero", src: tileir.BFloat16, dst: tileir.Float8E8M0, rounding: "zero", lanes: bf16ToE8M0Lanes},
		{name: "bf16_to_f8E8M0FNU_posinf", src: tileir.BFloat16, dst: tileir.Float8E8M0, rounding: "positive_inf", lanes: bf16ToE8M0Lanes},
		{name: "f32_to_f8E8M0FNU_zero", src: tileir.Float32, dst: tileir.Float8E8M0, rounding: "zero", lanes: f32ToE8M0Lanes},
		{name: "f32_to_f8E8M0FNU_posinf", src: tileir.Float32, dst: tileir.Float8E8M0, rounding: "positive_inf", lanes: f32ToE8M0Lanes},
		{name: "f64_to_f8E8M0FNU_zero", src: tileir.Float64, dst: tileir.Float8E8M0, rounding: "zero", lanes: f64ToE8M0Lanes},
		{name: "f64_to_f8E8M0FNU_posinf", src: tileir.Float64, dst: tileir.Float8E8M0, rounding: "positive_inf", lanes: f64ToE8M0Lanes},
		{name: "f8E8M0FNU_to_f16", src: tileir.Float8E8M0, dst: tileir.Float16, rounding: "nearest_even", lanes: e8m0Lanes},
		{name: "f8E8M0FNU_to_bf16", src: tileir.Float8E8M0, dst: tileir.BFloat16, rounding: "nearest_even", lanes: e8m0Lanes},
		{name: "f8E8M0FNU_to_f32", src: tileir.Float8E8M0, dst: tileir.Float32, rounding: "nearest_even", lanes: e8m0Lanes},
		{name: "f8E8M0FNU_to_f64", src: tileir.Float8E8M0, dst: tileir.Float64, rounding: "nearest_even", lanes: e8m0Lanes},
	}
}

func lowerE5M2RoundtripProbes() []fp8RoundtripProbe {
	return []fp8RoundtripProbe{
		{"pos_zero", 0x00000000},
		{"neg_zero", 0x80000000},
		{"min_subnormal", math.Float32bits(float32(math.Ldexp(1, -16)))},
		{"neg_min_sub", math.Float32bits(float32(-math.Ldexp(1, -16)))},
		{"half_below_sub", math.Float32bits(float32(math.Ldexp(1, -17)))},
		{"above_half_sub", math.Float32bits(float32(math.Ldexp(1, -17) + math.Ldexp(1, -19)))},
		{"min_normal", math.Float32bits(float32(math.Ldexp(1, -14)))},
		{"one", math.Float32bits(1.0)},
		{"neg_one", math.Float32bits(-1.0)},
		{"1.5", math.Float32bits(1.5)},
		{"49152", math.Float32bits(49152)},
		{"57343", math.Float32bits(57343)},
		{"57344_max", math.Float32bits(57344)},
		{"57344.1", math.Float32bits(57344.1)},
		{"61439", math.Float32bits(61439)},
		{"61440", math.Float32bits(61440)},
		{"61440.1", math.Float32bits(61440.1)},
		{"65536", math.Float32bits(65536)},
		{"1e6", math.Float32bits(1e6)},
		{"max_f32", math.Float32bits(math.MaxFloat32)},
		{"neg_57343", math.Float32bits(-57343)},
		{"neg_57344_min", math.Float32bits(-57344)},
		{"neg_57344.1", math.Float32bits(-57344.1)},
		{"neg_61439", math.Float32bits(-61439)},
		{"neg_61440", math.Float32bits(-61440)},
		{"neg_61440.1", math.Float32bits(-61440.1)},
		{"neg_65536", math.Float32bits(-65536)},
		{"neg_1e6", math.Float32bits(-1e6)},
		{"neg_max_f32", math.Float32bits(-math.MaxFloat32)},
		{"pos_inf", 0x7f800000},
		{"neg_inf", 0xff800000},
		{"pos_qnan_canon", 0x7fc00000},
		{"neg_qnan_canon", 0xffc00000},
		{"pos_qnan_payload", 0x7fc00001},
		{"neg_qnan_payload", 0xffc00001},
		{"pos_snan_low", 0x7f800001},
		{"neg_snan_low", 0xff800001},
		{"pos_snan_mid", 0x7fa00000},
		{"neg_snan_mid", 0xffa00000},
	}
}

func lowerE5M2RoundtripInputs() ([]fp8RoundtripProbe, []float32, int) {
	probes := lowerE5M2RoundtripProbes()
	const n = 64
	in32 := make([]float32, n)
	oneIdx := -1
	for i, p := range probes {
		in32[i] = math.Float32frombits(p.bits)
		if p.label == "one" {
			oneIdx = i
		}
	}
	for i := len(probes); i < n; i++ {
		in32[i] = float32(i - len(probes) + 1)
	}
	return probes, in32, oneIdx
}

func decodeFloatKindNaN(k tileir.TypeKind, raw uint64) (isNaN, signbit bool) {
	switch k {
	case tileir.KindFloat8E4M3:
		return (raw & 0x7f) == 0x7f, (raw & 0x80) != 0
	case tileir.KindFloat8E5M2:
		return (raw & 0x7f) > 0x7c, (raw & 0x80) != 0
	case tileir.KindFloat8E8M0:
		return uint8(raw) == 0xff, false
	case tileir.KindFloat16:
		return (raw & 0x7fff) > 0x7c00, (raw & 0x8000) != 0
	case tileir.KindBFloat16:
		return (raw & 0x7fff) > 0x7f80, (raw & 0x8000) != 0
	case tileir.KindFloat32:
		return (raw & 0x7fffffff) > 0x7f800000, (raw & 0x80000000) != 0
	case tileir.KindFloat64:
		return (raw & 0x7fffffffffffffff) > 0x7ff0000000000000, (raw >> 63) != 0
	default:
		return false, false
	}
}

func formatLowerKindHex(k tileir.TypeKind, raw uint64) string {
	switch k {
	case tileir.KindFloat8E4M3, tileir.KindFloat8E5M2, tileir.KindFloat8E8M0:
		return fmt.Sprintf("0x%02x", uint8(raw))
	case tileir.KindFloat16, tileir.KindBFloat16:
		return fmt.Sprintf("0x%04x", uint16(raw))
	case tileir.KindFloat32:
		return fmt.Sprintf("0x%08x", uint32(raw))
	case tileir.KindFloat64:
		return fmt.Sprintf("0x%016x", raw)
	default:
		return fmt.Sprintf("0x%x", raw)
	}
}

func makeTypedHostSlice(k tileir.TypeKind, n int, fillFrom []lowerTypedLane) (buf any, extract func() []uint64, err error) {
	switch k {
	case tileir.KindFloat8E4M3, tileir.KindFloat8E5M2, tileir.KindFloat8E8M0:
		s := make([]uint8, n)
		for i, l := range fillFrom {
			s[i] = uint8(l.bits)
		}
		return s, func() []uint64 {
			out := make([]uint64, n)
			for i, v := range s {
				out[i] = uint64(v)
			}
			return out
		}, nil
	case tileir.KindFloat16, tileir.KindBFloat16:
		s := make([]uint16, n)
		for i, l := range fillFrom {
			s[i] = uint16(l.bits)
		}
		return s, func() []uint64 {
			out := make([]uint64, n)
			for i, v := range s {
				out[i] = uint64(v)
			}
			return out
		}, nil
	case tileir.KindFloat32:
		s := make([]float32, n)
		for i, l := range fillFrom {
			s[i] = math.Float32frombits(uint32(l.bits))
		}
		return s, func() []uint64 {
			out := make([]uint64, n)
			for i, v := range s {
				out[i] = uint64(math.Float32bits(v))
			}
			return out
		}, nil
	case tileir.KindFloat64:
		s := make([]float64, n)
		for i, l := range fillFrom {
			s[i] = math.Float64frombits(l.bits)
		}
		return s, func() []uint64 {
			out := make([]uint64, n)
			for i, v := range s {
				out[i] = math.Float64bits(v)
			}
			return out
		}, nil
	default:
		return nil, nil, fmt.Errorf("unsupported typed host slice kind %v", k)
	}
}

func runLowerPairEval(spec lowerCrossPairSpec, n int) ([]uint64, error) {
	inSlice, _, err := makeTypedHostSlice(spec.src.Kind(), n, spec.lanes)
	if err != nil {
		return nil, err
	}
	outSlice, extract, err := makeTypedHostSlice(spec.dst.Kind(), n, nil)
	if err != nil {
		return nil, err
	}
	mod := buildLowerCrossPairModule(spec, int64(n))
	if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{
		"in":  inSlice,
		"out": outSlice,
	}); err != nil {
		return nil, err
	}
	return extract(), nil
}

func allocAndRunLowerPairDevice(ctx context.Context, dev *cuda.Device, stream *cuda.Stream, fn *cuda.Kernel, spec lowerCrossPairSpec, n int) ([]uint64, error) {
	var argIn, argOut any
	var copyIn func() error
	var copyOut func() ([]uint64, error)
	var frees []func() error
	defer func() {
		for _, f := range frees {
			_ = f()
		}
	}()

	switch spec.src.Kind() {
	case tileir.KindFloat8E4M3, tileir.KindFloat8E5M2, tileir.KindFloat8E8M0:
		buf := make([]uint8, n)
		for i, l := range spec.lanes {
			buf[i] = uint8(l.bits)
		}
		d, err := cuda.Alloc[uint8](dev, n)
		if err != nil {
			return nil, err
		}
		frees = append(frees, d.Close)
		argIn = d
		copyIn = func() error { return d.CopyFromHost(buf) }
	case tileir.KindFloat16, tileir.KindBFloat16:
		buf := make([]uint16, n)
		for i, l := range spec.lanes {
			buf[i] = uint16(l.bits)
		}
		d, err := cuda.Alloc[uint16](dev, n)
		if err != nil {
			return nil, err
		}
		frees = append(frees, d.Close)
		argIn = d
		copyIn = func() error { return d.CopyFromHost(buf) }
	case tileir.KindFloat32:
		buf := make([]float32, n)
		for i, l := range spec.lanes {
			buf[i] = math.Float32frombits(uint32(l.bits))
		}
		d, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			return nil, err
		}
		frees = append(frees, d.Close)
		argIn = d
		copyIn = func() error { return d.CopyFromHost(buf) }
	case tileir.KindFloat64:
		buf := make([]float64, n)
		for i, l := range spec.lanes {
			buf[i] = math.Float64frombits(l.bits)
		}
		d, err := cuda.Alloc[float64](dev, n)
		if err != nil {
			return nil, err
		}
		frees = append(frees, d.Close)
		argIn = d
		copyIn = func() error { return d.CopyFromHost(buf) }
	default:
		return nil, fmt.Errorf("unsupported pair src %v", spec.src)
	}

	switch spec.dst.Kind() {
	case tileir.KindFloat8E4M3, tileir.KindFloat8E5M2, tileir.KindFloat8E8M0:
		d, err := cuda.Alloc[uint8](dev, n)
		if err != nil {
			return nil, err
		}
		frees = append(frees, d.Close)
		poison := make([]uint8, n)
		for i := range poison {
			poison[i] = 0xa5
		}
		if err := dev.WithContext(func() error { return d.CopyFromHost(poison) }); err != nil {
			return nil, err
		}
		argOut = d
		copyOut = func() ([]uint64, error) {
			got := make([]uint8, n)
			if err := d.CopyToHost(got); err != nil {
				return nil, err
			}
			res := make([]uint64, n)
			for i, v := range got {
				res[i] = uint64(v)
			}
			return res, nil
		}
	case tileir.KindFloat16, tileir.KindBFloat16:
		d, err := cuda.Alloc[uint16](dev, n)
		if err != nil {
			return nil, err
		}
		frees = append(frees, d.Close)
		poison := make([]uint16, n)
		for i := range poison {
			poison[i] = 0xbeef
		}
		if err := dev.WithContext(func() error { return d.CopyFromHost(poison) }); err != nil {
			return nil, err
		}
		argOut = d
		copyOut = func() ([]uint64, error) {
			got := make([]uint16, n)
			if err := d.CopyToHost(got); err != nil {
				return nil, err
			}
			res := make([]uint64, n)
			for i, v := range got {
				res[i] = uint64(v)
			}
			return res, nil
		}
	case tileir.KindFloat32:
		d, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			return nil, err
		}
		frees = append(frees, d.Close)
		poison := make([]float32, n)
		for i := range poison {
			poison[i] = math.Float32frombits(0x7fc0beef)
		}
		if err := dev.WithContext(func() error { return d.CopyFromHost(poison) }); err != nil {
			return nil, err
		}
		argOut = d
		copyOut = func() ([]uint64, error) {
			got := make([]float32, n)
			if err := d.CopyToHost(got); err != nil {
				return nil, err
			}
			res := make([]uint64, n)
			for i, v := range got {
				res[i] = uint64(math.Float32bits(v))
			}
			return res, nil
		}
	case tileir.KindFloat64:
		d, err := cuda.Alloc[float64](dev, n)
		if err != nil {
			return nil, err
		}
		frees = append(frees, d.Close)
		poison := make([]float64, n)
		for i := range poison {
			poison[i] = math.Float64frombits(0x7ff8deadbeefcafe)
		}
		if err := dev.WithContext(func() error { return d.CopyFromHost(poison) }); err != nil {
			return nil, err
		}
		argOut = d
		copyOut = func() ([]uint64, error) {
			got := make([]float64, n)
			if err := d.CopyToHost(got); err != nil {
				return nil, err
			}
			res := make([]uint64, n)
			for i, v := range got {
				res[i] = math.Float64bits(v)
			}
			return res, nil
		}
	default:
		return nil, fmt.Errorf("unsupported pair dst %v", spec.dst)
	}

	if err := dev.WithContext(copyIn); err != nil {
		return nil, err
	}
	if err := cuda.OwnedKernel(fn).Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(argIn, argOut); err != nil {
		return nil, err
	}
	syncCtx, stopSync := context.WithTimeout(ctx, 15*time.Second)
	defer stopSync()
	if err := stream.Synchronize(syncCtx); err != nil {
		return nil, err
	}
	var out []uint64
	if err := dev.WithContext(func() error {
		var err error
		out, err = copyOut()
		return err
	}); err != nil {
		return nil, err
	}
	return out, nil
}

// TestFP8InterpreterCrossPairsAndE5M2Host runs EvalBuffers across all
// cross-type E4M3/E5M2/E8M0 ftof pairs plus E5M2 roundtrip and 256-code decode on host.
func TestFP8InterpreterCrossPairsAndE5M2Host(t *testing.T) {
	const pairN = 32
	for _, spec := range slices.Concat(lowerE4M3CrossPairSpecs(), lowerE5M2E8M0CrossPairSpecs()) {
		t.Run(spec.name, func(t *testing.T) {
			out, err := runLowerPairEval(spec, pairN)
			if err != nil {
				t.Fatalf("EvalBuffers(%s): %v", spec.name, err)
			}
			for i, l := range spec.lanes {
				inNaN, _ := decodeFloatKindNaN(spec.src.Kind(), l.bits)
				if inNaN {
					outNaN, outSign := decodeFloatKindNaN(spec.dst.Kind(), out[i])
					if !outNaN || outSign {
						t.Errorf("%s lane[%02d] %s: in=%s got=%s, want positive quiet NaN",
							spec.name, i, l.label, formatLowerKindHex(spec.src.Kind(), l.bits), formatLowerKindHex(spec.dst.Kind(), out[i]))
					}
					switch spec.dst.Kind() {
					case tileir.KindFloat8E4M3, tileir.KindFloat8E5M2:
						if out[i] != 0x7f {
							t.Errorf("%s lane[%02d] %s: got=0x%02x, want 0x7f", spec.name, i, l.label, out[i])
						}
					case tileir.KindFloat8E8M0:
						if out[i] != 0xff {
							t.Errorf("%s lane[%02d] %s: got=0x%02x, want 0xff", spec.name, i, l.label, out[i])
						}
					}
					continue
				}
				if spec.dst.Kind() == tileir.KindFloat8E5M2 {
					switch l.label {
					case "57343", "57344", "57344_plus_eps", "61184", "61408", "61440_minus_eps",
						"61440", "61440_plus_eps", "65536", "1e6", "max_f16", "max_bf16", "max_f64",
						"65536_f16sat", "2_127_max", "pos_inf":
						if out[i] != 0x7b {
							t.Errorf("%s lane[%02d] %s: got=0x%02x, want literal 0x7b", spec.name, i, l.label, out[i])
						}
					case "neg_57344", "neg_61440_m_eps", "neg_61440", "neg_65536",
						"neg_max_f16", "neg_max_bf16", "neg_max_f64", "neg_inf":
						if out[i] != 0xfb {
							t.Errorf("%s lane[%02d] %s: got=0x%02x, want literal 0xfb", spec.name, i, l.label, out[i])
						}
					}
				}
			}
		})
	}

	probes, in32, oneIdx := lowerE5M2RoundtripInputs()
	const n = 64
	out8 := make([]uint8, n)
	out32 := make([]float32, n)
	if err := EvalBuffers(buildLowerRoundtripForKindModule("fp8_e5m2_roundtrip", tileir.KindFloat8E5M2, false, int64(n)), [3]int{1, 1, 1}, map[string]any{
		"in":    in32,
		"out8":  out8,
		"out32": out32,
	}); err != nil {
		t.Fatalf("EvalBuffers(fp8_e5m2_roundtrip): %v", err)
	}
	wantE5M2Probes := [39]uint8{
		0x00, // 00: pos_zero
		0x80, // 01: neg_zero
		0x01, // 02: min_subnormal
		0x81, // 03: neg_min_sub
		0x00, // 04: half_below_sub
		0x01, // 05: above_half_sub
		0x04, // 06: min_normal
		0x3c, // 07: one
		0xbc, // 08: neg_one
		0x3e, // 09: 1.5
		0x7a, // 10: 49152
		0x7b, // 11: 57343
		0x7b, // 12: 57344_max
		0x7b, // 13: 57344.1
		0x7b, // 14: 61439
		0x7b, // 15: 61440
		0x7b, // 16: 61440.1
		0x7b, // 17: 65536
		0x7b, // 18: 1e6
		0x7b, // 19: max_f32
		0xfb, // 20: neg_57343
		0xfb, // 21: neg_57344_min
		0xfb, // 22: neg_57344.1
		0xfb, // 23: neg_61439
		0xfb, // 24: neg_61440
		0xfb, // 25: neg_61440.1
		0xfb, // 26: neg_65536
		0xfb, // 27: neg_1e6
		0xfb, // 28: neg_max_f32
		0x7b, // 29: pos_inf
		0xfb, // 30: neg_inf
		0x7f, // 31: pos_qnan_canon
		0x7f, // 32: neg_qnan_canon
		0x7f, // 33: pos_qnan_payload
		0x7f, // 34: neg_qnan_payload
		0x7f, // 35: pos_snan_low
		0x7f, // 36: neg_snan_low
		0x7f, // 37: pos_snan_mid
		0x7f, // 38: neg_snan_mid
	}
	if len(probes) != len(wantE5M2Probes) {
		t.Fatalf("len(probes) = %d, want %d", len(probes), len(wantE5M2Probes))
	}
	for i, p := range probes {
		want8 := wantE5M2Probes[i]
		if out8[i] != want8 {
			t.Errorf("E5M2 host probe[%02d] %s: out8=0x%02x, want literal 0x%02x", i, p.label, out8[i], want8)
		}
		switch want8 {
		case 0x7b:
			if out32[i] != 57344 {
				t.Errorf("E5M2 host probe[%02d] %s: out32=%v (%#08x), want 57344", i, p.label, out32[i], math.Float32bits(out32[i]))
			}
		case 0xfb:
			if out32[i] != -57344 {
				t.Errorf("E5M2 host probe[%02d] %s: out32=%v (%#08x), want -57344", i, p.label, out32[i], math.Float32bits(out32[i]))
			}
		case 0x7f:
			if !math.IsNaN(float64(out32[i])) || math.Signbit(float64(out32[i])) {
				t.Errorf("E5M2 host probe[%02d] %s: out32=%v (%#08x), want positive NaN", i, p.label, out32[i], math.Float32bits(out32[i]))
			}
		}
	}

	mut8 := make([]uint8, n)
	mut32 := make([]float32, n)
	if err := EvalBuffers(buildLowerRoundtripForKindModule("fp8_e5m2_roundtrip", tileir.KindFloat8E5M2, true, int64(n)), [3]int{1, 1, 1}, map[string]any{
		"in":    in32,
		"out8":  mut8,
		"out32": mut32,
	}); err != nil {
		t.Fatalf("EvalBuffers(fp8_e5m2_roundtrip negf): %v", err)
	}
	if mut8[oneIdx] != 0xbc || mut32[oneIdx] != -1.0 {
		t.Fatalf("E5M2 negf probe[%d] = (0x%02x, %v), want (0xbc, -1.0)", oneIdx, mut8[oneIdx], mut32[oneIdx])
	}

	allCodes := make([]uint8, 256)
	for i := range allCodes {
		allCodes[i] = uint8(i)
	}
	dec32 := make([]float32, 256)
	if err := EvalBuffers(buildLowerCrossPairModule(lowerCrossPairSpec{
		name:     "fp8_e5m2_decode256",
		src:      tileir.Float8E5M2,
		dst:      tileir.Float32,
		rounding: "nearest_even",
	}, 256), [3]int{1, 1, 1}, map[string]any{
		"in":  allCodes,
		"out": dec32,
	}); err != nil {
		t.Fatalf("EvalBuffers(fp8_e5m2_decode256): %v", err)
	}
	for b := range 256 {
		want := cuda.E5M2frombits(uint8(b))
		if (b & 0x7f) > 0x7c {
			if !math.IsNaN(float64(dec32[b])) || math.Signbit(float64(dec32[b])) {
				t.Errorf("E5M2 host decode[0x%02x] = 0x%08x, want positive quiet NaN", b, math.Float32bits(dec32[b]))
			}
			continue
		}
		if gotBits := math.Float32bits(dec32[b]); gotBits != math.Float32bits(want) {
			t.Errorf("E5M2 host decode[0x%02x] = 0x%08x, want 0x%08x", b, gotBits, math.Float32bits(want))
		}
	}
}

// TestFP8InterpreterCrossAndE5M2Device compares EvalBuffers against GB10 on
// all remaining cross-type ftof E4M3 pairs plus E5M2 roundtrip and decode256.
func TestFP8InterpreterCrossAndE5M2Device(t *testing.T) {
	owner, ordinal, err := admitFP8LowerGate(os.Getenv)
	if errors.Is(err, errFP8LowerNativePending) {
		t.Skip(err.Error())
	}
	if err != nil {
		t.Fatal(err)
	}
	nvccPath, nvccVer := cudatest.NVCC(t)

	if err := driver.Load(""); err != nil {
		t.Fatalf("driver.Load: %v", err)
	}
	if err := cuda.Init(); err != nil {
		t.Fatalf("cuda.Init: %v", err)
	}
	drvVer, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatalf("DriverGetVersion: %v", err)
	}
	dev, err := cuda.NewDevice(ordinal)
	if err != nil {
		t.Fatalf("cuda.NewDevice(%d): %v", ordinal, err)
	}
	t.Cleanup(func() {
		if err := dev.Close(); err != nil {
			t.Errorf("dev.Close: %v", err)
		}
	})
	devName, err := dev.Name()
	if err != nil {
		t.Fatalf("dev.Name: %v", err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("dev.ComputeCapability: %v", err)
	}
	target := fmt.Sprintf("sm_%d%d", major, minor)

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	asPath, asVer, err := tileir.Version(ctx)
	if err != nil {
		t.Fatalf("tileiras.Version: %v", err)
	}
	readable, err := tileir.BytecodeVersions(ctx)
	if err != nil {
		t.Fatalf("tileiras.BytecodeVersions: %v", err)
	}
	chosen, err := tileir.ChooseBytecodeVersion(readable)
	if err != nil {
		t.Fatalf("ChooseBytecodeVersion(%v): %v", readable, err)
	}
	t.Logf("provenance: git_commit=%s device=%d name=%q arch=%s driver=%d nvcc=%s (%s) tileiras=%s (%q) chosen_bc=%s lease_pid=%d",
		fp8NativeGitCommit, ordinal, devName, target, drvVer, nvccPath, nvccVer, asPath, asVer, chosen, owner.PID)

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Errorf("stream.Close: %v", err)
		}
	})

	tryAssemble := func(mod *tileir.Module, entry string) (*cuda.Kernel, string, error) {
		bc, err := mod.EncodeBytecodeVersion(chosen)
		if err != nil {
			return nil, "encode", err
		}
		res, err := tileir.Assemble(ctx, bc, tileir.WithGPUName(target))
		if err != nil {
			return nil, "tileiras", err
		}
		info, err := kernel.ParseCUBIN(res.CUBIN)
		if err != nil {
			return nil, "cubin", err
		}
		if info.Arch != target || !slices.Contains(info.Symbols, entry) {
			return nil, "cubin", fmt.Errorf("arch=%q symbols=%v, want arch=%q entry=%q", info.Arch, info.Symbols, target, entry)
		}
		cmod, err := cuda.LoadModule(dev, res.CUBIN)
		if err != nil {
			return nil, "load", err
		}
		t.Cleanup(func() {
			if err := cmod.Close(); err != nil {
				t.Errorf("cmod.Close(%s): %v", entry, err)
			}
		})
		fn, err := cmod.Function(entry)
		if err != nil {
			return nil, "function", err
		}
		return fn, "", nil
	}

	runPairParity := func(t *testing.T, tag string, specs []lowerCrossPairSpec) {
		const n = 32
		for _, spec := range specs {
			mod := buildLowerCrossPairModule(spec, int64(n))
			// Exercise the production lowering against the single-op
			// interpreter reference. The raw tileiras probes remain in
			// x/isa/tileir.TestFP8CrossPairsAndE5M2Device.
			if spec.src == tileir.Float64 && (spec.dst == tileir.Float8E4M3 || spec.dst == tileir.Float8E5M2) {
				lowered, err := lowerElementCast(spec.name, n, spec.src, spec.dst)
				if err != nil {
					t.Errorf("pair=%s lower: %v", spec.name, err)
					continue
				}
				mod = lowered
			}
			fn, stage, aerr := tryAssemble(mod, spec.name)
			if aerr != nil {
				t.Errorf("pair=%s assemble (%s) failed: %v", spec.name, stage, aerr)
				continue
			}
			devOut, derr := allocAndRunLowerPairDevice(ctx, dev, stream, fn, spec, n)
			if derr != nil {
				t.Errorf("pair=%s device run failed: %v", spec.name, derr)
				continue
			}
			interpOut, ierr := runLowerPairEval(spec, n)
			if ierr != nil {
				t.Errorf("pair=%s EvalBuffers failed: %v", spec.name, ierr)
				continue
			}
			for i, l := range spec.lanes {
				devNaN, devSign := decodeFloatKindNaN(spec.dst.Kind(), devOut[i])
				interpNaN, interpSign := decodeFloatKindNaN(spec.dst.Kind(), interpOut[i])
				var match bool
				if devNaN || interpNaN {
					// Positive quiet NaN contract for FP8 conversions: both NaN and !Signbit;
					// E4M3/E5M2 emit exact 0x7f and E8M0 emits 0xff.
					match = devNaN && interpNaN && !devSign && !interpSign
					switch spec.dst.Kind() {
					case tileir.KindFloat8E4M3, tileir.KindFloat8E5M2:
						match = match && devOut[i] == 0x7f && interpOut[i] == 0x7f
					case tileir.KindFloat8E8M0:
						match = match && devOut[i] == 0xff && interpOut[i] == 0xff
					}
				} else {
					match = devOut[i] == interpOut[i]
				}
				t.Logf("%s pair=%s idx=%02d label=%-18s in=%s dev=%s interp=%s match=%v",
					tag, spec.name, i, l.label, formatLowerKindHex(spec.src.Kind(), l.bits),
					formatLowerKindHex(spec.dst.Kind(), devOut[i]),
					formatLowerKindHex(spec.dst.Kind(), interpOut[i]), match)
				if !match {
					t.Errorf("%s mismatch pair=%s idx=%02d %s: in=%s dev=%s interp=%s",
						tag, spec.name, i, l.label, formatLowerKindHex(spec.src.Kind(), l.bits),
						formatLowerKindHex(spec.dst.Kind(), devOut[i]), formatLowerKindHex(spec.dst.Kind(), interpOut[i]))
				}
			}
		}
	}

	t.Run("e4m3_cross_pairs", func(t *testing.T) {
		runPairParity(t, "PROBE_E4M3_PAIR", lowerE4M3CrossPairSpecs())
	})

	t.Run("e5m2_e8m0_cross_pairs", func(t *testing.T) {
		runPairParity(t, "PROBE_FP8_PAIR", lowerE5M2E8M0CrossPairSpecs())
	})

	t.Run("e5m2_roundtrip_eval_vs_device", func(t *testing.T) {
		const n = 64
		probes, in32, oneIdx := lowerE5M2RoundtripInputs()
		modOK := buildLowerRoundtripForKindModule("fp8_e5m2_roundtrip", tileir.KindFloat8E5M2, false, int64(n))
		modMut := buildLowerRoundtripForKindModule("fp8_e5m2_roundtrip", tileir.KindFloat8E5M2, true, int64(n))
		fnOK, stage, err := tryAssemble(modOK, "fp8_e5m2_roundtrip")
		if err != nil {
			t.Errorf("e5m2_roundtrip %s failed: %v", stage, err)
			return
		}
		fnMut, stage, err := tryAssemble(modMut, "fp8_e5m2_roundtrip")
		if err != nil {
			t.Errorf("e5m2_roundtrip negf %s failed: %v", stage, err)
			return
		}

		dIn, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			t.Errorf("alloc dIn: %v", err)
			return
		}
		t.Cleanup(func() { _ = dIn.Close() })
		dOut8, err := cuda.Alloc[uint8](dev, n)
		if err != nil {
			t.Errorf("alloc dOut8: %v", err)
			return
		}
		t.Cleanup(func() { _ = dOut8.Close() })
		dOut32, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			t.Errorf("alloc dOut32: %v", err)
			return
		}
		t.Cleanup(func() { _ = dOut32.Close() })
		if err := dev.WithContext(func() error { return dIn.CopyFromHost(in32) }); err != nil {
			t.Errorf("copy dIn: %v", err)
			return
		}
		runRT := func(fn *cuda.Kernel) ([]uint8, []float32, error) {
			poison8 := make([]uint8, n)
			for i := range poison8 {
				poison8[i] = 0xa5
			}
			poison32 := make([]float32, n)
			for i := range poison32 {
				poison32[i] = math.Float32frombits(0x7fc0beef)
			}
			if err := dev.WithContext(func() error {
				if err := dOut8.CopyFromHost(poison8); err != nil {
					return err
				}
				return dOut32.CopyFromHost(poison32)
			}); err != nil {
				return nil, nil, err
			}
			if err := cuda.OwnedKernel(fn).Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(dIn, dOut8, dOut32); err != nil {
				return nil, nil, err
			}
			syncCtx, stopSync := context.WithTimeout(ctx, 15*time.Second)
			defer stopSync()
			if err := stream.Synchronize(syncCtx); err != nil {
				return nil, nil, err
			}
			out8 := make([]uint8, n)
			out32 := make([]float32, n)
			if err := dev.WithContext(func() error {
				if err := dOut8.CopyToHost(out8); err != nil {
					return err
				}
				return dOut32.CopyToHost(out32)
			}); err != nil {
				return nil, nil, err
			}
			return out8, out32, nil
		}

		devOut8, devOut32, err := runRT(fnOK)
		if err != nil {
			t.Errorf("run fp8_e5m2_roundtrip: %v", err)
			return
		}
		mut8, mut32, err := runRT(fnMut)
		if err != nil {
			t.Errorf("run fp8_e5m2_roundtrip negf: %v", err)
			return
		}
		if err := cudatest.Assert(
			cudatest.Planted{
				Site: "fp8_e5m2_roundtrip negf before ftof (tileirlower parity)",
				Reported: func() int {
					if devOut32[oneIdx] != mut32[oneIdx] {
						return 1
					}
					return 0
				}(),
				Ran: true,
			},
			cudatest.Adjacent{
				Site: "fp8_e5m2_roundtrip normal pos_zero",
				Reported: func() int {
					if devOut8[0] != 0x00 {
						return 1
					}
					return 0
				}(),
				Ran: true,
			},
			cudatest.Executed{
				Site:      "fp8_e5m2_roundtrip negf patch",
				Predicted: fp8Float32sDigest([]float32{-1.0}),
				Why:       "inserting negf before ftof negates input 1.0 to -1.0 (0xbc -> -1.0)",
				Unpatched: fp8Float32sDigest([]float32{devOut32[oneIdx]}),
				Patched:   fp8Float32sDigest([]float32{mut32[oneIdx]}),
				Ran:       true,
			},
		); err != nil {
			t.Errorf("cudaliveness.Assert: %v (mut8=0x%02x mut32=%v)", err, mut8[oneIdx], mut32[oneIdx])
		}

		interpOut8 := make([]uint8, n)
		interpOut32 := make([]float32, n)
		if err := EvalBuffers(modOK, [3]int{1, 1, 1}, map[string]any{
			"in":    in32,
			"out8":  interpOut8,
			"out32": interpOut32,
		}); err != nil {
			t.Errorf("EvalBuffers(fp8_e5m2_roundtrip): %v", err)
			return
		}

		var match8Count, match32Count int
		for i := range n {
			label := fmt.Sprintf("pad_%d", i-len(probes)+1)
			if i < len(probes) {
				label = probes[i].label
			}
			m8 := devOut8[i] == interpOut8[i]
			if m8 {
				match8Count++
			} else {
				t.Errorf("PARITY_E5M2[%02d] %-18s in32=0x%08x: devOut8=0x%02x != interpOut8=0x%02x",
					i, label, math.Float32bits(in32[i]), devOut8[i], interpOut8[i])
			}
			devBits := math.Float32bits(devOut32[i])
			interpBits := math.Float32bits(interpOut32[i])
			devNaN := math.IsNaN(float64(devOut32[i]))
			interpNaN := math.IsNaN(float64(interpOut32[i]))
			var m32 bool
			if devNaN || interpNaN {
				// Positive quiet NaN contract for E5M2 conversions: both NaN and !Signbit
				// (exact NaN payload bits like 0x7fffffff vs 0x7fc00000 may differ, while out8 is 0x7f).
				m32 = devNaN && interpNaN && !math.Signbit(float64(devOut32[i])) && !math.Signbit(float64(interpOut32[i]))
				if !m32 {
					t.Errorf("PARITY_E5M2[%02d] %-18s positive NaN mismatch: devOut32=0x%08x interpOut32=0x%08x",
						i, label, devBits, interpBits)
				} else {
					match32Count++
				}
			} else {
				m32 = devBits == interpBits
				if !m32 {
					t.Errorf("PARITY_E5M2[%02d] %-18s in32=0x%08x: devOut32=0x%08x (%g) != interpOut32=0x%08x (%g)",
						i, label, math.Float32bits(in32[i]), devBits, devOut32[i], interpBits, interpOut32[i])
				} else {
					match32Count++
				}
			}
			if i < len(probes) {
				t.Logf("PROBE_E5M2[%02d] %-18s in32=0x%08x dev=(0x%02x,0x%08x) interp=(0x%02x,0x%08x) match8=%v match32=%v",
					i, label, probes[i].bits, devOut8[i], devBits, interpOut8[i], interpBits, m8, m32)
			}
		}
		t.Logf("e5m2 roundtrip EvalBuffers vs GB10 summary: probes=%d lanes=%d byte_matches=%d/%d f32_matches=%d/%d",
			len(probes), n, match8Count, n, match32Count, n)
	})

	t.Run("e5m2_decode256_eval_vs_device", func(t *testing.T) {
		const n = 256
		mod256 := buildLowerCrossPairModule(lowerCrossPairSpec{
			name:     "fp8_e5m2_decode256",
			src:      tileir.Float8E5M2,
			dst:      tileir.Float32,
			rounding: "nearest_even",
		}, int64(n))
		fn256, stage, err := tryAssemble(mod256, "fp8_e5m2_decode256")
		if err != nil {
			t.Errorf("e5m2_decode256 %s failed: %v", stage, err)
			return
		}
		dAll8, err := cuda.Alloc[uint8](dev, n)
		if err != nil {
			t.Errorf("alloc dAll8: %v", err)
			return
		}
		t.Cleanup(func() { _ = dAll8.Close() })
		dAll32, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			t.Errorf("alloc dAll32: %v", err)
			return
		}
		t.Cleanup(func() { _ = dAll32.Close() })
		allCodes := make([]uint8, n)
		for i := range allCodes {
			allCodes[i] = uint8(i)
		}
		if err := dev.WithContext(func() error { return dAll8.CopyFromHost(allCodes) }); err != nil {
			t.Errorf("copy dAll8: %v", err)
			return
		}
		if err := cuda.OwnedKernel(fn256).Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(dAll8, dAll32); err != nil {
			t.Errorf("launch e5m2_decode256: %v", err)
			return
		}
		syncCtx, stopSync := context.WithTimeout(ctx, 15*time.Second)
		defer stopSync()
		if err := stream.Synchronize(syncCtx); err != nil {
			t.Errorf("sync e5m2_decode256: %v", err)
			return
		}
		devDec := make([]float32, n)
		if err := dev.WithContext(func() error { return dAll32.CopyToHost(devDec) }); err != nil {
			t.Errorf("copy dAll32: %v", err)
			return
		}
		interpDec := make([]float32, n)
		if err := EvalBuffers(mod256, [3]int{1, 1, 1}, map[string]any{
			"in":  allCodes,
			"out": interpDec,
		}); err != nil {
			t.Errorf("EvalBuffers(fp8_e5m2_decode256): %v", err)
			return
		}
		nonNaNMatches := 0
		nanMatches := 0
		for b := range n {
			devBits := math.Float32bits(devDec[b])
			interpBits := math.Float32bits(interpDec[b])
			isSpec := (b >= 0x78 && b <= 0x7f) || (b >= 0xf8 && b <= 0xff)
			if isSpec || devBits != interpBits {
				t.Logf("DECODE256_E5M2 code=0x%02x dev=0x%08x (%g) interp=0x%08x (%g)", b, devBits, devDec[b], interpBits, interpDec[b])
			}
			if (b & 0x7f) > 0x7c {
				if !math.IsNaN(float64(devDec[b])) || math.Signbit(float64(devDec[b])) ||
					!math.IsNaN(float64(interpDec[b])) || math.Signbit(float64(interpDec[b])) {
					t.Errorf("DECODE256_E5M2 code=0x%02x positive NaN mismatch: dev=0x%08x interp=0x%08x", b, devBits, interpBits)
				} else {
					nanMatches++
				}
				continue
			}
			if devBits != interpBits {
				t.Errorf("DECODE256_E5M2 code=0x%02x: dev=0x%08x (%g) != interp=0x%08x (%g)", b, devBits, devDec[b], interpBits, interpDec[b])
			} else {
				nonNaNMatches++
			}
		}
		t.Logf("DECODE256_E5M2 EvalBuffers vs GB10 summary: non_nan_exact=%d/250 nan_sign_match=%d/6", nonNaNMatches, nanMatches)
	})
}
