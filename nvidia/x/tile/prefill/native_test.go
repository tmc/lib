package prefill

import (
	"context"
	"crypto/sha256"
	"fmt"
	"math"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

const nativePrefillEnv = "TILEIR_BLOCK_FP8_NATIVE"

func requireNativePrefill(t *testing.T) (*cuda.Device, *cuda.Stream, []tileir.Option) {
	t.Helper()
	switch v := os.Getenv(nativePrefillEnv); v {
	case "":
		t.Skipf("set %s=1 under gpu-lock to run the GB10 fixture", nativePrefillEnv)
	case "1":
	default:
		t.Fatalf("%s=%q, want 1", nativePrefillEnv, v)
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("gpu-lock required: %v", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	cleanup(t, dev.Close)
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	cleanup(t, stream.Close)

	var opts []tileir.Option
	if path := os.Getenv("TILEIR_FP8_PREFILL_ASSEMBLER"); path != "" {
		opts = append(opts, tileir.WithPath(path))
	}
	return dev, stream, opts
}

func TestBlockFP8Native(t *testing.T) {
	dev, stream, opts := requireNativePrefill(t)
	for _, p := range []BlockFP8{{64, 16, 128}, {65, 145, 256}, {277, 288, 512}, {277, 145, 5120}} {
		t.Run(fmt.Sprintf("%dx%dx%d", p.Tokens, p.Outputs, p.Depth), func(t *testing.T) {
			program, err := p.Compile(t.Context(), opts...)
			if err != nil {
				t.Fatal(err)
			}
			kernel := loadNativePrefill(t, program, dev)
			checkNativePrefill(t, dev, stream, kernel, p)
		})
	}
}

func TestBlockFP8NativeDynamic(t *testing.T) {
	dev, stream, opts := requireNativePrefill(t)
	for _, template := range []BlockFP8{{512, 145, 256}, {512, 145, 5120}} {
		t.Run(fmt.Sprint(template.Depth), func(t *testing.T) {
			program, err := template.CompileDynamic(t.Context(), opts...)
			if err != nil {
				t.Fatal(err)
			}
			kernel := loadNativePrefill(t, program, dev)
			for _, m := range []int{64, 65, 277, 512} {
				p := template
				p.Tokens = m
				t.Run(fmt.Sprint(m), func(t *testing.T) { checkNativePrefill(t, dev, stream, kernel, p) })
			}
		})
	}
}

func loadNativePrefill(t *testing.T, program *Program, dev *cuda.Device) *Kernel {
	t.Helper()
	t.Logf("cubin_sha256=%x config=%+v regs=%d frame_bytes=%d shared_bytes=%d",
		sha256.Sum256(program.cubin), program.config, program.facts.Registers, program.facts.FrameBytes, program.facts.SharedBytes)
	kernel, err := program.Load(dev)
	if err != nil {
		t.Fatal(err)
	}
	cleanup(t, kernel.Close)
	return kernel
}

func checkNativePrefill(t *testing.T, dev *cuda.Device, stream *cuda.Stream, kernel *Kernel, p BlockFP8) {
	t.Helper()

	m, n, k := p.Tokens, p.Outputs, p.Depth
	x, w, xs, ws := nativeProjectionInputs(p)
	const guard = 16
	y := make([]float32, m*n+2*guard)
	for i := range y {
		y[i] = float32(math.NaN())
	}
	for i := range guard {
		y[i], y[len(y)-1-i] = 123, -456
	}
	out := upload(t, dev, y)
	b := Buffers{
		Activations:      upload(t, dev, x),
		Weights:          upload(t, dev, w),
		ActivationScales: upload(t, dev, xs),
		WeightScales:     upload(t, dev, ws),
		Output:           out.Slice(guard, guard+m*n),
	}
	short := b
	short.Output = b.Output.Slice(0, m*n-1)
	if err := kernel.LaunchTokens(stream, m, short); err == nil || !strings.Contains(err.Error(), "output must have") {
		t.Fatalf("short output slice: %v", err)
	}
	alias := b
	alias.ActivationScales = b.Output
	if err := kernel.LaunchTokens(stream, m, alias); err == nil || !strings.Contains(err.Error(), "overlap") {
		t.Fatalf("overlapping activation scales and output: %v", err)
	}
	if err := kernel.LaunchTokens(stream, m, b); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatal(err)
	}
	if err := out.CopyToHost(y); err != nil {
		t.Fatal(err)
	}
	for i := range guard {
		if y[i] != 123 || y[len(y)-1-i] != -456 {
			t.Fatalf("output guard changed at %d", i)
		}
	}
	for token := range m {
		for output := range n {
			var want float32
			for group := range k / 128 {
				var dot float32
				for i := group * 128; i < (group+1)*128; i++ {
					dot += cuda.E4M3frombits(x[token*k+i]) * cuda.E4M3frombits(w[output*k+i])
				}
				scale := xs[group*m+token] * ws[(output/128)*(k/128)+group]
				want = float32(math.FMA(float64(dot), float64(scale), float64(want)))
			}
			if got := y[guard+token*n+output]; math.Float32bits(got) != math.Float32bits(want) {
				t.Fatalf("token %d output %d: got %v (0x%x), want %v (0x%x)", token, output, got, math.Float32bits(got), want, math.Float32bits(want))
			}
		}
	}
	t.Logf("bitwise verified %d outputs with intact guards", m*n)
}

func nativeProjectionInputs(p BlockFP8) ([]uint8, []uint8, []float32, []float32) {
	m, n, k := p.Tokens, p.Outputs, p.Depth
	x, w := make([]uint8, m*k), make([]uint8, n*k)
	xs, ws := make([]float32, k/128*m), make([]float32, ((n+127)/128)*(k/128))
	for i := range x {
		x[i] = cuda.E4M3bits(float32((i/117+13*i)%57-28) / 8)
	}
	for i := range w {
		w[i] = cuda.E4M3bits(float32((i/91+7*i)%37-18) / 16)
	}
	for i := range xs {
		xs[i] = float32((i%19)+1) / 57
	}
	for i := range ws {
		ws[i] = float32((7*i%17)+1) / 11
	}
	return x, w, xs, ws
}

func upload[T uint8 | float32](t *testing.T, d *cuda.Device, src []T) cuda.Slice[T] {
	t.Helper()
	s, err := cuda.Alloc[T](d, len(src))
	if err != nil {
		t.Fatal(err)
	}
	cleanup(t, s.Close)
	if err := s.CopyFromHost(src); err != nil {
		t.Fatal(err)
	}
	return s
}

func cleanup(t *testing.T, fn func() error) {
	t.Helper()
	t.Cleanup(func() {
		if err := fn(); err != nil {
			t.Error(err)
		}
	})
}
