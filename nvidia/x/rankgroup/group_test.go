package rankgroup

import (
	"fmt"
	"math"
	"strings"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestParseMode(t *testing.T) {
	for _, tt := range []struct {
		in   string
		want Mode
		ok   bool
	}{
		{"serial", Serial, true},
		{"streams", Streams, true},
		{"green", Green, true},
		{"mps", 0, false},
	} {
		got, err := ParseMode(tt.in)
		if (err == nil) != tt.ok || got != tt.want {
			t.Errorf("ParseMode(%q) = %v, %v", tt.in, got, err)
		}
	}
}

func TestOnDeviceRanks(t *testing.T) {
	for _, n := range []int{0, MaxRanks + 1} {
		if _, err := OnDevice(nil, n, Serial); err == nil {
			t.Errorf("OnDevice with %d ranks succeeded", n)
		}
	}
	if _, err := OnDevices(make([]*cuda.Device, MaxRanks+1)); err == nil {
		t.Error("OnDevices with too many ranks succeeded")
	}
}

// TestPointersLayout pins the kernel's view of Pointers: MaxRanks 8-byte
// device addresses, as struct rankgroup_ptrs declares.
func TestPointersLayout(t *testing.T) {
	if got := unsafe.Sizeof(Pointers{}); got != 8*MaxRanks {
		t.Errorf("Pointers is %d bytes, want %d", got, 8*MaxRanks)
	}
	if !strings.Contains(deviceAllReduceSource, "const float* p[8];") || MaxRanks != 8 {
		t.Error("kernel pointer struct disagrees with MaxRanks")
	}
}

func TestBF16RoundTripAndAllReduce(t *testing.T) {
	tests := []struct {
		name  string
		ranks [][]float32
		want  []float32
	}{
		{
			name:  "single-rank",
			ranks: [][]float32{{1.5, -2.25, 0, 3.75}},
			want:  []float32{1.5, -2.25, 0, 3.75},
		},
		{
			name: "two-ranks",
			ranks: [][]float32{
				{1.25, -0.5, 4.0, 0.125},
				{0.75, 1.5, -1.0, 0.375},
			},
			want: []float32{2.0, 1.0, 3.0, 0.5},
		},
		{
			name: "four-ranks",
			ranks: [][]float32{
				{0.5, 1.0, -2.0},
				{1.5, 2.0, 0.5},
				{2.0, -0.5, 1.0},
				{-1.0, 0.5, 0.25},
			},
			want: []float32{3.0, 3.0, -0.25},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			in := make([][]uint16, len(tt.ranks))
			for r, row := range tt.ranks {
				in[r] = make([]uint16, len(row))
				for i, v := range row {
					in[r][i] = Float32ToBF16(v)
				}
			}
			got, err := AllReduceSumBF16(in)
			if err != nil {
				t.Fatalf("AllReduceSumBF16: %v", err)
			}
			for i, w := range tt.want {
				g := BF16ToFloat32(got[i])
				if math.Abs(float64(g-w)) > 1e-2 {
					t.Errorf("got[%d] = %g, want %g", i, g, w)
				}
			}
		})
	}
}

func TestAllReduceBF16ResidualHost(t *testing.T) {
	residual := []uint16{
		Float32ToBF16(10.0),
		Float32ToBF16(-4.0),
		Float32ToBF16(0.5),
	}
	partials := [][]uint16{
		{Float32ToBF16(1.25), Float32ToBF16(0.5), Float32ToBF16(-0.25)},
		{Float32ToBF16(0.75), Float32ToBF16(1.5), Float32ToBF16(0.75)},
	}
	got, err := AllReduceBF16ResidualHost(residual, partials)
	if err != nil {
		t.Fatalf("AllReduceBF16ResidualHost: %v", err)
	}
	want := []float32{12.0, -2.0, 1.0}
	for i, w := range want {
		if g := BF16ToFloat32(got[i]); g != w {
			t.Errorf("got[%d] = %g, want %g", i, g, w)
		}
	}

	// Verify that adding residual on both ranks before AllReduceSumBF16
	// doubles the residual and disagrees with AllReduceBF16ResidualHost.
	doubledInputs := [][]uint16{
		make([]uint16, len(residual)),
		make([]uint16, len(residual)),
	}
	for r := range 2 {
		for i := range residual {
			doubledInputs[r][i] = Float32ToBF16(BF16ToFloat32(residual[i]) + BF16ToFloat32(partials[r][i]))
		}
	}
	doubled, err := AllReduceSumBF16(doubledInputs)
	if err != nil {
		t.Fatalf("AllReduceSumBF16: %v", err)
	}
	if BF16ToFloat32(doubled[0]) == BF16ToFloat32(got[0]) {
		t.Fatalf("mutant with per-rank residual addition unexpectedly matched: %g", BF16ToFloat32(doubled[0]))
	}
}

func TestHostResidualPerRankDistinct(t *testing.T) {
	f32Res := [][]float32{
		{100.0, -50.0, 10.0},
		{200.0, 50.0, 20.0},
	}
	f32Partials := [][]float32{
		{1.25, 0.5, -0.25},
		{0.75, 1.5, 0.75},
	}
	f32Outs, err := reduceF32RanksHost(f32Res, f32Partials, 3)
	if err != nil {
		t.Fatalf("reduceF32RanksHost: %v", err)
	}
	wantF32 := [][]float32{
		{102.0, -48.0, 10.5},
		{202.0, 52.0, 20.5},
	}
	for r := range 2 {
		for i, w := range wantF32[r] {
			if f32Outs[r][i] != w {
				t.Errorf("f32 rank %d[%d] = %g, want %g", r, i, f32Outs[r][i], w)
			}
		}
	}
	if f32Outs[0][0] == f32Outs[1][0] {
		t.Fatalf("expected distinct rank outputs when residual[0] != residual[1], got %g == %g", f32Outs[0][0], f32Outs[1][0])
	}

	bf16Res := [][]uint16{
		{Float32ToBF16(100.0), Float32ToBF16(-50.0), Float32ToBF16(10.0)},
		{Float32ToBF16(200.0), Float32ToBF16(50.0), Float32ToBF16(20.0)},
	}
	bf16Partials := [][]uint16{
		{Float32ToBF16(1.25), Float32ToBF16(0.5), Float32ToBF16(-0.25)},
		{Float32ToBF16(0.75), Float32ToBF16(1.5), Float32ToBF16(0.75)},
	}
	bf16Outs, err := reduceBF16RanksHost(bf16Res, bf16Partials, 3)
	if err != nil {
		t.Fatalf("reduceBF16RanksHost: %v", err)
	}
	for r := range 2 {
		for i, w := range wantF32[r] {
			if g := BF16ToFloat32(bf16Outs[r][i]); g != w {
				t.Errorf("bf16 rank %d[%d] = %g, want %g", r, i, g, w)
			}
		}
	}
	if bf16Outs[0][0] == bf16Outs[1][0] {
		t.Fatalf("expected distinct bf16 rank outputs when residual[0] != residual[1], got %x == %x", bf16Outs[0][0], bf16Outs[1][0])
	}
}

func TestAllReduceHostErrors(t *testing.T) {
	if _, err := AllReduceSumBF16(nil); err == nil {
		t.Error("AllReduceSumBF16(nil) succeeded")
	}
	if _, err := AllReduceSumBF16([][]uint16{{1, 2}, {1}}); err == nil {
		t.Error("AllReduceSumBF16 with mismatched lengths succeeded")
	}
	if _, err := AllReduceBF16ResidualHost([]uint16{1}, nil); err == nil {
		t.Error("AllReduceBF16ResidualHost(nil) succeeded")
	}
	if _, err := AllReduceBF16ResidualHost([]uint16{1, 2}, [][]uint16{{1}}); err == nil {
		t.Error("AllReduceBF16ResidualHost with mismatched lengths succeeded")
	}
	if _, err := AllReduceF32ResidualHost([]float32{1}, nil); err == nil {
		t.Error("AllReduceF32ResidualHost(nil) succeeded")
	}
	if _, err := AllReduceF32ResidualHost([]float32{1, 2}, [][]float32{{1}}); err == nil {
		t.Error("AllReduceF32ResidualHost with mismatched lengths succeeded")
	}
	if _, err := EnablePeerAccess(nil); err == nil {
		t.Error("EnablePeerAccess(nil) succeeded")
	}
	d := &DeviceAllReduce{peerEnabled: true}
	if !d.PeerEnabled() {
		t.Error("PeerEnabled() = false, want true")
	}
	d.SetForceHostFallback(true)
	if d.PeerEnabled() {
		t.Error("PeerEnabled() with SetForceHostFallback(true) = true, want false")
	}
}

func ExampleAllReduceSumBF16() {
	r0 := []uint16{Float32ToBF16(1.25), Float32ToBF16(-0.5)}
	r1 := []uint16{Float32ToBF16(0.75), Float32ToBF16(2.5)}
	out, err := AllReduceSumBF16([][]uint16{r0, r1})
	if err != nil {
		panic(err)
	}
	fmt.Printf("%.1f %.1f\n", BF16ToFloat32(out[0]), BF16ToFloat32(out[1]))
	// Output:
	// 2.0 2.0
}

func ExampleAllReduceBF16ResidualHost() {
	res := []uint16{Float32ToBF16(10.0), Float32ToBF16(4.0)}
	r0 := []uint16{Float32ToBF16(1.5), Float32ToBF16(-0.5)}
	r1 := []uint16{Float32ToBF16(0.5), Float32ToBF16(1.5)}
	out, err := AllReduceBF16ResidualHost(res, [][]uint16{r0, r1})
	if err != nil {
		panic(err)
	}
	fmt.Printf("%.1f %.1f\n", BF16ToFloat32(out[0]), BF16ToFloat32(out[1]))
	// Output:
	// 12.0 5.0
}
