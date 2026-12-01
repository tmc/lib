//go:build !tpu

package main

import (
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func TestServeRowsBuckets(t *testing.T) {
	tests := []struct {
		n    int
		want int
	}{
		{n: 1, want: 1},
		{n: 2, want: 2},
		{n: 3, want: 4},
		{n: 4, want: 4},
		{n: 5, want: 8},
		{n: 15, want: 16},
		{n: 17, want: 24},
		{n: 25, want: 32},
		{n: 33, want: 48},
		{n: 49, want: 64},
		{n: 64, want: 64},
		{n: 65, want: 68},
		{n: 68, want: 68},
		{n: 69, want: 72},
		{n: 72, want: 72},
		{n: 73, want: 80},
		{n: 80, want: 80},
		{n: 81, want: 96},
		{n: 96, want: 96},
		{n: 97, want: 128},
		{n: 128, want: 128},
		{n: 384, want: 384},
		{n: 512, want: 512},
	}
	for _, tt := range tests {
		if got := mega.PadRows(tt.n); got != tt.want {
			t.Errorf("stepdesc.PadRows(%d) = %d, want %d", tt.n, got, tt.want)
		}
	}

	wantOutputWidths := []int{1, 2, 4, 8, 16, 24, 32, 48, 64, 68, 72, 80, 96, 128}
	gotOutputWidths := mega.PadWidths(128)
	if !slices.Equal(gotOutputWidths, wantOutputWidths) {
		t.Errorf("stepdesc.PadWidths(128) = %v, want %v", gotOutputWidths, wantOutputWidths)
	}
}

func TestServeTuneCacheRoundTrip(t *testing.T) {
	dir := t.TempDir()
	key := serveTuneCacheKey{
		DeviceName:        "NVIDIA L4",
		ComputeCapability: "8.9",
		DriverRelease:     "580.173.02",
		CUDAVersion:       12080,
		CUBLASLtVersion:   120900,
		Descriptors:       servePlanDescriptorsFor(true, 68, 128256, 2048).String(),
		Dtype:             "fp8",
		M:                 68,
		N:                 128256,
		K:                 2048,
		SplitK:            true,
		WorkspaceBytes:    32 << 20,
	}
	if _, ok := loadServeTuneCache(dir, key); ok {
		t.Fatal("expected cache miss before save")
	}
	want := serveTuneCacheEntry{
		Key:           key,
		AlgoData:      [8]uint64{11, 22, 33, 44, 55, 66, 77, 88},
		WorkspaceSize: 4096,
		DurationNs:    123456,
	}
	if err := saveServeTuneCache(dir, want); err != nil {
		t.Fatalf("saveServeTuneCache: %v", err)
	}
	got, ok := loadServeTuneCache(dir, key)
	if !ok {
		t.Fatal("expected cache hit after save")
	}
	if got != want {
		t.Errorf("loadServeTuneCache = %+v, want %+v", got, want)
	}

	// Changing any key field must miss the cache.
	v := reflect.ValueOf(key)
	for i := range v.NumField() {
		other := key
		f := reflect.ValueOf(&other).Elem().Field(i)
		switch f.Kind() {
		case reflect.String:
			f.SetString(f.String() + "x")
		case reflect.Int:
			f.SetInt(f.Int() + 1)
		case reflect.Uint64:
			f.SetUint(f.Uint() + 1)
		case reflect.Bool:
			f.SetBool(!f.Bool())
		case reflect.Float64:
			f.SetFloat(f.Float() + 1)
		default:
			t.Fatalf("key field %s has unhandled kind %v", v.Type().Field(i).Name, f.Kind())
		}
		if _, ok := loadServeTuneCache(dir, other); ok {
			t.Errorf("key with %s changed hit the cache", v.Type().Field(i).Name)
		}
	}

	// Corrupted cache file must return ok == false.
	path, err := serveTuneCachePath(dir, key)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("{corrupt"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, ok := loadServeTuneCache(dir, key); ok {
		t.Error("expected cache miss on corrupted JSON")
	}

	// Oversized WorkspaceSize in cache entry must be rejected.
	badWS := want
	badWS.WorkspaceSize = uint(key.WorkspaceBytes) + 1024
	if err := saveServeTuneCache(dir, badWS); err != nil {
		t.Fatal(err)
	}
	if _, ok := loadServeTuneCache(dir, key); ok {
		t.Error("expected cache miss when entry WorkspaceSize exceeds key WorkspaceBytes")
	}

	// The default cache path is independent of the removed environment knob.
	base, err := os.UserCacheDir()
	if err == nil && base != "" {
		if got := serveTuneCacheDir(); got != filepath.Join(base, "llama-infer", "cublaslt-tune") {
			t.Fatalf("default tune cache directory %q", got)
		}
	}

}

// TestServeTuneKeyComplete checks that every input of a plan's candidate
// list and of the choice among them reaches the cache key, so that no plan
// reads a choice made for another.
func TestServeTuneKeyComplete(t *testing.T) {
	host := serveTuneHost{DeviceName: "NVIDIA L4", ComputeCapability: "8.9", DriverRelease: "580.173.02", CUDAVersion: 13000, CUBLASLtVersion: 120900, WorkspaceBytes: 32 << 20}
	type plan struct {
		host                   serveTuneHost
		m, n, k                int
		fp8, accumulate, split bool
		exact                  bool
	}
	base := plan{host, 16, 2048, 8192, true, false, true, false}
	tests := []struct {
		name   string
		change func(*plan)
	}{
		{"device", func(p *plan) { p.host.DeviceName = "NVIDIA GB10" }},
		{"compute capability", func(p *plan) { p.host.ComputeCapability = "12.1" }},
		{"driver release", func(p *plan) { p.host.DriverRelease = "580.95.05" }},
		{"CUDA", func(p *plan) { p.host.CUDAVersion++ }},
		{"cuBLASLt", func(p *plan) { p.host.CUBLASLtVersion++ }},
		{"workspace", func(p *plan) { p.host.WorkspaceBytes /= 2 }},
		{"rows", func(p *plan) { p.m = 512 }},
		{"columns", func(p *plan) { p.n = 3072 }},
		{"depth", func(p *plan) { p.k = 2048 }},
		{"dtype", func(p *plan) { p.fp8 = false }},
		{"accumulate", func(p *plan) { p.accumulate = true }},
		{"split k", func(p *plan) { p.split = false }},
		{"exact", func(p *plan) { p.exact = true }},
	}
	key := func(p plan) serveTuneCacheKey {
		return p.host.key(p.m, p.n, p.k, p.fp8, p.accumulate, p.split, p.exact)
	}
	path := func(p plan) string {
		s, err := serveTuneCachePath("dir", key(p))
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	want := path(base)
	if got := path(base); got != want {
		t.Fatalf("same plan, paths %s and %s", want, got)
	}
	for _, tt := range tests {
		p := base
		tt.change(&p)
		if path(p) == want {
			t.Errorf("changing %s keeps the cache path", tt.name)
		}
	}
	// The key records what the plan's descriptors are built from, so a
	// change to how plans are built changes every key.
	if got, want := key(base).Descriptors, servePlanDescriptorsFor(base.fp8, base.m, base.n, base.k).String(); got != want || got == "" {
		t.Errorf("key descriptors %q, want %q", got, want)
	}
	if key(base).Tolerance != serveTuneTolerance(true) {
		t.Errorf("fp8 key tolerance %g, want %g", key(base).Tolerance, serveTuneTolerance(true))
	}
}

// TestServeTuneCacheRowCounts checks that a choice cached for one row count
// is never read for another: batched and serial steps run at different
// widths, and a plan for one may differ numerically from a plan for another.
func TestServeTuneCacheRowCounts(t *testing.T) {
	dir := t.TempDir()
	host := serveTuneHost{DeviceName: "NVIDIA L4", ComputeCapability: "8.9", CUDAVersion: 13000, CUBLASLtVersion: 120900, WorkspaceBytes: 32 << 20}
	widths := mega.PadWidths(512)
	for i, m := range widths {
		e := serveTuneCacheEntry{Key: host.key(m, 2048, 8192, true, false, true, false), AlgoData: [8]uint64{uint64(m)}}
		if err := saveServeTuneCache(dir, e); err != nil {
			t.Fatal(err)
		}
		for _, other := range widths[:i] {
			got, ok := loadServeTuneCache(dir, host.key(other, 2048, 8192, true, false, true, false))
			if !ok || got.AlgoData[0] != uint64(other) || got.Key.M != other {
				t.Fatalf("load at %d rows after saving %d rows: %+v, %v", other, m, got, ok)
			}
		}
	}
	if _, ok := loadServeTuneCache(dir, host.key(3, 2048, 8192, true, false, true, false)); ok {
		t.Error("loaded a choice for 3 rows, a width nothing saved")
	}
}

func TestServeTuneAgrees(t *testing.T) {
	ref := []float32{1, -2, 4, 0}
	nan := float32(math.NaN())
	tests := []struct {
		name string
		got  []float32
		tol  float64
		want bool
	}{
		{"equal", []float32{1, -2, 4, 0}, 0, true},
		{"one ulp, exact", []float32{1, -2, math.Nextafter32(4, 5), 0}, 0, false},
		{"one ulp, loose", []float32{1, -2, math.Nextafter32(4, 5), 0}, 1e-3, true},
		{"within tolerance", []float32{1.003, -2, 4, 0}, 1e-3, true},
		{"beyond tolerance", []float32{1.005, -2, 4, 0}, 1e-3, false},
		{"NaN", []float32{1, -2, 4, nan}, 1, false},
		{"short", []float32{1, -2, 4}, 1, false},
	}
	for _, tt := range tests {
		if got := serveTuneAgrees(ref, tt.got, tt.tol); got != tt.want {
			t.Errorf("%s: serveTuneAgrees = %v, want %v", tt.name, got, tt.want)
		}
	}
	if serveTuneAgrees([]float32{1, nan}, []float32{1, nan}, 1) {
		t.Error("NaN in the reference agrees")
	}
	if serveTuneTolerance(true) != 0 {
		t.Errorf("fp8 tolerance %g, want 0", serveTuneTolerance(true))
	}
}

// TestServeTuneMatch checks the predicate autotuning accepts a candidate
// by: by default only output with the default's float32 bits, under
// serve.cublaslt_autotune_tolerance output within serveTuneTolerance.
func TestServeTuneMatch(t *testing.T) {
	ref := []float32{1, -2, 4, 0}
	nan := float32(math.NaN())
	ulp := []float32{1, -2, math.Nextafter32(4, 5), 0}
	negZero := []float32{1, -2, 4, float32(math.Copysign(0, -1))}
	tests := []struct {
		name       string
		fp8, exact bool
		ref, got   []float32
		want       bool
	}{
		{"bf16 equal", false, false, ref, ref, true},
		{"bf16 one ulp", false, false, ref, ulp, true},
		{"bf16 negative zero", false, false, ref, negZero, true},
		{"fp8 one ulp", true, false, ref, ulp, false},
		{"fp8 negative zero", true, false, ref, negZero, true},
		{"exact equal", false, true, ref, slices.Clone(ref), true},
		{"exact one ulp", false, true, ref, ulp, false},
		{"exact negative zero", false, true, ref, negZero, false},
		{"exact fp8 negative zero", true, true, ref, negZero, false},
		{"exact same NaN", false, true, []float32{1, nan}, []float32{1, nan}, true},
		{"exact short", false, true, ref, ref[:3], false},
	}
	for _, tt := range tests {
		if got := serveTuneMatch(tt.fp8, tt.exact)(tt.ref, tt.got); got != tt.want {
			t.Errorf("%s: serveTuneMatch(%v, %v) = %v, want %v", tt.name, tt.fp8, tt.exact, got, tt.want)
		}
	}
	// Tolerance-rule choices keep the paths they had before the exact rule.
	b, err := json.Marshal(serveTuneHost{}.key(1, 2, 3, false, false, true, false))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(b), "exact") {
		t.Errorf("tolerance key %s names exact", b)
	}
}

func TestServeTuneInput(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	codes := serveTuneInputFP8(1<<16, r)
	var signs [2]int
	for i, c := range codes {
		v := fp8E4M3Value(c)
		if math.IsNaN(float64(v)) {
			t.Fatalf("code %d is %#x, a NaN", i, c)
		}
		signs[c>>7]++
	}
	if signs[0] == 0 || signs[1] == 0 {
		t.Errorf("fp8 input signs %v, want both", signs)
	}
	for i, b := range serveTuneInputBF16(1<<16, r) {
		v := math.Float32frombits(uint32(b) << 16)
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("bf16 input %d is %v", i, v)
		}
	}
}

func TestServePlanMonotonicViolations(t *testing.T) {
	widths := []int{1, 2, 4, 8, 16}
	monotonic := map[int]time.Duration{
		1:  10 * time.Microsecond,
		2:  11 * time.Microsecond,
		4:  12 * time.Microsecond,
		8:  15 * time.Microsecond,
		16: 20 * time.Microsecond,
	}
	if got := servePlanMonotonicViolations("qkv", widths, monotonic); len(got) != 0 {
		t.Errorf("unexpected violations on monotonic map: %v", got)
	}

	nonMonotonic := map[int]time.Duration{
		1:  10 * time.Microsecond,
		2:  18 * time.Microsecond,
		4:  12 * time.Microsecond,
		8:  15 * time.Microsecond,
		16: 20 * time.Microsecond,
	}
	got := servePlanMonotonicViolations("qkv", widths, nonMonotonic)
	if len(got) != 1 {
		t.Fatalf("len(violations) = %d, want 1 (%v)", len(got), got)
	}
}

func TestDriverReleaseOf(t *testing.T) {
	for _, tt := range []struct{ in, want string }{
		{"NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  580.173.02  Release Build  (dvs-builder@U22-A24-5-4)  Tue Jun 23 08:34:19 UTC 2026\nGCC version:\n", "580.173.02"},
		{"NVRM version: NVIDIA UNIX x86_64 Kernel Module  550.54.15  Tue Mar  5 22:23:56 UTC 2024\n", "550.54.15"},
		{"NVRM version: unknown\n", ""},
		{"", ""},
	} {
		if got := driverReleaseOf([]byte(tt.in)); got != tt.want {
			t.Errorf("driverReleaseOf(%q) = %q, want %q", tt.in, got, tt.want)
		}
	}
}
