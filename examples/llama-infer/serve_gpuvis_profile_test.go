package main

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
)

func serveTPGPUVisProfileFixture(t *testing.T, rank serveTPGPUVisRank) (serveTPGPUVisObservedLaunch, serveTPGPUVisProfile) {
	t.Helper()
	read := func(name string) []byte {
		t.Helper()
		path := filepath.Join("..", "..", "nvidia", "x", "obs", "internal", "obsprofcore", "testdata", name)
		b, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	cubin, err := hex.DecodeString(strings.TrimSpace(string(read("kernels.cubin.hex"))))
	if err != nil {
		t.Fatal(err)
	}
	digest := fmt.Sprintf("%x", sha256.Sum256(cubin))
	id := serveTPGPUVisLaunch{
		CaptureID: rank.CaptureID, Device: rank.Device, Rank: rank.Rank, Ordinal: rank.Ordinal,
		CaptureStartNS: rank.StartNS, CaptureEndNS: rank.EndNS, Clock: "host_monotonic_ns",
		LaunchStartNS: rank.StartNS + 10, LaunchEndNS: rank.StartNS + 20, Process: 7, Context: 8, Stream: 9,
		Correlation: uint32(10 + rank.Rank), NativeStart: 1000, NativeEnd: 2000,
		Module: "m1", DriverModule: 3, Generation: 2, CubinSHA256: digest, Entry: "fill",
	}
	files := cudaprof.CodeFiles{Source: "kernels.cu", PTX: "kernels.ptx", CUBIN: "kernels.cubin", SASS: "kernels.sass"}
	code := &cudaprof.Capture{
		Files:   map[string][]byte{files.Source: read(files.Source), files.PTX: read(files.PTX), files.CUBIN: cubin, files.SASS: read(files.SASS)},
		Modules: []cudaprof.Module{{ID: id.Module, DriverID: id.DriverModule, Generation: id.Generation, ImageSHA256: digest, Code: files}},
	}
	d, err := sass.ParseString(string(code.Files[files.SASS]))
	if err != nil {
		t.Fatal(err)
	}
	fn := d.Function(id.Entry)
	if fn == nil || len(fn.Instructions) == 0 {
		t.Fatal("fixture missing fill instructions")
	}
	m, err := stallmap.Build(id.Entry, []limiter.PCSample{
		{Function: id.Entry, Offset: fn.Instructions[0].Address - fn.BaseAddress, Stalls: map[string]uint64{"selected": 3}},
	}, fn, cubin)
	if err != nil {
		t.Fatal(err)
	}
	return serveTPGPUVisObservedLaunch{Identity: id, Activity: cudaprof.ActivityRecord{
			Valid: true, Subtype: "kernel", Name: id.Entry, Process: id.Process, Context: id.Context, Stream: id.Stream, Correlation: id.Correlation,
			Start: id.NativeStart, End: id.NativeEnd, Device: uint32(id.Ordinal), ModuleID: id.DriverModule, ModuleSHA256: digest,
		}}, serveTPGPUVisProfile{
			Launch: id, Code: code, StallMap: m, Limiter: &limiter.Verdict{Kernel: id.Entry, Limiter: "memory"},
		}
}

func TestServeTPGPUVisProfileRequiresExactLaunch(t *testing.T) {
	rank := serveTPGPUVisRank{CaptureID: "live", Device: "cuda:abc", Rank: 1, Ordinal: 2, StartNS: 100, EndNS: 200}
	for _, tt := range []struct {
		name   string
		mutate func(*serveTPGPUVisObservedLaunch, *serveTPGPUVisProfile)
	}{
		{"other rank", func(_ *serveTPGPUVisObservedLaunch, p *serveTPGPUVisProfile) { p.Launch.Rank = 0 }},
		{"other device", func(o *serveTPGPUVisObservedLaunch, p *serveTPGPUVisProfile) {
			o.Identity.Device = "cuda:def"
			p.Launch = o.Identity
		}},
		{"other capture", func(_ *serveTPGPUVisObservedLaunch, p *serveTPGPUVisProfile) { p.Launch.CaptureID = "old" }},
		{"other window", func(_ *serveTPGPUVisObservedLaunch, p *serveTPGPUVisProfile) { p.Launch.CaptureEndNS-- }},
		{"launch crosses capture end", func(o *serveTPGPUVisObservedLaunch, p *serveTPGPUVisProfile) {
			o.Identity.LaunchEndNS = rank.EndNS + 1
			p.Launch = o.Identity
		}},
		{"other clock", func(o *serveTPGPUVisObservedLaunch, p *serveTPGPUVisProfile) {
			o.Identity.Clock = "globaltimer"
			p.Launch = o.Identity
		}},
		{"same symbol other launch", func(_ *serveTPGPUVisObservedLaunch, p *serveTPGPUVisProfile) { p.Launch.Correlation++ }},
		{"activity lacks module digest", func(o *serveTPGPUVisObservedLaunch, _ *serveTPGPUVisProfile) { o.Activity.ModuleSHA256 = "" }},
		{"other module generation", func(_ *serveTPGPUVisObservedLaunch, p *serveTPGPUVisProfile) { p.Code.Modules[0].Generation++ }},
		{"substituted cubin", func(_ *serveTPGPUVisObservedLaunch, p *serveTPGPUVisProfile) { p.Code.Files["kernels.cubin"][0] ^= 1 }},
		{"other stall binary", func(_ *serveTPGPUVisObservedLaunch, p *serveTPGPUVisProfile) {
			p.StallMap.CubinSHA256 = strings.Repeat("a", 64)
		}},
		{"other limiter entry", func(_ *serveTPGPUVisObservedLaunch, p *serveTPGPUVisProfile) { p.Limiter.Kernel = "other" }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			o, p := serveTPGPUVisProfileFixture(t, rank)
			tt.mutate(&o, &p)
			if got, err := rank.bindProfiles([]serveTPGPUVisObservedLaunch{o}, []serveTPGPUVisProfile{p}); err == nil || got != nil {
				t.Fatalf("accepted incompatible profile: %+v, %v", got, err)
			}
		})
	}
	o, p := serveTPGPUVisProfileFixture(t, rank)
	if got, err := rank.bindProfiles(nil, []serveTPGPUVisProfile{p}); err == nil || got != nil {
		t.Fatal("profile was accepted without an owner-observed launch")
	}
	dup := o
	dup.Identity.LaunchStartNS++
	if got, err := rank.bindProfiles([]serveTPGPUVisObservedLaunch{o, dup}, []serveTPGPUVisProfile{p}); err == nil || got != nil {
		t.Fatal("accepted ambiguous launch mappings")
	}
	got, err := rank.bindProfiles([]serveTPGPUVisObservedLaunch{o}, []serveTPGPUVisProfile{p})
	if err != nil || len(got) != 1 || got[0].CubinSHA256 != o.Identity.CubinSHA256 || got[0].StallMap.TotalSamples != 3 || got[0].Limiter == nil {
		t.Fatalf("matching profile = %+v, %v", got, err)
	}
}
