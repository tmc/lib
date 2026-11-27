package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func TestPrepareTPGPUVisPublisher(t *testing.T) {
	const session = "000102030405060708090a0b0c0d0e0f"
	const device = "cuda:000102030405060708090a0b0c0d0e10"
	rank := serveTPGPUVisRank{CaptureID: "capture", Device: device, Ordinal: 3, StartNS: 100, EndNS: 200}
	_, p := serveTPGPUVisProfileFixture(t, rank)
	c := p.Code
	c.Code = c.Modules[0].Code
	c.Profile = &profile.Profile{SampleType: []*profile.ValueType{{Type: "gpu_time", Unit: "nanoseconds"}}}
	var data bytes.Buffer
	if err := cudaprof.Write(&data, c); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "capture.pprof")
	if err := os.WriteFile(path, data.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	inv := cuptix.ReasonInventory{CUPTIVersion: 130001, Reasons: []cuptix.StallReason{
		{Index: 2, Name: "selected"}, {Index: 4, Name: "long_scoreboard"},
	}}
	inventory := filepath.Join(dir, "inventory.json")
	encodedInventory, err := json.Marshal(inv)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(inventory, encodedInventory, 0600); err != nil {
		t.Fatal(err)
	}

	args := []string{"-capture", path, "-module", p.Launch.Module, "-inventory", inventory,
		"-session", session, "-device", device, "-ordinal", "3", "-out-dir", dir}
	if err := runPrepareTPGPUVisPublisher(args); err == nil {
		t.Fatal("accepted the fixture without a ServeEmbed entry")
	}
	args = append(args, "-entry", "fill")
	if err := runPrepareTPGPUVisPublisher(args); err != nil {
		t.Fatal(err)
	}
	path = filepath.Join(dir, "publisher.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var cfg serveTPGPUVisPublisherConfig
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	if err := cfg.validate(); err != nil {
		t.Fatal(err)
	}
	if cfg.CubinSHA256 != p.Launch.CubinSHA256 || cfg.Generation != p.Launch.Generation ||
		cfg.Module != p.Launch.Module || cfg.DriverModule != p.Launch.DriverModule || cfg.Session != session || cfg.Device != device ||
		cfg.Rank != 0 || cfg.Ordinal != 3 || cfg.Entry != "fill" || !reflect.DeepEqual(cfg.ReasonIDs, []uint32{2, 4}) {
		t.Fatalf("unexpected config identity: %+v", cfg)
	}
	source, err := newServeTPGPUVisSource(dir, session, 7, 1, rank)
	if err != nil {
		t.Fatal(err)
	}
	if err := cfg.validateBinding(source); err == nil {
		t.Fatal("accepted a non-embedding fixture for the live publisher")
	}
	wrong := cfg
	wrong.Source = []byte("different CUDA source")
	if err := wrong.validate(); err == nil {
		t.Fatal("accepted changed source bytes")
	}
	wrong = cfg
	wrong.Session = strings.Repeat("0", 32)
	if err := wrong.validate(); err == nil {
		t.Fatal("accepted a zero injector session")
	}
	wrong = cfg
	wrong.Inventory.Reasons = append([]cuptix.StallReason(nil), inv.Reasons...)
	wrong.Inventory.Reasons[1].Index = 2
	if err := wrong.validate(); err == nil {
		t.Fatal("accepted duplicated native reason identity")
	}
	counterDir := t.TempDir()
	counterArgs := []string{"-capture", filepath.Join(dir, "capture.pprof"), "-module", p.Launch.Module,
		"-counter-only", "-session", session, "-device", device, "-ordinal", "3", "-out-dir", counterDir, "-entry", "fill"}
	if err := runPrepareTPGPUVisPublisher(append(counterArgs, "-inventory", inventory)); err == nil {
		t.Fatal("accepted PC inventory in counter-only mode")
	}
	if err := runPrepareTPGPUVisPublisher(counterArgs); err != nil {
		t.Fatal(err)
	}
	counterConfig, err := os.ReadFile(filepath.Join(counterDir, "publisher.json"))
	if err != nil {
		t.Fatal(err)
	}
	var counter serveTPGPUVisPublisherConfig
	if err := json.Unmarshal(counterConfig, &counter); err != nil || !counter.CounterOnly || counter.Period != 0 ||
		len(counter.ReasonIDs) != 0 || counter.CubinSHA256 != p.Launch.CubinSHA256 {
		t.Fatalf("counter publisher config = %+v, %v", counter, err)
	}
	c.Files[c.Modules[0].Code.CUBIN][0] ^= 1
	if _, err := prepareTPGPUVisPublisher(c, p.Launch.Module, "fill", session, device, 3, 15, inv); err == nil {
		t.Fatal("accepted altered retained CUBIN bytes")
	}
	if err := runPrepareTPGPUVisPublisher(args); err == nil {
		t.Fatal("overwrote an existing publisher.json")
	}
	after, err := os.ReadFile(path)
	if err != nil || !bytes.Equal(raw, after) {
		t.Fatalf("publisher.json changed during refused overwrite: %v", err)
	}
}

func TestPrepareTPGPUVisPublisherRejectsLiveInventoryDrift(t *testing.T) {
	want := cuptix.ReasonInventory{CUPTIVersion: 130001, Reasons: []cuptix.StallReason{
		{Index: 17, Name: "selected"},
	}}
	reordered := cuptix.ReasonInventory{CUPTIVersion: 130001, Reasons: []cuptix.StallReason{
		{Index: 17, Name: "long_scoreboard"},
	}}
	s := &serveTPGPUVisSource{}
	err := s.sealReportedPhase(serveTPGPUVisPublisherConfig{Inventory: want}, cuptix.PhaseRequest{},
		cuptix.PhaseReport{Info: cuptix.Info{Inventory: reordered}}, time.Time{}, time.Time{})
	if err == nil || !strings.Contains(err.Error(), "actual CUPTI reason inventory differs") || s.pending != nil {
		t.Fatalf("same-ID inventory drift produced a pending profile: %v", err)
	}
}
