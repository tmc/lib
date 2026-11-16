package devicetable

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

// gb10Facts returns the record cmd/cudadevicetable -measure wrote on a GB10.
func gb10Facts(t testing.TB) Facts {
	t.Helper()
	data, err := os.ReadFile("testdata/facts-gb10.json")
	if err != nil {
		t.Fatal(err)
	}
	f, err := DecodeFacts(data)
	if err != nil {
		t.Fatal(err)
	}
	return f
}

// unlistedFacts returns the GB10 record relabelled as a device the table
// does not list, at a compute capability cc.
func unlistedFacts(t testing.TB, name, cc string) Facts {
	t.Helper()
	f := gb10Facts(t)
	f.Device.Name = name
	f.Device.ComputeCapability = cc
	f.Device.Architecture = "sm_" + strings.ReplaceAll(cc, ".", "")
	attrs := map[string]Value{}
	for k, v := range f.Attributes {
		attrs[k] = v
	}
	v := attrs["multiprocessorCount"]
	v.Value = 40
	attrs["multiprocessorCount"] = v
	f.Attributes = attrs
	sweep := append([]ReadPoint(nil), f.StreamRead.Sweep...)
	for i := range sweep {
		sweep[i].SMs = 40
	}
	s := *f.StreamRead
	s.Sweep = sweep
	f.StreamRead = &s
	hs := append([]HostMapping(nil), f.HostMappings...)
	for i := range hs {
		if hs[i].Read != nil {
			r := *hs[i].Read
			r.SMs = 40
			hs[i].Read = &r
		}
	}
	f.HostMappings = hs
	if err := f.Validate(); err != nil {
		t.Fatal(err)
	}
	return f
}

// supply registers fs for the test.
func supply(t testing.TB, fs ...Facts) {
	t.Helper()
	for _, f := range fs {
		if err := Register(f); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { Unregister(f) })
	}
}

func TestFactsRoundTrip(t *testing.T) {
	data, err := os.ReadFile("testdata/facts-gb10.json")
	if err != nil {
		t.Fatal(err)
	}
	f, err := DecodeFacts(data)
	if err != nil {
		t.Fatal(err)
	}
	out, err := f.Encode()
	if err != nil {
		t.Fatal(err)
	}
	if string(out) != string(data) {
		t.Error("encoding the decoded GB10 record does not reproduce the file")
	}
	g, err := DecodeFacts(out)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(f, g) {
		t.Error("the record changed across encode and decode")
	}
	if f.SMs() != 48 || f.Device.Name != "NVIDIA GB10" {
		t.Errorf("GB10 record: %s with %d SMs", f.Device.Name, f.SMs())
	}
}

// edit returns the GB10 record's JSON with fn applied to its decoded form.
func edit(t *testing.T, fn func(m map[string]any)) []byte {
	t.Helper()
	data, err := os.ReadFile("testdata/facts-gb10.json")
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err := json.Unmarshal(data, &m); err != nil {
		t.Fatal(err)
	}
	fn(m)
	out, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func TestDecodeFactsRejects(t *testing.T) {
	sub := func(m map[string]any, keys ...string) map[string]any {
		for _, k := range keys {
			m = m[k].(map[string]any)
		}
		return m
	}
	mapping := func(m map[string]any, i int) map[string]any {
		return m["host_mappings"].([]any)[i].(map[string]any)
	}
	tests := []struct {
		name string
		fn   func(m map[string]any)
		want string
	}{
		{"a later version", func(m map[string]any) { m["version"] = 2 }, "version 2, want 1"},
		{"no version", func(m map[string]any) { delete(m, "version") }, "version 0"},
		{"an unknown field", func(m map[string]any) { m["sm_count"] = 48 }, "unknown field"},
		{"no device name", func(m map[string]any) { sub(m, "device")["name"] = " " }, "no device name"},
		{"architecture of another capability", func(m map[string]any) { sub(m, "device")["architecture"] = "sm_120" }, "is not compute capability 12.1"},
		{"a malformed capability", func(m map[string]any) { sub(m, "device")["compute_capability"] = "12" }, "compute capability"},
		{"no tool", func(m map[string]any) { delete(sub(m, "conditions"), "tool") }, "no tool"},
		{"no date", func(m map[string]any) { sub(m, "conditions")["date"] = "0001-01-01T00:00:00Z" }, "no date"},
		{"a timing with no commit", func(m map[string]any) { delete(sub(m, "conditions"), "commit") }, "needs the commit"},
		{"a timing with no driver version", func(m map[string]any) { delete(sub(m, "conditions"), "cuda_driver") }, "needs the commit"},
		{"no SM count", func(m map[string]any) { delete(sub(m, "attributes"), "multiprocessorCount") }, "SM count is required"},
		{"a zero SM count", func(m map[string]any) { sub(m, "attributes", "multiprocessorCount")["value"] = 0 }, "0 SMs"},
		{"a hand-entered attribute", func(m map[string]any) {
			sub(m, "attributes")["warpSize"] = map[string]any{"value": 32, "source": "unverified", "note": "datasheet"}
		}, "holds only what was read"},
		{"an attribute with no instrument", func(m map[string]any) { delete(sub(m, "attributes", "warpSize"), "instrument") }, "want a driver.DevAttr"},
		{"zero for unmeasured memory", func(m map[string]any) { sub(m, "memory")["total_bytes"] = 0 }, "omit the section"},
		{"memory with no instrument", func(m map[string]any) { delete(sub(m, "memory"), "instrument") }, "names no instrument"},
		{"more free than total", func(m map[string]any) { sub(m, "memory")["free_bytes"] = 1 << 50 }, "bytes free of"},
		{"a buffer in other units than memory", func(m map[string]any) {
			sub(m, "memory")["total_bytes"] = 127 << 10
			delete(sub(m, "memory"), "free_bytes")
		}, "the units disagree"},
		{"a zero stream rate", func(m map[string]any) { sub(m, "stream_read")["gbps"] = 0 }, "not the best full-device median"},
		{"a headline above its sweep", func(m map[string]any) { sub(m, "stream_read")["gbps"] = 273.0 }, "not the best full-device median"},
		{"an empty sweep", func(m map[string]any) { sub(m, "stream_read")["sweep"] = []any{} }, "empty sweep"},
		{"a sweep with no full-device point", func(m map[string]any) {
			for _, p := range sub(m, "stream_read")["sweep"].([]any) {
				p.(map[string]any)["sms"] = 8
			}
		}, "no point on all 48 SMs"},
		{"a point with a zero rate", func(m map[string]any) {
			sub(m, "stream_read")["sweep"].([]any)[0].(map[string]any)["min_gbps"] = 0
		}, "rate 0 GB/s"},
		{"a point out of order", func(m map[string]any) {
			sub(m, "stream_read")["sweep"].([]any)[0].(map[string]any)["min_gbps"] = 999.0
		}, "out of order"},
		{"a point with no runs", func(m map[string]any) {
			sub(m, "stream_read")["sweep"].([]any)[0].(map[string]any)["runs"] = 0
		}, "0 runs"},
		{"a stream read with no method", func(m map[string]any) { delete(sub(m, "stream_read"), "method") }, "no method or residency"},
		{"an empty mappings section", func(m map[string]any) { m["host_mappings"] = []any{} }, "omit the section"},
		{"an unknown mapping mode", func(m map[string]any) { mapping(m, 0)["mode"] = "pinned" }, `mode "pinned"`},
		{"a mode probed twice", func(m map[string]any) { mapping(m, 1)["mode"] = "registered" }, "two registered"},
		{"a failure with no status", func(m map[string]any) { delete(mapping(m, 0), "status") }, "with no status"},
		{"a failure with no stage", func(m map[string]any) { delete(mapping(m, 0), "stage") }, `failed at stage ""`},
		{"a failure with a read rate", func(m map[string]any) { mapping(m, 0)["read"] = mapping(m, 1)["read"] }, "but records a read rate"},
		{"a pass that records a failure", func(m map[string]any) { mapping(m, 1)["status"] = "x"; mapping(m, 1)["stage"] = "readback" }, "works but records a failure"},
		{"a mapping of no bytes", func(m map[string]any) { mapping(m, 1)["bytes"] = 0 }, "of 0 bytes"},
		{"a mapped read on some SMs", func(m map[string]any) { mapping(m, 1)["read"].(map[string]any)["sms"] = 8 }, "on 8 of 48 SMs"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := DecodeFacts(edit(t, tt.fn))
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("DecodeFacts error = %v, want one mentioning %q", err, tt.want)
			}
		})
	}
	if _, err := DecodeFacts(edit(t, func(map[string]any) {})); err != nil {
		t.Errorf("the unedited record does not decode: %v", err)
	}
}

// TestFactsAbsentIsNotZero checks that a record with a section left out is
// valid and encodes without the section, so that absence survives a round
// trip and no reader meets a zero in its place.
func TestFactsAbsentIsNotZero(t *testing.T) {
	data := edit(t, func(m map[string]any) {
		delete(m, "memory")
		delete(m, "stream_read")
		delete(m, "host_mappings")
	})
	f, err := DecodeFacts(data)
	if err != nil {
		t.Fatal(err)
	}
	if f.Memory != nil || f.StreamRead != nil || f.HostMappings != nil {
		t.Fatalf("absent sections decoded as present: %+v %+v %+v", f.Memory, f.StreamRead, f.HostMappings)
	}
	if _, ok := f.Mapping(ModeRegistered); ok {
		t.Error("Mapping reports a probe the record does not hold")
	}
	out, err := f.Encode()
	if err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"memory", "stream_read", "host_mappings", "free_bytes"} {
		if strings.Contains(string(out), `"`+key+`"`) {
			t.Errorf("encoded record has a %s key for a section that was not measured", key)
		}
	}
}

func TestBuiltinFacts(t *testing.T) {
	fs := BuiltinFacts()
	if len(fs) != 1 {
		t.Fatalf("%d built-in records, want 1: the embedded table holds one probe", len(fs))
	}
	f := fs[0]
	if err := f.Validate(); err != nil {
		t.Fatal(err)
	}
	if _, err := f.Encode(); err != nil {
		t.Fatalf("a built-in row does not encode as a record: %v", err)
	}
	a, _ := Lookup("sm_121")
	if f.Device.Name != a.Probe.Device || f.SMs() != 48 {
		t.Errorf("built-in record is %s with %d SMs", f.Device.Name, f.SMs())
	}
	if f.Memory != nil || f.StreamRead != nil || f.HostMappings != nil {
		t.Error("a built-in record claims a measurement the embedded probe did not make")
	}
	for name, v := range f.Attributes {
		if b := a.Attributes[name]; b.Value != v.Value || b.Source != Probed {
			t.Errorf("%s = %d, the embedded table has %d (%s)", name, v.Value, b.Value, b.Source)
		}
	}
	// regAllocationUnit is hand-entered and l2CacheSize was not read
	// through a driver attribute; neither is a fact of this kind.
	for _, name := range []string{"regAllocationUnit", "smemAllocationUnit", "l2CacheSize"} {
		if _, ok := f.Attributes[name]; ok {
			t.Errorf("built-in record holds %s, which no driver attribute produced", name)
		}
	}
}

// TestGB10RecordAgainstBuiltin checks that the measured GB10 record and
// the built-in GB10 row do not disagree: the record's read rate fills the
// achieved field the row leaves unknown, and the row's cited peak stays.
func TestGB10RecordAgainstBuiltin(t *testing.T) {
	f := gb10Facts(t)
	if diffs := f.Compare(); len(diffs) != 0 {
		t.Fatalf("differences = %v, want none", diffs)
	}
	p, err := f.Profile()
	if err != nil {
		t.Fatal(err)
	}
	if p.MemoryGBps.Value != 273 || p.MemoryGBps.Source != Unverified || !strings.Contains(p.MemoryGBps.Note, "datasheet peak, not a measurement") {
		t.Errorf("peak = %+v, want the datasheet's 273", p.MemoryGBps)
	}
	if r := p.MemoryReadGBps; r.Value != 234 || r.Source != Probed || r.Instrument != streamInstrument || !strings.Contains(r.Note, "measured") {
		t.Errorf("achieved read = %+v, want the record's 234 via %s", r, streamInstrument)
	}
	if got := unlistedFacts(t, "NVIDIA Test Device", "13.9").Compare(); len(got) != 0 {
		t.Errorf("a device the table does not hold differs from it: %v", got)
	}
}

func TestSuppliedRecordOverridesBuiltin(t *testing.T) {
	before, err := LookupProfile("GB10")
	if err != nil {
		t.Fatal(err)
	}
	if before.MemoryGBps.Value != 273 || before.MemoryGBps.Source != Unverified || before.SMs.Source != Probed {
		t.Fatalf("built-in GB10 = %+v", before)
	}
	f := gb10Facts(t)
	// A record that disagrees with the built-in probe, to tell which wins.
	v := f.Attributes["maxBlocksPerMultiprocessor"]
	v.Value = 16
	f.Attributes["maxBlocksPerMultiprocessor"] = v
	supply(t, f)

	for _, lookup := range []func() (Profile, error){
		func() (Profile, error) { return LookupProfile("NVIDIA GB10") },
		func() (Profile, error) { return LookupProfile("sm_121a") },
		func() (Profile, error) { return LookupDevice("NVIDIA GB10", 12, 1) },
		func() (Profile, error) { return LookupDeviceName("NVIDIA GB10") },
	} {
		p, err := lookup()
		if err != nil {
			t.Fatal(err)
		}
		if p.Product != "GB10" || p.Target != "sm_121a" {
			t.Errorf("profile = %s/%s", p.Target, p.Product)
		}
		if p.MemoryGBps != before.MemoryGBps {
			t.Errorf("memory bandwidth = %+v, want the cited peak %+v", p.MemoryGBps, before.MemoryGBps)
		}
		if p.MemoryReadGBps.Value != 234 || p.MemoryReadGBps.Source != Probed {
			t.Errorf("achieved read = %+v, want the record's 234 GB/s", p.MemoryReadGBps)
		}
		if p.BlocksPerSM.Value != 16 {
			t.Errorf("blocks per SM = %d, want the record's 16 over the built-in probe's 24", p.BlocksPerSM.Value)
		}
		// What the record did not measure stays as built in.
		if p.TMEMPerSM != before.TMEMPerSM || p.NVLinkGBps != before.NVLinkGBps || p.ClusterSize != before.ClusterSize {
			t.Errorf("unmeasured values changed: %+v", p)
		}
		if err := p.Validate(); err != nil {
			t.Error(err)
		}
		// GB10's datasheet row and probe record all but these; the probe
		// gives its L2 size and the record its memory size.
		want := []string{"coldCodeFromL2Ns", "coldCodeFromMemoryNs", "hostToDeviceBandwidthGBps", "hostToDeviceRemoteBandwidthGBps", "peerBandwidthGBps"}
		if u := p.Unknown(); !reflect.DeepEqual(u, want) {
			t.Errorf("a listed product has unknown values %v, want %v", u, want)
		}
	}
	a, ok := Lookup("sm_121")
	if !ok || a.Attributes["maxBlocksPerMultiprocessor"].Value != 16 {
		t.Errorf("Lookup(sm_121) blocks per SM = %d, want the record's 16", a.Attributes["maxBlocksPerMultiprocessor"].Value)
	}
	if v := a.Attributes["regAllocationUnit"]; v.Source != Unverified || v.Value != 256 {
		t.Errorf("Lookup(sm_121) lost the built-in value the record does not hold: %+v", v)
	}
	// Another product of the same target is not the record's device.
	if p, _ := LookupProfile("RTX 5090"); p.SMs.Value != 170 || p.MemoryGBps.Value != 1792 {
		t.Errorf("RTX 5090 took a GB10 record's values: %+v", p)
	}

	Unregister(f)
	after, err := LookupProfile("GB10")
	if err != nil {
		t.Fatal(err)
	}
	if after != before {
		t.Errorf("after Unregister GB10 = %+v, want the built-in %+v", after, before)
	}
}

func TestNewestSuppliedRecordWins(t *testing.T) {
	older, newer := gb10Facts(t), gb10Facts(t)
	older.Conditions.Date = newer.Conditions.Date.Add(-24 * time.Hour)
	for _, f := range []*Facts{&older, &newer} {
		attrs := map[string]Value{}
		for k, v := range f.Attributes {
			attrs[k] = v
		}
		f.Attributes = attrs
	}
	v := older.Attributes["maxBlocksPerMultiprocessor"]
	v.Value = 8
	older.Attributes["maxBlocksPerMultiprocessor"] = v
	for _, order := range [][]Facts{{older, newer}, {newer, older}} {
		supply(t, order...)
		p, err := LookupProfile("GB10")
		if err != nil {
			t.Fatal(err)
		}
		if p.BlocksPerSM.Value != 24 {
			t.Errorf("blocks per SM = %d, want the newer record's 24", p.BlocksPerSM.Value)
		}
		recs, err := Supplied()
		if err != nil || len(recs) != 1 {
			t.Errorf("Supplied = %d records, %v; want one per device", len(recs), err)
		}
		Unregister(older)
	}
}

func TestSuppliedRecordAddsAnUnlistedProduct(t *testing.T) {
	const name = "NVIDIA Test Device"
	if _, err := LookupProfile(name); !errors.Is(err, ErrUnknownDevice) {
		t.Fatalf("LookupProfile of an unlisted device = %v, want ErrUnknownDevice", err)
	}
	if _, err := LookupDeviceName(name); !errors.Is(err, ErrUnknownDevice) {
		t.Fatalf("LookupDeviceName of an unlisted device = %v, want ErrUnknownDevice", err)
	}
	if _, err := LookupDevice(name, 13, 9); !errors.Is(err, ErrUnknownDevice) {
		t.Fatalf("LookupDevice at an unlisted capability = %v, want ErrUnknownDevice", err)
	}
	if _, err := LookupFacts(name, 13, 9); !errors.Is(err, ErrUnknownDevice) {
		t.Fatalf("LookupFacts of an unlisted device = %v, want ErrUnknownDevice", err)
	}
	if _, ok := Lookup("sm_139"); ok {
		t.Fatal("Lookup(sm_139) found a record nobody supplied")
	}

	t.Run("unlisted target", func(t *testing.T) {
		f := unlistedFacts(t, name, "13.9")
		supply(t, f)
		for _, lookup := range []func() (Profile, error){
			func() (Profile, error) { return LookupProfile(name) },
			func() (Profile, error) { return LookupProfile("sm_139a") },
			func() (Profile, error) { return LookupDevice(name, 13, 9) },
			func() (Profile, error) { return LookupDeviceName(name) },
		} {
			p, err := lookup()
			if err != nil {
				t.Fatal(err)
			}
			if p.Target != "sm_139a" || p.Product != "Test Device" {
				t.Errorf("profile = %s/%s", p.Target, p.Product)
			}
			if p.SMs.Value != 40 || p.SMs.Source != Probed || p.SharedPerBlockOptin.Value != 101376 || p.MemoryReadGBps.Value != 234 {
				t.Errorf("profile = %+v, want the record's values", p)
			}
			// Nothing measured these and no listed product shares the
			// target, so they are unknown, not zero-with-a-reason.
			want := []string{"clusterSize", "clusterSizeOptin", "coldCodeFromL2Ns", "coldCodeFromMemoryNs", "hostToDeviceBandwidthGBps", "hostToDeviceRemoteBandwidthGBps", "l2CacheSize", "memoryBandwidthGBps", "nvlinkBandwidthGBps", "nvlinkGeneration", "peerBandwidthGBps", "tensorMemoryPerMultiprocessor"}
			if got := p.Unknown(); !reflect.DeepEqual(got, want) {
				t.Errorf("unknown values = %v, want %v", got, want)
			}
			if p.TMEMPerSM.Source != Unknown || p.TMEMPerSM.Value != 0 || p.TMEMPerSM.Note == "" {
				t.Errorf("TMEM = %+v", p.TMEMPerSM)
			}
			if err := p.Validate(); err != nil {
				t.Error(err)
			}
		}
		if got, err := LookupFacts("nvidia  test device", 13, 9); err != nil || got.SMs() != 40 {
			t.Errorf("LookupFacts = %d SMs, %v", got.SMs(), err)
		}
		a, ok := Lookup("sm_139a")
		if !ok || a.Probe == nil || a.Probe.Device != name {
			t.Fatalf("Lookup(sm_139a) = %+v, %v", a, ok)
		}
		if n, err := a.ProbedAttr("maxSharedMemoryPerBlockOptin"); err != nil || n != 101376 {
			t.Errorf("ProbedAttr = %d, %v", n, err)
		}
		found := false
		for _, n := range ProfileNames() {
			found = found || n == "Test Device"
		}
		if !found {
			t.Error("ProfileNames does not list the supplied product")
		}
		// LookupDevice's rule for a name it does not know is unchanged:
		// the target's products agree, there being one, so another
		// sm_139 device is answered with that product's profile, and
		// Product says whose it is.
		if p, err := LookupDevice("NVIDIA Other Device", 13, 9); err != nil || p.Product != "Test Device" {
			t.Errorf("another sm_139 device = %q, %v", p.Product, err)
		}
	})

	t.Run("listed target", func(t *testing.T) {
		supply(t, unlistedFacts(t, name, "10.0"))
		p, err := LookupDevice(name, 10, 0)
		if err != nil {
			t.Fatal(err)
		}
		if p.Target != "sm_100a" || p.Product != "Test Device" || p.SMs.Value != 40 {
			t.Errorf("profile = %s/%s with %d SMs", p.Target, p.Product, p.SMs.Value)
		}
		// B200 and GB200 agree on these, so the record's product takes
		// them, marked as not measured.
		if p.TMEMPerSM.Value != 256<<10 || p.TMEMPerSM.Source != Unverified || !strings.Contains(p.TMEMPerSM.Note, "not measured") || !strings.Contains(p.TMEMPerSM.Note, "B200, GB200") {
			t.Errorf("TMEM = %+v", p.TMEMPerSM)
		}
		if p.NVLinkGBps.Value != 1800 || p.ClusterSizeOptin.Value != 16 {
			t.Errorf("NVLink %d, cluster %d", p.NVLinkGBps.Value, p.ClusterSizeOptin.Value)
		}
		// Only what neither the record nor a listed product records.
		want := []string{"coldCodeFromL2Ns", "coldCodeFromMemoryNs", "hostToDeviceBandwidthGBps", "hostToDeviceRemoteBandwidthGBps", "l2CacheSize", "memoryBandwidthGBps", "peerBandwidthGBps"}
		if u := p.Unknown(); !reflect.DeepEqual(u, want) {
			t.Errorf("unknown values = %v, want %v", u, want)
		}
		// The target now has a product that differs from the listed
		// two, so the target's own profile no longer gives an SM count.
		if tp, err := LookupProfile("sm_100a"); err != nil || tp.Product != "" || tp.SMs.Known() || !tp.TMEMPerSM.Known() {
			t.Errorf("sm_100a = %q, SMs %+v, TMEM %+v, %v", tp.Product, tp.SMs, tp.TMEMPerSM, err)
		}
		// With a third sm_100a product of another bandwidth, an unnamed
		// sm_100a device is no longer answered as a B200.
		if p, err := LookupDevice("", 10, 0); err == nil {
			t.Errorf("an unnamed sm_100a device got %s; want an error, since the products now differ in bandwidth", p.Product)
		}
	})

	t.Run("products of the target differ", func(t *testing.T) {
		supply(t, unlistedFacts(t, name, "9.0"))
		p, err := LookupDevice(name, 9, 0)
		if err != nil {
			t.Fatal(err)
		}
		// H200 and H100 PCIe differ in NVLink bandwidth.
		if p.NVLinkGBps.Source != Unknown {
			t.Errorf("NVLink = %+v, want unknown: the listed sm_90a products differ", p.NVLinkGBps)
		}
		if p.ClusterSizeOptin.Value != 16 || p.ClusterSizeOptin.Source != Unverified {
			t.Errorf("cluster size = %+v", p.ClusterSizeOptin)
		}
	})
}

// TestIncompleteRecordIsRefusedNotReplaced checks that a record too thin
// to describe an unlisted product is an error for that product, and that
// the lookup does not fall back to another product's values.
func TestIncompleteRecordIsRefusedNotReplaced(t *testing.T) {
	const name = "NVIDIA Test Device"
	for _, tt := range []struct {
		name string
		edit func(*Facts)
		want string
	}{
		{"no stream read", func(f *Facts) { f.StreamRead = nil }, "no device-resident stream read"},
		{"no shared memory limit", func(f *Facts) { delete(f.Attributes, "maxSharedMemoryPerBlockOptin") }, "has no maxSharedMemoryPerBlockOptin"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			f := unlistedFacts(t, name, "10.0")
			tt.edit(&f)
			if _, err := f.Profile(); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("Profile error = %v, want one mentioning %q", err, tt.want)
			}
			supply(t, f)
			// Without the record this lookup answers as a B200.
			for _, lookup := range []func() (Profile, error){
				func() (Profile, error) { return LookupDevice(name, 10, 0) },
				func() (Profile, error) { return LookupProfile(name) },
				func() (Profile, error) { return LookupDeviceName(name) },
			} {
				if p, err := lookup(); err == nil || !strings.Contains(err.Error(), tt.want) {
					t.Errorf("lookup = %s, %v; want the record's refusal", p.Product, err)
				}
			}
			// The record still answers what it can.
			if got, err := LookupFacts(name, 10, 0); err != nil || got.SMs() != 40 {
				t.Errorf("LookupFacts = %d SMs, %v", got.SMs(), err)
			}
		})
	}
	// A listed product needs neither: its datasheet row fills the gaps.
	f := gb10Facts(t)
	f.StreamRead = nil
	p, err := f.Profile()
	if err != nil {
		t.Fatal(err)
	}
	if p.MemoryGBps.Value != 273 || p.MemoryGBps.Source != Unverified {
		t.Errorf("memory bandwidth = %+v, want the datasheet value kept", p.MemoryGBps)
	}
}

func TestRegisterRefusesAnInvalidRecord(t *testing.T) {
	f := gb10Facts(t)
	f.Version = 2
	if err := Register(f); err == nil {
		t.Fatal("Register accepted a record of another version")
	}
	if recs, _ := Supplied(); len(recs) != 0 {
		t.Errorf("%d records supplied after a refused Register", len(recs))
	}
}

// resetEnv makes the next lookup read $CUDADEVICETABLE_FACTS again, and
// restores the unread state when the test ends.
func resetEnv(t *testing.T, value string) {
	t.Helper()
	t.Setenv(FactsEnv, value)
	clear := func() {
		supplied.mu.Lock()
		supplied.envRead, supplied.env, supplied.envErr = false, nil, nil
		supplied.mu.Unlock()
	}
	clear()
	t.Cleanup(clear)
}

func TestFactsFromEnvironment(t *testing.T) {
	dir := t.TempDir()
	write := func(name string, f Facts) string {
		data, err := f.Encode()
		if err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, data, 0o644); err != nil {
			t.Fatal(err)
		}
		return path
	}
	file := write("one.json", unlistedFacts(t, "NVIDIA Test Device", "13.9"))
	write("more/a.json", unlistedFacts(t, "NVIDIA Other Device", "13.9"))
	write("more/b.json", gb10Facts(t))
	if err := os.WriteFile(filepath.Join(dir, "more", "notes.txt"), []byte("not a record"), 0o644); err != nil {
		t.Fatal(err)
	}

	t.Run("file and directory", func(t *testing.T) {
		resetEnv(t, file+string(os.PathListSeparator)+filepath.Join(dir, "more"))
		recs, err := Supplied()
		if err != nil || len(recs) != 3 {
			t.Fatalf("Supplied = %d records, %v; want 3", len(recs), err)
		}
		if p, err := LookupDevice("NVIDIA Other Device", 13, 9); err != nil || p.Product != "Other Device" {
			t.Errorf("LookupDevice = %s, %v", p.Product, err)
		}
		if p, err := LookupProfile("GB10"); err != nil || p.MemoryReadGBps.Value != 234 {
			t.Errorf("GB10 achieved read = %d, %v; want the supplied 234", p.MemoryReadGBps.Value, err)
		}
	})
	t.Run("unset", func(t *testing.T) {
		resetEnv(t, "")
		if recs, err := Supplied(); err != nil || len(recs) != 0 {
			t.Errorf("Supplied = %d records, %v", len(recs), err)
		}
		if p, err := LookupProfile("GB10"); err != nil || p.MemoryGBps.Value != 273 {
			t.Errorf("GB10 memory bandwidth = %d, %v; want the built-in 273", p.MemoryGBps.Value, err)
		}
	})
	t.Run("a record that does not validate", func(t *testing.T) {
		bad := filepath.Join(dir, "bad.json")
		if err := os.WriteFile(bad, edit(t, func(m map[string]any) { m["version"] = 9 }), 0o644); err != nil {
			t.Fatal(err)
		}
		resetEnv(t, file+string(os.PathListSeparator)+bad)
		// A record the operator supplied must not be dropped in favour of
		// a built-in row: every lookup that can say so does.
		for name, err := range map[string]error{
			"Supplied":         second(Supplied()),
			"LookupProfile":    second(LookupProfile("GB10")),
			"LookupDevice":     second(LookupDevice("NVIDIA GB10", 12, 1)),
			"LookupDeviceName": second(LookupDeviceName("NVIDIA GB10")),
			"LookupFacts":      second(LookupFacts("NVIDIA GB10", 12, 1)),
		} {
			if err == nil || !strings.Contains(err.Error(), "bad.json") || !strings.Contains(err.Error(), "version 9") {
				t.Errorf("%s error = %v, want the bad record named", name, err)
			}
		}
	})
	t.Run("a path that does not exist", func(t *testing.T) {
		resetEnv(t, filepath.Join(dir, "missing.json"))
		if _, err := LookupProfile("GB10"); err == nil || !strings.Contains(err.Error(), "$"+FactsEnv) {
			t.Errorf("LookupProfile error = %v, want the variable named", err)
		}
	})
}

func second[T any](_ T, err error) error { return err }

func TestReadFacts(t *testing.T) {
	fs, err := ReadFacts("testdata/facts-gb10.json")
	if err != nil || len(fs) != 1 {
		t.Fatalf("ReadFacts(file) = %d records, %v", len(fs), err)
	}
	fs, err = ReadFacts("testdata")
	if err != nil || len(fs) != 2 {
		t.Fatalf("ReadFacts(dir) = %d records, %v", len(fs), err)
	}
	if _, err := ReadFacts("testdata/missing.json"); err == nil {
		t.Error("ReadFacts of a missing file succeeded")
	}
}

// TestProfileValidateUnknown checks the rule for an unknown value: zero,
// explained, and never taken for a measurement.
func TestProfileValidateUnknown(t *testing.T) {
	p, err := LookupProfile("GB10")
	if err != nil {
		t.Fatal(err)
	}
	p.NVLinkGBps = Value{Source: Unknown, Note: "not measured"}
	if err := p.Validate(); err != nil {
		t.Errorf("a noted unknown value is refused: %v", err)
	}
	p.NVLinkGBps = Value{Source: Unknown}
	if err := p.Validate(); err == nil {
		t.Error("an unknown value with no note validates")
	}
	p.NVLinkGBps = Value{Value: 600, Source: Unknown, Note: "a guess"}
	if err := p.Validate(); err == nil {
		t.Error("an unknown value that is not zero validates")
	}
	// A listed product's unknown values, such as the H100 PCIe's NVLink
	// generation, which its datasheet does not state, each say why.
	for _, q := range datasheet {
		if err := withProbe(q).Validate(); err != nil {
			t.Errorf("built-in product %s: %v", q.Product, err)
		}
	}
}

// TestFactsHostLabelOptional checks that a record need not name its
// machine.
func TestFactsHostLabelOptional(t *testing.T) {
	fs, err := ReadFacts("testdata/facts-gb10.json")
	if err != nil {
		t.Fatal(err)
	}
	f := fs[0]
	f.Conditions.Host = ""
	if err := f.Validate(); err != nil {
		t.Errorf("a record with no host label: %v", err)
	}
	p, err := f.Profile()
	if err != nil {
		t.Fatal(err)
	}
	if n := p.MemoryReadGBps.Note; !strings.HasSuffix(n, "measured 2026-11-12; rounded") {
		t.Errorf("bandwidth note = %q, want no host named", n)
	}
}

// measuredFacts returns the GB10 record with the cluster sizes and copy
// rates a newer -measure records, at values no built-in row holds, so a
// test can tell the record's value from the table's.
func measuredFacts(t testing.TB) Facts {
	t.Helper()
	f := gb10Facts(t)
	const note = "a kernel with no compile-time cluster dims, 32-thread blocks, 0 bytes of dynamic shared memory, a 192-block grid"
	f.Attributes["clusterSize"] = Value{Value: 4, Source: Probed, Instrument: "cuOccupancyMaxPotentialClusterSize", Note: note}
	f.Attributes["clusterSizeOptin"] = Value{Value: 12, Source: Probed, Instrument: "cuOccupancyMaxPotentialClusterSize", Note: note + ", non-portable sizes allowed"}
	f.Copies = []Copy{
		{Kind: CopyHostToDevice, Locality: LocalityLocal, Method: "fake", Bytes: 1 << 30, Runs: 5, MedianGBps: 55.56, MinGBps: 50, MaxGBps: 56},
		{Kind: CopyHostToDevice, Locality: LocalityRemote, Method: "fake", Bytes: 1 << 30, Runs: 5, MedianGBps: 30.4, MinGBps: 30, MaxGBps: 31},
		{Kind: CopyPeer, Peer: "NVIDIA GB10 (device 1)", Method: "fake", Bytes: 256 << 20, Runs: 3, MedianGBps: 400.5, MinGBps: 399, MaxGBps: 402},
	}
	if err := f.Validate(); err != nil {
		t.Fatal(err)
	}
	return f
}

// TestProfileTakesMeasuredValues checks that each section a record
// measures replaces the value it measures, with that value's source and
// instrument, and that the record survives a round trip.
func TestProfileTakesMeasuredValues(t *testing.T) {
	before, err := LookupProfile("GB10")
	if err != nil {
		t.Fatal(err)
	}
	f := measuredFacts(t)
	p, err := f.Profile()
	if err != nil {
		t.Fatal(err)
	}
	if err := p.Validate(); err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name       string
		got, was   Value
		value      int64
		instrument string
		note       string
	}{
		{"totalGlobalMem", p.MemoryBytes, before.MemoryBytes, 130662936576, "cuDeviceTotalMem", ""},
		{"clusterSize", p.ClusterSize, before.ClusterSize, 4, "cuOccupancyMaxPotentialClusterSize", "32-thread blocks"},
		{"clusterSizeOptin", p.ClusterSizeOptin, before.ClusterSizeOptin, 12, "cuOccupancyMaxPotentialClusterSize", "non-portable"},
		{"hostToDeviceBandwidthGBps", p.HostToDeviceGBps, before.HostToDeviceGBps, 56, "cuMemcpyHtoDAsync",
			"55.6 GB/s, the median of 5 copies of 1024 MiB from pinned host memory on the GPU's own NUMA node, as the measurer stated, measured 2026-11-12 on gpu-host; rounded"},
		{"hostToDeviceRemoteBandwidthGBps", p.HostToDeviceRemoteGBps, before.HostToDeviceRemoteGBps, 30, "cuMemcpyHtoDAsync",
			"30.4 GB/s, the median of 5 copies of 1024 MiB from pinned host memory on another NUMA node"},
		{"peerBandwidthGBps", p.PeerGBps, before.PeerGBps, 401, "cuMemcpyPeerAsync",
			"400.5 GB/s, the median of 3 copies of 256 MiB to NVIDIA GB10 (device 1), measured"},
	}
	for _, tt := range tests {
		if tt.was.Source == Probed && tt.was.Value == tt.value {
			t.Fatalf("%s: the built-in profile already holds %d, so the test cannot tell the record's value from it", tt.name, tt.value)
		}
		if tt.got.Value != tt.value || tt.got.Source != Probed || tt.got.Instrument != tt.instrument || !strings.Contains(tt.got.Note, tt.note) {
			t.Errorf("%s = %+v, want %d probed through %s, noting %q", tt.name, tt.got, tt.value, tt.instrument, tt.note)
		}
	}
	data, err := f.Encode()
	if err != nil {
		t.Fatal(err)
	}
	g, err := DecodeFacts(data)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(f, g) {
		t.Error("the record changed across encode and decode")
	}
	if c, ok := g.Copy(CopyPeer, ""); !ok || c.Peer != "NVIDIA GB10 (device 1)" {
		t.Errorf("Copy(peer) = %+v, %v", c, ok)
	}

	// A memory size read some other way does not stand for the driver's
	// total.
	f.Memory.Instrument = "cuMemGetInfo"
	if p, err := f.Profile(); err != nil || p.MemoryBytes != before.MemoryBytes {
		t.Errorf("memory read with cuMemGetInfo: totalGlobalMem = %+v, %v; want the built-in %+v", p.MemoryBytes, err, before.MemoryBytes)
	}
}

func TestValidateRefusesMeasured(t *testing.T) {
	tests := []struct {
		name string
		edit func(*Facts)
		want string
	}{
		{"an empty copies section", func(f *Facts) { f.Copies = []Copy{} }, "omit the section"},
		{"an unknown kind", func(f *Facts) { f.Copies[0].Kind = "device-to-host" }, `kind "device-to-host"`},
		{"an unknown locality", func(f *Facts) { f.Copies[0].Locality = "near" }, `locality "near"`},
		{"a host copy with no locality", func(f *Facts) { f.Copies[0].Locality = "" }, `locality ""`},
		{"a peer copy with a locality", func(f *Facts) { f.Copies[2].Locality = LocalityLocal }, `locality "local"`},
		{"a peer copy naming no peer", func(f *Facts) { f.Copies[2].Peer = "" }, `peer ""`},
		{"min above median", func(f *Facts) { f.Copies[0].MinGBps = 60 }, "out of order"},
		{"median above max", func(f *Facts) { f.Copies[1].MedianGBps = 32 }, "out of order"},
		{"a zero rate", func(f *Facts) { f.Copies[0].MinGBps = 0 }, "rate 0 GB/s"},
		{"an infinite rate", func(f *Facts) { f.Copies[0].MaxGBps = math.Inf(1) }, "rate +Inf GB/s"},
		{"two of one kind and locality", func(f *Facts) { f.Copies = append(f.Copies, f.Copies[1]) }, "two remote host-to-device copies"},
		{"two peer copies", func(f *Facts) { c := f.Copies[2]; c.Peer = "NVIDIA GB10 (device 2)"; f.Copies = append(f.Copies, c) }, "two  peer copies"},
		{"a copy with no method", func(f *Facts) { f.Copies[0].Method = "" }, "names no method"},
		{"a copy of no bytes", func(f *Facts) { f.Copies[0].Bytes = 0 }, "of 0 bytes"},
		{"a copy with no runs", func(f *Facts) { f.Copies[0].Runs = 0 }, "over 0 runs"},
		{"copies with no commit", func(f *Facts) { f.StreamRead, f.HostMappings, f.Conditions.Commit = nil, nil, "" }, "needs the commit"},
		{"a cluster size through an unknown instrument", func(f *Facts) {
			v := f.Attributes["clusterSize"]
			v.Instrument = "cuFuncGetAttribute"
			f.Attributes["clusterSize"] = v
		}, `clusterSize names instrument "cuFuncGetAttribute"`},
		{"an instrument that only starts like one", func(f *Facts) {
			v := f.Attributes["clusterSize"]
			v.Instrument = "cuOccupancyMaxPotentialClusterSizeX"
			f.Attributes["clusterSize"] = v
		}, "names instrument"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := measuredFacts(t)
			tt.edit(&f)
			if err := f.Validate(); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("Validate() = %v, want an error mentioning %q", err, tt.want)
			}
		})
	}
}
