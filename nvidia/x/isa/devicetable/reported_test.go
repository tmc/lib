package devicetable

import (
	"encoding/json"
	"strings"
	"testing"
)

// maxQReported is every value of the GB300 Max-Q that was reported, by the
// name devices.json gives it.
var maxQReported = map[string]int64{
	"multiprocessorCount":             152,
	"l2CacheSize":                     135266304,
	"totalGlobalMem":                  298013687808,
	"memoryBandwidthGBps":             7545,
	"coldCodeFromL2Ns":                580,
	"coldCodeFromMemoryNs":            770,
	"hostToDeviceBandwidthGBps":       210,
	"hostToDeviceRemoteBandwidthGBps": 125,
	"peerBandwidthGBps":               779,
}

// TestGB300MaxQIsItsOwnProduct checks that the GB300 Max-Q and the GB300
// are found only by their own names: every word of "GB300" is a word of
// "NVIDIA GB300 Max-Q", and a word match must not return the 160-SM GB300
// for it.
func TestGB300MaxQIsItsOwnProduct(t *testing.T) {
	lookups := []struct {
		name   string
		lookup func(string) (Profile, error)
	}{
		{"LookupProfile", LookupProfile},
		{"LookupDeviceName", LookupDeviceName},
		{"LookupDevice", func(name string) (Profile, error) { return LookupDevice(name, 10, 3) }},
		{"Facts.Profile", func(name string) (Profile, error) { return unlistedFacts(t, name, "10.3").Profile() }},
	}
	tests := []struct {
		name string
		want string
	}{
		{"NVIDIA GB300 Max-Q", "GB300 Max-Q"},
		{"GB300 Max-Q", "GB300 Max-Q"},
		{"nvidia gb300 max-q", "GB300 Max-Q"},
		{"NVIDIA GB300", "GB300"},
		{"GB300", "GB300"},
	}
	for _, l := range lookups {
		for _, tt := range tests {
			p, err := l.lookup(tt.name)
			if err != nil {
				t.Errorf("%s(%q): %v", l.name, tt.name, err)
				continue
			}
			if p.Product != tt.want || p.Target != "sm_103a" {
				t.Errorf("%s(%q) = %s/%s, want sm_103a/%s", l.name, tt.name, p.Target, p.Product, tt.want)
			}
			if tt.want == "GB300" && p.SMs.Value != 152 && l.name != "Facts.Profile" {
				t.Errorf("%s(%q) SMs = %+v, want the GB300's 152", l.name, tt.name, p.SMs)
			}
			if tt.want != "GB300" && l.name != "Facts.Profile" && p.SMs.Value != 152 {
				t.Errorf("%s(%q) SMs = %+v, want the GB300 Max-Q's 152", l.name, tt.name, p.SMs)
			}
		}
	}
}

// TestReportedIsUsedByDefault checks that every lookup returns each
// reported value of the GB300 Max-Q as it is, labelled reported, known,
// and citing the report.
func TestReportedIsUsedByDefault(t *testing.T) {
	lookups := map[string]func() (Profile, error){
		"LookupProfile":    func() (Profile, error) { return LookupProfile("GB300 Max-Q") },
		"LookupDevice":     func() (Profile, error) { return LookupDevice("NVIDIA GB300 Max-Q", 10, 3) },
		"LookupDeviceName": func() (Profile, error) { return LookupDeviceName("NVIDIA GB300 Max-Q") },
		"TargetProfiles": func() (Profile, error) {
			for _, p := range TargetProfiles("sm_103a") {
				if p.Product == "GB300 Max-Q" {
					return p, nil
				}
			}
			return Profile{}, ErrUnknownDevice
		},
	}
	gb300, err := LookupProfile("GB300")
	if err != nil {
		t.Fatal(err)
	}
	for lookup, fn := range lookups {
		p, err := fn()
		if err != nil {
			t.Fatalf("%s: %v", lookup, err)
		}
		vs := p.values()
		for name, want := range maxQReported {
			v := *vs[name]
			if v.Source != Reported || v.Value != want || !v.Known() || !strings.HasSuffix(v.Note, gb300MaxQ) {
				t.Errorf("%s: %s = %+v, want reported %d citing the report", lookup, name, v, want)
			}
		}
		if err := p.Validate(); err != nil {
			t.Errorf("%s: %v", lookup, err)
		}
		// The per-SM limits are compute capability 10.3's, as for the GB300.
		if p.SharedPerBlockOptin != gb300.SharedPerBlockOptin || p.TMEMPerSM != gb300.TMEMPerSM || p.ClusterSizeOptin != gb300.ClusterSizeOptin {
			t.Errorf("%s: per-SM limits differ from the GB300's: %+v", lookup, p)
		}
		if p.NVLinkGBps.Source != Unknown {
			t.Errorf("%s: NVLink = %+v, want unknown", lookup, p.NVLinkGBps)
		}
	}

	// A record of the device replaces what it measured and keeps the
	// reported values it did not.
	fp, err := unlistedFacts(t, "NVIDIA GB300 Max-Q", "10.3").Profile()
	if err != nil {
		t.Fatal(err)
	}
	if fp.SMs.Value != 40 || fp.SMs.Source != Probed || fp.ColdCodeL2Ns.Value != 580 || fp.ColdCodeL2Ns.Source != Reported || fp.PeerGBps.Value != 779 {
		t.Errorf("record's profile = %+v", fp)
	}
}

// TestUnnamedSM103a checks that a 10.3 device with no name is asked to
// name one of the target's products, and that a device reporting its own
// name never is.
func TestUnnamedSM103a(t *testing.T) {
	_, err := LookupDevice("", 10, 3)
	if err == nil || !strings.Contains(err.Error(), "name one of GB300, B300, GB300 Max-Q") {
		t.Errorf(`LookupDevice("", 10, 3) error = %v, want the products to choose from`, err)
	}
	for name, want := range map[string]string{
		"NVIDIA GB300 Max-Q": "GB300 Max-Q",
		"NVIDIA GB300":       "GB300",
		"NVIDIA B300":        "B300",
	} {
		if p, err := LookupDevice(name, 10, 3); err != nil || p.Product != want {
			t.Errorf("LookupDevice(%q, 10, 3) = %s, %v; want %s", name, p.Product, err, want)
		}
	}
}

// TestReportedTarget checks what sm_103a's products agree on now that the
// GB300 Max-Q is one: not the SM count or the bandwidths.
func TestReportedTarget(t *testing.T) {
	p, err := LookupProfile("sm_103a")
	if err != nil {
		t.Fatal(err)
	}
	for name, v := range map[string]Value{"SMs": p.SMs, "MemoryGBps": p.MemoryGBps, "NVLinkGBps": p.NVLinkGBps, "MemoryBytes": p.MemoryBytes} {
		if v.Source != Unknown {
			t.Errorf("sm_103a %s = %+v, want unknown", name, v)
		}
	}
	if p.SharedPerBlockOptin.Value != 227<<10 || p.TMEMPerSM.Value != 256<<10 {
		t.Errorf("sm_103a per-SM limits = %+v", p)
	}
	// Whatever product comes first, a reported value it does not share
	// is not the target's (GB300 and GB300 Max-Q agree on 152 SMs and
	// 7545 GB/s HBM, while their NVLink bandwidths differ).
	maxQ, _ := LookupProfile("GB300 Max-Q")
	gb300, _ := LookupProfile("GB300")
	for _, ps := range [][]Profile{{maxQ, gb300}, {gb300, maxQ}} {
		if c := commonProfile(ps); c.SMs.Value != 152 || c.MemoryGBps.Value != 7545 || c.NVLinkGBps.Source != Unknown {
			t.Errorf("common profile of %s, %s: SMs %+v, bandwidth %+v, nvlink %+v", ps[0].Product, ps[1].Product, c.SMs, c.MemoryGBps, c.NVLinkGBps)
		}
	}
}

// TestGB300MeasuredCeilings checks that GB300 (sm_103a) carries the receipt-backed
// 152 live SMs and 7,545 GB/s HBM bandwidth with Reported provenance.
func TestGB300MeasuredCeilings(t *testing.T) {
	p, err := LookupProfile("GB300")
	if err != nil {
		t.Fatal(err)
	}
	if p.Target != "sm_103a" || p.Product != "GB300" {
		t.Fatalf("LookupProfile(GB300) = %s/%s, want sm_103a/GB300", p.Target, p.Product)
	}
	if p.SMs.Value != 152 || p.SMs.Source != Reported || !strings.Contains(p.SMs.Note, "55b551450a") {
		t.Errorf("GB300 SMs = %+v, want 152 reported citing receipt 55b551450a", p.SMs)
	}
	if p.MemoryGBps.Value != 7545 || p.MemoryGBps.Source != Reported || !strings.Contains(p.MemoryGBps.Note, "55b551450a") {
		t.Errorf("GB300 MemoryGBps = %+v, want 7545 reported citing receipt 55b551450a", p.MemoryGBps)
	}
	if err := p.Validate(); err != nil {
		t.Errorf("GB300 Validate() = %v", err)
	}
}

func TestKnown(t *testing.T) {
	for _, tt := range []struct {
		s    Source
		want bool
	}{
		{Probed, true},
		{Derived, true},
		{Unverified, true},
		{Unknown, false},
		{Reported, true},
	} {
		if got := (Value{Value: 1, Source: tt.s}).Known(); got != tt.want {
			t.Errorf("Value{Source: %s}.Known() = %v, want %v", tt.s, got, tt.want)
		}
	}
}

// TestReportedValidate checks the rules for a reported value: a note, and
// no instrument, since nothing here can reproduce it; and that a Facts
// record, which holds only what was read here, refuses one.
func TestReportedValidate(t *testing.T) {
	tests := []struct {
		name string
		v    Value
		ok   bool
	}{
		{"with note", Value{Value: 152, Source: Reported, Note: gb300MaxQ}, true},
		{"no note", Value{Value: 152, Source: Reported}, false},
		{"with instrument", Value{Value: 152, Source: Reported, Note: gb300MaxQ, Instrument: "DevAttrMultiprocessorCount"}, false},
	}
	for _, tt := range tests {
		p, err := LookupProfile("GB300")
		if err != nil {
			t.Fatal(err)
		}
		p.SMs = tt.v
		if err := p.Validate(); (err == nil) != tt.ok {
			t.Errorf("Profile %s: Validate() = %v, want ok %v", tt.name, err, tt.ok)
		}
		tbl := Table{Schema: 1, Architectures: map[string]Architecture{
			"sm_103": {Architecture: "sm_103", Attributes: map[string]Value{"multiprocessorCount": tt.v}},
		}}
		if err := tbl.Validate(); (err == nil) != tt.ok {
			t.Errorf("Table %s: Validate() = %v, want ok %v", tt.name, err, tt.ok)
		}
		f := gb10Facts(t)
		f.Attributes["multiprocessorCount"] = tt.v
		if err := f.Validate(); err == nil {
			t.Errorf("Facts %s: Validate() = nil, want a refusal", tt.name)
		}
	}
}

// TestReportedRoundTrip checks that the GB300 Max-Q's profile, and a table
// holding a reported value, survive JSON unchanged.
func TestReportedRoundTrip(t *testing.T) {
	p, err := LookupProfile("GB300 Max-Q")
	if err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(p)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), `"source":"reported"`) {
		t.Errorf("encoded profile has no reported source: %s", data)
	}
	var q Profile
	if err := json.Unmarshal(data, &q); err != nil {
		t.Fatal(err)
	}
	if q != p {
		t.Errorf("round trip:\n got %+v\nwant %+v", q, p)
	}
	if err := q.Validate(); err != nil {
		t.Error(err)
	}

	tbl := Table{Schema: 1, Architectures: map[string]Architecture{
		"sm_103": {Architecture: "sm_103", Attributes: map[string]Value{"l2CacheSize": p.L2Bytes}},
	}}
	data, err = json.Marshal(tbl)
	if err != nil {
		t.Fatal(err)
	}
	var back Table
	if err := json.Unmarshal(data, &back); err != nil {
		t.Fatal(err)
	}
	if err := back.Validate(); err != nil {
		t.Fatal(err)
	}
	if v := back.Architectures["sm_103"].Attributes["l2CacheSize"]; v != p.L2Bytes {
		t.Errorf("table round trip = %+v, want %+v", v, p.L2Bytes)
	}
	if _, err := back.Architectures["sm_103"].ProbedAttr("l2CacheSize"); err == nil {
		t.Error("ProbedAttr accepted a reported value")
	}
}
