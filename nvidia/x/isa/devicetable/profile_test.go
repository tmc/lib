package devicetable

import (
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// TestLookupProfile checks a product's own profile, and that a target's
// profile holds only the values its products agree on: sm_90a's H100s and
// H200 differ in SM count, so it has none, and no product.
func TestLookupProfile(t *testing.T) {
	tests := []struct {
		name      string
		target    string
		product   string
		sms       int64
		optin     int64
		tcgen05   bool
		wgmma     bool
		probedSMs bool
	}{
		{"sm_90a", "sm_90a", "", 0, 227 << 10, false, true, false},
		{"H100 SXM", "sm_90a", "H100 SXM", 132, 227 << 10, false, true, false},
		{"sm_100a", "sm_100a", "", 148, 227 << 10, true, false, false},
		{"sm_103a", "sm_103a", "", 0, 227 << 10, true, false, false}, // GB300 152, B300 160, GB300 Max-Q 152
		{"NVIDIA B300", "sm_103a", "B300", 160, 227 << 10, true, false, false},
		{"sm_120a", "sm_120a", "", 0, 99 << 10, false, false, false},
		{"NVIDIA GeForce RTX 5090", "sm_120a", "RTX 5090", 170, 99 << 10, false, false, false},
		{"sm_121a", "sm_121a", "GB10", 48, 99 << 10, false, false, true},
		{"NVIDIA GB10", "sm_121a", "GB10", 48, 99 << 10, false, false, true},
		{"sm_110a", "sm_110a", "Thor", 20, 227 << 10, true, false, false},
		{"sm_89", "sm_89", "", 0, 99 << 10, false, false, false},
		{"NVIDIA L4", "sm_89", "L4", 58, 99 << 10, false, false, false},
		{"Orin", "sm_87", "Orin", 16, 163 << 10, false, false, false},
		{"NVIDIA A10", "sm_86", "A10", 72, 99 << 10, false, false, false},
		{"NVIDIA H100 PCIe", "sm_90a", "H100 PCIe", 114, 227 << 10, false, true, false},
		{"sm_80", "sm_80", "", 108, 163 << 10, false, false, false},
		{"sm_75", "sm_75", "T4", 40, 64 << 10, false, false, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p, err := LookupProfile(tt.name)
			if err != nil {
				t.Fatal(err)
			}
			if p.Target != tt.target || p.Product != tt.product {
				t.Errorf("profile = %s/%s, want %s/%s", p.Target, p.Product, tt.target, tt.product)
			}
			if p.SMs.Value != tt.sms || p.SharedPerBlockOptin.Value != tt.optin {
				t.Errorf("SMs, shared opt-in = %d, %d; want %d, %d", p.SMs.Value, p.SharedPerBlockOptin.Value, tt.sms, tt.optin)
			}
			if got := p.SMs.Source == Probed; got != tt.probedSMs {
				t.Errorf("SMs source = %s, want probed %v", p.SMs.Source, tt.probedSMs)
			}
			edge := tt.target == "sm_120a" || tt.target == "sm_121a"
			// The mmasync probe is a BF16 MMA, which sm_75 lacks.
			mmasync := tt.target != "sm_75"
			for feature, want := range map[string]bool{"tcgen05": tt.tcgen05, "wgmma": tt.wgmma, "mmasync": mmasync, "mmasyncmxf4": edge} {
				got, err := p.Supports(feature)
				if err != nil {
					t.Fatal(err)
				}
				if got != want {
					t.Errorf("Supports(%q) = %v, want %v", feature, got, want)
				}
			}
			if (p.TMEMPerSM.Value > 0) != tt.tcgen05 {
				t.Errorf("TMEM = %d bytes, but tcgen05 = %v", p.TMEMPerSM.Value, tt.tcgen05)
			}
		})
	}
}

func TestLookupProfileMiss(t *testing.T) {
	// CUDA 13 ptxas no longer accepts sm_70, so it has no profile.
	_, err := LookupProfile("sm_70")
	if err == nil || !strings.Contains(err.Error(), "sm_103a") {
		t.Errorf("LookupProfile(sm_70) error = %v, want a miss listing the known names", err)
	}
}

// TestDatasheetProvenance checks that every datasheet value is unverified,
// reported or unknown and explains itself, so that only a probe can make a
// value [Probed].
func TestDatasheetProvenance(t *testing.T) {
	for _, p := range datasheet {
		for name, v := range p.values() {
			if v.Source != Unverified && v.Source != Reported && v.Source != Unknown || v.Note == "" {
				t.Errorf("%s/%s: %s = %+v, want unverified, reported or unknown with a note", p.Target, p.Product, name, *v)
			}
		}
		if _, ok := LookupTarget(p.Target); !ok {
			t.Errorf("%s/%s: target has no probed features", p.Target, p.Product)
		}
	}
	for _, name := range ProfileNames() {
		p, err := LookupProfile(name)
		if err != nil {
			t.Fatal(err)
		}
		if err := p.Validate(); err != nil {
			t.Error(err)
		}
	}
}

// TestProbeOverlaysOnlyItsProduct checks that the GB10 probe replaces GB10's
// datasheet values and no other product's.
func TestProbeOverlaysOnlyItsProduct(t *testing.T) {
	gb10, err := LookupProfile("GB10")
	if err != nil {
		t.Fatal(err)
	}
	if gb10.SharedPerBlockOptin.Source != Probed || gb10.SharedPerBlockOptin.Instrument != "DevAttrMaxSharedMemoryPerBlockOptin" {
		t.Errorf("GB10 shared opt-in = %+v, want the probed value", gb10.SharedPerBlockOptin)
	}
	if gb10.MemoryGBps.Source != Unverified {
		t.Errorf("GB10 memory bandwidth = %+v; no driver attribute measures it", gb10.MemoryGBps)
	}
	for _, p := range TargetProfiles("sm_120a") {
		if p.SMs.Source == Probed {
			t.Errorf("%s: SM count %+v came from another product's probe", p.Product, p.SMs)
		}
	}
}

func TestTargetName(t *testing.T) {
	tests := []struct {
		major, minor int
		want         string
	}{
		{7, 5, "sm_75"},
		{8, 0, "sm_80"},
		{8, 6, "sm_86"},
		{8, 7, "sm_87"},
		{8, 9, "sm_89"},
		{9, 0, "sm_90a"},
		{10, 0, "sm_100a"},
		{10, 3, "sm_103a"},
		{11, 0, "sm_110a"},
		{12, 0, "sm_120a"},
		{12, 1, "sm_121a"},
	}
	for _, tt := range tests {
		if got := TargetName(tt.major, tt.minor); got != tt.want {
			t.Errorf("TargetName(%d, %d) = %s, want %s", tt.major, tt.minor, got, tt.want)
		}
	}
}

// TestTargetNameProfiles checks TargetName against every listed profile,
// so a device of any listed product finds its target's profile.
func TestTargetNameProfiles(t *testing.T) {
	for _, p := range datasheet {
		digits := strings.TrimSuffix(strings.TrimPrefix(p.Target, "sm_"), "a")
		cc, err := strconv.Atoi(digits)
		if err != nil || len(digits) < 2 {
			t.Fatalf("%s: target %s has no compute capability", p.Product, p.Target)
		}
		major, minor := cc/10, cc%10
		if got := TargetName(major, minor); got != p.Target {
			t.Errorf("%s: TargetName(%d, %d) = %s, want the profile's %s", p.Product, major, minor, got, p.Target)
		}
	}
}

func TestLookupDevice(t *testing.T) {
	tests := []struct {
		name         string
		major, minor int
		want         string // product, or "" for an error
		gbps         int64
	}{
		{"NVIDIA L4", 8, 9, "L4", 300},
		{"NVIDIA L40S", 8, 9, "L40S", 864},
		{"L4", 8, 9, "L4", 300},
		{"NVIDIA GeForce RTX 4090", 8, 9, "RTX 4090", 1008},
		{"", 8, 9, "", 0},           // L4, L40S and RTX 4090 differ
		{"NVIDIA L20", 8, 9, "", 0}, // an unlisted sm_89 part
		{"NVIDIA L4", 9, 0, "", 0},  // L4 is not 9.0
		{"NVIDIA L40", 8, 9, "", 0}, // not the L40S, and L4 is not a word of it
		{"NVIDIA H100 80GB HBM3", 9, 0, "H100 SXM", 3350},
		{"NVIDIA H100 PCIe", 9, 0, "H100 PCIe", 2000},
		{"NVIDIA H100 NVL", 9, 0, "H100 NVL", 3900},
		{"NVIDIA H100", 9, 0, "", 0}, // SXM, PCIe and NVL differ
		{"NVIDIA H200", 9, 0, "H200", 4800},
		{"NVIDIA H200 SXM", 9, 0, "H200", 4800},
		{"NVIDIA H200 NVL", 9, 0, "", 0},
		{"H200-PCIe", 9, 0, "", 0},
		{"NVIDIA H800", 9, 0, "", 0}, // H100 and H200 differ
		{"NVIDIA A100-SXM4-40GB", 8, 0, "A100 SXM4 40GB", 1555},
		{"NVIDIA A100-SXM4-80GB", 8, 0, "A100 SXM4 80GB", 2039},
		{"NVIDIA A100 80GB PCIe", 8, 0, "A100 PCIe 80GB", 1935},
		{"NVIDIA A100-PCIE-40GB", 8, 0, "A100 PCIe 40GB", 1555},
		{"NVIDIA A100", 8, 0, "", 0}, // 40GB and 80GB differ
		{"", 8, 0, "", 0},
		{"", 10, 0, "B200", 8000}, // B200 and GB200 agree
		{"NVIDIA GB10", 12, 1, "GB10", 273},
		{"", 7, 0, "", 0}, // no 7.0 profile
	}
	for _, tt := range tests {
		p, err := LookupDevice(tt.name, tt.major, tt.minor)
		if tt.want == "" {
			if err == nil {
				t.Errorf("LookupDevice(%q, %d, %d) = %s, want an error", tt.name, tt.major, tt.minor, p.Product)
			}
			continue
		}
		if err != nil || p.Product != tt.want || p.MemoryGBps.Value != tt.gbps {
			t.Errorf("LookupDevice(%q, %d, %d) = %s at %d GB/s, %v, want %s at %d", tt.name, tt.major, tt.minor, p.Product, p.MemoryGBps.Value, err, tt.want, tt.gbps)
		}
	}
}

func TestLookupDeviceName(t *testing.T) {
	tests := []struct {
		name string
		want string // product, or "" for an error
		sms  int64
	}{
		{"NVIDIA H100 80GB HBM3", "H100 SXM", 132},
		{"NVIDIA H100 PCIe", "H100 PCIe", 114},
		{"NVIDIA H100 NVL", "H100 NVL", 132},
		{"NVIDIA H100", "", 0}, // SXM, PCIe and NVL differ
		{"NVIDIA H200", "H200", 132},
		{"NVIDIA H200 NVL", "", 0},
		{"NVIDIA H200 SXM", "H200", 132},
		{"NVIDIA A100-SXM4-80GB", "A100 SXM4 80GB", 108},
		{"NVIDIA A100-SXM4-40GB", "A100 SXM4 40GB", 108},
		{"NVIDIA A100 80GB PCIe", "A100 PCIe 80GB", 108},
		{"NVIDIA A100", "", 0},
		{"A100 SXM4 40GB 80GB", "", 0}, // names two products
		{"NVIDIA A10", "A10", 72},      // not A100
		{"NVIDIA GB200", "GB200", 148}, // not B200
		{"NVIDIA B200", "B200", 148},
		{"NVIDIA L4", "L4", 58}, // not L40S
		{"NVIDIA L40", "", 0},   // L4 is not a word of it
		{"NVIDIA GeForce RTX 4090", "RTX 4090", 128},
		{"NVIDIA RTX PRO 6000 Blackwell Server Edition", "RTX PRO 6000", 188},
		{"Tesla T4", "T4", 40},
		{"NVIDIA GB10", "GB10", 48},
		{"GB10", "GB10", 48},
		{"GB20B", "GB10", 48},
		{"NVIDIA GB20B", "GB10", 48},
		{"sm_90a", "", 0}, // a target, not a product
		{"", "", 0},
	}
	for _, tt := range tests {
		p, err := LookupDeviceName(tt.name)
		if tt.want == "" {
			if err == nil {
				t.Errorf("LookupDeviceName(%q) = %s, want an error", tt.name, p.Product)
			}
			continue
		}
		if err != nil || p.Product != tt.want || p.SMs.Value != tt.sms {
			t.Errorf("LookupDeviceName(%q) = %s with %d SMs, %v, want %s with %d", tt.name, p.Product, p.SMs.Value, err, tt.want, tt.sms)
		}
	}
	// The probed GB10 has the datasheet's SM count; only the source tells
	// whether the probe replaced it.
	if p, err := LookupDeviceName("NVIDIA GB10"); err != nil || p.SMs.Source != Probed {
		t.Errorf("LookupDeviceName(%q) SMs source = %q, %v, want %q", "NVIDIA GB10", p.SMs.Source, err, Probed)
	}
}

// TestValidateUnknownValue checks that a target's profile marks a value
// its products differ on as unknown, with a note, which Validate accepts,
// and that Validate refuses an unknown value that is not zero.
func TestValidateUnknownValue(t *testing.T) {
	p, err := LookupProfile("sm_90a")
	if err != nil {
		t.Fatal(err)
	}
	if p.SMs.Known() || p.SMs.Value != 0 || !strings.Contains(p.SMs.Note, "H200") {
		t.Fatalf("sm_90a SMs = %+v, want unknown naming the products", p.SMs)
	}
	if err := p.Validate(); err != nil {
		t.Errorf("Validate(sm_90a) = %v, want nil", err)
	}
	p.SMs.Value = 132
	if err := p.Validate(); err == nil {
		t.Error("Validate(unknown SMs 132) = nil, want an error")
	}
}

// TestNVLinkGeneration checks the NVLink generation each product's
// datasheet states, and that one it does not state is unknown.
func TestNVLinkGeneration(t *testing.T) {
	for _, tt := range []struct {
		product string
		gen     int64
		known   bool
	}{
		{"A100 SXM4 80GB", 3, true},
		{"H200", 4, true},
		{"H100 SXM", 4, true},
		{"H100 PCIe", 0, false},
		{"B200", 5, true},
		{"GB300", 5, true},
		{"GB10", 0, true},
		{"L4", 0, true},
	} {
		p, err := LookupProfile(tt.product)
		if err != nil {
			t.Fatal(err)
		}
		if p.NVLinkGen.Value != tt.gen || p.NVLinkGen.Known() != tt.known {
			t.Errorf("%s NVLinkGen = %+v, want %d (known %v)", tt.product, p.NVLinkGen, tt.gen, tt.known)
		}
	}
	// sm_90a's products disagree, so the target has no generation.
	if p, _ := LookupProfile("sm_90a"); p.NVLinkGen.Known() {
		t.Errorf("sm_90a NVLinkGen = %+v, want unknown", p.NVLinkGen)
	}
}

// TestRubinProfile checks the sm_107a profile: the compute capability 10.7
// limits the programming guide states, and unknown values, not guesses or
// another product's, where no source states them.
func TestRubinProfile(t *testing.T) {
	p, err := LookupProfile(TargetName(10, 7))
	if err != nil {
		t.Fatal(err)
	}
	if p.Target != "sm_107a" || p.Product != "Rubin" {
		t.Fatalf("LookupProfile(%q) = %s/%s, want sm_107a/Rubin", TargetName(10, 7), p.Target, p.Product)
	}
	known := []struct {
		name string
		v    Value
		want int64
	}{
		{"SharedPerBlock", p.SharedPerBlock, 48 << 10},
		{"SharedPerBlockOptin", p.SharedPerBlockOptin, 327 << 10},
		{"SharedPerSM", p.SharedPerSM, 328 << 10},
		{"ThreadsPerSM", p.ThreadsPerSM, 1024},
		{"BlocksPerSM", p.BlocksPerSM, 16},
		{"ClusterSize", p.ClusterSize, 8},
		// The Vera Rubin NVL72's GPU, from [vr] and [rubinplat].
		{"SMs", p.SMs, 224},
		{"MemoryGBps", p.MemoryGBps, 19200},
		{"NVLinkGBps", p.NVLinkGBps, 3000},
		{"NVLinkGen", p.NVLinkGen, 6},
	}
	for _, k := range known {
		if !k.v.Known() || k.v.Source != Unverified || k.v.Value != k.want {
			t.Errorf("%s = %+v, want unverified %d", k.name, k.v, k.want)
		}
	}
	for _, v := range []Value{p.SMs, p.MemoryGBps, p.NVLinkGBps, p.NVLinkGen} {
		if !strings.Contains(v.Note, "measure: ") {
			t.Errorf("%+v: note does not say what would measure it", v)
		}
	}
	unknownValues := map[string]Value{
		"ClusterSizeOptin": p.ClusterSizeOptin,
	}
	for name, v := range unknownValues {
		if v.Known() || v.Value != 0 || v.Note == "" {
			t.Errorf("%s = %+v, want unknown with a note", name, v)
		}
	}
	if ok, err := p.Supports("tcgen05"); err != nil || !ok {
		t.Errorf("Supports(tcgen05) = %v, %v; want true from the sm_107a probe", ok, err)
	}
}

func TestValidateUnknown(t *testing.T) {
	tests := []struct {
		name string
		v    Value
		ok   bool
	}{
		{"unknown with note", Value{Source: Unknown, Note: "no source"}, true},
		{"unknown without note", Value{Source: Unknown}, false},
		{"unknown with a value", Value{Value: 132, Source: Unknown, Note: "no source"}, false},
		{"unknown with instrument", Value{Source: Unknown, Note: "no source", Instrument: "DevAttrMultiprocessorCount"}, false},
	}
	for _, tt := range tests {
		p, err := LookupProfile("sm_107a")
		if err != nil {
			t.Fatal(err)
		}
		p.SMs = tt.v
		if err := p.Validate(); (err == nil) != tt.ok {
			t.Errorf("%s: Validate() = %v, want ok %v", tt.name, err, tt.ok)
		}
	}
}

func TestProfileMemoryModel(t *testing.T) {
	wantModel := map[string]cuda.MemoryModel{
		"GB10":        cuda.MemoryIntegrated,
		"Orin":        cuda.MemoryIntegrated,
		"Thor":        cuda.MemoryIntegrated,
		"GB200":       cuda.MemoryCoherentC2C,
		"GB300":       cuda.MemoryCoherentC2C,
		"GB300 Max-Q": cuda.MemoryCoherentC2C,
		"Rubin":       cuda.MemoryCoherentC2C,
	}

	seen := map[string]bool{}
	for _, p := range datasheet {
		seen[p.Product] = true
		got, err := LookupProfile(p.Product)
		if err != nil {
			t.Fatalf("LookupProfile(%q): %v", p.Product, err)
		}
		want := cuda.MemoryDiscrete
		if m, ok := wantModel[p.Product]; ok {
			want = m
		}
		if got.MemoryModel != want {
			t.Errorf("LookupProfile(%q).MemoryModel = %v, want %v", p.Product, got.MemoryModel, want)
		}
	}
	for name := range wantModel {
		if !seen[name] {
			t.Errorf("expected non-discrete product %q not found in datasheet", name)
		}
	}
}
