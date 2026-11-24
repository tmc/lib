package checkpoint

import (
	"bytes"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

func TestParseDriverVersion(t *testing.T) {
	valid := []struct {
		in   string
		want DriverVersion
		str  string
	}{
		{"570.124", DriverVersion{Major: 570, Minor: 124}, "570.124"},
		{"570.124.06", DriverVersion{Major: 570, Minor: 124, Patch: 6}, "570.124.6"},
		{"580.0.0", DriverVersion{Major: 580, Minor: 0, Patch: 0}, "580.0"},
	}
	for _, tc := range valid {
		got, err := ParseDriverVersion(tc.in)
		if err != nil {
			t.Fatalf("ParseDriverVersion(%q): %v", tc.in, err)
		}
		if got != tc.want {
			t.Errorf("ParseDriverVersion(%q) = %+v, want %+v", tc.in, got, tc.want)
		}
		if got.String() != tc.str {
			t.Errorf("String() = %q, want %q", got.String(), tc.str)
		}
	}

	for _, bad := range []string{"", "570", "0.1", "-570.1", "570.1.2.3", "570.a", "570.1.-2"} {
		if _, err := ParseDriverVersion(bad); err == nil {
			t.Errorf("ParseDriverVersion(%q): expected error", bad)
		}
	}

	a := DriverVersion{Major: 570, Minor: 124, Patch: 6}
	b := DriverVersion{Major: 570, Minor: 124, Patch: 7}
	c := DriverVersion{Major: 580, Minor: 0, Patch: 0}
	if a.Compare(a) != 0 || a.Compare(b) != -1 || b.Compare(a) != 1 || b.Compare(c) != -1 || c.Compare(b) != 1 {
		t.Errorf("DriverVersion.Compare ordering failed")
	}
}

func validTestManifest(t *testing.T) Manifest {
	t.Helper()
	return Manifest{
		Version:    ManifestVersion,
		CreatedAt:  time.Date(2026, 11, 23, 20, 0, 0, 0, time.UTC),
		PID:        1234,
		RestoreTID: 1235,
		Source: HostInfo{
			Arch:          "arm64",
			KernelRelease: "6.11.0-nvidia",
			DriverVersion: DriverVersion{Major: 570, Minor: 124, Patch: 6},
			CUDAVersion:   12080,
			CPUFeatures:   []string{"asimd", "fp"},
			GPUs: []GPUInfo{
				{
					UUID:              mustParseUUID(t, "GPU-11111111-1111-1111-1111-111111111111"),
					Name:              "NVIDIA GB10",
					ComputeCapability: "12.1",
					MemoryBytes:       128 << 30,
				},
			},
		},
	}
}

func TestManifestCodecRoundTrip(t *testing.T) {
	// External reference JSON fixture (independent of EncodeManifest).
	const refJSON = `{
  "version": 1,
  "created_at": "2026-11-23T20:00:00Z",
  "pid": 1234,
  "restore_tid": 1235,
  "source": {
    "arch": "arm64",
    "kernel_release": "6.11.0-nvidia",
    "driver_version": {
      "major": 570,
      "minor": 124,
      "patch": 6
    },
    "cuda_version": 12080,
    "cpu_features": [
      "asimd",
      "fp"
    ],
    "gpus": [
      {
        "uuid": "GPU-11111111-1111-1111-1111-111111111111",
        "name": "NVIDIA GB10",
        "compute_capability": "12.1",
        "memory_bytes": 137438953472
      }
    ]
  }
}`
	want := validTestManifest(t)
	decoded, err := DecodeManifest(strings.NewReader(refJSON))
	if err != nil {
		t.Fatalf("DecodeManifest(refJSON): %v", err)
	}
	if decoded.Version != want.Version || decoded.PID != want.PID || decoded.RestoreTID != want.RestoreTID ||
		!decoded.CreatedAt.Equal(want.CreatedAt) || decoded.Source.Arch != want.Source.Arch ||
		decoded.Source.DriverVersion != want.Source.DriverVersion || decoded.Source.CUDAVersion != want.Source.CUDAVersion ||
		len(decoded.Source.GPUs) != 1 || decoded.Source.GPUs[0] != want.Source.GPUs[0] {
		t.Fatalf("decoded = %+v, want %+v", decoded, want)
	}

	var buf bytes.Buffer
	if err := EncodeManifest(&buf, want); err != nil {
		t.Fatalf("EncodeManifest: %v", err)
	}
	rt, err := DecodeManifest(&buf)
	if err != nil {
		t.Fatalf("DecodeManifest(encoded): %v", err)
	}
	if rt.Source.GPUs[0].UUID != want.Source.GPUs[0].UUID {
		t.Errorf("round-trip UUID = %s, want %s", rt.Source.GPUs[0].UUID, want.Source.GPUs[0].UUID)
	}
}

func TestDecodeManifestWrongButParsing(t *testing.T) {
	// Every row of SPEC.frozen.md Phase 3 §1 wrong-but-parsing invariant table.
	cases := []struct {
		name   string
		mutate func(m *Manifest)
		msg    string
	}{
		{
			name:   "unsupported_version",
			mutate: func(m *Manifest) { m.Version = 2 },
			msg:    "wrong-but-parsing invariant failed: accepted unsupported Manifest.Version",
		},
		{
			name:   "zero_created_at",
			mutate: func(m *Manifest) { m.CreatedAt = time.Time{} },
			msg:    "wrong-but-parsing invariant failed: accepted zero Manifest.CreatedAt",
		},
		{
			name:   "zero_pid",
			mutate: func(m *Manifest) { m.PID = 0 },
			msg:    "wrong-but-parsing invariant failed: accepted non-positive Manifest.PID",
		},
		{
			name:   "overflow_pid",
			mutate: func(m *Manifest) { m.PID = 2147483648 },
			msg:    "wrong-but-parsing invariant failed: accepted Manifest.PID > MaxInt32",
		},
		{
			name:   "zero_restore_tid",
			mutate: func(m *Manifest) { m.RestoreTID = 0 },
			msg:    "wrong-but-parsing invariant failed: accepted non-positive Manifest.RestoreTID",
		},
		{
			name:   "invalid_arch",
			mutate: func(m *Manifest) { m.Source.Arch = "riscv64" },
			msg:    "wrong-but-parsing invariant failed: accepted unsupported Source.Arch",
		},
		{
			name:   "empty_kernel_release",
			mutate: func(m *Manifest) { m.Source.KernelRelease = "   " },
			msg:    "wrong-but-parsing invariant failed: accepted blank Source.KernelRelease",
		},
		{
			name:   "invalid_driver_version",
			mutate: func(m *Manifest) { m.Source.DriverVersion = DriverVersion{Major: 0, Minor: 1} },
			msg:    "wrong-but-parsing invariant failed: accepted non-positive DriverVersion.Major",
		},
		{
			name:   "invalid_cuda_version",
			mutate: func(m *Manifest) { m.Source.CUDAVersion = 0 },
			msg:    "wrong-but-parsing invariant failed: accepted non-positive Source.CUDAVersion",
		},
		{
			name:   "empty_cpu_feature",
			mutate: func(m *Manifest) { m.Source.CPUFeatures = []string{"asimd", ""} },
			msg:    "wrong-but-parsing invariant failed: accepted empty CPU feature",
		},
		{
			name:   "duplicate_cpu_feature",
			mutate: func(m *Manifest) { m.Source.CPUFeatures = []string{"asimd", "asimd"} },
			msg:    "wrong-but-parsing invariant failed: accepted duplicate CPU feature",
		},
		{
			name:   "empty_gpus",
			mutate: func(m *Manifest) { m.Source.GPUs = nil },
			msg:    "wrong-but-parsing invariant failed: accepted empty Source.GPUs",
		},
		{
			name:   "zero_gpu_uuid",
			mutate: func(m *Manifest) { m.Source.GPUs[0].UUID = UUID{} },
			msg:    "wrong-but-parsing invariant failed: accepted all-zero GPU UUID",
		},
		{
			name: "duplicate_gpu_uuid",
			mutate: func(m *Manifest) {
				m.Source.GPUs = append(m.Source.GPUs, m.Source.GPUs[0])
			},
			msg: "wrong-but-parsing invariant failed: accepted duplicate GPU UUID",
		},
		{
			name:   "empty_gpu_name",
			mutate: func(m *Manifest) { m.Source.GPUs[0].Name = " " },
			msg:    "wrong-but-parsing invariant failed: accepted blank GPU Name",
		},
		{
			name:   "invalid_compute_capability",
			mutate: func(m *Manifest) { m.Source.GPUs[0].ComputeCapability = "0.0" },
			msg:    "wrong-but-parsing invariant failed: accepted invalid GPU ComputeCapability",
		},
		{
			name:   "zero_memory_bytes",
			mutate: func(m *Manifest) { m.Source.GPUs[0].MemoryBytes = 0 },
			msg:    "wrong-but-parsing invariant failed: accepted zero GPU MemoryBytes",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := validTestManifest(t)
			tc.mutate(&m)
			if err := ValidateManifest(m); err == nil {
				t.Errorf("%s", tc.msg)
			}
		})
	}
}

func TestDecodeManifestOversizedAndTrailing(t *testing.T) {
	if err := EncodeManifest(nil, validTestManifest(t)); err == nil {
		t.Errorf("EncodeManifest(nil): expected error")
	}
	if _, err := DecodeManifest(nil); err == nil {
		t.Errorf("DecodeManifest(nil): expected error")
	}

	// Unknown field rejected.
	const unknownField = `{"version":1,"extra_field":true}`
	if _, err := DecodeManifest(strings.NewReader(unknownField)); err == nil {
		t.Errorf("DecodeManifest(unknown field): expected error")
	}

	// Trailing JSON object rejected.
	var buf bytes.Buffer
	if err := EncodeManifest(&buf, validTestManifest(t)); err != nil {
		t.Fatalf("EncodeManifest: %v", err)
	}
	trailing := buf.String() + "\n{}"
	if _, err := DecodeManifest(strings.NewReader(trailing)); err == nil {
		t.Errorf("DecodeManifest(trailing data): expected error")
	}

	// Oversized input (> 1 MiB) rejected.
	oversized := bytes.Repeat([]byte(" "), maxManifestBytes+2)
	if _, err := DecodeManifest(bytes.NewReader(oversized)); err == nil {
		t.Errorf("DecodeManifest(>1MiB): expected error")
	}
}

func TestCheckCompatibility(t *testing.T) {
	src := validTestManifest(t)
	u1 := src.Source.GPUs[0].UUID
	u2 := mustParseUUID(t, "GPU-22222222-2222-2222-2222-222222222222")
	u3 := mustParseUUID(t, "GPU-33333333-3333-3333-3333-333333333333")
	u4 := mustParseUUID(t, "GPU-44444444-4444-4444-4444-444444444444")

	t.Run("same_host_identity_map", func(t *testing.T) {
		res, err := CheckCompatibility(src, src.Source)
		if err != nil {
			t.Fatalf("CheckCompatibility: %v", err)
		}
		if !res.Compatible {
			t.Fatalf("Compatible = false, reasons = %v", res.Reasons)
		}
		if len(res.DeviceMaps) != 1 || res.DeviceMaps[0] != (DeviceMap{Old: u1, New: u1}) {
			t.Errorf("DeviceMaps = %+v, want identity map %s=%s", res.DeviceMaps, u1, u1)
		}
	})

	t.Run("cross_host_remaps_uuid", func(t *testing.T) {
		dst := src.Source
		dst.DriverVersion = DriverVersion{Major: 570, Minor: 124, Patch: 9}
		dst.CUDAVersion = 12090
		dst.CPUFeatures = []string{"asimd", "fp", "sve"}
		dst.GPUs = []GPUInfo{
			{UUID: u2, Name: "NVIDIA GB10", ComputeCapability: "12.1", MemoryBytes: 128 << 30},
		}
		res, err := CheckCompatibility(src, dst)
		if err != nil {
			t.Fatalf("CheckCompatibility: %v", err)
		}
		if !res.Compatible {
			t.Fatalf("Compatible = false, reasons = %v", res.Reasons)
		}
		if len(res.DeviceMaps) != 1 || res.DeviceMaps[0] != (DeviceMap{Old: u1, New: u2}) {
			t.Errorf("DeviceMaps = %+v, want %s=%s", res.DeviceMaps, u1, u2)
		}
	})

	t.Run("two_source_gpus_require_two_distinct_compatible_targets", func(t *testing.T) {
		multiSrc := validTestManifest(t)
		multiSrc.Source.GPUs = []GPUInfo{
			{UUID: u1, Name: "NVIDIA H100", ComputeCapability: "9.0", MemoryBytes: 80 << 30},
			{UUID: u2, Name: "NVIDIA H100", ComputeCapability: "9.0", MemoryBytes: 80 << 30},
		}
		// Target has 2 GPUs, but only ONE is cc 9.0 (the second is cc 8.0).
		dstOneCompatible := multiSrc.Source
		dstOneCompatible.GPUs = []GPUInfo{
			{UUID: u3, Name: "NVIDIA H100", ComputeCapability: "9.0", MemoryBytes: 80 << 30},
			{UUID: u4, Name: "NVIDIA A100", ComputeCapability: "8.0", MemoryBytes: 80 << 30},
		}
		res, err := CheckCompatibility(multiSrc, dstOneCompatible)
		if err != nil {
			t.Fatalf("CheckCompatibility: %v", err)
		}
		if res.Compatible {
			t.Errorf("Compatible = true with only one matching target GPU (DeviceMaps=%+v), want false", res.DeviceMaps)
		}
	})

	t.Run("incompatibilities_reported", func(t *testing.T) {
		dst := src.Source
		dst.Arch = "amd64"
		dst.DriverVersion = DriverVersion{Major: 560, Minor: 0}
		dst.CUDAVersion = 12060
		dst.CPUFeatures = []string{"fp"} // missing "asimd"
		dst.GPUs = []GPUInfo{
			{UUID: u2, Name: "NVIDIA L4", ComputeCapability: "8.9", MemoryBytes: 24 << 30},
		}
		res, err := CheckCompatibility(src, dst)
		if err != nil {
			t.Fatalf("CheckCompatibility: %v", err)
		}
		if res.Compatible {
			t.Fatalf("expected Compatible = false")
		}
		if len(res.Reasons) < 5 {
			t.Errorf("got %d reasons (%v), want at least 5 (arch, driver, cuda, cpu feature, gpu)", len(res.Reasons), res.Reasons)
		}
	})

	t.Run("invalid_manifest_returns_error", func(t *testing.T) {
		bad := src
		bad.Version = 99
		if _, err := CheckCompatibility(bad, src.Source); err == nil {
			t.Errorf("expected error for invalid manifest")
		}
	})
}

func TestCheckCompatibilityLiveness(t *testing.T) {
	src := validTestManifest(t)
	u2 := mustParseUUID(t, "GPU-22222222-2222-2222-2222-222222222222")

	// Planted: target GPU has lower VRAM than source -> must be rejected.
	plantedDst := src.Source
	plantedDst.GPUs = []GPUInfo{
		{UUID: u2, Name: "NVIDIA GB10", ComputeCapability: "12.1", MemoryBytes: 64 << 30},
	}
	plantedRes, err := CheckCompatibility(src, plantedDst)
	if err != nil {
		t.Fatalf("CheckCompatibility(planted): %v", err)
	}
	plantedReported := 0
	if !plantedRes.Compatible && len(plantedRes.Reasons) > 0 {
		plantedReported = 1
	}

	// Adjacent: target GPU has equal VRAM and matching CC -> must be accepted (0 rejection reasons).
	adjDst := src.Source
	adjDst.GPUs = []GPUInfo{
		{UUID: u2, Name: "NVIDIA GB10", ComputeCapability: "12.1", MemoryBytes: 128 << 30},
	}
	adjRes, err := CheckCompatibility(src, adjDst)
	if err != nil {
		t.Fatalf("CheckCompatibility(adjacent): %v", err)
	}
	adjReported := len(adjRes.Reasons)

	if err := cudatest.Assert(
		cudatest.Planted{
			Site:     "CheckCompatibility rejects target GPU with insufficient VRAM",
			Reported: plantedReported,
			Ran:      true,
		},
		cudatest.Adjacent{
			Site:     "CheckCompatibility accepts adjacent compatible target GPU",
			Reported: adjReported,
			Ran:      true,
		},
	); err != nil {
		t.Fatalf("liveness controls failed: %v", err)
	}
}
