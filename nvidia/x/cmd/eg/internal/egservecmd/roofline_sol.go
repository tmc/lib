package egservecmd

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

// HardwareRooflineSpec describes the HBM bandwidth, L2 cache bandwidth, FP32
// compute ceiling, and roofline ridge point for a target GPU architecture.
// A zero ceiling is unknown.
type HardwareRooflineSpec struct {
	Arch                  string  `json:"arch"`
	DeviceName            string  `json:"device_name"`
	PeakHBMBandwidthGBps  float64 `json:"peak_hbm_bandwidth_gbps,omitempty"`
	PeakL2BandwidthGBps   float64 `json:"peak_l2_bandwidth_gbps,omitempty"`
	PeakFP32GFLOPS        float64 `json:"peak_fp32_gflops,omitempty"`
	RidgePointFLOPPerByte float64 `json:"ridge_point_flop_per_byte,omitempty"`

	// MemoryProvenance and ComputeProvenance are cudaroofline's provenance
	// for the bandwidth and FP32 figures, when the spec comes from its table.
	MemoryProvenance  string `json:"memory_provenance,omitempty"`
	ComputeProvenance string `json:"compute_provenance,omitempty"`
}

// CandidateRooflinePoint places one candidate on the roofline. Attained
// throughput needs a measured latency and the launch's FLOP and byte counts;
// without them Measurement is [MeasurementUnknown] and nothing is placed.
type CandidateRooflinePoint struct {
	Iteration   int    `json:"iteration"`
	Phase       string `json:"phase"`
	Promoted    bool   `json:"promoted"`
	Measurement string `json:"measurement"`
}

// RooflineTrajectoryReport holds the device's roofline ceilings and one
// point per candidate.
type RooflineTrajectoryReport struct {
	Hardware HardwareRooflineSpec     `json:"hardware"`
	Points   []CandidateRooflinePoint `json:"points"`
}

// errUnknownRooflineArch reports an architecture with no roofline ceiling.
var errUnknownRooflineArch = errors.New("no ceiling for architecture")

// ResolveHardwareRooflineSpec returns the roofline specification for
// device, as NVML names it, of architecture arch. device may be empty when
// arch's products agree on bandwidth. The spec is cudaroofline's entry for
// the product when it has one and the product is named or is arch's only
// one, such as GB10 for sm_121a; otherwise it is the bandwidth
// cudadevicetable lists, with no compute or L2 ceiling. An architecture
// the tables do not hold, or whose products differ when device is empty,
// is an error: another part's ceiling would make every SOL percentage
// wrong by the ratio of the two.
func ResolveHardwareRooflineSpec(device, arch string) (HardwareRooflineSpec, error) {
	arch = strings.ToLower(strings.TrimSpace(arch))
	device = strings.TrimSpace(device)
	n, err := strconv.Atoi(strings.TrimPrefix(devicetable.Normalize(arch), "sm_"))
	if err != nil || n < 10 {
		return HardwareRooflineSpec{}, fmt.Errorf("resolve hardware roofline spec: %w %q", errUnknownRooflineArch, arch)
	}
	p, err := devicetable.LookupDevice(device, n/10, n%10)
	if err != nil {
		return HardwareRooflineSpec{}, fmt.Errorf("resolve hardware roofline spec: %w %q: %v", errUnknownRooflineArch, arch, err)
	}
	return rooflineSpecFor(arch, device, p, devicetable.TargetProfiles(p.Target))
}

// rooflineSpecFor returns the spec for product p of arch, which device
// names or which is the profile arch's products share when device is
// empty; products are all of arch's products. A spec with no memory
// bandwidth is an error.
func rooflineSpecFor(arch, device string, p devicetable.Profile, products []devicetable.Profile) (HardwareRooflineSpec, error) {
	var spec HardwareRooflineSpec
	if c, err := diag.LookupDeviceCeiling("NVIDIA "+p.Product, diag.DeviceResident); err == nil && (device != "" || len(products) == 1) {
		spec = deviceRooflineSpec(arch, c)
	} else {
		var names []string
		for _, q := range products {
			if device == "" || q.Product == p.Product {
				names = append(names, q.Product)
			}
		}
		spec = HardwareRooflineSpec{
			Arch:                 arch,
			DeviceName:           "NVIDIA " + strings.Join(names, " or "),
			PeakHBMBandwidthGBps: float64(p.MemoryGBps.Value),
			MemoryProvenance:     string(p.MemoryGBps.Source),
		}
	}
	if spec.PeakHBMBandwidthGBps <= 0 {
		return HardwareRooflineSpec{}, fmt.Errorf("resolve hardware roofline spec: %w %q: no memory bandwidth listed for %s", errUnknownRooflineArch, arch, spec.DeviceName)
	}
	if spec.PeakHBMBandwidthGBps > 0 && spec.PeakFP32GFLOPS > 0 {
		spec.RidgePointFLOPPerByte = round2(spec.PeakFP32GFLOPS / spec.PeakHBMBandwidthGBps)
	}
	return spec, nil
}

// deviceRooflineSpec returns arch's spec from cudaroofline ceiling c. A
// ceiling c does not hold, such as GB10's L2 bandwidth, is zero and
// omitted from the JSON.
func deviceRooflineSpec(arch string, c diag.Ceiling) HardwareRooflineSpec {
	return HardwareRooflineSpec{
		Arch:                 arch,
		DeviceName:           c.Device,
		PeakHBMBandwidthGBps: c.PeakMemoryGBps,
		PeakL2BandwidthGBps:  c.L2BandwidthGBps,
		PeakFP32GFLOPS:       c.PeakTFLOPS * 1000,
		MemoryProvenance:     string(c.MemoryProvenance),
		ComputeProvenance:    string(c.ComputeProvenance),
	}
}

// BuildRooflineTrajectory returns the ceilings of device of architecture
// arch (see [ResolveHardwareRooflineSpec]) and a point per candidate in
// iters. A candidate with no measurement record is reported as unknown.
func BuildRooflineTrajectory(device, arch string, iters []KernelStreamIteration) (*RooflineTrajectoryReport, error) {
	if len(iters) == 0 {
		return nil, errors.New("build roofline trajectory: empty iteration sequence")
	}
	hw, err := ResolveHardwareRooflineSpec(device, arch)
	if err != nil {
		return nil, fmt.Errorf("build roofline trajectory: %w", err)
	}
	points := make([]CandidateRooflinePoint, len(iters))
	for i, it := range iters {
		points[i] = CandidateRooflinePoint{
			Iteration:   it.Iteration,
			Phase:       it.Phase,
			Promoted:    it.Promoted,
			Measurement: MeasurementUnknown,
		}
	}
	return &RooflineTrajectoryReport{Hardware: hw, Points: points}, nil
}

// handleKernelsRoofline serves GET /v1/kernels/roofline.
func (s *EGServer) handleKernelsRoofline(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	q := r.URL.Query()
	// The served device is the default only for the served arch.
	arch, device := strings.TrimSpace(q.Get("arch")), strings.TrimSpace(q.Get("device"))
	if arch == "" {
		arch = s.cfg.Arch
		if device == "" {
			device = s.cfg.Device
		}
	}
	rawMode := strings.TrimSpace(q.Get("mode"))
	mode := "simple"
	if rawMode != "" {
		mode = normalizeStreamMode(rawMode)
	}
	bucketRaw := q.Get("bucket")
	if bucketRaw == "" {
		bucketRaw = q.Get("bucket_m")
	}
	bucketM := normalizeBucketM(bucketRaw)

	iters, err := s.BuildKernelStreamIterations(mode, bucketM)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	rep, err := BuildRooflineTrajectory(device, arch, iters)
	if errors.Is(err, errUnknownRooflineArch) {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	_ = enc.Encode(rep)
}
