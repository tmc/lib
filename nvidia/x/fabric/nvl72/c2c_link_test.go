package nvl72

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvml"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// c2cLinkEvidence says whether a GPU's link to its CPU is NVLink-C2C, and
// what the device said that decided it. Evidence lists the basis first,
// then every reading in the order it was asked, including the ones that
// failed.
type c2cLinkEvidence struct {
	C2C      bool
	Evidence []string
}

func (e c2cLinkEvidence) String() string {
	return fmt.Sprintf("c2c=%v: %s", e.C2C, strings.Join(e.Evidence, "; "))
}

// A c2cReading is one source's answer, or its failure to answer.
type c2cReading struct {
	Source string
	Value  string
	Err    error
}

func (r c2cReading) String() string {
	if r.Err != nil {
		return fmt.Sprintf("%s: unavailable: %v", r.Source, r.Err)
	}
	return r.Source + "=" + r.Value
}

// Sources of the readings c2cReadings.evidence decides on.
const (
	c2cSourceNVML         = "nvml.DeviceGetC2cModeInfoV.isC2cEnabled"
	c2cSourceAtomics      = "cuda.DevAttrHostNativeAtomicSupported"
	c2cSourceHostPageTabs = "cuda.DevAttrPageableMemoryAccessUsesHostPageTables"
)

// c2cReadings are a device's answers about its CPU link.
type c2cReadings struct {
	GOARCH string
	NVML   c2cReading   // c2cSourceNVML
	Attrs  []c2cReading // driver attributes
	Link   []c2cReading // the GPU's PCI identity and link, recorded only
}

func (r c2cReadings) attr(source string) (string, bool) {
	for _, a := range r.Attrs {
		if a.Source == source && a.Err == nil {
			return a.Value, true
		}
	}
	return "", false
}

// evidence decides from the readings, in order:
//
//  1. NVML's C2C mode, when NVML answers, decides alone: enabled is C2C,
//     disabled is not, whatever the driver attributes say.
//  2. When NVML cannot answer, the evidence says so, and the link counts
//     as C2C only on an arm64 host whose driver reports both native host
//     atomics and GPU access to pageable memory through the host's page
//     tables: a hardware-coherent CPU-GPU link, which on arm64 is C2C.
//  3. Otherwise the link is not C2C.
//
// The PCI readings are evidence only; the device name is never read.
func (r c2cReadings) evidence() c2cLinkEvidence {
	var e c2cLinkEvidence
	atomics, _ := r.attr(c2cSourceAtomics)
	hostPT, _ := r.attr(c2cSourceHostPageTabs)
	var basis string
	switch {
	case r.NVML.Err == nil:
		e.C2C = r.NVML.Value != "0"
		basis = "basis: nvml c2c mode"
	case r.GOARCH == "arm64" && atomics == "1" && hostPT == "1":
		e.C2C = true
		basis = "basis: nvml c2c mode unavailable; driver reports native host atomics and host page tables on arm64 (hardware-coherent link, taken as C2C)"
	default:
		basis = fmt.Sprintf("basis: nvml c2c mode unavailable; driver attributes do not establish a hardware-coherent arm64 link (goarch %s)", r.GOARCH)
	}
	e.Evidence = append(e.Evidence, basis, r.NVML.String())
	for _, a := range r.Attrs {
		e.Evidence = append(e.Evidence, a.String())
	}
	for _, a := range r.Link {
		e.Evidence = append(e.Evidence, a.String())
	}
	return e
}

// readC2CLink asks dev, its NVML device and sysfs about the link between
// dev and the CPU. Every failure becomes a reading; none is fatal.
func readC2CLink(dev *cuda.Device) c2cReadings {
	r := c2cReadings{GOARCH: runtime.GOARCH}
	busID, err := dev.Raw().PCIBusId()
	r.Link = append(r.Link, c2cReading{Source: "cuda.PCIBusId", Value: busID, Err: err})

	r.NVML = c2cReading{Source: c2cSourceNVML}
	if err == nil {
		r.NVML.Value, r.Link, r.NVML.Err = readNVMLC2C(busID, r.Link)
	} else {
		r.NVML.Err = fmt.Errorf("no pci bus id to find the nvml device: %w", err)
	}

	for _, a := range []struct {
		source string
		attr   driver.DeviceAttribute
	}{
		{c2cSourceAtomics, driver.DevAttrHostNativeAtomicSupported},
		{c2cSourceHostPageTabs, driver.DevAttrPageableMemoryAccessUsesHostPageTables},
		{"cuda.DevAttrPageableMemoryAccess", driver.DevAttrPageableMemoryAccess},
		{"cuda.DevAttrIntegrated", driver.DevAttrIntegrated},
	} {
		v, err := dev.Attribute(a.attr)
		r.Attrs = append(r.Attrs, c2cReading{Source: a.source, Value: strconv.Itoa(v), Err: err})
	}

	if busID != "" {
		dir := filepath.Join("/sys/bus/pci/devices", strings.ToLower(busID))
		for _, f := range []string{"current_link_speed", "current_link_width"} {
			b, err := os.ReadFile(filepath.Join(dir, f))
			r.Link = append(r.Link, c2cReading{Source: "sysfs." + f, Value: strings.TrimSpace(string(b)), Err: err})
		}
	}
	return r
}

// readNVMLC2C returns NVML's C2C mode for the device at busID, appending
// NVML's bus type and PCIe link readings to link.
func readNVMLC2C(busID string, link []c2cReading) (string, []c2cReading, error) {
	if err := nvml.Init(); err != nil {
		return "", link, fmt.Errorf("nvml init: %w", err)
	}
	defer nvml.Shutdown()
	d, err := nvml.NewDeviceByPciBusId(busID)
	if err != nil {
		return "", link, fmt.Errorf("nvml device %s: %w", busID, err)
	}
	bt, err := d.BusType()
	link = append(link, c2cReading{Source: "nvml.BusType", Value: bt.String(), Err: err})
	gen, err := d.CurrPcieLinkGeneration()
	link = append(link, c2cReading{Source: "nvml.CurrPcieLinkGeneration", Value: strconv.FormatUint(uint64(gen), 10), Err: err})
	width, err := d.CurrPcieLinkWidth()
	link = append(link, c2cReading{Source: "nvml.CurrPcieLinkWidth", Value: strconv.FormatUint(uint64(width), 10), Err: err})

	var info nvml.C2cModeInfoV1
	if err := d.C2cModeInfoV(&info); err != nil {
		return "", link, err
	}
	return strconv.FormatUint(uint64(info.IsC2cEnabled), 10), link, nil
}

func TestC2CLinkEvidence(t *testing.T) {
	unsupported := errors.New("not supported")
	coherent := []c2cReading{
		{Source: c2cSourceAtomics, Value: "1"},
		{Source: c2cSourceHostPageTabs, Value: "1"},
	}
	pcie := []c2cReading{
		{Source: c2cSourceAtomics, Value: "0"},
		{Source: c2cSourceHostPageTabs, Value: "0"},
	}
	tests := []struct {
		name string
		r    c2cReadings
		want c2cLinkEvidence
	}{
		{
			name: "nvml enabled",
			r:    c2cReadings{GOARCH: "arm64", NVML: c2cReading{Source: c2cSourceNVML, Value: "1"}, Attrs: coherent},
			want: c2cLinkEvidence{C2C: true, Evidence: []string{
				"basis: nvml c2c mode",
				c2cSourceNVML + "=1",
				c2cSourceAtomics + "=1",
				c2cSourceHostPageTabs + "=1",
			}},
		},
		{
			name: "nvml disabled overrides coherent attributes",
			r:    c2cReadings{GOARCH: "arm64", NVML: c2cReading{Source: c2cSourceNVML, Value: "0"}, Attrs: coherent},
			want: c2cLinkEvidence{C2C: false, Evidence: []string{
				"basis: nvml c2c mode",
				c2cSourceNVML + "=0",
				c2cSourceAtomics + "=1",
				c2cSourceHostPageTabs + "=1",
			}},
		},
		{
			name: "nvml unavailable, coherent arm64",
			r: c2cReadings{GOARCH: "arm64", NVML: c2cReading{Source: c2cSourceNVML, Err: unsupported}, Attrs: coherent,
				Link: []c2cReading{{Source: "sysfs.current_link_width", Err: errors.New("no such file")}}},
			want: c2cLinkEvidence{C2C: true, Evidence: []string{
				"basis: nvml c2c mode unavailable; driver reports native host atomics and host page tables on arm64 (hardware-coherent link, taken as C2C)",
				c2cSourceNVML + ": unavailable: not supported",
				c2cSourceAtomics + "=1",
				c2cSourceHostPageTabs + "=1",
				"sysfs.current_link_width: unavailable: no such file",
			}},
		},
		{
			name: "nvml unavailable, coherent but not arm64",
			r:    c2cReadings{GOARCH: "ppc64le", NVML: c2cReading{Source: c2cSourceNVML, Err: unsupported}, Attrs: coherent},
			want: c2cLinkEvidence{C2C: false, Evidence: []string{
				"basis: nvml c2c mode unavailable; driver attributes do not establish a hardware-coherent arm64 link (goarch ppc64le)",
				c2cSourceNVML + ": unavailable: not supported",
				c2cSourceAtomics + "=1",
				c2cSourceHostPageTabs + "=1",
			}},
		},
		{
			name: "nvml unavailable, pcie",
			r:    c2cReadings{GOARCH: "arm64", NVML: c2cReading{Source: c2cSourceNVML, Err: unsupported}, Attrs: pcie},
			want: c2cLinkEvidence{C2C: false, Evidence: []string{
				"basis: nvml c2c mode unavailable; driver attributes do not establish a hardware-coherent arm64 link (goarch arm64)",
				c2cSourceNVML + ": unavailable: not supported",
				c2cSourceAtomics + "=0",
				c2cSourceHostPageTabs + "=0",
			}},
		},
		{
			name: "nvml unavailable, attribute read failed",
			r: c2cReadings{GOARCH: "arm64", NVML: c2cReading{Source: c2cSourceNVML, Err: unsupported}, Attrs: []c2cReading{
				{Source: c2cSourceAtomics, Value: "1", Err: errors.New("invalid value")},
				{Source: c2cSourceHostPageTabs, Value: "1"},
			}},
			want: c2cLinkEvidence{C2C: false, Evidence: []string{
				"basis: nvml c2c mode unavailable; driver attributes do not establish a hardware-coherent arm64 link (goarch arm64)",
				c2cSourceNVML + ": unavailable: not supported",
				c2cSourceAtomics + ": unavailable: invalid value",
				c2cSourceHostPageTabs + "=1",
			}},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tt.r.evidence()
			if got.String() != tt.want.String() {
				t.Errorf("evidence:\n got %s\nwant %s", got, tt.want)
			}
		})
	}
}
