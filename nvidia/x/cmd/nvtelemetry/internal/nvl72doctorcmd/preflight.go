package nvl72doctorcmd

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// A CubinPreflight is the result of checking a cubin set against the
// devices of one node, as -load-cubins writes it.
//
// Status is PASS, FAIL or NOT_RUN. Without -expect-refused it is PASS
// only if the driver is new enough for the toolkit that built the set
// and every cubin's target may run on every device and loaded on it.
// With -expect-refused (a control set built for another architecture) it
// is PASS only if the target check refused every cubin on every device.
// Evaluated against a facts file, no cubin is loaded and Status is
// NOT_RUN at best.
type CubinPreflight struct {
	Schema        int         `json:"schema"`
	Target        string      `json:"target"`
	ExpectRefused bool        `json:"expect_refused,omitempty"`
	Toolkit       string      `json:"toolkit"`
	Driver        int         `json:"cuda_driver_version"` // 13000 is CUDA 13.0
	DriverError   string      `json:"driver_error,omitempty"`
	Devices       []string    `json:"devices"` // compute capability of each device, "10.3"
	Source        string      `json:"source"`  // "driver" or "facts"
	Records       []CubinLoad `json:"records"`
	Status        string      `json:"status"`
	Reason        string      `json:"reason,omitempty"`
}

// A CubinLoad is one cubin checked against one device.
type CubinLoad struct {
	Kernel   string `json:"kernel"`
	File     string `json:"file"`
	SHA256   string `json:"sha256"`
	Target   string `json:"target"` // read from the cubin, not the manifest
	Device   int    `json:"device"`
	DeviceCC string `json:"device_cc"`
	// TargetOK reports whether the cubin's target may run on the device
	// by NVIDIA's documented rule (cudasass.Target.RunsOn).
	TargetOK bool   `json:"target_ok"`
	Detail   string `json:"detail,omitempty"`
	// Load is "ok", "not_run", or the driver's error from cuModuleLoadData.
	Load string `json:"load"`
}

// A cudaDevice is one device the preflight loads cubins on.
type cudaDevice struct {
	Major, Minor int
	// load loads image into the device's primary context and unloads it.
	// It is nil when the device facts came from a file.
	load func(image []byte) error
}

// openDevices returns this node's CUDA devices and the driver's CUDA
// version. Tests replace it.
var openDevices = driverDevices

func driverDevices() ([]cudaDevice, int, error) {
	if err := driver.Init(0); err != nil {
		return nil, 0, err
	}
	version, err := driver.DriverGetVersion()
	if err != nil {
		return nil, 0, fmt.Errorf("driver version: %w", err)
	}
	n, err := driver.DeviceGetCount()
	if err != nil {
		return nil, version, fmt.Errorf("device count: %w", err)
	}
	var ds []cudaDevice
	for i := range n {
		d, err := driver.DeviceGet(i)
		if err != nil {
			return nil, version, fmt.Errorf("device %d: %w", i, err)
		}
		major, err := d.Attribute(driver.DevAttrComputeCapabilityMajor)
		if err != nil {
			return nil, version, fmt.Errorf("device %d: %w", i, err)
		}
		minor, err := d.Attribute(driver.DevAttrComputeCapabilityMinor)
		if err != nil {
			return nil, version, fmt.Errorf("device %d: %w", i, err)
		}
		ds = append(ds, cudaDevice{Major: int(major), Minor: int(minor), load: loader(d)})
	}
	return ds, version, nil
}

// loader returns a function that loads a cubin into d's primary context
// and unloads it again.
func loader(d driver.Device) func([]byte) error {
	return func(image []byte) error {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		ctx, err := d.PrimaryCtxRetain()
		if err != nil {
			return err
		}
		defer d.PrimaryCtxRelease()
		if err := ctx.SetCurrent(); err != nil {
			return err
		}
		m, err := driver.ModuleLoadData(image)
		if err != nil {
			return err
		}
		return m.Close()
	}
}

// factsDevices returns the devices a facts file records, which cannot
// load anything.
func factsDevices(f Facts) []cudaDevice {
	var ds []cudaDevice
	for _, g := range f.GPUs {
		ds = append(ds, cudaDevice{Major: g.Major, Minor: g.Minor})
	}
	return ds
}

// preflightCubins checks the cubin set in dir, described by its
// cubins.json, against devs.
func preflightCubins(dir string, devs []cudaDevice, driverVersion int, driverErr error, expectRefused bool, source string) (*CubinPreflight, error) {
	var m CubinManifest
	data, err := os.ReadFile(filepath.Join(dir, "cubins.json"))
	if err == nil {
		err = json.Unmarshal(data, &m)
	}
	if err != nil {
		return nil, fmt.Errorf("read cubin manifest: %w", err)
	}
	p := &CubinPreflight{Schema: 1, Target: m.Target, ExpectRefused: expectRefused, Toolkit: m.Toolkit, Driver: driverVersion, Source: source}
	if driverErr != nil {
		p.DriverError = driverErr.Error()
	}
	for _, d := range devs {
		p.Devices = append(p.Devices, fmt.Sprintf("%d.%d", d.Major, d.Minor))
	}
	var fails []string
	fail := func(format string, args ...any) { fails = append(fails, fmt.Sprintf(format, args...)) }
	if p.DriverError != "" {
		fail("driver: %s", p.DriverError)
	}
	if len(devs) == 0 {
		fail("no devices")
	}
	if need, ok := toolkitMajor(m.Toolkit); !ok {
		fail("manifest toolkit %q has no release", m.Toolkit)
	} else if driverVersion/1000 < need {
		fail("driver supports CUDA %s; cubins from CUDA %d.x need a CUDA %d.x driver or newer", cudaVersion(driverVersion), need, need)
	}
	if len(m.Cubins) == 0 {
		fail("manifest lists no cubins")
	}
	loaded, refused, notRun := 0, 0, 0
	for _, c := range m.Cubins {
		if c.File == "" && slices.ContainsFunc(c.Checks, func(k KernelCheck) bool { return k.Name == "compile" && k.Status == "not_run" }) {
			continue // the toolkit cannot build it; no cubin to load
		}
		image, err := os.ReadFile(filepath.Join(dir, c.File))
		if err != nil {
			fail("%s: %v", c.File, err)
			continue
		}
		sum := sha256.Sum256(image)
		if got := hex.EncodeToString(sum[:]); got != c.SHA256 {
			fail("%s: sha256 %s, manifest %s", c.File, got[:12], c.SHA256)
			continue
		}
		t, err := sass.ReadTarget(bytes.NewReader(image))
		if err != nil {
			fail("%s: %v", c.File, err)
			continue
		}
		if t.String() != m.Target {
			fail("%s: cubin target %s, manifest target %s", c.File, t, m.Target)
		}
		for i, d := range devs {
			r := CubinLoad{Kernel: c.Kernel, File: c.File, SHA256: c.SHA256, Target: t.String(), Device: i, DeviceCC: fmt.Sprintf("%d.%d", d.Major, d.Minor), Load: "not_run"}
			r.TargetOK = t.RunsOn(d.Major, d.Minor)
			if !r.TargetOK {
				r.Detail = fmt.Sprintf("%s code may not run on compute capability %s", t, r.DeviceCC)
				refused++
			}
			if d.load == nil {
				notRun++
			} else if err := d.load(image); err != nil {
				r.Load = err.Error()
			} else {
				r.Load = "ok"
				loaded++
			}
			if !expectRefused {
				switch {
				case !r.TargetOK:
					fail("%s on device %d: %s", c.Kernel, i, r.Detail)
				case r.Load != "ok" && r.Load != "not_run":
					fail("%s on device %d: load: %s", c.Kernel, i, r.Load)
				}
			} else if r.TargetOK {
				fail("%s on device %d: control cubin %s was not refused on compute capability %s", c.Kernel, i, t, r.DeviceCC)
			}
			p.Records = append(p.Records, r)
		}
	}
	switch {
	case len(fails) > 0:
		p.Status, p.Reason = "FAIL", strings.Join(fails[:min(len(fails), 3)], "; ")
		if len(fails) > 3 {
			p.Reason += fmt.Sprintf(" (and %d more)", len(fails)-3)
		}
	case notRun > 0 && !expectRefused:
		p.Status, p.Reason = "NOT_RUN", fmt.Sprintf("%d of %d loads not run: device facts from a file; target checks passed", notRun, len(p.Records))
	case expectRefused:
		p.Status, p.Reason = "PASS", fmt.Sprintf("target check refused all %d control records (%d loaded, %d not run by the driver)", refused, loaded, notRun)
	default:
		p.Status = "PASS"
	}
	return p, nil
}

// toolkitMajor returns the major version in a ptxas stamp such as "Cuda
// compilation tools, release 13.5, V13.5.37".
func toolkitMajor(stamp string) (int, bool) {
	_, rest, ok := strings.Cut(stamp, "release ")
	if !ok {
		return 0, false
	}
	major, _, ok := strings.Cut(rest, ".")
	if !ok {
		return 0, false
	}
	n, err := strconv.Atoi(major)
	return n, err == nil
}
