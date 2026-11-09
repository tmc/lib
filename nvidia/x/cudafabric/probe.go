package cudafabric

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudaerrors"
)

// Capability records observations from the driver. Attributes omitted from
// Attributes could not be read; their errors are returned by Probe.
type Capability struct {
	Device        driver.Device
	Major, Minor  int
	DriverVersion int
	Attributes    map[driver.DeviceAttribute]int32
	Peers         []driver.Device
	peersRead     bool
}

// Probe reads dev's logical endpoint attributes and accessible peers. The
// package requires driver support for CUDA 13.5 for its PTX 9.5 kernels.
// Missing libraries and failed queries retain their underlying errors.
func Probe(dev driver.Device) (Capability, error) {
	c := Capability{Device: dev, Attributes: make(map[driver.DeviceAttribute]int32)}
	var errs []error
	var err error
	c.Major, c.Minor, err = dev.ComputeCapability()
	if err != nil {
		errs = append(errs, fmt.Errorf("compute capability: %w", err))
	}
	c.DriverVersion, err = driver.DriverGetVersion()
	if err != nil {
		errs = append(errs, fmt.Errorf("driver version: %w", err))
	}
	for _, a := range endpointAttributes {
		v, e := dev.Attribute(a)
		if e != nil {
			errs = append(errs, fmt.Errorf("attribute %s: %w", a, e))
			continue
		}
		c.Attributes[a] = v
	}
	n, e := driver.DeviceGetCount()
	if e != nil {
		errs = append(errs, fmt.Errorf("device count: %w", e))
	} else {
		c.peersRead = true
		for i := 0; i < n; i++ {
			p, e := driver.DeviceGet(i)
			if e != nil {
				c.peersRead = false
				errs = append(errs, fmt.Errorf("device ordinal %d: %w", i, e))
				continue
			}
			if p == dev {
				continue
			}
			v, e := dev.CanAccessPeer(p)
			if e != nil {
				c.peersRead = false
				errs = append(errs, fmt.Errorf("peer %d: %w", p, e))
				continue
			}
			if v != 0 {
				c.Peers = append(c.Peers, p)
			}
		}
	}
	if err := c.validate(); err != nil {
		errs = append(errs, err)
	}
	if len(errs) > 0 {
		return c, fmt.Errorf("cudafabric: probe: %w", errors.Join(errs...))
	}
	return c, nil
}

var endpointAttributes = []driver.DeviceAttribute{
	driver.DevAttrLogicalEndpointUnicastSupported, driver.DevAttrLogicalEndpointMulticastSupported,
	driver.DevAttrLogicalEndpointCountedOpsSupported, driver.DevAttrLogicalEndpointUnicastAccessOnOwnerDeviceSupported,
	driver.DevAttrLogicalEndpointSupportedHandleTypes,
}

func (c Capability) validate() error {
	var missing []error
	if c.Major > 0 && c.Major < 10 {
		missing = append(missing, fmt.Errorf("architecture sm_%d%d requires sm_100 or newer", c.Major, c.Minor))
	}
	if c.DriverVersion > 0 && c.DriverVersion < 13050 {
		missing = append(missing, fmt.Errorf("driver CUDA version %d requires 13050", c.DriverVersion))
	}
	if v, ok := c.Attributes[driver.DevAttrLogicalEndpointUnicastSupported]; ok && v == 0 {
		missing = append(missing, fmt.Errorf("attribute %s is unavailable", driver.DevAttrLogicalEndpointUnicastSupported))
	}
	if c.peersRead && len(c.Peers) == 0 {
		missing = append(missing, errors.New("no accessible peer device"))
	}
	if len(missing) > 0 {
		return fmt.Errorf("cudafabric: %w: %w", errors.Join(missing...), cudaerrors.ErrUnsupported)
	}
	return nil
}
