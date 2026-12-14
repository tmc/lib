package cudatest

import (
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvml"
)

// CUDA ordinal zero is mapped to a busy GPU with NVML handle 7.
func testIdleOperations(t *testing.T, want IdleStatus) idleOperations {
	return idleOperations{
		load:     func(string) error { return nil },
		init:     func() error { return nil },
		shutdown: func() error { return nil },
		processes: func(d nvml.Device, buf []nvml.ProcessInfo) ([]nvml.ProcessInfo, error) {
			if want == IdleUnverified {
				t.Fatalf("queried processes for unverified handle %d", d)
			}
			if d != 7 {
				t.Fatalf("queried NVML handle %d, want 7", d)
			}
			return append(buf, nvml.ProcessInfo{Pid: 101}, nvml.ProcessInfo{Pid: 102}), nil
		},
	}
}

func TestIdleUUID(t *testing.T) {
	const uuid = "01234567-89ab-cdef-fedc-ba9876543210"
	for _, tt := range []struct {
		name   string
		prefix string
		handle nvml.Device
		want   IdleStatus
	}{
		{"remapped GPU", "GPU-", 7, IdleContended},
		{"MIG instance", "MIG-", 7, IdleContended},
		{"unknown UUID", "", 0, IdleUnverified},
		{"null handle", "GPU-", 0, IdleUnverified},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ops := testIdleOperations(t, tt.want)
			ops.uuid = func(dev driver.Device) (driver.Uuid, error) {
				if dev != 0 {
					t.Fatalf("CUDA device = %d, want 0", dev)
				}
				return driver.Uuid{Bytes: [16]byte{
					0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
					0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10,
				}}, nil
			}
			ops.byUUID = func(id string) (nvml.Device, error) {
				if id != tt.prefix+uuid {
					return 0, nvml.ErrNotFound
				}
				return tt.handle, nil
			}
			ops.pciBusID = func(driver.Device) (string, error) {
				t.Fatal("discarded known UUID in favor of PCI address")
				return "", nil
			}
			got := checkDeviceIdle(0, ops)
			if got.Status != tt.want || got.Reason == "" {
				t.Errorf("got %+v, want %v with reason", got, tt.want)
			}
		})
	}
}

func TestIdlePCI(t *testing.T) {
	const pci = "0000:af:1a.0"
	const bus = "00000000:AF:1A.0"
	for _, tt := range []struct {
		name    string
		pci     string
		pciErr  error
		lookup  error
		null    bool
		busID   string
		infoErr error
		mig     uint32
		migErr  error
		want    IdleStatus
	}{
		{name: "full address", pci: pci, busID: bus, want: IdleContended},
		{name: "no MIG support", pci: pci, busID: bus, migErr: nvml.ErrNotSupported, want: IdleContended},
		{name: "missing address", want: IdleUnverified},
		{name: "unavailable address", pciErr: errors.New("no PCI data"), want: IdleUnverified},
		{name: "partial address", pci: "af:1a.0", want: IdleUnverified},
		{name: "malformed address", pci: "0000:af:1a.8", want: IdleUnverified},
		{name: "lookup failed", pci: pci, lookup: nvml.ErrNotFound, want: IdleUnverified},
		{name: "null handle", pci: pci, null: true, busID: bus, want: IdleUnverified},
		{name: "readback failed", pci: pci, infoErr: nvml.ErrNoPermission, busID: bus, want: IdleUnverified},
		{name: "empty readback", pci: pci, want: IdleUnverified},
		{name: "wrong domain", pci: pci, busID: "00000001:AF:1A.0", want: IdleUnverified},
		{name: "wrong function", pci: pci, busID: "00000000:AF:1A.1", want: IdleUnverified},
		{name: "MIG enabled", pci: pci, busID: bus, mig: nvml.DeviceMigEnable, want: IdleUnverified},
		{name: "MIG unknown", pci: pci, busID: bus, migErr: nvml.ErrNoPermission, want: IdleUnverified},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ops := testIdleOperations(t, tt.want)
			ops.uuid = func(driver.Device) (driver.Uuid, error) { return driver.Uuid{}, driver.ErrNotSupported }
			ops.pciBusID = func(driver.Device) (string, error) { return tt.pci, tt.pciErr }
			ops.byPCI = func(id string) (nvml.Device, error) {
				if id != pci {
					t.Fatalf("unexpected PCI lookup %q", id)
				}
				if tt.null {
					return 0, nil
				}
				return 7, tt.lookup
			}
			ops.pciInfo = func(d nvml.Device) (nvml.PciInfo, error) {
				if d != 7 || tt.lookup != nil {
					t.Fatalf("unexpected PCI query for handle %d", d)
				}
				var info nvml.PciInfo
				copy(info.BusId[:], tt.busID)
				return info, tt.infoErr
			}
			ops.migMode = func(nvml.Device) (uint32, uint32, error) { return tt.mig, 0, tt.migErr }
			got := checkDeviceIdle(0, ops)
			if got.Status != tt.want || got.Reason == "" {
				t.Errorf("got %+v, want %v with reason", got, tt.want)
			}
		})
	}
}

func TestIdleNVMLUnavailable(t *testing.T) {
	ops := idleOperations{load: func(string) error { return errors.New("no NVML") }}
	got := checkDeviceIdle(0, ops)
	if got.Status != IdleUnverified || got.Reason == "" {
		t.Errorf("got %+v, want unverified with reason", got)
	}
}
