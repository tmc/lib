package cuda

import (
	"encoding/binary"
	"strings"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
)

func TestLocalizedLocation(t *testing.T) {
	tests := []struct {
		name            string
		ordinal, domain int
		wantErr         string
	}{
		{name: "device 0 domain 0"},
		{name: "device 3 domain 1", ordinal: 3, domain: 1},
		{name: "largest", ordinal: 255, domain: 255},
		{name: "negative domain", domain: -1, wantErr: "locality domain -1"},
		{name: "domain too large", domain: 256, wantErr: "locality domain 256"},
		{name: "ordinal too large", ordinal: 256, wantErr: "device ordinal 256"},
		{name: "negative ordinal", ordinal: -1, wantErr: "device ordinal -1"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			loc, err := localizedLocation(tt.ordinal, tt.domain)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("localizedLocation() error = %v, want one containing %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if loc.Type != driver.MemLocationTypeDeviceLocalityDomain {
				t.Errorf("type = %v, want MemLocationTypeDeviceLocalityDomain", loc.Type)
			}
			// CUmemLocation's localized member is {unsigned char deviceId;
			// unsigned char localityDomainId;} over the id field: the
			// device in its first byte and the domain in its second.
			id := (*[4]byte)(unsafe.Pointer(&loc.Id))
			if got := binary.LittleEndian.Uint16(id[:2]); got != uint16(tt.ordinal)|uint16(tt.domain)<<8 {
				t.Errorf("id bytes = %x, want device %d then domain %d", id[:2], tt.ordinal, tt.domain)
			}
			if id[2] != 0 || id[3] != 0 {
				t.Errorf("id bytes = %x, want the rest zero", id)
			}
		})
	}
}

func TestLocalizedProp(t *testing.T) {
	prop, err := localizedProp(2, 1)
	if err != nil {
		t.Fatal(err)
	}
	if prop.Type != driver.MemAllocationTypePinned || prop.RequestedHandleTypes != 0 {
		t.Errorf("prop = %+v, want pinned memory with no handle types", prop)
	}
	if l := prop.Location.Localized(); prop.Location.Type != driver.MemLocationTypeDeviceLocalityDomain || l.DeviceId != 2 || l.LocalityDomainId != 1 {
		t.Errorf("location = %+v, localized %+v, want device 2 domain 1", prop.Location, *l)
	}
	if _, err := localizedProp(0, 300); err == nil {
		t.Error("localizedProp(0, 300) succeeded, want an error")
	}
}

func TestRoundUp(t *testing.T) {
	tests := []struct {
		n, g, want uint64
		wantErr    bool
	}{
		{n: 1, g: 2 << 20, want: 2 << 20},
		{n: 2 << 20, g: 2 << 20, want: 2 << 20},
		{n: 2<<20 + 1, g: 2 << 20, want: 4 << 20},
		{n: 5, g: 0, wantErr: true},
		{n: ^uint64(0) - 1, g: 2 << 20, wantErr: true},
	}
	for _, tt := range tests {
		got, err := roundUp(tt.n, tt.g)
		if (err != nil) != tt.wantErr || got != tt.want {
			t.Errorf("roundUp(%d, %d) = %d, %v; want %d, error %v", tt.n, tt.g, got, err, tt.want, tt.wantErr)
		}
	}
}

func TestDefaultPoolCloseIsNoOp(t *testing.T) {
	// A pool cudamem did not create is not destroyed: Close of a
	// non-owned pool must not reach the driver.
	p := &Pool{raw: driver.MemoryPool(1)}
	if err := p.Close(); err != nil {
		t.Fatalf("Close of a default pool = %v, want nil", err)
	}
}

func TestPoolClosedAndNilGuards(t *testing.T) {
	var nilPool *Pool
	if err := nilPool.TrimTo(0); err == nil || !strings.Contains(err.Error(), "nil pool") {
		t.Fatalf("nil Pool.TrimTo = %v, want nil pool error", err)
	}
	if _, err := nilPool.LocalityDomain(); err == nil || !strings.Contains(err.Error(), "nil pool") {
		t.Fatalf("nil Pool.LocalityDomain = %v, want nil pool error", err)
	}

	closed := &Pool{raw: driver.MemoryPool(1), closed: true}
	if err := closed.TrimTo(0); err == nil || !strings.Contains(err.Error(), "pool is closed") {
		t.Fatalf("closed Pool.TrimTo = %v, want closed error", err)
	}
	if _, err := closed.LocalityDomain(); err == nil || !strings.Contains(err.Error(), "pool is closed") {
		t.Fatalf("closed Pool.LocalityDomain = %v, want closed error", err)
	}

	noDev := &Pool{raw: driver.MemoryPool(1)}
	if err := noDev.TrimTo(0); err == nil || !strings.Contains(err.Error(), "nil pool device") {
		t.Fatalf("nil-device Pool.TrimTo = %v, want nil pool device error", err)
	}
	if _, err := noDev.LocalityDomain(); err == nil || !strings.Contains(err.Error(), "nil pool device") {
		t.Fatalf("nil-device Pool.LocalityDomain = %v, want nil pool device error", err)
	}
}
