package cudadevicetable_test

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudadevicetable"
)

// attrs is an [cudadevicetable.AttributeReader] that reports the
// attributes it holds and refuses the rest as a driver that does not know
// them does, with ErrInvalidValue wrapped in a CallError.
type attrs map[driver.DeviceAttribute]int32

func (a attrs) Attribute(attr driver.DeviceAttribute) (int32, error) {
	v, ok := a[attr]
	if !ok {
		return 0, &driver.CallError{Func: "cuDeviceGetAttribute", Result: driver.ErrInvalidValue}
	}
	return v, nil
}

// failing reports err for every attribute.
type failing struct{ err error }

func (f failing) Attribute(driver.DeviceAttribute) (int32, error) { return 0, f.err }

func TestReadLocalityDomains(t *testing.T) {
	tests := []struct {
		name    string
		dev     cudadevicetable.AttributeReader
		want    cudadevicetable.LocalityDomains
		str     string
		divided bool
		wantErr string
	}{
		{
			name: "driver without the attribute",
			dev:  attrs{driver.DevAttrMultiprocessorCount: 48},
			str:  "locality domains unreported",
		},
		{
			name: "undivided",
			dev:  attrs{driver.DevAttrLocalityDomainCount: 1, driver.DevAttrLocalityDomainMultiprocessorCount: 48},
			want: cudadevicetable.LocalityDomains{Reported: true, Count: 1, SMsPerDomain: 48},
			str:  "1 locality domain",
		},
		{
			name:    "two domains",
			dev:     attrs{driver.DevAttrLocalityDomainCount: 2, driver.DevAttrLocalityDomainMultiprocessorCount: 74},
			want:    cudadevicetable.LocalityDomains{Reported: true, Count: 2, SMsPerDomain: 74},
			str:     "2 locality domains of 74 SMs",
			divided: true,
		},
		{
			name:    "count without SMs",
			dev:     attrs{driver.DevAttrLocalityDomainCount: 2},
			want:    cudadevicetable.LocalityDomains{Reported: true, Count: 2},
			str:     "2 locality domains",
			divided: true,
		},
		{
			name:    "other error",
			dev:     failing{&driver.CallError{Func: "cuDeviceGetAttribute", Result: driver.ErrNotInitialized}},
			wantErr: "ErrNotInitialized",
		},
		{
			name:    "negative count",
			dev:     attrs{driver.DevAttrLocalityDomainCount: -1},
			wantErr: "is -1",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := cudadevicetable.ReadLocalityDomains(tt.dev)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("ReadLocalityDomains() error = %v, want one containing %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got != tt.want {
				t.Errorf("ReadLocalityDomains() = %+v, want %+v", got, tt.want)
			}
			if s := got.String(); s != tt.str {
				t.Errorf("String() = %q, want %q", s, tt.str)
			}
			if got.Divided() != tt.divided {
				t.Errorf("Divided() = %v, want %v", got.Divided(), tt.divided)
			}
		})
	}
}

func TestFactsLocalityDomains(t *testing.T) {
	probed := func(v int64, instrument string) cudadevicetable.Value {
		return cudadevicetable.Value{Value: v, Source: cudadevicetable.Probed, Instrument: instrument}
	}
	var f cudadevicetable.Facts
	f.Attributes = map[string]cudadevicetable.Value{"multiprocessorCount": probed(148, "DevAttrMultiprocessorCount")}
	if got := f.LocalityDomains(); got.Reported {
		t.Errorf("record without the attribute: %+v, want unreported", got)
	}
	f.Attributes[cudadevicetable.AttrLocalityDomainCount] = probed(2, "DevAttrLocalityDomainCount")
	f.Attributes[cudadevicetable.AttrLocalityDomainSMs] = probed(74, "DevAttrLocalityDomainMultiprocessorCount")
	want := cudadevicetable.LocalityDomains{Reported: true, Count: 2, SMsPerDomain: 74}
	if got := f.LocalityDomains(); got != want {
		t.Errorf("LocalityDomains() = %+v, want %+v", got, want)
	}
}

// A driver older than the locality-domain attributes refuses them; the
// device is then reported as unreported rather than as one domain.
func ExampleReadLocalityDomains() {
	for _, dev := range []cudadevicetable.AttributeReader{
		attrs{},
		attrs{driver.DevAttrLocalityDomainCount: 1, driver.DevAttrLocalityDomainMultiprocessorCount: 48},
		attrs{driver.DevAttrLocalityDomainCount: 2, driver.DevAttrLocalityDomainMultiprocessorCount: 74},
	} {
		l, err := cudadevicetable.ReadLocalityDomains(dev)
		if err != nil {
			fmt.Println(err)
			continue
		}
		fmt.Println(l, l.Divided())
	}
	// Output:
	// locality domains unreported false
	// 1 locality domain false
	// 2 locality domains of 74 SMs true
}
