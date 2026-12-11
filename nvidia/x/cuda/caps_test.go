package cuda

import (
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
)

func TestMemoryModelString(t *testing.T) {
	if got := MemoryDiscrete.String(); got != "discrete" {
		t.Errorf("MemoryDiscrete.String() = %q, want %q", got, "discrete")
	}
	if got := MemoryCoherentC2C.String(); got != "coherent-c2c" {
		t.Errorf("MemoryCoherentC2C.String() = %q, want %q", got, "coherent-c2c")
	}
	if got := MemoryIntegrated.String(); got != "integrated" {
		t.Errorf("MemoryIntegrated.String() = %q, want %q", got, "integrated")
	}
	if got := MemoryModel(42).String(); got != "MemoryModel(42)" {
		t.Errorf("MemoryModel(42).String() = %q, want %q", got, "MemoryModel(42)")
	}
}

func TestDeviceCapsFrom(t *testing.T) {
	tests := []struct {
		name      string
		sm        SM
		devName   string
		totalMem  uint64
		attrs     map[driver.DeviceAttribute]int
		attrErrs  map[driver.DeviceAttribute]error
		wantModel MemoryModel
		wantHMM   bool
		wantClust bool
		wantMcast bool
	}{
		{
			name:     "H100 discrete with HMM, multicast and cluster",
			sm:       SM{Major: 9, Minor: 0},
			devName:  "NVIDIA H100 80GB HBM3",
			totalMem: 80 << 30,
			attrs: map[driver.DeviceAttribute]int{
				driver.DevAttrMultiprocessorCount:                    132,
				driver.DevAttrL2CacheSize:                            50 << 20,
				driver.DevAttrMaxSharedMemoryPerBlock:                48 << 10,
				driver.DevAttrMaxSharedMemoryPerBlockOptin:           227 << 10,
				driver.DevAttrMaxSharedMemoryPerMultiprocessor:       228 << 10,
				driver.DevAttrMaxThreadsPerMultiprocessor:            2048,
				driver.DevAttrMaxBlocksPerMultiprocessor:             32,
				driver.DevAttrIntegrated:                             0,
				driver.DevAttrUnifiedAddressing:                      1,
				driver.DevAttrPageableMemoryAccess:                   1,
				driver.DevAttrPageableMemoryAccessUsesHostPageTables: 0,
				driver.DevAttrConcurrentManagedAccess:                1,
				driver.DevAttrMulticastSupported:                     1,
			},
			wantModel: MemoryDiscrete,
			wantHMM:   true,
			wantClust: true,
			wantMcast: true,
		},
		{
			name:     "GB10 integrated SoC",
			sm:       SM{Major: 12, Minor: 1},
			devName:  "NVIDIA GB10",
			totalMem: 128 << 30,
			attrs: map[driver.DeviceAttribute]int{
				driver.DevAttrMultiprocessorCount:                    48,
				driver.DevAttrL2CacheSize:                            24 << 20,
				driver.DevAttrMaxSharedMemoryPerBlock:                48 << 10,
				driver.DevAttrMaxSharedMemoryPerBlockOptin:           99 << 10,
				driver.DevAttrMaxSharedMemoryPerMultiprocessor:       100 << 10,
				driver.DevAttrMaxThreadsPerMultiprocessor:            1536,
				driver.DevAttrMaxBlocksPerMultiprocessor:             24,
				driver.DevAttrIntegrated:                             1,
				driver.DevAttrUnifiedAddressing:                      1,
				driver.DevAttrPageableMemoryAccess:                   1,
				driver.DevAttrPageableMemoryAccessUsesHostPageTables: 1,
				driver.DevAttrConcurrentManagedAccess:                1,
				driver.DevAttrMulticastSupported:                     0,
			},
			wantModel: MemoryIntegrated,
			wantHMM:   false,
			wantClust: true,
			wantMcast: false,
		},
		{
			name:     "GH200 coherent NVLink-C2C ATS",
			sm:       SM{Major: 9, Minor: 0},
			devName:  "NVIDIA GH200 480GB",
			totalMem: 96 << 30,
			attrs: map[driver.DeviceAttribute]int{
				driver.DevAttrMultiprocessorCount:                    132,
				driver.DevAttrL2CacheSize:                            50 << 20,
				driver.DevAttrMaxSharedMemoryPerBlock:                48 << 10,
				driver.DevAttrMaxSharedMemoryPerBlockOptin:           227 << 10,
				driver.DevAttrMaxSharedMemoryPerMultiprocessor:       228 << 10,
				driver.DevAttrMaxThreadsPerMultiprocessor:            2048,
				driver.DevAttrMaxBlocksPerMultiprocessor:             32,
				driver.DevAttrIntegrated:                             0,
				driver.DevAttrUnifiedAddressing:                      1,
				driver.DevAttrPageableMemoryAccess:                   1,
				driver.DevAttrPageableMemoryAccessUsesHostPageTables: 1,
				driver.DevAttrConcurrentManagedAccess:                1,
				driver.DevAttrMulticastSupported:                     1,
			},
			wantModel: MemoryCoherentC2C,
			wantHMM:   false,
			wantClust: true,
			wantMcast: true,
		},
		{
			name:     "A100 pre-Hopper discrete without HMM and unsupported multicast attr",
			sm:       SM{Major: 8, Minor: 0},
			devName:  "NVIDIA A100-SXM4-80GB",
			totalMem: 80 << 30,
			attrs: map[driver.DeviceAttribute]int{
				driver.DevAttrMultiprocessorCount:                    108,
				driver.DevAttrL2CacheSize:                            40 << 20,
				driver.DevAttrMaxSharedMemoryPerBlock:                48 << 10,
				driver.DevAttrMaxSharedMemoryPerBlockOptin:           163 << 10,
				driver.DevAttrMaxSharedMemoryPerMultiprocessor:       164 << 10,
				driver.DevAttrMaxThreadsPerMultiprocessor:            2048,
				driver.DevAttrMaxBlocksPerMultiprocessor:             32,
				driver.DevAttrIntegrated:                             0,
				driver.DevAttrUnifiedAddressing:                      1,
				driver.DevAttrPageableMemoryAccess:                   0,
				driver.DevAttrPageableMemoryAccessUsesHostPageTables: 0,
				driver.DevAttrConcurrentManagedAccess:                1,
			},
			attrErrs: map[driver.DeviceAttribute]error{
				driver.DevAttrMulticastSupported: driver.ErrInvalidValue,
			},
			wantModel: MemoryDiscrete,
			wantHMM:   false,
			wantClust: false,
			wantMcast: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			caps, err := deviceCapsFrom(capsSource{
				name:     func() (string, error) { return tt.devName, nil },
				totalMem: func() (uint64, error) { return tt.totalMem, nil },
				sm:       func() (SM, error) { return tt.sm, nil },
				attr: func(a driver.DeviceAttribute) (int, error) {
					if err, ok := tt.attrErrs[a]; ok {
						return 0, err
					}
					return tt.attrs[a], nil
				},
			})
			if err != nil {
				t.Fatalf("deviceCapsFrom: %v", err)
			}
			if caps.SM != tt.sm {
				t.Errorf("SM = %+v, want %+v", caps.SM, tt.sm)
			}
			if caps.Name != tt.devName {
				t.Errorf("Name = %q, want %q", caps.Name, tt.devName)
			}
			if caps.TotalMemBytes != tt.totalMem {
				t.Errorf("TotalMemBytes = %d, want %d", caps.TotalMemBytes, tt.totalMem)
			}
			if caps.SMCount != tt.attrs[driver.DevAttrMultiprocessorCount] {
				t.Errorf("SMCount = %d, want %d", caps.SMCount, tt.attrs[driver.DevAttrMultiprocessorCount])
			}
			if caps.L2CacheBytes != int64(tt.attrs[driver.DevAttrL2CacheSize]) {
				t.Errorf("L2CacheBytes = %d, want %d", caps.L2CacheBytes, tt.attrs[driver.DevAttrL2CacheSize])
			}
			if caps.MaxSharedPerBlock != tt.attrs[driver.DevAttrMaxSharedMemoryPerBlock] {
				t.Errorf("MaxSharedPerBlock = %d, want %d", caps.MaxSharedPerBlock, tt.attrs[driver.DevAttrMaxSharedMemoryPerBlock])
			}
			if caps.MaxSharedPerBlockOptin != tt.attrs[driver.DevAttrMaxSharedMemoryPerBlockOptin] {
				t.Errorf("MaxSharedPerBlockOptin = %d, want %d", caps.MaxSharedPerBlockOptin, tt.attrs[driver.DevAttrMaxSharedMemoryPerBlockOptin])
			}
			if caps.MaxSharedPerSM != tt.attrs[driver.DevAttrMaxSharedMemoryPerMultiprocessor] {
				t.Errorf("MaxSharedPerSM = %d, want %d", caps.MaxSharedPerSM, tt.attrs[driver.DevAttrMaxSharedMemoryPerMultiprocessor])
			}
			if caps.MaxThreadsPerSM != tt.attrs[driver.DevAttrMaxThreadsPerMultiprocessor] {
				t.Errorf("MaxThreadsPerSM = %d, want %d", caps.MaxThreadsPerSM, tt.attrs[driver.DevAttrMaxThreadsPerMultiprocessor])
			}
			if caps.MaxBlocksPerSM != tt.attrs[driver.DevAttrMaxBlocksPerMultiprocessor] {
				t.Errorf("MaxBlocksPerSM = %d, want %d", caps.MaxBlocksPerSM, tt.attrs[driver.DevAttrMaxBlocksPerMultiprocessor])
			}
			if caps.MemoryModel != tt.wantModel {
				t.Errorf("MemoryModel = %v, want %v", caps.MemoryModel, tt.wantModel)
			}
			if caps.HasHMM != tt.wantHMM {
				t.Errorf("HasHMM = %v, want %v", caps.HasHMM, tt.wantHMM)
			}
			if caps.ConcurrentManaged != (tt.attrs[driver.DevAttrConcurrentManagedAccess] != 0) {
				t.Errorf("ConcurrentManaged = %v, want %v", caps.ConcurrentManaged, tt.attrs[driver.DevAttrConcurrentManagedAccess] != 0)
			}
			if caps.ClusterLaunch != tt.wantClust {
				t.Errorf("ClusterLaunch = %v, want %v", caps.ClusterLaunch, tt.wantClust)
			}
			if caps.MulticastSupported != tt.wantMcast {
				t.Errorf("MulticastSupported = %v, want %v", caps.MulticastSupported, tt.wantMcast)
			}
		})
	}
}

func TestDeviceCapsErrors(t *testing.T) {
	var nilDev *Device
	if _, err := nilDev.Caps(); err == nil {
		t.Fatal("(*Device)(nil).Caps() = nil error, want error")
	}

	wantErr := errors.New("driver boom")
	_, err := deviceCapsFrom(capsSource{
		name:     func() (string, error) { return "GPU", nil },
		totalMem: func() (uint64, error) { return 0, nil },
		sm:       func() (SM, error) { return SM{Major: 9, Minor: 0}, nil },
		attr: func(a driver.DeviceAttribute) (int, error) {
			if a == driver.DevAttrL2CacheSize {
				return 0, wantErr
			}
			return 0, nil
		},
	})
	if !errors.Is(err, wantErr) {
		t.Errorf("deviceCapsFrom err = %v, want %v", err, wantErr)
	}
}
