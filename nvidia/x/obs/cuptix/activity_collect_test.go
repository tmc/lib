package cuptix

import (
	"errors"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/driver"
)

func TestCollectionCompletion(t *testing.T) {
	size := int(unsafe.Sizeof(cupti.ActivityAPI{}))
	pool, err := newBufferPool(size, 1)
	if err != nil {
		t.Fatal(err)
	}
	ptr, bytes := pool.request()
	// Reach test-owned storage through the allocation, not uintptr conversion.
	b := pool.buffers[ptr]
	a := (*cupti.ActivityAPI)(unsafe.Pointer(&b.words[0]))
	*a = cupti.ActivityAPI{Kind: cupti.ActivityKindDriver, Start: 10, End: 20, CorrelationId: 7}
	iterations := 0
	c := collection{pool: pool, limit: 0,
		layouts: map[cupti.ActivityKind]uint{cupti.ActivityKindDriver: uint(size)},
		next: func(_ *uint8, _ uint, out **cupti.Activity) error {
			iterations++
			if iterations > 1 {
				return cupti.ErrMaxLimitReached
			}
			*out = (*cupti.Activity)(unsafe.Pointer(a))
			return nil
		},
		dropped: func(driver.Context, uint32) (uint, error) { return 3, nil },
	}
	c.complete(0, 0, ptr, bytes, bytes)
	if c.discarded != 1 || c.nativeDropped != 3 || c.failures != 0 || len(c.records) != 0 {
		t.Fatalf("discarded=%d dropped=%d failures=%d records=%d", c.discarded, c.nativeDropped, c.failures, len(c.records))
	}
	if pending, _ := pool.status(); pending != 0 {
		t.Fatal("buffer retained after callback")
	}
	ptr, bytes = pool.request()
	c.complete(0, 0, ptr, bytes, 0)
	if c.nativeDropped != 6 {
		t.Fatalf("cumulative dropped=%d", c.nativeDropped)
	}
}

func TestCollectionErrors(t *testing.T) {
	pool, err := newBufferPool(64, 1)
	if err != nil {
		t.Fatal(err)
	}
	want := errors.New("native dropped query failed")
	c := collection{pool: pool, dropped: func(driver.Context, uint32) (uint, error) { return 0, want }}
	ptr, size := pool.request()
	c.complete(0, 0, ptr, size, 0)
	if c.failures != 1 || !errors.Is(c.firstError, want) {
		t.Fatalf("failures=%d error=%v", c.failures, c.firstError)
	}
	c.complete(0, 0, 0, 0, 0)
	if c.failures != 3 || !errors.Is(c.firstError, want) {
		t.Fatal("callback errors lost")
	}
}

func TestExternalCorrelationIsNotIncompleteTiming(t *testing.T) {
	pool, err := newBufferPool(64, 1)
	if err != nil {
		t.Fatal(err)
	}
	ptr, size := pool.request()
	a := (*cupti.ActivityExternalCorrelation)(unsafe.Pointer(&pool.buffers[ptr].words[0]))
	*a = cupti.ActivityExternalCorrelation{Kind: cupti.ActivityKindExternalCorrelation, ExternalKind: cupti.ExternalCorrelationKindCustom0, ExternalId: 99, CorrelationId: 42}
	calls := 0
	c := collection{pool: pool, limit: 1, layouts: map[cupti.ActivityKind]uint{a.Kind: uint(unsafe.Sizeof(*a))}, next: func(_ *uint8, _ uint, out **cupti.Activity) error {
		calls++
		if calls > 1 {
			return cupti.ErrMaxLimitReached
		}
		*out = (*cupti.Activity)(unsafe.Pointer(a))
		return nil
	}, dropped: func(driver.Context, uint32) (uint, error) { return 0, nil }}
	c.complete(0, 0, ptr, size, uint(unsafe.Sizeof(*a)))
	if c.incomplete != 0 || c.failures != 0 || len(c.records) != 1 || c.records[0].ExternalID != 99 {
		t.Fatalf("incomplete=%d failures=%d records=%v", c.incomplete, c.failures, c.records)
	}
}

func TestMemoryInstantCompleteness(t *testing.T) {
	for _, timestamp := range []uint64{0, 10} {
		size := int(unsafe.Sizeof(cupti.ActivityMemory4{}))
		pool, err := newBufferPool(size, 1)
		if err != nil {
			t.Fatal(err)
		}
		ptr, n := pool.request()
		a := (*cupti.ActivityMemory4)(unsafe.Pointer(&pool.buffers[ptr].words[0]))
		*a = cupti.ActivityMemory4{Kind: cupti.ActivityKindMemory2, Timestamp: timestamp}
		calls := 0
		c := collection{pool: pool, limit: 1, layouts: map[cupti.ActivityKind]uint{a.Kind: uint(size)}, next: func(_ *uint8, _ uint, out **cupti.Activity) error {
			calls++
			if calls > 1 {
				return cupti.ErrMaxLimitReached
			}
			*out = (*cupti.Activity)(unsafe.Pointer(a))
			return nil
		}, dropped: func(driver.Context, uint32) (uint, error) { return 0, nil }}
		c.complete(0, 0, ptr, n, n)
		want := uint64(0)
		if timestamp == 0 {
			want = 1
		}
		if c.incomplete != want || c.failures != 0 || len(c.records) != 1 {
			t.Fatalf("timestamp=%d incomplete=%d failures=%d", timestamp, c.incomplete, c.failures)
		}
	}
}

func TestCollectionDriverAPIFirewall(t *testing.T) {
	size := int(unsafe.Sizeof(cupti.ActivityAPI{}))
	pool, err := newBufferPool(size*4, 1)
	if err != nil {
		t.Fatal(err)
	}
	ptr, bytes := pool.request()
	b := pool.buffers[ptr]
	apis := unsafe.Slice((*cupti.ActivityAPI)(unsafe.Pointer(&b.words[0])), 3)
	apis[0] = cupti.ActivityAPI{Kind: cupti.ActivityKindDriver, Start: 10, End: 20, CorrelationId: 1, Cbid: 100}
	apis[1] = cupti.ActivityAPI{Kind: cupti.ActivityKindDriver, Start: 21, End: 30, CorrelationId: 2, Cbid: 100}
	apis[2] = cupti.ActivityAPI{Kind: cupti.ActivityKindDriver, Start: 31, End: 40, CorrelationId: 3, Cbid: 200}

	lookups := 0
	idx := 0
	c := collection{
		pool:     pool,
		limit:    10,
		firewall: DefaultDriverAPIFirewall(),
		layouts:  map[cupti.ActivityKind]uint{cupti.ActivityKindDriver: uint(size)},
		driverCallbackName: func(cbid uint32) (string, error) {
			lookups++
			if cbid == 100 {
				return "cuCtxGetCurrent", nil
			}
			return "cuLaunchKernel", nil
		},
		next: func(_ *uint8, _ uint, out **cupti.Activity) error {
			if idx >= 3 {
				return cupti.ErrMaxLimitReached
			}
			*out = (*cupti.Activity)(unsafe.Pointer(&apis[idx]))
			idx++
			return nil
		},
		dropped: func(driver.Context, uint32) (uint, error) { return 0, nil },
	}
	c.complete(0, 0, ptr, bytes, uint(size*3))
	if c.totalDriverAPIs != 3 || c.keptDriverAPIs != 1 || c.droppedDriverAPIs != 2 {
		t.Fatalf("stats: total=%d kept=%d dropped=%d", c.totalDriverAPIs, c.keptDriverAPIs, c.droppedDriverAPIs)
	}
	if lookups != 2 {
		t.Fatalf("cbid lookups = %d, want 2 (cached on second cbid=100)", lookups)
	}
	if len(c.records) != 1 || c.records[0].Name != "cuLaunchKernel" {
		t.Fatalf("records = %+v, want [cuLaunchKernel]", c.records)
	}
	if err := c.checkBlindFirewall(); err != nil {
		t.Fatalf("checkBlindFirewall() = %v", err)
	}
}

// TestSessionFirewallNeedsDriverRecords checks that a session collecting
// only device records gets no driver API firewall, so Close does not report
// it blind, while one collecting driver API records keeps the firewall and
// is still reported blind when every driver API is dropped.
func TestSessionFirewallNeedsDriverRecords(t *testing.T) {
	dropAll := &DriverAPIFirewall{Rules: []FirewallRule{{Op: FirewallExclude}}}
	kernel := []cupti.ActivityKind{cupti.ActivityKindConcurrentKernel}
	withDriver := []cupti.ActivityKind{cupti.ActivityKindConcurrentKernel, cupti.ActivityKindDriver}
	tests := []struct {
		name      string
		config    ActivityConfig
		dropped   uint64 // driver API records the firewall dropped
		wantFW    bool
		wantBlind bool
	}{
		{"kernel only, default", ActivityConfig{Kinds: kernel}, 0, false, false},
		{"kernel only, explicit", ActivityConfig{Kinds: kernel, Firewall: dropAll}, 0, false, false},
		// Requested driver API records that never arrived beside device
		// work still read as blind: CheckBlind's original case.
		{"driver, none arrived", ActivityConfig{Kinds: withDriver}, 0, true, true},
		{"driver, drop all", ActivityConfig{Kinds: withDriver, Firewall: dropAll}, 5, true, true},
		{"driver, unfiltered", ActivityConfig{Kinds: withDriver, UnfilteredDriverAPIs: true}, 0, false, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fw, err := sessionFirewall(tt.config)
			if err != nil {
				t.Fatal(err)
			}
			if (fw != nil) != tt.wantFW {
				t.Fatalf("sessionFirewall = %v, want firewall %v", fw, tt.wantFW)
			}
			c := collection{firewall: fw, deviceWorkRecords: 10, totalDriverAPIs: tt.dropped, droppedDriverAPIs: tt.dropped}
			err = c.checkBlindFirewall()
			if blind := errors.Is(err, ErrBlindAPIFirewall); blind != tt.wantBlind {
				t.Fatalf("checkBlindFirewall() = %v, want blind %v", err, tt.wantBlind)
			}
		})
	}
	if _, err := sessionFirewall(ActivityConfig{Kinds: kernel, Firewall: &DriverAPIFirewall{Rules: []FirewallRule{{Op: "bogus"}}}}); err == nil {
		t.Error("sessionFirewall accepted an invalid firewall on a kernel-only session")
	}
}
