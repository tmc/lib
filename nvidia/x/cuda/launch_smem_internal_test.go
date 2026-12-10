package cuda

import (
	"fmt"
	"sync"
	"testing"
)

func TestKernelPrepareSharedMemCache(t *testing.T) {
	k := &Kernel{}

	var (
		staticCalls   int
		checkCalls    int
		getMaxCalls   int
		setMaxCalls   int
		currentMax    = 49152
		devMaxOptin   = 101376
		staticSmemVal = 1024
	)

	getStatic := func() (int, error) {
		staticCalls++
		return staticSmemVal, nil
	}
	checkLimit := func(staticSmem, req int) (int, error) {
		checkCalls++
		maxDyn := devMaxOptin - staticSmem
		if req > maxDyn {
			return maxDyn, fmt.Errorf("exceeds limit")
		}
		return maxDyn, nil
	}
	getMax := func() (int, error) {
		getMaxCalls++
		return currentMax, nil
	}
	setMax := func(v int) error {
		setMaxCalls++
		currentMax = v
		return nil
	}

	// First call at 32 KiB populates static and maxDynamic cache without SetAttribute.
	if err := k.prepareSharedMemWith(32768, getStatic, checkLimit, getMax, setMax); err != nil {
		t.Fatalf("first prepare: %v", err)
	}
	if staticCalls != 1 || checkCalls != 1 || getMaxCalls != 1 || setMaxCalls != 0 {
		t.Fatalf("after first prepare: static=%d check=%d getMax=%d setMax=%d, want 1,1,1,0",
			staticCalls, checkCalls, getMaxCalls, setMaxCalls)
	}

	// Repeated calls at or below cached high-water mark make zero driver calls.
	for _, req := range []int{32768, 49152, 16384} {
		if err := k.prepareSharedMemWith(req, getStatic, checkLimit, getMax, setMax); err != nil {
			t.Fatalf("cached prepare(%d): %v", req, err)
		}
	}
	if staticCalls != 1 || checkCalls != 1 || getMaxCalls != 1 || setMaxCalls != 0 {
		t.Fatalf("after cached prepares: static=%d check=%d getMax=%d setMax=%d, want 1,1,1,0",
			staticCalls, checkCalls, getMaxCalls, setMaxCalls)
	}

	// Raising above high-water mark reuses cached staticSmem, checks limit, sets, and reads back.
	if err := k.prepareSharedMemWith(65536, getStatic, checkLimit, getMax, setMax); err != nil {
		t.Fatalf("raise prepare: %v", err)
	}
	if staticCalls != 1 || checkCalls != 2 || getMaxCalls != 2 || setMaxCalls != 1 {
		t.Fatalf("after raise prepare: static=%d check=%d getMax=%d setMax=%d, want 1,2,2,1",
			staticCalls, checkCalls, getMaxCalls, setMaxCalls)
	}

	// Subsequent calls up to 65536 hit cache with zero driver calls.
	if err := k.prepareSharedMemWith(65536, getStatic, checkLimit, getMax, setMax); err != nil {
		t.Fatalf("post-raise cached prepare: %v", err)
	}
	if staticCalls != 1 || checkCalls != 2 || getMaxCalls != 2 || setMaxCalls != 1 {
		t.Fatalf("after post-raise cached prepare: static=%d check=%d getMax=%d setMax=%d, want 1,2,2,1",
			staticCalls, checkCalls, getMaxCalls, setMaxCalls)
	}

	// Exceeding device opt-in limit fails without corrupting the cache.
	if err := k.prepareSharedMemWith(devMaxOptin, getStatic, checkLimit, getMax, setMax); err == nil {
		t.Fatal("prepare exceeding device limit succeeded, want error")
	}

	// Concurrent cached prepares are race-free.
	var wg sync.WaitGroup
	for range 16 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := k.prepareSharedMemWith(65536, getStatic, checkLimit, getMax, setMax); err != nil {
				t.Errorf("concurrent prepare: %v", err)
			}
		}()
	}
	wg.Wait()
}
