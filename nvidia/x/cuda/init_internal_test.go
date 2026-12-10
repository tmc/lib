package cuda

import (
	"errors"
	"testing"
)

func TestInitRetryAfterTransientError(t *testing.T) {
	initMu.Lock()
	origInited := inited
	origFn := initFn
	inited = false
	initMu.Unlock()
	t.Cleanup(func() {
		initMu.Lock()
		inited = origInited
		initFn = origFn
		initMu.Unlock()
	})

	transient := errors.New("driver busy")
	calls := 0
	initMu.Lock()
	initFn = func() error {
		calls++
		if calls == 1 {
			return transient
		}
		return nil
	}
	initMu.Unlock()

	if err := Init(); !errors.Is(err, transient) {
		t.Fatalf("first Init() = %v, want %v", err, transient)
	}
	if err := Init(); err != nil {
		t.Fatalf("second Init() = %v, want nil", err)
	}
	if err := Init(); err != nil {
		t.Fatalf("third Init() = %v, want nil", err)
	}
	if calls != 2 {
		t.Fatalf("initFn calls = %d, want 2 (retry once then latch success)", calls)
	}
}
