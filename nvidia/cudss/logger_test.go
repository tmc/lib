//go:build linux

package cudss

import "testing"

func TestSetLogFuncFailureAllocatesNoCallback(t *testing.T) {
	if Loaded() {
		t.Skip("library is loaded")
	}
	for i := 0; i < 3; i++ {
		if err := SetLogFunc(func(int, string, string) {}); err == nil {
			t.Skip("library available")
		}
		if logTrampoline != 0 || logRegistered {
			t.Fatalf("after failed SetLogFunc: trampoline=%#x registered=%v", logTrampoline, logRegistered)
		}
	}
}

func TestAddrFuncsUnboundWithoutLibrary(t *testing.T) {
	if Loaded() {
		t.Skip("library is loaded")
	}
	if fnDataSetAddr != nil || fnDataGetAddr != nil {
		t.Fatal("address bindings set without a loaded library")
	}
	if err := bindAddrFuncs(); err == nil {
		t.Skip("library available")
	}
	// A failed attempt must not latch: a second attempt reports the same error source.
	if err := bindAddrFuncs(); err == nil {
		t.Fatal("second bindAddrFuncs succeeded without a library")
	}
}
