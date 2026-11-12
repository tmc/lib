//go:build !linux

package cuptipcsampling

// bindNVPerf does nothing: collection is restricted to Linux.
func bindNVPerf() error { return nil }
