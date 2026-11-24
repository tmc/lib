//go:build !linux

package hotreload_test

import (
	"os"
	"runtime"
	"testing"
)

// TestScorerABBAAcceptanceNative skips cleanly when HOTRELOAD_NATIVE_SCORER is
// unset and fails loudly if enabled on a non-Linux host.
func TestScorerABBAAcceptanceNative(t *testing.T) {
	if os.Getenv("HOTRELOAD_NATIVE_SCORER") != "1" {
		t.Skip("native qualification pending: HOTRELOAD_NATIVE_SCORER=1 required")
	}
	t.Fatalf("native gate enabled but TestScorerABBAAcceptanceNative requires linux (got %s)", runtime.GOOS)
}
