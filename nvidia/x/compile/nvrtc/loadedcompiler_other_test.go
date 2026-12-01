//go:build !linux

package nvrtc

import "testing"

func TestLoadedCompilerIdentityUnavailable(t *testing.T) {
	if id, reason, err := loadedCompilerIdentity("/unverified/compiler.so"); id != "" || reason == "" || err != nil {
		t.Fatalf("unavailable mapping invented: %q %q %v", id, reason, err)
	}
}
