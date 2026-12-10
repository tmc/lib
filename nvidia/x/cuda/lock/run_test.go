package lock

import (
	"strings"
	"testing"
)

func TestRunEnvDeduplicates(t *testing.T) {
	base := []string{
		"PATH=/usr/bin",
		"GPU_LOCK_HELD=111",
		"GPU_LOCK_HELD=222",
		"GPU_LOCKDIR=/old/lock",
		"OTHER=ok",
	}

	got := runEnv(base, 999, "/new/lock", true)
	var held, dir int
	for _, kv := range got {
		if strings.HasPrefix(kv, "GPU_LOCK_HELD=") {
			held++
			if kv != "GPU_LOCK_HELD=999" {
				t.Fatalf("unexpected GPU_LOCK_HELD entry: %q", kv)
			}
		}
		if strings.HasPrefix(kv, "GPU_LOCKDIR=") {
			dir++
			if kv != "GPU_LOCKDIR=/new/lock" {
				t.Fatalf("unexpected GPU_LOCKDIR entry: %q", kv)
			}
		}
	}
	if held != 1 {
		t.Fatalf("GPU_LOCK_HELD count = %d, want 1 (env=%v)", held, got)
	}
	if dir != 1 {
		t.Fatalf("GPU_LOCKDIR count = %d, want 1 (env=%v)", dir, got)
	}

	// When setDir is false, GPU_LOCK_HELD is still deduplicated and GPU_LOCKDIR is left untouched.
	gotDefault := runEnv(base, 888, "/default/lock", false)
	held = 0
	dir = 0
	for _, kv := range gotDefault {
		if strings.HasPrefix(kv, "GPU_LOCK_HELD=") {
			held++
			if kv != "GPU_LOCK_HELD=888" {
				t.Fatalf("unexpected GPU_LOCK_HELD entry: %q", kv)
			}
		}
		if strings.HasPrefix(kv, "GPU_LOCKDIR=") {
			dir++
		}
	}
	if held != 1 || dir != 1 {
		t.Fatalf("default dir env counts: held=%d dir=%d, want 1, 1 (env=%v)", held, dir, gotDefault)
	}
}
