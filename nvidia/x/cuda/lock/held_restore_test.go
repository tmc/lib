package lock

import (
	"os"
	"testing"
)

// TestReleaseRestoresPriorHeld checks that a root acquisition in the
// default directory, which exports its own pid in GPU_LOCK_HELD, restores
// the value it replaced when released, through a nested acquisition and
// across a second root.
func TestReleaseRestoresPriorHeld(t *testing.T) {
	for _, prior := range []string{"", "4242"} {
		t.Run("prior="+prior, func(t *testing.T) {
			t.Setenv("GPU_LOCKDIR", privateGuardDir(t))
			t.Setenv("GPU_LOCK_HELD", prior)
			root, err := Acquire(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			if root.IsNested() {
				t.Fatal("first acquisition is nested")
			}
			own := os.Getenv("GPU_LOCK_HELD")
			if own == prior {
				t.Fatalf("root acquisition left GPU_LOCK_HELD = %q", own)
			}
			nested, err := Acquire(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			if !nested.IsNested() {
				t.Fatal("second acquisition is not nested")
			}
			if err := nested.Release(); err != nil {
				t.Fatal(err)
			}
			if got := os.Getenv("GPU_LOCK_HELD"); got != own {
				t.Fatalf("after nested release GPU_LOCK_HELD = %q, want the root's %q", got, own)
			}
			if err := root.Release(); err != nil {
				t.Fatal(err)
			}
			if got := os.Getenv("GPU_LOCK_HELD"); got != prior {
				t.Fatalf("after root release GPU_LOCK_HELD = %q, want the prior %q", got, prior)
			}
			// A second root sees the restored value, not the first root's.
			again, err := Acquire(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			if err := again.Release(); err != nil {
				t.Fatal(err)
			}
			if got := os.Getenv("GPU_LOCK_HELD"); got != prior {
				t.Errorf("after a second root's release GPU_LOCK_HELD = %q, want the prior %q", got, prior)
			}
		})
	}
}
