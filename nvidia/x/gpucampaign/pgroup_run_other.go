//go:build !linux || android

package gpucampaign

import (
	"context"
	"fmt"
	"os/exec"
	"time"
)

// runProcessGroup runs cmd and kills its process group on cancellation.
// Unlike the Linux version, exec.Cmd reaps the child, so the group signal
// can race with the reap and reach a reused process group ID.
func runProcessGroup(_ context.Context, cmd *exec.Cmd) error {
	cmd.Cancel = func() error { return killProcessGroup(cmd.Process) }
	return cmd.Run()
}

func processGroupDeadlineReason(_ error, cap time.Duration) string {
	return fmt.Sprintf("cap %v expired; process group killed", cap)
}
