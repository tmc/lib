//go:build !unix

package lock

import (
	"os/exec"
	"time"
)

const runWaitDelay = 5 * time.Second

func configureRunCmd(cmd *exec.Cmd) {
	cmd.WaitDelay = runWaitDelay
}
