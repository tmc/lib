// SPDX-License-Identifier: Apache-2.0

//go:build !unix

package fallback

import (
	"os/exec"
	"time"
)

func configureCmd(cmd *exec.Cmd, waitDelay time.Duration) {
	cmd.WaitDelay = waitDelay
}
