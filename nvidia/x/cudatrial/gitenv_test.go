package cudatrial

import (
	"os"
	"os/exec"
	"strings"
)

// gitFreeEnv and gitCommand follow buildHelper's environment in
// nvidia/x/cmd/cudaprof/capture_identity_test.go.

// gitFreeEnv returns the test's environment without the GIT_ variables.
// git rebase -x exports GIT_DIR, which overrides git -C: a read would
// answer for the repository being rebased instead of the one named.
func gitFreeEnv() []string {
	var env []string
	for _, kv := range os.Environ() {
		if !strings.HasPrefix(kv, "GIT_") {
			env = append(env, kv)
		}
	}
	return env
}

// gitCommand returns a git command that runs without the inherited GIT_
// variables.
func gitCommand(args ...string) *exec.Cmd {
	cmd := exec.Command("git", args...)
	cmd.Env = gitFreeEnv()
	return cmd
}
