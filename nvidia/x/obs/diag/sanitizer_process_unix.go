//go:build unix

package diag

import (
	"fmt"
	"os"
	"os/exec"
	"strconv"
	"syscall"
)

// setGroup puts the run in its own process group so that a timeout can kill
// compute-sanitizer and the application it launched together.
func setGroup(cmd *exec.Cmd) {
	if cmd.SysProcAttr == nil {
		cmd.SysProcAttr = &syscall.SysProcAttr{}
	}
	cmd.SysProcAttr.Setpgid = true
	cmd.SysProcAttr.Pgid = 0
}

// killGroup kills the whole process group. Killing only the direct child can
// leave the instrumented application running, still holding the output pipes,
// which would turn a timeout into a hang.
func killGroup(cmd *exec.Cmd) error {
	if cmd.Process == nil {
		return nil
	}
	pid := cmd.Process.Pid
	attrs := cmd.SysProcAttr
	if pid <= 1 || attrs == nil || !attrs.Setpgid || attrs.Pgid != 0 {
		// Only kill a whole group when setGroup created it for this command.
		return cmd.Process.Kill()
	}
	// Setpgid with Pgid zero makes the child's PID its group ID. The leader
	// can already be reaped while descendants remain in this group, so do
	// not require Getpgid(pid) to succeed before signaling it.
	err := syscall.Kill(-pid, syscall.SIGKILL)
	if err == syscall.ESRCH {
		return nil
	}
	return err
}

// parentFDEnv names the environment variable that holds the number of the
// descriptor on which a process started by startGroup inherits the read
// end of its parent's liveness pipe.
const parentFDEnv = "DIAG_PARENT_FD"

// processGroup owns one run's Unix process group.
type processGroup struct {
	cmd    *exec.Cmd
	alive  *os.File // write end of the liveness pipe
	killed bool
}

// startGroup starts cmd in its own process group, holding the write end
// of a pipe whose read end cmd's process inherits and hands down to its
// descendants. Nothing is ever written to the pipe. It reaches end of file
// when the run ends or this process dies, whichever is first, which is how
// a descendant that calls watchParent learns that it has been orphaned: the
// process group puts it out of reach of a signal sent to its parent.
func startGroup(cmd *exec.Cmd) (*processGroup, error) {
	setGroup(cmd)
	r, w, err := os.Pipe()
	if err != nil {
		return nil, fmt.Errorf("create liveness pipe: %w", err)
	}
	defer r.Close()
	cmd.Env = append(cmd.Environ(), parentFDEnv+"="+strconv.Itoa(3+len(cmd.ExtraFiles)))
	cmd.ExtraFiles = append(cmd.ExtraFiles, r)
	if err := cmd.Start(); err != nil {
		w.Close()
		return nil, err
	}
	return &processGroup{cmd: cmd, alive: w}, nil
}

func (g *processGroup) kill() error {
	if g.killed {
		return nil
	}
	err := killGroup(g.cmd)
	if err == nil {
		g.killed = true
	}
	return err
}

func (g *processGroup) close() error {
	g.alive.Close()
	return g.kill()
}

// watchParent kills the calling process when the liveness pipe it
// inherited from startGroup reaches end of file: when the process that
// started the run has died, even by SIGKILL, or has finished with the run.
// It does nothing in a process that inherited no such pipe.
//
// The watch is a goroutine. It runs while other threads are blocked in
// system calls or foreign code, but not in a process that is stopped or
// cannot schedule a goroutine.
func watchParent() {
	fd, err := strconv.Atoi(os.Getenv(parentFDEnv))
	if err != nil || fd < 3 {
		return
	}
	var st syscall.Stat_t
	if err := syscall.Fstat(fd, &st); err != nil || st.Mode&syscall.S_IFMT != syscall.S_IFIFO {
		// Something between the parent and this process closed the
		// descriptor or put another file there.
		fmt.Fprintf(os.Stderr, "diag: descriptor %d is not the parent's liveness pipe; not watching the parent\n", fd)
		return
	}
	pipe := os.NewFile(uintptr(fd), "parent")
	go func() {
		var b [1]byte
		for {
			if _, err := pipe.Read(b[:]); err != nil {
				// SIGKILL rather than exit: exit handlers must not
				// run, since they may wait on a driver that is busy.
				syscall.Kill(syscall.Getpid(), syscall.SIGKILL)
				os.Exit(2)
			}
		}
	}()
}
