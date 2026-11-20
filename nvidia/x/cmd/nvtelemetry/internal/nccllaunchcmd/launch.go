//go:build unix

package nccllaunchcmd

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

// launch runs one agent per host and returns the launch's exit status.
func launch(ctx context.Context, o *options) int {
	if err := plan(o); err != nil {
		fmt.Fprintf(os.Stderr, "nccllaunch: %v\n", err)
		return 1
	}
	if !o.ssh && o.lock == "" {
		return runAgent(ctx, agentOptions(o, 0))
	}
	self, err := os.Executable()
	if err != nil {
		fmt.Fprintf(os.Stderr, "nccllaunch: %v\n", err)
		return 1
	}
	stdout, stderr := &lineWriter{w: os.Stdout}, &lineWriter{w: os.Stderr}
	hosts := max(len(o.hosts), 1)
	var procs []*proc
	for i := range hosts {
		var argv []string
		if o.ssh {
			argv = sshArgv(o, o.hosts[i], agentArgs(o, i))
		} else {
			argv = append(strings.Fields(o.lock), self)
			if len(os.Args) > 1 && os.Args[1] == "nccllaunch" {
				argv = append(argv, "nccllaunch")
			}
			argv = append(argv, agentArgs(o, i)...)
		}
		name := "local agent"
		if o.ssh {
			name = "host " + o.hosts[i]
		}
		p := &proc{name: name, argv: argv, env: os.Environ(), stdout: stdout, stderr: stderr, stdin: o.ssh}
		procs = append(procs, p)
	}
	return supervise(ctx, procs, o.grace)
}

// agentOptions returns the agent options for host i of the launch o.
func agentOptions(o *options, i int) *options {
	a := *o
	a.agent = true
	a.rankOffset = i * o.gpusPerHost
	if i != 0 {
		a.listenAddr = ""
	}
	return &a
}

// runAgent runs this host's ranks and returns the first failing status.
func runAgent(ctx context.Context, o *options) int {
	dir := o.dir
	if rest, ok := strings.CutPrefix(dir, "~/"); ok {
		dir = filepath.Join(os.Getenv("HOME"), rest)
	}
	if o.watchStdin {
		var cancel context.CancelCauseFunc
		ctx, cancel = context.WithCancelCause(ctx)
		go func() {
			io.Copy(io.Discard, os.Stdin)
			cancel(errors.New("standard input closed"))
		}()
	}
	base := make([]string, 0, len(os.Environ())+len(o.env))
	for _, kv := range os.Environ() {
		if !strings.HasPrefix(kv, "NCCLBOOT_") {
			base = append(base, kv)
		}
	}
	base = append(base, o.env...)
	var procs []*proc
	for local := range o.gpusPerHost {
		rank := o.rankOffset + local
		env := append(base[:len(base):len(base)],
			"NCCLBOOT_RANK="+strconv.Itoa(rank),
			"NCCLBOOT_NRANKS="+strconv.Itoa(o.nranks),
			"NCCLBOOT_LOCAL_RANK="+strconv.Itoa(local),
			"NCCLBOOT_LAUNCH_ID="+o.launchID,
			"NCCLBOOT_TIMEOUT="+o.bootTimeout.String(),
		)
		if o.idFile != "" {
			env = append(env, "NCCLBOOT_ID_FILE="+o.idFile)
		} else {
			env = append(env, "NCCLBOOT_ROOT_ADDR="+o.rootAddr)
			if rank == 0 && o.listenAddr != "" {
				env = append(env, "NCCLBOOT_LISTEN_ADDR="+o.listenAddr)
			}
		}
		prefix := fmt.Sprintf("[rank %d] ", rank)
		procs = append(procs, &proc{
			name:   "rank " + strconv.Itoa(rank),
			argv:   o.argv,
			dir:    dir,
			env:    env,
			stdout: &lineWriter{w: os.Stdout, prefix: prefix},
			stderr: &lineWriter{w: os.Stderr, prefix: prefix},
		})
	}
	return supervise(ctx, procs, o.grace)
}

// A proc is one child process: a rank, or a host's agent.
type proc struct {
	name   string
	argv   []string
	dir    string
	env    []string
	stdin  bool // give the child a pipe it can watch for EOF
	stdout io.Writer
	stderr io.Writer

	cmd  *exec.Cmd
	in   io.WriteCloser
	done bool // Wait returned; set only by supervise
}

type exit struct {
	p    *proc
	code int
	err  error
}

// supervise starts procs, waits for them, and returns the status of the
// first to fail. When one fails or ctx is done, it stops the rest.
func supervise(ctx context.Context, procs []*proc, grace time.Duration) int {
	exits := make(chan exit, len(procs))
	running := 0
	status := 0
	stopping := false
	// SIGKILL is sent from this loop, not a timer callback, so that it
	// reaches only groups whose exit has not been reported, and none after
	// return.
	var kill <-chan time.Time
	stop := func() {
		stopping = true
		if stopAll(procs) {
			kill = time.After(grace)
		}
	}
	for _, p := range procs {
		if err := p.start(grace); err != nil {
			fmt.Fprintf(os.Stderr, "nccllaunch: %s: %v\n", p.name, err)
			status = 127
			stop()
			break
		}
		running++
		go func() {
			err := p.cmd.Wait()
			exits <- exit{p, exitCode(err), err}
		}()
	}
	reaped := func(e exit) {
		running--
		e.p.done = true
		if e.p.in != nil {
			e.p.in.Close()
		}
		flush(e.p)
		if e.code == 0 || stopping {
			return
		}
		status = e.code
		fmt.Fprintf(os.Stderr, "nccllaunch: %s: %v; stopping %d others\n", e.p.name, describe(e.err), running)
		stop()
	}
	for running > 0 {
		select {
		case e := <-exits:
			reaped(e)
		case <-kill:
			kill = nil
			// Take the exits already reported, so as not to signal their
			// groups. A leader reaped but not yet reported is still
			// signaled: its Wait goroutine sends right after reaping.
			for drained := false; !drained; {
				select {
				case e := <-exits:
					reaped(e)
				default:
					drained = true
				}
			}
			killAll(procs)
		case <-ctx.Done():
			cause := context.Cause(ctx)
			ctx = context.Background()
			if stopping {
				continue
			}
			status = 130
			if errors.Is(cause, errTimeout) {
				status = 124
			}
			fmt.Fprintf(os.Stderr, "nccllaunch: %v; stopping %d processes\n", cause, running)
			stop()
		}
	}
	return status
}

func (p *proc) start(grace time.Duration) error {
	p.cmd = exec.Command(p.argv[0], p.argv[1:]...)
	p.cmd.Dir = p.dir
	p.cmd.Env = p.env
	p.cmd.Stdout = p.stdout
	p.cmd.Stderr = p.stderr
	p.cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	p.cmd.WaitDelay = grace
	if p.stdin {
		in, err := p.cmd.StdinPipe()
		if err != nil {
			return err
		}
		p.in = in
	}
	return p.cmd.Start()
}

// signalGroup sends sig to the process group led by pid.
var signalGroup = func(pid int, sig syscall.Signal) { syscall.Kill(-pid, sig) }

// running reports whether p started and supervise has not seen it exit.
// A reaped leader's process group may be gone and its ID reused, so
// only a running p may be signaled.
func (p *proc) running() bool {
	return p.cmd != nil && p.cmd.Process != nil && !p.done
}

// stopAll sends SIGTERM to every process group still running and
// reports whether there were any.
func stopAll(procs []*proc) bool {
	live := false
	for _, p := range procs {
		if p.running() {
			if p.in != nil {
				p.in.Close()
			}
			signalGroup(p.cmd.Process.Pid, syscall.SIGTERM)
			live = true
		}
	}
	return live
}

// killAll sends SIGKILL to every process group still running.
func killAll(procs []*proc) {
	for _, p := range procs {
		if p.running() {
			signalGroup(p.cmd.Process.Pid, syscall.SIGKILL)
		}
	}
}

func flush(p *proc) {
	for _, w := range []io.Writer{p.stdout, p.stderr} {
		if lw, ok := w.(*lineWriter); ok {
			lw.Flush()
		}
	}
}

// exitCode returns the shell-style status of a Wait error: the exit code,
// or 128+signal for a process killed by a signal.
func exitCode(err error) int {
	if err == nil {
		return 0
	}
	var ee *exec.ExitError
	if errors.As(err, &ee) {
		if ws, ok := ee.Sys().(syscall.WaitStatus); ok && ws.Signaled() {
			return 128 + int(ws.Signal())
		}
		if c := ee.ExitCode(); c > 0 {
			return c
		}
	}
	return 1
}

func describe(err error) string {
	var ee *exec.ExitError
	if errors.As(err, &ee) {
		return ee.String()
	}
	return err.Error()
}

// A lineWriter writes whole lines to w, each with prefix, so lines from
// concurrent processes do not interleave. Writers to the same w share
// a lock.
type lineWriter struct {
	w      io.Writer
	prefix string

	mu  sync.Mutex
	buf []byte
}

var outputMu sync.Mutex

func (lw *lineWriter) Write(p []byte) (int, error) {
	lw.mu.Lock()
	defer lw.mu.Unlock()
	lw.buf = append(lw.buf, p...)
	i := strings.LastIndexByte(string(lw.buf), '\n')
	if i < 0 {
		return len(p), nil
	}
	lw.emit(lw.buf[:i+1])
	lw.buf = append(lw.buf[:0], lw.buf[i+1:]...)
	return len(p), nil
}

// Flush writes a final unterminated line.
func (lw *lineWriter) Flush() {
	lw.mu.Lock()
	defer lw.mu.Unlock()
	if len(lw.buf) > 0 {
		lw.emit(append(lw.buf, '\n'))
		lw.buf = lw.buf[:0]
	}
}

func (lw *lineWriter) emit(lines []byte) {
	var out []byte
	for line := range strings.SplitAfterSeq(string(lines), "\n") {
		if line != "" {
			out = append(out, lw.prefix...)
			out = append(out, line...)
		}
	}
	outputMu.Lock()
	lw.w.Write(out)
	outputMu.Unlock()
}
