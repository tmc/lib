package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/cudainject"
)

const agentUsage = `usage: cudaprof agent [-build] [-cc CC] [-cuda-home DIR] [-target x86_64-linux|sbsa-linux] [-cupti-include DIR -cupti-lib DIR] [-timeout D] -o NEW_DIR
       cudaprof agent -revision

Agent writes the sources of cupti_agent.so, the CUPTI agent that capture
injects, from this cudaprof binary into the new directory NEW_DIR, with a
POSIX shell script build.sh that compiles them, and prints the compiler
command the script runs. Building needs a C11 compiler and a CUDA toolkit
with CUPTI. It needs no Go toolchain, no version control and no checkout.

With -build, agent runs the compiler itself and leaves NEW_DIR/cupti_agent.so
and NEW_DIR/build.log.

The agent is stamped with a revision computed from its sources' content.
Capture accepts an agent with such a revision only when it is the one this
cudaprof prints for -revision, that is, when the agent was built from the
sources this cudaprof carries.`

// agentOptions are the flags of "cudaprof agent".
type agentOptions struct {
	build        bool
	revision     bool
	compiler     string
	cudaHome     string
	target       string
	cuptiInclude string
	cuptiLibrary string
	dir          string
	timeout      time.Duration
}

// runAgentCommand implements "cudaprof agent".
func runAgentCommand(args []string, stdout io.Writer) error {
	var o agentOptions
	fs := flag.NewFlagSet("agent", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.BoolVar(&o.build, "build", false, "compile the agent after writing its sources")
	fs.BoolVar(&o.revision, "revision", false, "print the revision of the agent sources this cudaprof carries and exit")
	fs.StringVar(&o.compiler, "cc", "", "C compiler `CC` (default: $CC, else cc)")
	fs.StringVar(&o.cudaHome, "cuda-home", "", "CUDA toolkit `DIR` (default: $CUDA_HOME, else /usr/local/cuda)")
	fs.StringVar(&o.target, "target", "", "toolkit target, x86_64-linux or sbsa-linux (default: this machine's)")
	fs.StringVar(&o.cuptiInclude, "cupti-include", "", "include `DIR` of a CUPTI installed outside the toolkit; needs -cupti-lib")
	fs.StringVar(&o.cuptiLibrary, "cupti-lib", "", "library `DIR` of a CUPTI installed outside the toolkit; needs -cupti-include")
	fs.StringVar(&o.dir, "o", "", "`NEW_DIR` to create and write the sources into")
	fs.DurationVar(&o.timeout, "timeout", 5*time.Minute, "with -build, how long the compiler may run")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(stdout, agentUsage)
			fs.SetOutput(stdout)
			fs.PrintDefaults()
			return nil
		}
		return fmt.Errorf("agent: %w\n%s", err, agentUsage)
	}
	if fs.NArg() != 0 {
		return errors.New(agentUsage)
	}
	revision, err := cudainject.SourceRevision()
	if err != nil {
		return fmt.Errorf("agent: %w", err)
	}
	if o.revision {
		_, err := fmt.Fprintln(stdout, revision)
		return err
	}
	if o.dir == "" {
		return errors.New(agentUsage)
	}
	if o.timeout <= 0 {
		return fmt.Errorf("agent: invalid -timeout %v", o.timeout)
	}
	if o.compiler == "" {
		o.compiler = os.Getenv("CC")
	}
	if o.compiler == "" {
		o.compiler = "cc"
	}
	if o.cudaHome == "" {
		o.cudaHome = os.Getenv("CUDA_HOME")
	}
	if o.cudaHome == "" {
		o.cudaHome = "/usr/local/cuda"
	}
	if o.target == "" {
		switch runtime.GOARCH {
		case "amd64":
			o.target = "x86_64-linux"
		case "arm64":
			o.target = "sbsa-linux"
		default:
			return fmt.Errorf("agent: no toolkit target for %s; pass -target", runtime.GOARCH)
		}
	}
	for _, p := range []*string{&o.dir, &o.cudaHome, &o.cuptiInclude, &o.cuptiLibrary} {
		if *p == "" {
			continue
		}
		abs, err := filepath.Abs(*p)
		if err != nil {
			return fmt.Errorf("agent: %w", err)
		}
		*p = abs
	}
	build := cudainject.BuildOptions{CUDAHome: o.cudaHome, Directory: o.dir, Target: o.target, CUPTIInclude: o.cuptiInclude, CUPTILibrary: o.cuptiLibrary}
	arguments, err := cudainject.AgentArguments(build)
	if err != nil {
		return fmt.Errorf("agent: %w", err)
	}
	if o.build {
		return buildAgent(stdout, o, build, revision)
	}
	if _, err := cudainject.WriteAgentSource(o.dir); err != nil {
		return fmt.Errorf("agent: %w", err)
	}
	entries, err := os.ReadDir(o.dir)
	if err != nil {
		return fmt.Errorf("agent: %w", err)
	}
	names := make([]string, 0, len(entries))
	for _, e := range entries {
		names = append(names, e.Name())
	}
	sort.Strings(names)
	script := filepath.Join(o.dir, "build.sh")
	env := "CUDA_HOME=" + shellQuote(o.cudaHome) + " TARGET=" + o.target
	if o.cuptiInclude != "" {
		env += " CUPTI_INCLUDE=" + shellQuote(o.cuptiInclude) + " CUPTI_LIB=" + shellQuote(o.cuptiLibrary)
	}
	fmt.Fprintf(stdout, "wrote %s: %s\n", o.dir, strings.Join(names, " "))
	fmt.Fprintf(stdout, "revision %s\n", revision)
	fmt.Fprintf(stdout, "to build, where there is a C compiler and the CUDA toolkit (no Go, no git):\n\t%s sh %s\n", env, shellQuote(script))
	fmt.Fprintf(stdout, "which runs:\n\t%s\n", shellJoin(append([]string{"cc"}, arguments...)))
	fmt.Fprintf(stdout, "then capture with it (libcupti.so must be on the loader path, for example LD_LIBRARY_PATH=%s):\n\tcudaprof capture --inject %s -o run.pprof -- command\n",
		shellQuote(filepath.Join(o.cudaHome, "targets", o.target, "lib")), shellQuote(filepath.Join(o.dir, agentName)))
	return nil
}

// buildAgent compiles the agent into o.dir and checks that the result
// carries revision.
func buildAgent(stdout io.Writer, o agentOptions, build cudainject.BuildOptions, revision string) error {
	compiler, err := exec.LookPath(o.compiler)
	if err != nil {
		return fmt.Errorf("agent: C compiler %s not found; pass -cc or set CC", o.compiler)
	}
	if build.Compiler, err = filepath.Abs(compiler); err != nil {
		return fmt.Errorf("agent: %w", err)
	}
	if err := findCUPTIHeader(o); err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(context.Background(), o.timeout)
	defer cancel()
	agent, err := cudainject.BuildAgent(ctx, build)
	if err != nil {
		return fmt.Errorf("agent: %w; the compiler's output is in %s", err, filepath.Join(o.dir, "build.log"))
	}
	fmt.Fprintf(stdout, "%s\n", shellJoin(append([]string{build.Compiler}, agent.Arguments...)))
	f, err := os.Open(agent.Path)
	if err != nil {
		return fmt.Errorf("agent: %w", err)
	}
	defer f.Close()
	got, stamped := extractAgentRevision(f)
	if !stamped || got != revision {
		return fmt.Errorf("agent: %s carries revision %q, not %s: the compiler did not build the sources it was given", agent.Path, got, revision)
	}
	_, err = fmt.Fprintf(stdout, "built %s revision %s\n", agent.Path, revision)
	return err
}

// findCUPTIHeader reports an error unless cupti.h is in one of the
// include directories the compiler will search for it.
func findCUPTIHeader(o agentOptions) error {
	dirs := []string{filepath.Join(o.cudaHome, "targets", o.target, "include"), filepath.Join(o.cudaHome, "include")}
	if o.cuptiInclude != "" {
		dirs = append([]string{o.cuptiInclude}, dirs...)
	}
	for _, dir := range dirs {
		if fi, err := os.Stat(filepath.Join(dir, "cupti.h")); err == nil && fi.Mode().IsRegular() {
			return nil
		}
	}
	return fmt.Errorf("agent: cupti.h not found in %s; pass -cuda-home or set CUDA_HOME to a CUDA toolkit, or pass -cupti-include and -cupti-lib for a CUPTI installed outside it",
		strings.Join(dirs[:len(dirs)-1], ", ")+" or "+dirs[len(dirs)-1])
}

// checkSourceAgentPair is checkAgentPair for an agent whose revision was
// computed from its sources rather than taken from version control. Such
// an agent pairs with this cudaprof exactly when it was built from the
// agent sources this cudaprof carries, whatever commit either came from.
func checkSourceAgentPair(agent *executableIdentity, journalAgentRev string) error {
	own, err := cudainject.SourceRevision()
	if err != nil {
		return err
	}
	const remedy = "rebuild cupti_agent.so with this cudaprof: cudaprof agent -build -o NEW_DIR"
	if agent != nil && agent.AgentRevisionStamped && agent.AgentRevision != own {
		return fmt.Errorf("agent revision %q (%s) is not %s, the revision of the agent sources this cudaprof carries; %s", agent.AgentRevision, agent.Path, own, remedy)
	}
	if journalAgentRev != "" && journalAgentRev != own {
		return fmt.Errorf("journal agent revision %q is not %s, the revision of the agent sources this cudaprof carries; %s", journalAgentRev, own, remedy)
	}
	return nil
}

// shellJoin returns args as one POSIX shell command line.
func shellJoin(args []string) string {
	quoted := make([]string, len(args))
	for i, arg := range args {
		quoted[i] = shellQuote(arg)
	}
	return strings.Join(quoted, " ")
}

// shellQuote returns s as one POSIX shell word.
func shellQuote(s string) string {
	if s != "" && strings.IndexFunc(s, func(r rune) bool {
		return !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || strings.ContainsRune("-_=+./:,@%", r))
	}) < 0 {
		return s
	}
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}
