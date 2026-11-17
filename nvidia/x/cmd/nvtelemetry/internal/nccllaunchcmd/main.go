//go:build unix

// Command nccllaunch starts one process per NCCL rank, on this host or on
// several hosts over ssh, with the environment package ncclboot reads.
//
// Usage:
//
//	nccllaunch [flags] -- command [args...]
//
// Each rank runs command with NCCLBOOT_RANK, NCCLBOOT_NRANKS,
// NCCLBOOT_LOCAL_RANK, NCCLBOOT_ROOT_ADDR (or NCCLBOOT_ID_FILE),
// NCCLBOOT_LAUNCH_ID and NCCLBOOT_TIMEOUT set. Host i runs ranks
// i*N .. i*N+N-1 on devices 0 .. N-1, where N is -gpus-per-host; rank 0, on
// the first host, serves the unique id. Each output line is prefixed with
// "[rank r] ". When a rank exits with a non-zero status, nccllaunch stops the
// others (SIGTERM, then SIGKILL after -grace) and exits with that status.
//
// The ranks of one host share one GPU lock. nccllaunch runs one agent per
// host under the -lock command (gpu-lock by default), and the agent, which
// inherits GPU_LOCK_HELD, starts that host's ranks. A rank therefore never
// takes the lock itself, so ranks on one host cannot deadlock waiting for
// one another's lock, and hosts lock independently. Host by host:
//
//	gpu-lock nccllaunch -agent -rank-offset R ... -- command [args...]
//
// With -ssh, the agent is started on each host by -ssh-cmd, in which %h is
// replaced by the host name; the agent command is appended as one shell
// word. The nccllaunch binary must be installed on every host (see
// -launcher). The agent watches its standard input and stops its ranks when
// the ssh connection closes.
//
// Two RDMA hosts, eight GPUs each:
//
//	nccllaunch -ssh -hosts a4-0,a4-1 -gpus-per-host 8 -root-addr 10.0.0.2:29517 \
//		-C '~/src/lib/nvidia/x/nccldev' -env NCCLDEV_NATIVE_TEST=1 \
//		-- ./nccldev.test -test.run 'TestNativeMultiProcess'
//
// The flags are:
//
//	-hosts list
//	    comma-separated hosts, one agent each (default: this host)
//	-gpus-per-host n
//	    ranks per host (default 1)
//	-ssh
//	    start each host's agent with -ssh-cmd
//	-ssh-cmd template
//	    remote shell command; %h is the host (default "ssh %h"), for
//	    example 'gcloud compute ssh %h --zone us-west1-a --command'
//	-launcher path
//	    nccllaunch on the remote hosts (default "nccllaunch")
//	-lock command
//	    per-host lock wrapper (default "gpu-lock"); empty runs unlocked
//	-C dir
//	    working directory of the ranks
//	-env NAME=VALUE
//	    set in every rank's environment; repeatable. NAME alone copies
//	    this process's value. Over ssh nothing else is forwarded.
//	-root-addr host:port
//	    where rank 0 serves the id (default 127.0.0.1:free-port locally,
//	    first-host:-port with -ssh)
//	-port n
//	    root port with -ssh (default 29517)
//	-id-file path
//	    exchange the id through a file on a shared filesystem instead
//	-boot-timeout d
//	    NCCLBOOT_TIMEOUT for each rank (default 2m)
//	-timeout d
//	    stop every rank after d; exit status 124 (default 0, no limit)
//	-grace d
//	    wait between SIGTERM and SIGKILL (default 5s)
package nccllaunchcmd

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"
)

type envFlag []string

func (e *envFlag) String() string { return strings.Join(*e, ",") }
func (e *envFlag) Set(s string) error {
	if s == "" || strings.HasPrefix(s, "=") {
		return fmt.Errorf("bad -env %q", s)
	}
	if !strings.Contains(s, "=") {
		s += "=" + os.Getenv(s)
	}
	*e = append(*e, s)
	return nil
}

// options are the flags shared by the launcher and its agents.
type options struct {
	hosts       []string
	gpusPerHost int
	ssh         bool
	sshCmd      string
	launcher    string
	lock        string
	dir         string
	env         envFlag
	rootAddr    string
	port        int
	idFile      string
	bootTimeout time.Duration
	timeout     time.Duration
	grace       time.Duration

	// agent
	agent      bool
	rankOffset int
	nranks     int
	launchID   string
	listenAddr string
	watchStdin bool

	argv []string
}

func Run(args []string) int {
	return run(args)
}

func run(args []string) int {
	o, err := parseFlags(args, os.Stderr)
	if err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		fmt.Fprintf(os.Stderr, "nccllaunch: %v\n", err)
		return 2
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM, syscall.SIGHUP)
	defer stop()
	if o.timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeoutCause(ctx, o.timeout, errTimeout)
		defer cancel()
	}
	if o.agent {
		return runAgent(ctx, o)
	}
	return launch(ctx, o)
}

var errTimeout = errors.New("timeout")

func parseFlags(args []string, stderr io.Writer) (*options, error) {
	o := new(options)
	fs := flag.NewFlagSet("nccllaunch", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() {
		fmt.Fprintf(fs.Output(), "usage: nccllaunch [flags] -- command [args...]\n")
		fs.PrintDefaults()
	}
	hosts := fs.String("hosts", "", "comma-separated hosts, one agent each (default: this host)")
	fs.IntVar(&o.gpusPerHost, "gpus-per-host", 1, "ranks per host")
	fs.BoolVar(&o.ssh, "ssh", false, "start each host's agent with -ssh-cmd")
	fs.StringVar(&o.sshCmd, "ssh-cmd", "ssh %h", "remote shell command; %h is the host")
	fs.StringVar(&o.launcher, "launcher", "nccllaunch", "nccllaunch on the remote hosts")
	fs.StringVar(&o.lock, "lock", "gpu-lock", "per-host lock wrapper; empty runs unlocked")
	fs.StringVar(&o.dir, "C", "", "working directory of the ranks")
	fs.Var(&o.env, "env", "NAME=VALUE set in every rank's environment; repeatable")
	fs.StringVar(&o.rootAddr, "root-addr", "", "host:port where rank 0 serves the id")
	fs.IntVar(&o.port, "port", 29517, "root port with -ssh")
	fs.StringVar(&o.idFile, "id-file", "", "exchange the id through this shared file instead")
	fs.DurationVar(&o.bootTimeout, "boot-timeout", 2*time.Minute, "NCCLBOOT_TIMEOUT for each rank")
	fs.DurationVar(&o.timeout, "timeout", 0, "stop every rank after this long (0: no limit)")
	fs.DurationVar(&o.grace, "grace", 5*time.Second, "wait between SIGTERM and SIGKILL")
	fs.BoolVar(&o.agent, "agent", false, "internal: run one host's ranks")
	fs.IntVar(&o.rankOffset, "rank-offset", 0, "internal: first rank on this host")
	fs.IntVar(&o.nranks, "nranks", 0, "internal: ranks in the communicator")
	fs.StringVar(&o.launchID, "launch-id", "", "internal: NCCLBOOT_LAUNCH_ID")
	fs.StringVar(&o.listenAddr, "listen-addr", "", "internal: NCCLBOOT_LISTEN_ADDR")
	fs.BoolVar(&o.watchStdin, "watch-stdin", false, "internal: stop when standard input closes")
	if err := fs.Parse(args); err != nil {
		return nil, err
	}
	o.argv = fs.Args()
	if len(o.argv) == 0 {
		fs.Usage()
		return nil, errors.New("no command")
	}
	if o.gpusPerHost < 1 {
		return nil, fmt.Errorf("-gpus-per-host %d, want >= 1", o.gpusPerHost)
	}
	if *hosts != "" {
		for h := range strings.SplitSeq(*hosts, ",") {
			if h = strings.TrimSpace(h); h == "" {
				return nil, fmt.Errorf("-hosts %q: empty host", *hosts)
			}
			o.hosts = append(o.hosts, h)
		}
	}
	if o.agent {
		if o.nranks < 1 || o.rankOffset < 0 || o.rankOffset+o.gpusPerHost > o.nranks {
			return nil, fmt.Errorf("agent ranks %d..%d outside [0, %d)", o.rankOffset, o.rankOffset+o.gpusPerHost-1, o.nranks)
		}
		return o, nil
	}
	if o.ssh && len(o.hosts) == 0 {
		return nil, errors.New("-ssh needs -hosts")
	}
	if !o.ssh && len(o.hosts) > 1 {
		return nil, fmt.Errorf("%d hosts need -ssh", len(o.hosts))
	}
	if o.ssh && !strings.Contains(o.sshCmd, "%h") {
		return nil, fmt.Errorf("-ssh-cmd %q has no %%h", o.sshCmd)
	}
	if o.rootAddr != "" && o.idFile != "" {
		return nil, errors.New("-root-addr and -id-file are exclusive")
	}
	if o.rootAddr != "" {
		if _, _, err := net.SplitHostPort(o.rootAddr); err != nil {
			return nil, fmt.Errorf("-root-addr: %w", err)
		}
	}
	return o, nil
}

// plan fills in the agent fields of o for a whole launch.
func plan(o *options) error {
	hosts := max(len(o.hosts), 1)
	o.nranks = hosts * o.gpusPerHost
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return fmt.Errorf("launch id: %w", err)
	}
	o.launchID = hex.EncodeToString(b[:])
	if o.idFile != "" {
		return nil
	}
	switch {
	case o.ssh:
		port := strconv.Itoa(o.port)
		if o.rootAddr == "" {
			o.rootAddr = net.JoinHostPort(o.hosts[0], port)
		} else {
			_, port, _ = net.SplitHostPort(o.rootAddr)
		}
		o.listenAddr = net.JoinHostPort("", port)
	case o.rootAddr == "":
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			return fmt.Errorf("pick root port: %w", err)
		}
		o.rootAddr = ln.Addr().String()
		ln.Close()
		o.listenAddr = o.rootAddr
	default:
		o.listenAddr = o.rootAddr
	}
	return nil
}

// agentArgs returns the flags that start host i's agent.
func agentArgs(o *options, i int) []string {
	args := []string{
		"-agent",
		"-rank-offset", strconv.Itoa(i * o.gpusPerHost),
		"-nranks", strconv.Itoa(o.nranks),
		"-gpus-per-host", strconv.Itoa(o.gpusPerHost),
		"-launch-id", o.launchID,
		"-boot-timeout", o.bootTimeout.String(),
		"-grace", o.grace.String(),
	}
	if o.idFile != "" {
		args = append(args, "-id-file", o.idFile)
	} else {
		args = append(args, "-root-addr", o.rootAddr)
		if i == 0 {
			args = append(args, "-listen-addr", o.listenAddr)
		}
	}
	if o.dir != "" {
		args = append(args, "-C", o.dir)
	}
	for _, e := range o.env {
		args = append(args, "-env", e)
	}
	if o.ssh {
		args = append(args, "-watch-stdin")
	}
	args = append(args, "--")
	return append(args, o.argv...)
}
