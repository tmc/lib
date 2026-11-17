package tracehostcmd

import (
	"bufio"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"strconv"
	"strings"
	"syscall"
)

// Linux capability bits, from include/uapi/linux/capability.h.
const (
	capSysAdmin = 21
	capPerfmon  = 38
	capBPF      = 39
)

// hostState is what preflight needs to know about the collecting host.
type hostState struct {
	goos, goarch    string
	euid            int
	capEff          uint64 // effective capability set
	tracefsWritable bool
}

// preflight refuses collection the host cannot qualify, before any probe is
// attached. Linux/amd64 has a native receipt; linux/arm64 privileged
// attachment is unqualified (nvidia/x/BPF.md) and needs allowARM64.
func preflight(h hostState, backend string, allowARM64 bool) error {
	if h.goos != "linux" {
		return fmt.Errorf("cudatracehost: host CUDA tracing needs Linux uprobes; %s/%s is not supported", h.goos, h.goarch)
	}
	switch h.goarch {
	case "amd64":
	case "arm64":
		if !allowARM64 {
			return errors.New("cudatracehost: linux/arm64 privileged probe attachment is unqualified (see nvidia/x/BPF.md); pass -allow-unqualified-arm64 to collect anyway")
		}
	default:
		return fmt.Errorf("cudatracehost: linux/%s is not supported; the probe ABIs are SysV amd64 and AAPCS64 arm64", h.goarch)
	}
	if h.euid == 0 {
		return nil
	}
	has := func(bit uint) bool { return h.capEff&(1<<bit) != 0 }
	if backend == "bpf" && !has(capSysAdmin) && !(has(capBPF) && has(capPerfmon)) {
		return errPrivileges("bpf uprobes need CAP_BPF and CAP_PERFMON (or CAP_SYS_ADMIN)")
	}
	if !h.tracefsWritable {
		return errPrivileges("tracefs is not writable; uprobe events and scheduler capture write to it")
	}
	return nil
}

func errPrivileges(why string) error {
	return fmt.Errorf("cudatracehost: insufficient privileges: %s; run as root, or with CAP_BPF, CAP_PERFMON and write access to tracefs", why)
}

// privileged rewrites a permission failure from attachment as a privileges
// error, keeping the original as the cause.
func privileged(err error) error {
	if errors.Is(err, fs.ErrPermission) || errors.Is(err, syscall.EPERM) || errors.Is(err, syscall.EACCES) {
		return fmt.Errorf("%w: %w", errPrivileges("attachment was refused"), err)
	}
	return err
}

// currentHost reads the running host's state for preflight.
func currentHost(goos, goarch, traceRoot string) hostState {
	h := hostState{goos: goos, goarch: goarch, euid: os.Geteuid()}
	h.capEff, _ = effectiveCapabilities("/proc/self/status")
	f, err := os.OpenFile(traceRoot+"/uprobe_events", os.O_WRONLY, 0)
	if err == nil {
		f.Close()
		h.tracefsWritable = true
	}
	return h
}

// effectiveCapabilities parses the CapEff line of a /proc status file.
func effectiveCapabilities(path string) (uint64, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	s := bufio.NewScanner(f)
	for s.Scan() {
		if v, ok := strings.CutPrefix(s.Text(), "CapEff:"); ok {
			return strconv.ParseUint(strings.TrimSpace(v), 16, 64)
		}
	}
	if err := s.Err(); err != nil {
		return 0, err
	}
	return 0, errors.New("no CapEff line")
}
