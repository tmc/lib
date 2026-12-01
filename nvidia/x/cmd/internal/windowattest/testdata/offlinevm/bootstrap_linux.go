package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"syscall"
	"time"

	"golang.org/x/sys/unix"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "OFFLINE_REPLAY_FAILED", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	if len(args) == 8 && args[0] == "--guest-init" {
		return guestInit(args[1:])
	}
	if len(args) != 3 {
		return errors.New("usage: offlinevm READ_ONLY_MEDIA JOB_FILE JOB_SHA256")
	}
	if os.Geteuid() != 0 {
		return errors.New("trusted guest bootstrap requires guest root")
	}
	links, err := net.Interfaces()
	if err != nil {
		return err
	}
	for _, link := range links {
		if link.Flags&net.FlagLoopback == 0 {
			return fmt.Errorf("guest has non-loopback interface %q", link.Name)
		}
	}
	for _, pattern := range []string{"/dev/nvidia*", "/dev/dri/*", "/dev/dxg", "/dev/kfd", "/dev/vsock"} {
		if p, _ := filepath.Glob(pattern); len(p) > 0 {
			return fmt.Errorf("guest exposes %s", p[0])
		}
	}
	media, err := unix.Open(args[0], unix.O_PATH|unix.O_DIRECTORY|unix.O_CLOEXEC|unix.O_NOFOLLOW, 0)
	if err != nil {
		return err
	}
	defer unix.Close(media)
	var fs unix.Statfs_t
	if err := unix.Fstatfs(media, &fs); err != nil {
		return err
	}
	if fs.Flags&unix.ST_RDONLY == 0 {
		return errors.New("input media must be mounted read-only")
	}
	f, err := openMedia(media, args[1])
	if err != nil {
		return err
	}
	defer f.Close()
	b, err := io.ReadAll(io.LimitReader(f, maxManifest+1))
	if err != nil {
		return err
	}
	if len(b) > maxManifest {
		return errors.New("job manifest exceeds size bound")
	}
	j, err := decodeJob(b, args[2])
	if err != nil {
		return err
	}
	root, err := os.MkdirTemp("", "offline-replay-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(root)
	if err := projectFiles(media, root, j.Files); err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, "/proc/self/exe", "--guest-init", root, strconv.Itoa(j.UID), strconv.Itoa(j.GID), j.Interpreter, j.Adapter, j.Campaign, j.SignedWindow+"\n"+j.GPUUUID)
	cmd.Env = []string{"LC_ALL=C"}
	cmd.SysProcAttr = &syscall.SysProcAttr{Cloneflags: unix.CLONE_NEWNS | unix.CLONE_NEWPID | unix.CLONE_NEWNET | unix.CLONE_NEWIPC | unix.CLONE_NEWUTS, Pdeathsig: syscall.SIGKILL}
	out := boundedOutput{limit: maxResult}
	errOut := boundedOutput{limit: 16384}
	cmd.Stdout, cmd.Stderr = &out, &errOut
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("isolated adapter: %w: %q", err, errOut.Bytes())
	}
	if out.exceeded || errOut.exceeded {
		return errors.New("adapter output exceeds size bound")
	}
	result, err := resultLine(out.Bytes(), j)
	if err != nil {
		return err
	}
	_, err = os.Stdout.Write(result)
	return err
}

type boundedOutput struct {
	bytes.Buffer
	limit    int
	exceeded bool
}

func (w *boundedOutput) Write(p []byte) (int, error) {
	if len(p) > w.limit-w.Len() {
		w.exceeded = true
		p = p[:w.limit-w.Len()]
	}
	n, err := w.Buffer.Write(p)
	if w.exceeded {
		return n, errors.New("output bound exceeded")
	}
	return n, err
}

func openMedia(dir int, rel string) (*os.File, error) {
	if !validGuestPath("/" + rel) {
		return nil, errors.New("media filename must be canonical and relative")
	}
	fd, err := unix.Openat2(dir, rel, &unix.OpenHow{
		Flags:   unix.O_RDONLY | unix.O_CLOEXEC | unix.O_NONBLOCK,
		Resolve: unix.RESOLVE_BENEATH | unix.RESOLVE_NO_SYMLINKS | unix.RESOLVE_NO_XDEV,
	})
	if err != nil {
		return nil, err
	}
	f := os.NewFile(uintptr(fd), rel)
	st, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, err
	}
	if !st.Mode().IsRegular() || st.Size() == 0 || st.Size() > maxFile {
		f.Close()
		return nil, errors.New("input is not a bounded regular file")
	}
	return f, nil
}

func projectFiles(media int, root string, items []projection) error {
	var total int64
	for _, p := range items {
		filename := filepath.Join(root, p.Target)
		if err := os.MkdirAll(filepath.Dir(filename), 0755); err != nil {
			return err
		}
		n, err := projectFile(media, p, filename, min(maxFile, maxTotal-total))
		if err != nil {
			return fmt.Errorf("projection %s: %w", p.Target, err)
		}
		total += n
	}
	return nil
}

func projectFile(media int, p projection, dest string, limit int64) (int64, error) {
	f, err := openMedia(media, p.Source)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	mode := os.FileMode(0444)
	if p.Executable {
		mode = 0555
	}
	w, err := os.OpenFile(dest, os.O_CREATE|os.O_EXCL|os.O_WRONLY, mode)
	if err != nil {
		return 0, err
	}
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(w, h), io.LimitReader(f, limit+1))
	if err = errors.Join(err, w.Close()); err != nil {
		return 0, err
	}
	if n > limit || fmt.Sprintf("%x", h.Sum(nil)) != p.SHA256 {
		return 0, errors.New("projection exceeds size bound or differs from SHA-256 pin")
	}
	return n, nil
}

func guestInit(args []string) error {
	runtime.LockOSThread()
	if os.Getpid() != 1 || os.Geteuid() != 0 {
		return errors.New("guest init must start as namespace PID 1")
	}
	root := args[0]
	uid, e1 := strconv.Atoi(args[1])
	gid, e2 := strconv.Atoi(args[2])
	if e1 != nil || e2 != nil || uid < 1 || gid < 1 || uid >= 65534 || gid >= 65534 {
		return errors.New("invalid verifier identity")
	}
	if err := unix.Mount("", "/", "", unix.MS_REC|unix.MS_PRIVATE, ""); err != nil {
		return err
	}
	if err := os.Chmod(root, 0755); err != nil {
		return err
	}
	for _, dir := range []string{"proc", "dev", "tmp"} {
		if err := os.Mkdir(filepath.Join(root, dir), 0755); err != nil {
			return err
		}
	}
	if err := unix.Mount(root, root, "", unix.MS_BIND, ""); err != nil {
		return err
	}
	if err := unix.Mount("", root, "", unix.MS_BIND|unix.MS_REMOUNT|unix.MS_RDONLY|unix.MS_NODEV|unix.MS_NOSUID, ""); err != nil {
		return err
	}
	if err := unix.Mount("proc", filepath.Join(root, "proc"), "proc", unix.MS_RDONLY|unix.MS_NOSUID|unix.MS_NODEV|unix.MS_NOEXEC, "hidepid=2"); err != nil {
		return err
	}
	if err := unix.Mount("tmpfs", filepath.Join(root, "tmp"), "tmpfs", unix.MS_NOSUID|unix.MS_NODEV|unix.MS_NOEXEC, "size=128m,nr_inodes=8192,mode=1777"); err != nil {
		return err
	}
	dev := filepath.Join(root, "dev")
	if err := unix.Mount("tmpfs", dev, "tmpfs", unix.MS_NOSUID|unix.MS_NOEXEC, "size=1m,nr_inodes=64,mode=0755"); err != nil {
		return err
	}
	for name, minor := range map[string]uint32{"null": 3, "zero": 5, "urandom": 9} {
		if err := unix.Mknod(filepath.Join(dev, name), unix.S_IFCHR|0666, int(unix.Mkdev(1, minor))); err != nil {
			return err
		}
		if err := os.Chmod(filepath.Join(dev, name), 0666); err != nil {
			return err
		}
	}
	if err := unix.Mount("", dev, "", unix.MS_REMOUNT|unix.MS_RDONLY|unix.MS_NOSUID|unix.MS_NOEXEC, ""); err != nil {
		return err
	}
	if err := unix.Chroot(root); err != nil {
		return err
	}
	if err := os.Chdir("/"); err != nil {
		return err
	}
	limit := unix.Rlimit{Cur: 32 << 20, Max: 32 << 20}
	if err := unix.Setrlimit(unix.RLIMIT_FSIZE, &limit); err != nil {
		return fmt.Errorf("bound replay file size: %w", err)
	}
	if err := dropPrivileges(uid, gid); err != nil {
		return err
	}
	if err := unix.CloseRange(3, uint(0xffffffff), unix.CLOSE_RANGE_CLOEXEC); err != nil {
		return fmt.Errorf("close inherited descriptors: %w", err)
	}
	for _, dir := range []string{"/", "/dev", "/proc"} {
		var fs unix.Statfs_t
		if err := unix.Statfs(dir, &fs); err != nil {
			return err
		}
		if fs.Flags&unix.ST_RDONLY == 0 {
			return fmt.Errorf("%s is not read-only", dir)
		}
	}
	parts := bytes.Split([]byte(args[6]), []byte{'\n'})
	if len(parts) != 2 || !validGuestPath(string(parts[0])) || !gpuUUID.Match(parts[1]) {
		return errors.New("invalid adapter parameters")
	}
	return unix.Exec(args[3], []string{args[3], "-I", "-S", args[4], args[5], string(parts[0]), string(parts[1])}, []string{"LC_ALL=C", "PATH=/replay-tools", "TMPDIR=/tmp"})
}

func dropPrivileges(uid, gid int) error {
	// Set no-new-privileges before changing identities, and constrain the
	// bounding set before losing CAP_SETPCAP.
	if err := unix.Prctl(unix.PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0); err != nil {
		return err
	}
	if err := unix.Prctl(unix.PR_CAP_AMBIENT, unix.PR_CAP_AMBIENT_CLEAR_ALL, 0, 0, 0); err != nil {
		return err
	}
	for cap := uintptr(0); cap <= 255; cap++ {
		_, err := unix.PrctlRetInt(unix.PR_CAPBSET_READ, cap, 0, 0, 0)
		if errors.Is(err, unix.EINVAL) {
			if cap == 0 {
				return err
			}
			break
		}
		if err != nil {
			return err
		}
		if err := unix.Prctl(unix.PR_CAPBSET_DROP, cap, 0, 0, 0); err != nil {
			return err
		}
		if cap == 255 {
			return errors.New("unknown capability bound")
		}
	}
	if err := unix.Setgroups(nil); err != nil {
		return err
	}
	if err := unix.Setresgid(gid, gid, gid); err != nil {
		return err
	}
	if err := unix.Setresuid(uid, uid, uid); err != nil {
		return err
	}
	var hdr unix.CapUserHeader
	hdr.Version = unix.LINUX_CAPABILITY_VERSION_3
	var caps [2]unix.CapUserData
	if err := unix.Capset(&hdr, &caps[0]); err != nil {
		return err
	}
	if err := unix.Capget(&hdr, &caps[0]); err != nil {
		return err
	}
	if caps != [2]unix.CapUserData{} {
		return errors.New("verifier retained capabilities")
	}
	r, e, s := unix.Getresuid()
	gr, ge, gs := unix.Getresgid()
	groups, err := unix.Getgroups()
	if err != nil {
		return err
	}
	if r != uid || e != uid || s != uid || gr != gid || ge != gid || gs != gid || len(groups) != 0 {
		return errors.New("verifier retained an unexpected identity")
	}
	return nil
}
