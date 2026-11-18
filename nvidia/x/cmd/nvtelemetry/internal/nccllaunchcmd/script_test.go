//go:build unix

package nccllaunchcmd

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"fmt"
	"github.com/tmc/lib/nvidia/nccl"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx/ncclboot"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"rsc.io/script"
	"rsc.io/script/scripttest"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/cmdwork"
	"time"
)

// TestMain runs bootenv, the rank the scripts launch, when the test binary
// is invoked under that name.
func TestMain(m *testing.M) {
	if filepath.Base(os.Args[0]) == "bootenv" {
		os.Exit(bootenv(os.Args[1:]))
	}
	os.Exit(m.Run())
}

// bootenv prints this rank's NCCLBOOT_* environment and GPU_LOCK_HELD.
// With "share", it then runs ncclboot.ShareID with a random id from rank 0
// and prints the id's digest, also writing it to $BOOTENV_OUT/id.RANK. If BOOTENV_FAIL_RANK names this rank, it
// exits 3; if it names another rank, it sleeps until killed.
func bootenv(args []string) int {
	var kv []string
	for _, e := range os.Environ() {
		if strings.HasPrefix(e, "NCCLBOOT_") || strings.HasPrefix(e, "GPU_LOCK_HELD=") || strings.HasPrefix(e, "BOOTENV_X=") {
			kv = append(kv, e)
		}
	}
	slices.Sort(kv)
	rank := os.Getenv("NCCLBOOT_RANK")
	fmt.Printf("env %s\n", strings.Join(kv, " "))
	if dir, err := os.Getwd(); err == nil {
		fmt.Printf("dir %s\n", filepath.Base(dir))
	}
	if slices.Contains(args, "share") {
		cfg, err := ncclboot.ConfigFromEnv(os.Getenv)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		id, err := ncclboot.ShareID(context.Background(), cfg, func() (nccl.UniqueId, error) {
			var id nccl.UniqueId
			rand.Read(id.Internal[:])
			return id, nil
		})
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		sum := fmt.Sprintf("%x\n", sha256.Sum256(id.Internal[:]))
		fmt.Printf("id sha256 %s", sum)
		if dir := os.Getenv("BOOTENV_OUT"); dir != "" {
			if err := os.WriteFile(filepath.Join(dir, "id."+rank), []byte(sum), 0o644); err != nil {
				fmt.Fprintln(os.Stderr, err)
				return 1
			}
		}
	}
	switch fail := os.Getenv("BOOTENV_FAIL_RANK"); {
	case fail == "":
	case fail == rank:
		fmt.Fprintf(os.Stderr, "failing on purpose\n")
		return 3
	default:
		fmt.Println("sleeping")
		time.Sleep(time.Minute)
		fmt.Println("woke: not killed")
	}
	return 0
}

func TestScript(t *testing.T) {
	if testing.Short() {
		t.Skip("builds the CLI")
	}
	bin := t.TempDir()
	parentBin := filepath.Join(bin, "nvtelemetry-parent")
	build := exec.Command("go", "build", "-o", parentBin, "../..")
	build.Env = cmdwork.Env(t, os.Environ())
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build nvtelemetry: %v\n%s", err, out)
	}
	wrapper := "#!/bin/sh\nexec \"" + parentBin + "\" nccllaunch \"$@\"\n"
	if err := os.WriteFile(filepath.Join(bin, "nccllaunch"), []byte(wrapper), 0o755); err != nil {
		t.Fatal(err)
	}
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(self, filepath.Join(bin, "bootenv")); err != nil {
		t.Fatal(err)
	}
	engine := &script.Engine{
		Cmds:  scripttest.DefaultCmds(),
		Conds: scripttest.DefaultConds(),
	}
	env := []string{
		"PATH=" + bin + string(os.PathListSeparator) + os.Getenv("PATH"),
		"HOME=" + os.Getenv("HOME"),
	}
	scripttest.Test(t, context.Background(), engine, env, "testdata/script/*.txtar")
}

func TestShellQuote(t *testing.T) {
	tests := []struct{ in, want string }{
		{"go", "go"},
		{"-test.run=TestX", "-test.run=TestX"},
		{"a b", "'a b'"},
		{"it's", `'it'\''s'`},
		{"", "''"},
		{"~/src/lib", "~/src/lib"},
		{"~/a b", "~/'a b'"},
		{"$HOME", "'$HOME'"},
	}
	for _, tt := range tests {
		if got := shellQuote(tt.in); got != tt.want {
			t.Errorf("shellQuote(%q) = %s, want %s", tt.in, got, tt.want)
		}
	}
}

func TestSSHArgv(t *testing.T) {
	tests := []struct {
		name   string
		sshCmd string
		lock   string
		want   []string
	}{
		{"ssh", "ssh %h", "gpu-lock", []string{"ssh", "h2", "gpu-lock /opt/nccllaunch -agent -- go test 'a b'"}},
		{"gcloud", "gcloud compute ssh %h --zone us-west1-a --command", "", []string{"gcloud", "compute", "ssh", "h2", "--zone", "us-west1-a", "--command", "/opt/nccllaunch -agent -- go test 'a b'"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			o := &options{sshCmd: tt.sshCmd, lock: tt.lock, launcher: "/opt/nccllaunch"}
			got := sshArgv(o, "h2", []string{"-agent", "--", "go", "test", "a b"})
			if !slices.Equal(got, tt.want) {
				t.Fatalf("sshArgv = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestPlanSSH(t *testing.T) {
	o, err := parseFlags([]string{"-ssh", "-hosts", "a,b", "-gpus-per-host", "4", "--", "x"}, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	if err := plan(o); err != nil {
		t.Fatal(err)
	}
	if o.nranks != 8 || o.rootAddr != "a:29517" || o.listenAddr != ":29517" || len(o.launchID) != 16 {
		t.Fatalf("plan: nranks=%d root=%q listen=%q launch=%q", o.nranks, o.rootAddr, o.listenAddr, o.launchID)
	}
	args := strings.Join(agentArgs(o, 1), " ")
	for _, want := range []string{"-rank-offset 4", "-nranks 8", "-root-addr a:29517", "-watch-stdin", "-- x"} {
		if !strings.Contains(args, want) {
			t.Errorf("agentArgs(1) = %s, want %q", args, want)
		}
	}
	if strings.Contains(args, "-listen-addr") {
		t.Errorf("agentArgs(1) = %s: only host 0 listens", args)
	}
}

func TestParseFlagsErrors(t *testing.T) {
	tests := []struct {
		args []string
		want string
	}{
		{[]string{}, "no command"},
		{[]string{"-gpus-per-host", "0", "--", "x"}, "-gpus-per-host 0"},
		{[]string{"-hosts", "a,b", "--", "x"}, "2 hosts need -ssh"},
		{[]string{"-ssh", "--", "x"}, "-ssh needs -hosts"},
		{[]string{"-ssh", "-hosts", "a", "-ssh-cmd", "ssh", "--", "x"}, "has no %h"},
		{[]string{"-hosts", "a,,b", "--", "x"}, "empty host"},
		{[]string{"-root-addr", "x", "--", "x"}, "-root-addr"},
		{[]string{"-root-addr", "x:1", "-id-file", "f", "--", "x"}, "exclusive"},
		{[]string{"-agent", "-nranks", "2", "-rank-offset", "1", "-gpus-per-host", "2", "--", "x"}, "agent ranks 1..2 outside [0, 2)"},
		{[]string{"-env", "=x", "--", "x"}, "bad -env"},
	}
	for _, tt := range tests {
		_, err := parseFlags(tt.args, io.Discard)
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("parseFlags(%q) = %v, want %q", tt.args, err, tt.want)
		}
	}
}

func TestExitCode(t *testing.T) {
	tests := []struct {
		script string
		want   int
	}{
		{"exit 0", 0},
		{"exit 3", 3},
		{"kill -TERM $$", 128 + 15},
	}
	for _, tt := range tests {
		err := exec.Command("sh", "-c", tt.script).Run()
		if got := exitCode(err); got != tt.want {
			t.Errorf("exitCode(sh -c %q) = %d, want %d", tt.script, got, tt.want)
		}
	}
	if got := exitCode(fmt.Errorf("start: %w", os.ErrNotExist)); got != 1 {
		t.Errorf("exitCode(non-exit error) = %d, want 1", got)
	}
}
