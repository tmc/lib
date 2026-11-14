//go:build linux && (amd64 || arm64)

package bpfprobe

import (
	"bytes"
	"context"
	"debug/elf"
	"errors"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/tmc/lib/ebpfhost/bpfload"
)

// This admission gate is deliberately opt-in and CPU-only. It proves actual
// kernel loading, checked reads, new-thread/new-process coverage and shared
// cross-CPU correlation. It establishes no CUDA ABI or GPU qualification.
func TestNativeSystemGroup(t *testing.T) {
	if os.Getenv("EBPFHOST_NATIVE_SYSTEM") != "1" {
		t.Skip("native system-wide CPU uprobe admission is opt-in")
	}
	selected := os.Getenv("EBPFHOST_NATIVE_SELECTED") == "1"
	cpus := nativeAllowedCPUs(t)
	dir := t.TempDir()
	src := filepath.Join(dir, "system.c")
	bin := filepath.Join(dir, "system")
	code := `#include <stdint.h>
#include <stdio.h>
#include <pthread.h>
__attribute__((noinline)) int inspect(uint8_t *p) { return p[0]==0x55 ? 0 : 1; }
__attribute__((noinline)) int fill(uint64_t a,uint64_t b,uint64_t c,uint64_t d,uint64_t e,uint64_t f,uint64_t g,uint64_t h,uint64_t i,uint64_t j,uint8_t *p) { for(int n=0;n<128;n++)p[n]=(uint8_t)n;return 0; }
static void *worker(void *unused) { uint8_t p[128];for(int n=0;n<128;n++)p[n]=0x55; if(inspect(p)||fill(0,0,0,0,0,0,0,0,0,0,p))return (void*)1;return 0; }
int main(void) { if(getchar()!='x')return 2;pthread_t t;void *result;if(pthread_create(&t,0,worker,0))return 3;if(pthread_join(t,&result))return 4;return result!=0; }
`
	if err := os.WriteFile(src, []byte(code), 0600); err != nil {
		t.Fatal(err)
	}
	if out, err := exec.Command("cc", "-O0", "-fno-omit-frame-pointer", "-pthread", "-o", bin, src).CombinedOutput(); err != nil {
		t.Fatalf("fixture: %v %s", err, out)
	}
	f, err := elf.Open(bin)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	symbols, err := f.Symbols()
	if err != nil {
		t.Fatal(err)
	}
	offsets := make(map[string]uint64)
	for _, s := range symbols {
		if s.Name == "inspect" || s.Name == "fill" {
			if int(s.Section) >= len(f.Sections) {
				t.Fatal("invalid symbol section")
			}
			sec := f.Sections[s.Section]
			offsets[s.Name] = sec.Offset + s.Value - sec.Addr
		}
	}
	if len(offsets) != 2 {
		t.Fatal("fixture symbols missing")
	}
	var cmds []*exec.Cmd
	var inputs []io.WriteCloser
	start := func() {
		cmd := exec.Command(bin)
		in, err := cmd.StdinPipe()
		if err != nil {
			t.Fatal(err)
		}
		if err := cmd.Start(); err != nil {
			t.Fatal(err)
		}
		cmds = append(cmds, cmd)
		inputs = append(inputs, in)
	}
	defer func() {
		for _, in := range inputs {
			in.Close()
		}
		for _, cmd := range cmds {
			if cmd.ProcessState == nil {
				cmd.Process.Kill()
				cmd.Wait()
			}
		}
	}()
	start() // Existing process; the worker thread has not been created yet.
	g, err := AttachSystemGroup(SystemConfig{CPUs: cpus, Capacity: 65536, MaxAttachments: len(cpus) * 3, SelectedProcesses: selected})
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	var selectedPIDFD *os.File
	if selected {
		fd, _, errno := syscall.Syscall(434, uintptr(cmds[0].Process.Pid), 0, 0) // pidfd_open
		if errno != 0 {
			t.Fatal(errno)
		}
		selectedPIDFD = os.NewFile(fd, "fixture-pidfd")
		defer selectedPIDFD.Close()
		if err := g.AllowProcess(int(fd), 123); err != nil {
			t.Fatal(err)
		}
		if allowed, err := g.ProcessAllowed(int(fd)); err != nil || !allowed {
			t.Fatal("live selected task query", allowed, err)
		}

		second, err := duplicateProcessHandle(int(fd))
		if err != nil {
			t.Fatal(err)
		}
		defer second.Close()
		if err := g.AllowProcess(int(second.Fd()), 124); err == nil {
			t.Fatal("duplicate task admitted through second pidfd")
		}

	}

	c := []Config{
		{Path: bin, Offset: offsets["inspect"], Tag: 1, MemoryRead: &MemoryRead{Size: 128}},
		{Path: bin, Offset: offsets["fill"], Tag: 2, CorrelationTag: 99, MemoryRead: &MemoryRead{Argument: 10, Size: 128, AtReturn: true, SuccessOnly: true}},
		{Path: bin, Offset: offsets["fill"], Tag: 3, Return: true, CorrelationTag: 99, MemoryRead: &MemoryRead{Argument: 10, Size: 128, AtReturn: true, SuccessOnly: true}},
	}
	if err := g.Add("fixture", c); err != nil {
		var load *bpfload.LoadError
		if errors.As(err, &load) {
			t.Log(load.Log)
		}
		t.Fatal(err)
	}
	logLoadAttempts(t, g)
	start() // Future process, attached by mapped inode rather than task inheritance.
	for _, in := range inputs {
		if _, err := in.Write([]byte("x")); err != nil {
			t.Fatal(err)
		}
		in.Close()
	}
	for _, cmd := range cmds {
		if err := cmd.Wait(); err != nil {
			t.Fatal(err)
		}
	}
	if err := g.Disable(); err != nil {
		t.Fatal(err)
	}
	submitted, dropped, err := g.Counts()
	wantSubmitted := uint64(6)
	if selected {
		wantSubmitted = 3
	}
	if err != nil || submitted != wantSubmitted || dropped != 0 {
		t.Fatalf("counts %d/%d %v", submitted, dropped, err)
	}
	failures, err := g.OutputFailures()
	if err != nil || failures != (OutputFailures{}) {
		t.Fatal(failures, err)
	}
	identityFailures, err := g.ProcessGenerationFailures()
	if err != nil || identityFailures != 0 {
		t.Fatal(identityFailures, err)
	}
	seen := make(map[uint64]int)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	for i := uint64(0); i < submitted; i++ {
		e, err := g.Read(ctx)
		if err != nil {
			t.Fatal(err)
		}
		if !e.ThreadGenerationKnown || !e.ExecIDKnown || !e.ProcessGenerationRequested || !e.ProcessGenerationKnown || e.ProcessGeneration == 0 || e.PIDTGID>>32 == uint64(os.Getpid()) {
			t.Fatalf("identity %+v", e)
		}
		switch e.Tag {
		case 1:
			if !e.MemoryKnown || !bytes.Equal(e.Memory, bytes.Repeat([]byte{0x55}, 128)) {
				t.Fatalf("entry %+v", e)
			}
		case 2:
			if e.MemoryRequested || e.MemoryKnown {
				t.Fatalf("pair entry %+v", e)
			}
		case 3:
			want := make([]byte, 128)
			for i := range want {
				want[i] = byte(i)
			}
			if !e.MemoryKnown || !bytes.Equal(e.Memory, want) {
				t.Fatalf("return %+v", e)
			}
		default:
			t.Fatalf("unknown event %+v", e)
		}
		seen[e.PIDTGID>>32]++
	}
	for i, cmd := range cmds {
		want := 3
		if selected && i == 1 {
			want = 0
		}
		if seen[uint64(cmd.Process.Pid)] != want {
			t.Fatal("missing process coverage", seen)
		}
	}
	if selected {
		if allowed, err := g.ProcessAllowed(int(selectedPIDFD.Fd())); err != nil || allowed {
			t.Fatal("exited selected task query after disable", allowed, err)
		}
		if err := g.RemoveProcess(int(selectedPIDFD.Fd())); err != nil {
			t.Fatal(err)
		}
	}
	if err := g.Remove("fixture"); err != nil {
		t.Fatal(err)
	}
	if g.AttachmentCount() != 0 {
		t.Fatal("attachment leak")
	}
}

func nativeAllowedCPUs(t *testing.T) []int {
	t.Helper()
	data, err := os.ReadFile("/proc/self/status")
	if err != nil {
		t.Fatal(err)
	}
	for _, line := range strings.Split(string(data), "\n") {
		if !strings.HasPrefix(line, "Cpus_allowed_list:") {
			continue
		}
		var cpus []int
		for _, part := range strings.Split(strings.TrimSpace(strings.TrimPrefix(line, "Cpus_allowed_list:")), ",") {
			bounds := strings.Split(part, "-")
			lo, err := strconv.Atoi(bounds[0])
			if err != nil {
				t.Fatal(err)
			}
			hi := lo
			if len(bounds) == 2 {
				hi, err = strconv.Atoi(bounds[1])
				if err != nil {
					t.Fatal(err)
				}
			}
			if lo < 0 || hi < lo || hi-lo > 4096 {
				t.Fatal("invalid CPU range")
			}
			for n := lo; n <= hi; n++ {
				cpus = append(cpus, n)
			}
		}
		if len(cpus) == 0 || len(cpus) > 4096 {
			t.Fatal("invalid allowed CPU set")
		}
		return cpus
	}
	t.Fatal("allowed CPU set unavailable")
	return nil
}

// logLoadAttempts logs how many BPF_PROG_LOAD calls the group's programs
// took. Each attempt beyond the first was a retry after EAGAIN.
func logLoadAttempts(t *testing.T, g *SystemGroup) {
	t.Helper()
	g.mu.Lock()
	defer g.mu.Unlock()
	var all []systemAttachment
	for _, a := range g.images {
		all = append(all, a...)
	}
	all = append(all, g.lifecycle...)
	programs, attempts, most := 0, 0, 0
	for _, a := range all {
		p, ok := a.(*Probe)
		if !ok {
			t.Fatalf("attachment %T, want *Probe", a)
		}
		n := p.program.Attempts()
		if n < 1 {
			t.Fatalf("program loaded with %d attempts", n)
		}
		programs++
		attempts += n
		most = max(most, n)
	}
	if programs == 0 {
		t.Fatal("no programs attached")
	}
	t.Logf("load attempts: programs=%d attempts=%d retries=%d max=%d", programs, attempts, attempts-programs, most)
}
