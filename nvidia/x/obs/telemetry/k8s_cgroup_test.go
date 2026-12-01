package telemetry

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const c2PodUID = "12345678-1234-1234-abcd-123456789abc"

func TestParseKubernetesCgroup(t *testing.T) {
	id := strings.Repeat("ab", 32)
	for _, parent := range []string{
		"0::/kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod" + strings.ReplaceAll(c2PodUID, "-", "_") + ".slice/cri-containerd-" + id + ".scope",
		"5:memory:/kubepods/burstable/pod" + c2PodUID + "/" + id,
		"0::/kubepods.slice/kubepods-pod" + c2PodUID + ".slice/crio-" + id + ".scope",
		"0::/kubepods.slice/kubepods-pod" + c2PodUID + ".slice/docker-" + id + ".scope",
	} {
		uid, cid := ParseKubernetesCgroup([]string{parent})
		if uid != c2PodUID || cid != id {
			t.Fatalf("%s: %q %q", parent, uid, cid)
		}
	}
	if u, c := ParseKubernetesCgroup([]string{"0::/outside/pod" + c2PodUID + "/" + id}); u != "" || c != "" {
		t.Fatal("accepted non-Kubernetes path")
	}
}

func TestK8sProcessGeneration(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, "42")
	if err := os.Mkdir(dir, 0700); err != nil {
		t.Fatal(err)
	}
	write := func(name, content string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0600); err != nil {
			t.Fatal(err)
		}
	}
	stat := func(start int) {
		write("stat", fmt.Sprintf("42 (command ) name) R %s%d\n", strings.Repeat("0 ", 18), start))
	}
	group := func(id string) { write("cgroup", "0::/kubepods/pod"+c2PodUID+"/"+id+"\n") }
	first, second := strings.Repeat("a", 64), strings.Repeat("b", 64)
	stat(11)
	group(first)
	r := NewK8sAttributionResolver(root, "boot", "node", nil, []PodEntityMetadata{{Namespace: "ns", PodName: "pod", ContainerName: "app", NodeName: "node", Owner: EntityOwner{PodUID: c2PodUID, ContainerID: "containerd://" + first}}})
	a, err := r.LookupProcess(42)
	if err != nil || a.PodName != "pod" || a.ContainerID != first {
		t.Fatalf("first: %+v %v", a, err)
	}
	if err := os.Remove(filepath.Join(dir, "cgroup")); err != nil {
		t.Fatal(err)
	}
	a, err = r.LookupProcess(42)
	if err != nil || a.ContainerID != first {
		t.Fatalf("cached: %+v %v", a, err)
	}
	stat(12)
	group(second)
	a, err = r.LookupProcess(42)
	if err != nil || a.ContainerID != second || a.PodName != "" {
		t.Fatalf("reused pid: %+v %v", a, err)
	}
}
