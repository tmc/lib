package telemetry

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
)

func c2Snapshot() EntitySnapshot {
	return EntitySnapshot{SourceRevision: "fixture-v1", NodeID: "node", ClockDomain: "mono", ClockEpoch: "boot", EndNanos: 100}
}

func TestKubernetesPodsAndIdleGPU(t *testing.T) {
	h := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != "GET" || r.URL.Path != "/api/v1/pods" || r.URL.Query().Get("fieldSelector") != "spec.nodeName=node" {
			t.Errorf("unexpected request %s %s", r.Method, r.URL)
		}
		fmt.Fprintf(w, `{"apiVersion":"v1","kind":"PodList","items":[{"metadata":{"uid":%q,"name":"pod","namespace":"ns"},"spec":{"nodeName":"node","containers":[{"name":"app"}]}},{"metadata":{"name":"other","namespace":"ns"},"spec":{"nodeName":"different"},"status":{"containerStatuses":[{"name":"app"}]}}]}`, c2PodUID)
	}))
	defer h.Close()
	pods, err := (KubernetesPods{Node: "node", URL: h.URL + "/api/v1/pods", Client: h.Client()}).Fetch(context.Background(), c2Snapshot())
	if err != nil || len(pods) != 1 {
		t.Fatalf("pods=%+v err=%v", pods, err)
	}
	alloc := PodResourceAllocation{Namespace: "ns", PodName: "pod", ContainerName: "app", ResourceName: "nvidia.com/gpu", DeviceIDs: []string{"GPU-a"}, Snapshot: c2Snapshot()}
	r := NewK8sAttributionResolver("", "boot", "node", []PodResourceAllocation{alloc}, pods)
	if a := r.LookupGPU("GPU-a"); a.PodUID != c2PodUID || a.Container != "app" || a.AllocationState != "allocated" {
		t.Fatalf("allocated: %+v", a)
	}
	if a := r.LookupGPU("GPU-b"); a.PodUID != "" || a.PodName != "" || a.AllocationState != "unallocated" {
		t.Fatalf("unallocated: %+v", a)
	}
	second := alloc
	second.Namespace = "other"
	r = NewK8sAttributionResolver("", "boot", "node", []PodResourceAllocation{alloc, second}, pods)
	if a := r.LookupGPU("GPU-a"); a.PodUID != "" || a.AllocationState != "ambiguous" {
		t.Fatalf("ambiguous: %+v", a)
	}
}

func ExampleK8sAttributionResolver_LookupGPU() {
	resolver := NewK8sAttributionResolver("", "boot", "node", nil, nil)
	fmt.Println(resolver.LookupGPU("GPU-example").AllocationState)
	// Output: unallocated
}
