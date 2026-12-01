package telemetry

import (
	"bytes"
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"strings"
)

// KubernetesPods configures a node-scoped PodList fetch. With no URL or file,
// it uses in-cluster credentials. Client supplies transport settings for a URL.
type KubernetesPods struct {
	Node, URL, File string
	Client          *http.Client
}

// Fetch reads node-scoped pod metadata from the configured source.
func (p KubernetesPods) Fetch(ctx context.Context, snapshot EntitySnapshot) ([]PodEntityMetadata, error) {
	if p.Node == "" {
		return nil, fmt.Errorf("kubernetes pods: missing node")
	}
	if p.File != "" {
		f, err := os.Open(p.File)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		return p.read(f, snapshot)
	}
	endpoint, client := p.URL, p.Client
	var token string
	if endpoint == "" {
		host, port := os.Getenv("KUBERNETES_SERVICE_HOST"), os.Getenv("KUBERNETES_SERVICE_PORT")
		if host == "" || port == "" {
			return nil, fmt.Errorf("kubernetes pods: missing service address")
		}
		const auth = "/var/run/secrets/kubernetes.io/serviceaccount/"
		ca, err := os.ReadFile(auth + "ca.crt")
		if err != nil {
			return nil, err
		}
		roots := x509.NewCertPool()
		if !roots.AppendCertsFromPEM(ca) {
			return nil, fmt.Errorf("kubernetes pods: invalid service CA")
		}
		b, err := os.ReadFile(auth + "token")
		if err != nil {
			return nil, err
		}
		token = strings.TrimSpace(string(b))
		if token == "" {
			return nil, fmt.Errorf("kubernetes pods: empty service token")
		}
		client = &http.Client{Transport: &http.Transport{TLSClientConfig: &tls.Config{RootCAs: roots, MinVersion: tls.VersionTLS12}, DisableKeepAlives: true}}
		endpoint = "https://" + net.JoinHostPort(host, port) + "/api/v1/pods"
	}
	u, err := url.Parse(endpoint)
	if err != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") {
		return nil, fmt.Errorf("kubernetes pods: invalid URL")
	}
	q := u.Query()
	q.Set("fieldSelector", "spec.nodeName="+p.Node)
	u.RawQuery = q.Encode()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return nil, err
	}
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	if client == nil {
		client = http.DefaultClient
	}
	c := *client
	c.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	res, err := c.Do(req)
	if err != nil {
		return nil, err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("kubernetes pods: HTTP %d", res.StatusCode)
	}
	return p.read(res.Body, snapshot)
}

func (p KubernetesPods) read(r io.Reader, snapshot EntitySnapshot) ([]PodEntityMetadata, error) {
	// The existing reader projects containerStatuses. Include declared
	// containers whose statuses have not appeared yet, and init containers.
	var raw json.RawMessage
	if err := readEntityJSON(r, &raw, false); err != nil {
		return nil, err
	}
	data, err := includePodContainers(raw)
	if err != nil {
		return nil, err
	}
	pods, err := ReadKubernetesPodsJSON(bytes.NewReader(data), snapshot)
	if err != nil {
		return nil, err
	}
	out := pods[:0]
	for _, pod := range pods {
		if pod.NodeName == p.Node {
			out = append(out, pod)
		}
	}
	return out, nil
}

// includePodContainers adapts Pod and PodList to the existing status reader.
func includePodContainers(raw json.RawMessage) ([]byte, error) {
	var object map[string]json.RawMessage
	if err := json.Unmarshal(raw, &object); err != nil {
		return nil, err
	}
	normalize := func(pod map[string]json.RawMessage) error {
		type name struct{ Name string }
		var spec struct{ Containers, InitContainers, EphemeralContainers []name }
		if b := pod["spec"]; len(b) > 0 {
			if err := json.Unmarshal(b, &spec); err != nil {
				return err
			}
		}
		type statusItem struct{ Name string }
		var status struct{ ContainerStatuses, InitContainerStatuses, EphemeralContainerStatuses []json.RawMessage }
		if b := pod["status"]; len(b) > 0 {
			if err := json.Unmarshal(b, &status); err != nil {
				return err
			}
		}
		all := append(status.ContainerStatuses, status.InitContainerStatuses...)
		all = append(all, status.EphemeralContainerStatuses...)
		seen := make(map[string]bool)
		for _, b := range all {
			var item statusItem
			if err := json.Unmarshal(b, &item); err != nil {
				return err
			}
			seen[item.Name] = true
		}
		for _, names := range [][]name{spec.Containers, spec.InitContainers, spec.EphemeralContainers} {
			for _, c := range names {
				if !seen[c.Name] {
					b, _ := json.Marshal(c)
					all = append(all, b)
					seen[c.Name] = true
				}
			}
		}
		b, err := json.Marshal(map[string][]json.RawMessage{"containerStatuses": all})
		if err != nil {
			return err
		}
		pod["status"] = b
		return nil
	}
	switch string(object["kind"]) {
	case `"Pod"`:
		if err := normalize(object); err != nil {
			return nil, err
		}
	case `"PodList"`:
		var items []map[string]json.RawMessage
		if err := json.Unmarshal(object["items"], &items); err != nil {
			return nil, err
		}
		for _, item := range items {
			if item == nil {
				return nil, fmt.Errorf("kubernetes pods: missing pod")
			}
			if err := normalize(item); err != nil {
				return nil, err
			}
		}
		b, err := json.Marshal(items)
		if err != nil {
			return nil, err
		}
		object["items"] = b
	}
	return json.Marshal(object)
}

// K8sAttribution describes an observed GPU allocation or process.
type K8sAttribution struct {
	PodUID, PodName, Namespace, Container, ContainerID, Node, GPUUUID, AllocationState string
}

// K8sAttributionResolver joins one immutable pair of Kubernetes snapshots with
// live procfs membership. Construct a new resolver when snapshots are refreshed.
type K8sAttributionResolver struct {
	root, boot, node string
	gpu              map[string]K8sAttribution
	process          map[[2]string]K8sAttribution
	cache            cgroupCache
}

// NewK8sAttributionResolver indexes allocations and metadata for one node.
func NewK8sAttributionResolver(root, boot, node string, allocations []PodResourceAllocation, pods []PodEntityMetadata) *K8sAttributionResolver {
	if root == "" {
		root = "/proc"
	}
	r := &K8sAttributionResolver{root: root, boot: boot, node: node, gpu: make(map[string]K8sAttribution), process: make(map[[2]string]K8sAttribution)}
	byName := make(map[[3]string]K8sAttribution)
	for _, pod := range pods {
		if pod.NodeName != node {
			continue
		}
		a := K8sAttribution{PodUID: podUID(pod.Owner.PodUID), PodName: pod.PodName, Namespace: pod.Namespace, Container: pod.ContainerName, ContainerID: runtimeID(pod.Owner.ContainerID), Node: node}
		key := [3]string{a.Namespace, a.PodName, a.Container}
		if old, exists := byName[key]; exists && old != a {
			a = K8sAttribution{}
		}
		byName[key] = a
		if a.PodUID != "" && a.ContainerID != "" {
			key := [2]string{a.PodUID, a.ContainerID}
			if old, exists := r.process[key]; exists && old != a {
				a = K8sAttribution{}
			}
			r.process[key] = a
		}
	}
	for _, alloc := range allocations {
		if !strings.HasPrefix(alloc.ResourceName, "nvidia.com/") || (alloc.Snapshot.NodeID != "" && alloc.Snapshot.NodeID != node) {
			continue
		}
		for _, id := range alloc.DeviceIDs {
			if !strings.HasPrefix(id, "GPU-") || len(id) <= 4 {
				continue
			}
			a := byName[[3]string{alloc.Namespace, alloc.PodName, alloc.ContainerName}]
			a.Namespace, a.PodName, a.Container, a.Node, a.GPUUUID, a.AllocationState = alloc.Namespace, alloc.PodName, alloc.ContainerName, node, id, "allocated"
			if old, exists := r.gpu[id]; exists && old != a {
				a = K8sAttribution{Node: node, GPUUUID: id, AllocationState: "ambiguous"}
			}
			r.gpu[id] = a
		}
	}
	for _, a := range r.gpu {
		if a.AllocationState != "allocated" || a.PodUID == "" || a.ContainerID == "" {
			continue
		}
		key := [2]string{a.PodUID, a.ContainerID}
		process := r.process[key]
		if process.PodUID == "" {
			continue
		}
		switch process.AllocationState {
		case "":
			process.GPUUUID = a.GPUUUID
			process.AllocationState = "allocated"
		default:
			process.GPUUUID = ""
			process.AllocationState = "multiple"
		}
		r.process[key] = process
	}
	return r
}

// LookupGPU returns allocation metadata even when the GPU has no active processes.
func (r *K8sAttributionResolver) LookupGPU(uuid string) K8sAttribution {
	if a, ok := r.gpu[uuid]; ok {
		return a
	}
	return K8sAttribution{GPUUUID: uuid, Node: r.node, AllocationState: "unallocated"}
}

// LookupProcess resolves the currently observed generation of pid.
func (r *K8sAttributionResolver) LookupProcess(pid int) (K8sAttribution, error) {
	entry, err := r.cache.lookup(r.root, r.boot, r.node, pid)
	if err != nil {
		return K8sAttribution{}, err
	}
	a := r.process[[2]string{entry.uid, entry.container}]
	a.PodUID, a.ContainerID, a.Node = entry.uid, entry.container, r.node
	if a.AllocationState == "" {
		a.AllocationState = "unknown"
	}
	return a, nil
}
