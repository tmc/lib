package cudacallgraph

import (
	"bytes"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestProfileAttribution(t *testing.T) {
	p := &profile.Profile{SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}}, Sample: []*profile.Sample{
		{Value: []int64{1}, Label: map[string][]string{"subtype": {"kernel"}, "name": {"k"}, "cupti.external.stack_status": {"matched"}, "cupti.external.stack": {"_ZN3app3runEv;cudaLaunchKernel"}}},
		{Value: []int64{1}, Label: map[string][]string{"subtype": {"kernel"}, "name": {"k"}, "nvtx": {"decode", "token"}}},
	}}
	var b bytes.Buffer
	if err := cudaprof.Write(&b, &cudaprof.Capture{Profile: p, CodeUnavailable: map[string]string{"source": "unavailable", "ptx": "unavailable", "cubin": "unavailable", "sass": "unavailable"}, Files: map[string][]byte{"fixture.txt": []byte("fixture")}}); err != nil {
		t.Fatal(err)
	}
	g, err := ReadProfile("capture.pprof", &b, true)
	if err != nil {
		t.Fatal(err)
	}
	if len(g.Launches) != 2 {
		t.Fatalf("launches = %d", len(g.Launches))
	}
	if l := g.Launches[0]; l.Caller != "app::run()" || len(l.HostFrames) != 1 {
		t.Fatalf("C++ attribution = %+v", l)
	}
	if l := g.Launches[1]; l.Caller != "decode / token" || l.KernelID != "" {
		t.Fatalf("NVTX attribution = %+v", l)
	}
}
