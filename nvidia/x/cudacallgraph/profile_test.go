package cudacallgraph

import (
	"bytes"
	"errors"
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
	data := b.Bytes()
	var limitErr *cudaprof.LimitError
	if _, err := ReadProfileLimits("capture.pprof", bytes.NewReader(data), true, cudaprof.Limits{FileBytes: 1}); !errors.As(err, &limitErr) {
		t.Fatalf("tightened limit: got %v, want capture limit error", err)
	}
	g, err := ReadProfileLimits("capture.pprof", bytes.NewReader(data), true, cudaprof.Limits{FileBytes: 7})
	if err != nil {
		t.Fatal(err)
	}
	if got, want := g.Inputs[0].SHA256, digest(data); got != want {
		t.Fatalf("capture digest = %s, want %s", got, want)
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
