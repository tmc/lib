package ptxsync

import (
	"os"
	"os/exec"
	"strings"
	"testing"
)

type copyProjection struct {
	oneCTA, exclusive, stored, copied, bytes, wait string
	steps                                          []string
}

func (p copyProjection) args() []string {
	return append([]string{
		"async-copy", p.oneCTA, p.exclusive, p.stored, p.copied, p.bytes, p.wait,
	}, p.steps...)
}

func TestLeanAsyncCopy(t *testing.T) {
	oracle := os.Getenv("PTXSYNC_LEAN")
	if oracle == "" {
		t.Skip("set PTXSYNC_LEAN to the fresh ptxsyncmodel executable")
	}
	tests := []struct {
		name     string
		ptx      string
		premises ProtocolPremises
		change   func(*copyProjection)
	}{
		{"complete", proxyPTX, copyPremises, func(p *copyProjection) {}},
		{"equivalent zero spelling", strings.Replace(proxyPTX, "wait_group 0;", "wait_group 0x0;", 1),
			copyPremises, func(p *copyProjection) {}},
		{"no CTA count", proxyPTX, ProtocolPremises{ExclusiveDestination: true},
			func(p *copyProjection) { p.oneCTA = "no" }},
		{"no exclusive writer", proxyPTX, ProtocolPremises{SingleCTA: true},
			func(p *copyProjection) { p.exclusive = "no" }},
		{"generic fence", strings.Replace(proxyPTX, "fence.proxy.async.shared::cta", "fence.acq_rel.cta", 1),
			copyPremises, func(p *copyProjection) { p.steps[1] = "unsupported" }},
		{"fence omitted", strings.Replace(proxyPTX, "fence.proxy.async.shared::cta;", "", 1),
			copyPremises, func(p *copyProjection) { p.steps = append(p.steps[:1], p.steps[2:]...) }},
		{"wrong shared object", strings.Replace(proxyPTX, "[out], [input], 16;", "[out], [other], 16;", 1),
			copyPremises, func(p *copyProjection) { p.copied = "other" }},
		{"wrong byte count", strings.Replace(proxyPTX, "[out], [input], 16;", "[out], [input], 32;", 1),
			copyPremises, func(p *copyProjection) { p.bytes = "32" }},
		{"wait before commit", strings.Replace(proxyPTX,
			"cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group 0;",
			"cp.async.bulk.wait_group 0;\n\tcp.async.bulk.commit_group;", 1),
			copyPremises, func(p *copyProjection) { p.steps[3], p.steps[4] = p.steps[4], p.steps[3] }},
		{"wait leaves a group", strings.Replace(proxyPTX, "wait_group 0;", "wait_group 1;", 1),
			copyPremises, func(p *copyProjection) { p.wait = "1" }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			projection := copyProjection{
				oneCTA: "yes", exclusive: "yes", stored: "input", copied: "input", bytes: "16", wait: "0",
				steps: []string{"store", "shared-proxy-fence", "bulk-copy", "commit", "full-wait"},
			}
			tt.change(&projection)
			out, err := exec.Command(oracle, projection.args()...).CombinedOutput()
			if err != nil {
				t.Fatalf("model: %v: %s", err, out)
			}
			r, err := CheckProtocol([]byte(header+tt.ptx), SharedAsyncCopy, tt.premises, "single")
			if err != nil {
				t.Fatal(err)
			}
			if want := strings.TrimSpace(string(out)); r.Status.String() != want {
				t.Errorf("Go = %s (%s), model = %s", r.Status, r.Finding.Reason, want)
			}
		})
	}
}
