package ptxsync

import (
	"os"
	"os/exec"
	"strings"
	"testing"
)

type mbarrierProjection struct {
	oneThread, initialized, expected, arrived, issued, tested, read string
	opcodes                                                         []string
}

func (p mbarrierProjection) args() []string {
	return append([]string{
		"mbarrier", p.oneThread, p.initialized, p.expected, p.arrived, p.issued,
		p.tested, p.read,
	}, p.opcodes...)
}

func TestLeanMBarrier(t *testing.T) {
	oracle := os.Getenv("PTXSYNC_LEAN")
	if oracle == "" {
		t.Skip("set PTXSYNC_LEAN to the fresh ptxsyncmodel executable")
	}
	tests := []struct {
		name   string
		before string
		after  string
		change func(*mbarrierProjection)
	}{
		{"same opaque token", "[gate], %state;", "[gate], %state;", func(p *mbarrierProjection) {}},
		{"hexadecimal count", "[gate], 1;", "[gate], 0x1;", func(p *mbarrierProjection) {}},
		{"multiple threads", ".reqntid 1, 1, 1", ".reqntid 2, 1, 1",
			func(p *mbarrierProjection) { p.oneThread = "no" }},
		{"too many expected arrivals", "[gate], 1;", "[gate], 2;",
			func(p *mbarrierProjection) { p.expected = "2" }},
		{"wrong arrival object", "%state, [gate];", "%state, [other];",
			func(p *mbarrierProjection) { p.arrived = "other" }},
		{"wrong tested object", "[gate], %state;", "[other], %state;",
			func(p *mbarrierProjection) { p.tested = "other" }},
		{"foreign phase token", "[gate], %state;", "[gate], %wrong;",
			func(p *mbarrierProjection) { p.read = "%wrong" }},
		{"premature invalidation", "\n\tmbarrier.test_wait", "\n\tmbarrier.inval.shared::cta.b64 [gate];\n\tmbarrier.test_wait",
			func(p *mbarrierProjection) { p.opcodes = []string{"initialize", "arrive", "invalidate", "test"} }},
		{"clobbered phase token", "\n\tmbarrier.test_wait", "\n\tmov.b64 %state, 0;\n\tmbarrier.test_wait",
			func(p *mbarrierProjection) { p.opcodes = []string{"initialize", "arrive", "unsupported", "test"} }},
		{"missing initialization", "mbarrier.init.shared::cta.b64 [gate], 1;", "",
			func(p *mbarrierProjection) { p.opcodes = []string{"arrive", "test"} }},
		{"guarded arrival", "mbarrier.arrive.release.", "@%done mbarrier.arrive.release.",
			func(p *mbarrierProjection) { p.opcodes[1] = "unsupported" }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			projection := mbarrierProjection{
				oneThread: "yes", initialized: "gate", expected: "1", arrived: "gate",
				issued: "%state", tested: "gate", read: "%state",
				opcodes: []string{"initialize", "arrive", "test"},
			}
			tt.change(&projection)
			out, err := exec.Command(oracle, projection.args()...).CombinedOutput()
			if err != nil {
				t.Fatalf("model: %v: %s", err, out)
			}
			source := strings.Replace(mbarrierPTX, tt.before, tt.after, 1)
			r, err := CheckProtocol([]byte(header+source), CTAMBarrier, ProtocolPremises{}, "single")
			if err != nil {
				t.Fatal(err)
			}
			if want := strings.TrimSpace(string(out)); r.Status.String() != want {
				t.Errorf("Go = %s (%s), model = %s", r.Status, r.Finding.Reason, want)
			}
		})
	}
}
