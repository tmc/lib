package ptxsync

import (
	"os"
	"os/exec"
	"strings"
	"testing"
)

type publicationProjection struct {
	payload, flag, releaseOp, releaseScope, published string
	acquireScope, acquiredFlag, acquiredRegister      string
	compareRegister, compared, predicate              string
	readGuard, guardPredicate, readPayload            string
}

func (p publicationProjection) args() []string {
	return []string{
		"publication", p.payload, p.flag, p.releaseOp, p.releaseScope,
		p.published, p.acquireScope, p.acquiredFlag, p.acquiredRegister,
		p.compareRegister, p.compared, p.predicate, p.readGuard,
		p.guardPredicate, p.readPayload,
	}
}

func TestLeanPublication(t *testing.T) {
	oracle := os.Getenv("PTXSYNC_LEAN")
	if oracle == "" {
		t.Skip("set PTXSYNC_LEAN to the fresh ptxsyncmodel executable")
	}
	valid := publicationProjection{
		payload: "data", flag: "flag", releaseOp: "store", releaseScope: "gpu",
		published: "1", acquireScope: "gpu", acquiredFlag: "flag",
		acquiredRegister: "%seen", compareRegister: "%seen", compared: "1",
		predicate: "%ready", readGuard: "positive", guardPredicate: "%ready",
		readPayload: "data",
	}
	tests := []struct {
		name   string
		ptx    string
		change func(*publicationProjection)
	}{
		{"release store", gridPTX, func(p *publicationProjection) {}},
		{"release exchange", gridExchangePTX("release"),
			func(p *publicationProjection) { p.releaseOp = "exchange" }},
		{"acquire-release exchange", gridExchangePTX("acq_rel"),
			func(p *publicationProjection) { p.releaseOp = "acq-rel-exchange" }},
		{"relaxed writer", replaceGrid("st.release.gpu", "st.relaxed.gpu"),
			func(p *publicationProjection) { p.releaseOp = "relaxed-store" }},
		{"CTA release", replaceGrid("st.release.gpu", "st.release.cta"),
			func(p *publicationProjection) { p.releaseScope = "cta" }},
		{"wrong release value", replaceGrid("[flag], 1;", "[flag], 0;"),
			func(p *publicationProjection) { p.published = "0" }},
		{"CTA acquire", replaceGrid("ld.acquire.gpu", "ld.acquire.cta"),
			func(p *publicationProjection) { p.acquireScope = "cta" }},
		{"wrong acquire flag", replaceGrid("%seen, [flag];", "%seen, [data];"),
			func(p *publicationProjection) { p.acquiredFlag = "data" }},
		{"wrong compared register", replaceGrid("%ready, %seen, 1;", "%ready, %val, 1;"),
			func(p *publicationProjection) { p.compareRegister = "%val" }},
		{"wrong comparison value", replaceGrid("%ready, %seen, 1;", "%ready, %seen, 0;"),
			func(p *publicationProjection) { p.compared = "0" }},
		{"unguarded read", replaceGrid("@%ready ld.global", "ld.global"),
			func(p *publicationProjection) { p.readGuard, p.guardPredicate = "absent", "" }},
		{"negative read guard", replaceGrid("@%ready ld.global", "@!%ready ld.global"),
			func(p *publicationProjection) { p.readGuard = "negative" }},
		{"wrong read guard", strings.ReplaceAll(replaceGrid("@%ready ld.global", "@%other ld.global"), ".pred %ready;", ".pred %ready, %other;"),
			func(p *publicationProjection) { p.guardPredicate = "%other" }},
		{"wrong read payload", replaceGrid("%val, [data];", "%val, [flag];"),
			func(p *publicationProjection) { p.readPayload = "flag" }},
		{"payload aliases flag", strings.ReplaceAll(replaceGrid("[data], 42;", "[flag], 42;"), "%val, [data];", "%val, [flag];"),
			func(p *publicationProjection) { p.payload, p.readPayload = "flag", "flag" }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			projection := valid
			tt.change(&projection)
			out, err := exec.Command(oracle, projection.args()...).CombinedOutput()
			if err != nil {
				t.Fatalf("model: %v: %s", err, out)
			}
			r, err := CheckProtocol([]byte(header+tt.ptx), GridPublication, ProtocolPremises{}, "publish", "subscribe")
			if err != nil {
				t.Fatal(err)
			}
			if want := strings.TrimSpace(string(out)); r.Status.String() != want {
				t.Errorf("Go = %s (%s), model = %s", r.Status, r.Finding.Reason, want)
			}
		})
	}
}

func replaceGrid(old, replacement string) string {
	return strings.Replace(gridPTX, old, replacement, 1)
}
