package afmoe

import (
	"strings"
	"testing"
)

func TestAfmoeTCGen05ProxyFence(t *testing.T) {
	const kernel = "afmoe_tcgen05_mxfp8_gemm"
	ptx := compileHazardPTX(t, AfmoeTCGen05CUDA(), "sm_100a", "-DAFMOE_ENABLE_TCGEN05_PTX", "-DAFMOE_ENABLE_TMA_PTX")
	for _, f := range checkPTXHazards(t, ptx) {
		if f.Function == kernel && f.Rule == "async-proxy-fence" {
			t.Errorf("%s:%d: %s", kernel, f.Line, f.Rule)
		}
	}

	_, body, found := strings.Cut(ptx, ".entry "+kernel+"(")
	if !found {
		t.Fatalf("missing PTX entry %s", kernel)
	}
	body, _, _ = strings.Cut(body, ".entry ")
	staging, _, found := strings.Cut(body, "tcgen05.mma.")
	if !found {
		t.Fatal("missing tcgen05 MMA")
	}
	// All producers must fence before the CTA barrier admits the MMA thread.
	store := strings.LastIndex(staging, "st.shared.")
	fence := strings.LastIndex(staging, "fence.proxy.async.shared::cta")
	barrier := strings.LastIndex(staging, "bar.sync")
	if store < 0 || fence <= store || barrier <= fence {
		t.Error("want shared stores, proxy fence, and CTA barrier before the MMA")
	}
}
