package ptxcubin_test

import (
	"crypto/sha256"
	"fmt"

	"github.com/tmc/lib/nvidia/x/compile/ptxcubin"
)

// ExampleAuditFinalCUBIN shows the callable host-only pre-load audit gate
// pattern for mixed GB10 NVRTC + tileiras submissions before cuda.LoadModule.
func ExampleAuditFinalCUBIN() {
	// Pass the exact immutable CUBIN bytes that will be loaded with cuda.LoadModule.
	// Here nil demonstrates the fail-closed contract on missing/empty bytes.
	req := ptxcubin.FinalCUBINRequest{
		RequestedTarget: "sm_121a",
		CompilerFlags:   []string{"--gpu-name=sm_121"},
		Entries: []ptxcubin.EntryLaunchSpec{{
			Symbol:         "Add",
			Grid:           [3]uint32{2, 1, 1},
			ParamSizes:     []uint32{8, 8, 8, 8, 8, 8},
			RequireReqNTID: true,
			Origin:         ptxcubin.OriginTileIRAS,
		}},
	}
	receipt, err := ptxcubin.AuditFinalCUBIN(nil, req)
	fmt.Println(err != nil, receipt.OK, receipt.Verdict)
	// Output: true false FAIL
}

func ExampleLoadAudited() {
	// A stale image is rejected before any device access.
	req := ptxcubin.FinalCUBINRequest{ExpectedSHA256: fmt.Sprintf("%x", sha256.Sum256([]byte("known image")))}
	mod, receipt, err := ptxcubin.LoadAudited(nil, []byte("stale"), req)
	fmt.Println(mod == nil, receipt.DigestVerified, err != nil)
	// Output: true false true
}
