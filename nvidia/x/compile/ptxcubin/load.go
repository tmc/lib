package ptxcubin

import (
	"bytes"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// LoadAudited checks and loads a private snapshot of a final CUBIN, such as
// the output of tileiras. The caller closes the returned module. The receipt
// describes the audit even if the driver subsequently rejects the image.
//
// Provide ExpectedSHA256 from a trusted build to verify artifact identity.
// Without it the structural checks still run, but DigestVerified stays false.
// Loading requires all default checks on each requested entry.
func LoadAudited(dev *cuda.Device, cubin []byte, req FinalCUBINRequest) (*cuda.Module, *FinalCUBINReceipt, error) {
	return loadAudited(cubin, req, func(image []byte) (*cuda.Module, error) {
		if dev == nil {
			return nil, fmt.Errorf("ptxcubin: nil device")
		}
		return cuda.LoadModule(dev, image)
	})
}

func loadAudited(cubin []byte, req FinalCUBINRequest, load func([]byte) (*cuda.Module, error)) (*cuda.Module, *FinalCUBINReceipt, error) {
	image := bytes.Clone(cubin)
	receipt, err := AuditFinalCUBIN(image, req)
	if err != nil {
		return nil, receipt, err
	}
	if !receipt.OK || receipt.CheckedCount != len(DefaultFinalCUBINChecks())*len(req.Entries) {
		err := fmt.Errorf("ptxcubin: loading requires all default checks for every requested entry")
		receipt.OK = false
		receipt.Verdict = OutcomeFail
		receipt.Diagnostics = append(receipt.Diagnostics, err.Error())
		return nil, receipt, err
	}
	mod, err := load(image)
	return mod, receipt, err
}
