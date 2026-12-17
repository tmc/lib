package parity_test

import (
	"encoding/json"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/nn/parity"
	cudaprofparity "github.com/tmc/lib/nvidia/x/obs/cudaprof/parity"
)

func Example() {
	// Row 0 carries >80% of Frobenius energy (a typical BOS outlier), while
	// row 1 has a concentrated channel perturbation on dim 2.
	ref := []float64{
		100, 100, 100, 100,
		1, 1, 1, 1,
	}
	cand := []float64{
		100, 100, 100, 100,
		1, 1, 1.2, 1,
	}
	rep, err := parity.CompareTensors(ref, cand, 2, 4, parity.DefaultTensorOpts())
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("outlier=%v nonbos_rel=%.2f top_dim=%d svd1=%.2f\n",
		rep.OutlierDominated, rep.NonBOS.MaxRelRMSE, rep.TopDims[0].Dim, rep.Sigma1EnergyFrac)
	// Output:
	// outlier=true nonbos_rel=0.10 top_dim=2 svd1=1.00
}

func ExampleBuildTensorReceipt() {
	ref := []float64{3.0, 1.0, 0.5, -1.0}
	cand := []float64{3.0, 1.0, 0.5, -1.0}
	opts := parity.DefaultTensorOpts()
	opts.Logits = true
	opts.TopK = 2
	rep, err := parity.CompareTensors(ref, cand, 1, 4, opts)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	binSHA := cudaprofparity.SHA256Bytes([]byte("binary"))
	promptSHA := cudaprofparity.SHA256Bytes([]byte("prompt"))
	capSHA := cudaprofparity.SHA256Bytes([]byte("capture"))
	rec, err := parity.BuildTensorReceipt(rep, parity.ReceiptMeta{
		Binary:  binSHA,
		Prompt:  promptSHA,
		Capture: capSHA,
	})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	validated := cudaprofparity.ValidateReceipt(rec, binSHA, promptSHA, capSHA, true)
	fmt.Printf("passed=%v agree=%d/%d\n", validated.Passed, validated.TokenAgree, validated.TokenTotal)
	// Output:
	// passed=true agree=1/1
}

func ExampleTapBisectEntry_MarshalJSON() {
	e := parity.TapBisectEntry{MaxRelRMSE: math.Inf(1), ExceedsTol: true}
	b, err := json.Marshal(e)
	if err != nil {
		fmt.Println(err)
		return
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(b, &fields); err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("%s %s\n", fields["max_rel_rmse"], fields["exceeds_tol"])
	// Output: null true
}

func ExampleTensorReport_MarshalJSON() {
	r, err := parity.CompareTensors([]float64{0}, []float64{1}, 1, 1, parity.TensorOpts{})
	if err != nil {
		fmt.Println(err)
		return
	}
	b, err := json.Marshal(r)
	if err != nil {
		fmt.Println(err)
		return
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(b, &fields); err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("%s %s\n", fields["aggregate_rel_rmse"], fields["passed"])
	// Output: null false
}

func ExampleRowSummary_MarshalJSON() {
	s := parity.RowSummary{MaxRelRMSE: math.Inf(1), MaxRelRMSERow: 7}
	b, err := json.Marshal(s)
	if err != nil {
		fmt.Println(err)
		return
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(b, &fields); err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("%s %s\n", fields["max_rel_rmse"], fields["max_rel_rmse_row"])
	// Output: null 7
}
