package inspectcmd

import (
	"bytes"
	"encoding/json"
	"fmt"
)

func Example_contract() {
	var stdout, stderr bytes.Buffer
	code := run([]string{"contract", "-require", "all", "../../../testdata/thirdparty/triton_add_vec4.cubin.hex"}, &stdout, &stderr)
	var rep ContractReport
	_ = json.Unmarshal(stdout.Bytes(), &rep)
	kc := rep.Kernels[0]
	fmt.Println("exit:", code, "complete:", rep.Complete, "target:", kc.Target, "param0_align:", kc.Params[0].RequiredAlign)
	// Output:
	// exit: 0 complete: true target: sm_121a param0_align: 16
}
