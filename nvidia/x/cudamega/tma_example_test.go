package cudamega_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudamega"
)

func ExampleEmitLocalityDomainID() {
	ptx, err := cudamega.EmitLocalityDomainID("%r1")
	if err != nil {
		panic(err)
	}
	fmt.Println(ptx)
	// Output:
	// mov.u32 %r1, %locality_domain_id;
}

func ExampleEmitLocalityDomainSupplementalSM() {
	ptx, err := cudamega.EmitLocalityDomainSupplementalSM("%r2")
	if err != nil {
		panic(err)
	}
	fmt.Println(ptx)
	// Output:
	// mov.u32 %r2, %locality_domain_supplemental_sm;
}

func ExampleEmitAsyncProxyBulkWait() {
	ptx, err := cudamega.EmitAsyncProxyBulkWait(0)
	if err != nil {
		panic(err)
	}
	fmt.Println(ptx)
	// Output:
	// cp.async.bulk.wait_group.sync_restrict::proxy::async 0;
}
