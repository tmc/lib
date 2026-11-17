package layout_test

import (
	"fmt"

	isa_ptx "github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func ExampleEmitReplaceGlobalAddress() {
	ptx, err := layout.EmitReplaceGlobalAddress("%rd1", "%rd2", layout.AllocSame)
	if err != nil {
		panic(err)
	}
	fmt.Println(ptx)
	// Output:
	// tensormap.replace.tile.global_address.alloc_same.shared::cta.b1024.b64 [%rd1], %rd2;
}

func ExampleEmitQueryAllocClassLarge() {
	ptx, err := layout.EmitQueryAllocClassLarge("%p1", "%rd1")
	if err != nil {
		panic(err)
	}
	fmt.Println(ptx)
	// Output:
	// tensormap.query.alloc_class_large.global.b1024 %p1, [%rd1];
}

func ExampleEmitWaitGroupAsyncProxy() {
	ptx, err := layout.EmitWaitGroupAsyncProxy(0)
	if err != nil {
		panic(err)
	}
	fmt.Println(ptx)
	// Output:
	// cp.async.bulk.wait_group.sync_restrict::proxy::async 0;
}

func ExampleEmitPrefetchTile2DL2() {
	ptx, err := layout.EmitPrefetchTile2DL2("%rd1", "%r1", "%r2", "%rd2")
	if err != nil {
		panic(err)
	}
	fmt.Println(ptx)
	// Output:
	// cp.async.bulk.prefetch.tensor.2d.L2.global.tile.L2::cache_hint [%rd1, {%r1, %r2}], %rd2;
}

func ExampleAuditTensormapReplaceAllocClass() {
	inst, err := layout.EmitReplaceGlobalAddress("%rd1", "%rd2", layout.AllocLarge)
	if err != nil {
		panic(err)
	}
	src := ".version 9.5\n.target sm_121a\n.address_size 64\n.visible .entry k() {\n\t" + inst + "\n\tret;\n}\n"
	m, err := isa_ptx.ParseString(src)
	if err != nil {
		panic(err)
	}
	fmt.Println(layout.AuditTensormapReplaceAllocClass(m) == nil)
	// Output:
	// true
}
