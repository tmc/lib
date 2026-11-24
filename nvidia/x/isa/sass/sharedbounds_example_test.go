package sass_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func ExampleCheckSharedBounds() {
	// s[threadIdx.x + 1] = v for float s[256], in a block of 256 threads.
	d, err := sass.ParseString(`
	.section	.text.k,"ax",@progbits
k:
.text.k:
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   S2UR UR5, SR_CgaCtaId ;
        /*0020*/                   UMOV UR4, 0x400 ;
        /*0030*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*0040*/                   LEA R2, R0, UR4, 0x2 ;
        /*0050*/                   STS [R2+0x4], R3 ;
        /*0060*/                   EXIT ;
`)
	if err != nil {
		panic(err)
	}
	// .nv.shared.k is 0x800: 1 KB reserved, then the 1 KB array.
	acc, err := sass.CheckSharedBounds(d.Function("k"), sass.SharedLimit{Bytes: 0x800, BlockX: 256})
	if err != nil {
		panic(err)
	}
	for _, a := range acc {
		fmt.Println(a)
	}
	// If the launch may add more shared memory, the same access is
	// undecided: it fits some of the allowed window sizes.
	acc, err = sass.CheckSharedBounds(d.Function("k"), sass.SharedLimit{Bytes: 0x800, MaxBytes: 0x900, BlockX: 256})
	if err != nil {
		panic(err)
	}
	fmt.Println(acc[0].Verdict)
	// Output:
	// 0x50 STS: thread 255 touches 4 bytes at window offset 0x800 or above
	// unknown
}

func ExampleCheckBarriers() {
	// if (threadIdx.x < 64) __syncthreads(); __syncthreads();
	d, err := sass.ParseString(`
	.section	.text.k,"ax",@progbits
k:
.text.k:
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   ISETP.GT.U32.AND P0, PT, R0, 0x3f, PT ;
        /*0020*/              @!P0 BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0030*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0040*/                   EXIT ;
`)
	if err != nil {
		panic(err)
	}
	issues, err := sass.CheckBarriers(d.Function("k"), [3]int{128, 1, 1}, 0)
	if err != nil {
		panic(err)
	}
	for _, is := range issues {
		fmt.Println(is)
	}
	// Output:
	// 0x20 BAR.SYNC.DEFER_BLOCKING: threadIdx.x=0 waits here while threadIdx.x=64 skips it under the guard @!P0 and arrives at the barrier at 0x30
}
