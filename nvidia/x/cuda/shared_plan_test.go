package cuda

import (
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
)

func TestSharedPlanRequiresOwner(t *testing.T) {
	for _, l := range []*Launcher{nil, RawKernel(0), OwnedKernel(nil)} {
		if _, err := l.PrepareSharedPlan(nil, 0); err == nil {
			t.Fatal("unowned plan accepted")
		}
	}
}

func TestSharedPlanOverrideRefused(t *testing.T) {
	l := RawKernel(0).WithAttrs(driver.LaunchAttribute{Id: driver.LaunchAttributeSharedMemoryMode})
	if err := l.sharedPlanMode(); err == nil {
		t.Fatal("override accepted")
	}
}

func TestSharedPlanBytesCannotChange(t *testing.T) {
	p := stubSharedPlan{dynamicBytes: 16}
	l := RawKernel(0)
	l.sharedPlan = p
	l.shmem = 17
	if err := l.checkSharedPlan(); err == nil {
		t.Fatal("changed dynamic bytes accepted")
	}
}

func ExampleLauncher_PrepareSharedPlan() {
	_, err := OwnedKernel(nil).PrepareSharedPlan(nil, 0)
	fmt.Println(err)
	// Output: cudalaunch: shared plan requires an owned kernel
}
