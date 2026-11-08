package cupticallback_test

import (
	"errors"
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/cupticallback"
)

func ExampleDispatcher() {
	d := &cupticallback.Dispatcher{
		OnDriverApi: func(cbid uint32, data *cupticallback.ApiData) {
			fmt.Println("driver api:", data.FunctionName)
		},
		OnResource: func(cbid uint32, data *cupticallback.ResourceData) {
			fmt.Println("resource cbid:", cbid)
		},
	}

	d.HandleCallback(&cupticallback.Event{
		Domain: cupti.CbDomainDriverApi,
		Api: &cupticallback.ApiData{
			FunctionName: "cuMemAlloc_v2",
		},
	})
	d.HandleCallback(&cupticallback.Event{
		Domain: cupti.CbDomainResource,
		ID:     1,
		Res: &cupticallback.ResourceData{
			ResourceHandle: 42,
		},
	})

	// Output:
	// driver api: cuMemAlloc_v2
	// resource cbid: 1
}

func ExampleConflictError() {
	// Subscribe returns an error like this when another tool, here Nsight
	// Systems, holds CUPTI and will not share it.
	var err error = &cupticallback.ConflictError{
		Existing: "CUPTI for nsys",
		Err:      cupti.ErrMultipleSubscribersNotSupported,
	}

	var ce *cupticallback.ConflictError
	if errors.As(err, &ce) {
		fmt.Println("held by:", ce.Existing)
	}
	fmt.Println(errors.Is(err, cupti.ErrMultipleSubscribersNotSupported))

	// Output:
	// held by: CUPTI for nsys
	// true
}

// ExampleMux shares one CUPTI subscription between two readers. It needs a
// CUDA device and libcupti, so it is compiled but not run.
func ExampleMux() {
	m := cupticallback.NewMux(cupticallback.Options{AllowMultiple: true, Name: "example"})
	if err := m.EnableCallback(cupti.CbDomainDriverApi, uint32(cupti.DriverCBIDCuLaunchKernel)); err != nil {
		log.Fatal(err)
	}
	a, err := m.Subscribe(1024)
	if err != nil {
		log.Fatal(err)
	}
	b, err := m.Subscribe(1024)
	if err != nil {
		log.Fatal(err)
	}
	done := make(chan bool)
	go func() {
		for e := range a.Events() {
			fmt.Println("a:", e.Name)
		}
		done <- true
	}()

	// ... launch kernels ...

	b.Close() // a keeps receiving
	a.Close() // the last reader unsubscribes from CUPTI
	<-done
	fmt.Println("dropped:", a.Dropped())
}
