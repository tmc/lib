package weightxfer_test

import (
	"context"
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/cuda/vmmarena"
	"github.com/tmc/lib/nvidia/x/cuda/weightipc"
	"github.com/tmc/lib/nvidia/x/fabric/weightxfer"
)

type exampleHandle struct{}

func (exampleHandle) Poll() (bool, error) { return true, nil }
func (exampleHandle) Release() error      { return nil }

type exampleReg struct{}

func (exampleReg) Unregister() error { return nil }

type exampleEngine struct{}

func (exampleEngine) Register([]vmmarena.Range, weightipc.MemType, int) (weightxfer.Registration, error) {
	return exampleReg{}, nil
}

func (exampleEngine) PostRead(context.Context, string, []weightipc.TransferRange) (weightxfer.ReadHandle, error) {
	return exampleHandle{}, nil
}

func (exampleEngine) SyncDevice(int) error { return nil }

func Example() {
	runner, err := weightxfer.NewRunner(exampleEngine{}, 0)
	if err != nil {
		log.Fatal(err)
	}
	defer runner.Close()

	posted, err := runner.Post(context.Background(), "donor-0", []weightipc.TransferRange{
		{Name: "w0", RemoteAddr: 0x1000, LocalAddr: 0x2000, NBytes: 4096},
	})
	if err != nil {
		log.Fatal(err)
	}
	nbytes, nranges, _, err := runner.Await(context.Background(), []*weightxfer.PostedRead{posted})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("bytes=%d ranges=%d healthy=%v\n", nbytes, nranges, runner.Healthy())
	// Output:
	// bytes=4096 ranges=1 healthy=true
}

func ExampleRunner_Transfer() {
	runner, err := weightxfer.NewRunner(exampleEngine{}, 0)
	if err != nil {
		log.Fatal(err)
	}
	defer runner.Close()

	plan := &weightipc.TransferPlan{
		MatchedTensors: 2,
		TotalBytes:     8192,
		Groups: map[[2]weightipc.MemType][]weightipc.TransferRange{
			{weightipc.MemTypeVRAM, weightipc.MemTypeVRAM}: {
				{Name: "layer0.w", RemoteAddr: 0x1000, LocalAddr: 0x4000, NBytes: 4096, RemoteMemType: weightipc.MemTypeVRAM, LocalMemType: weightipc.MemTypeVRAM},
				{Name: "layer1.w", RemoteAddr: 0x2000, LocalAddr: 0x5000, NBytes: 4096, RemoteMemType: weightipc.MemTypeVRAM, LocalMemType: weightipc.MemTypeVRAM},
			},
		},
	}

	res, err := runner.Transfer(context.Background(), "donor-0", plan, weightxfer.TransferOptions{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("bytes=%d ranges=%d batches=%d\n", res.TotalBytes, res.NumRanges, res.NumBatches)
	// Output:
	// bytes=8192 ranges=2 batches=1
}
