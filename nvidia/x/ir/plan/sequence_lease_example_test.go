package plan_test

import (
	"fmt"
	cudaplan "github.com/tmc/lib/nvidia/x/ir/plan"
	"log"
)

func ExampleSequencePlanScope() {
	scope, err := cudaplan.NewSequencePlanScope("seq-01", 4096)
	if err != nil {
		log.Fatal(err)
	}
	defer func() {
		if closeErr := scope.Close(); closeErr != nil {
			log.Fatal(closeErr)
		}
	}()

	if err := scope.RegisterBuffer("weights", cudaplan.RoleReadOnly, []byte{1, 2, 3, 4}, nil); err != nil {
		log.Fatal(err)
	}
	if err := scope.RegisterBuffer("kv_pos", cudaplan.RoleReadWriteTransactional, []byte{0, 0, 0, 0}, nil); err != nil {
		log.Fatal(err)
	}

	tx, err := scope.BeginStep()
	if err != nil {
		log.Fatal(err)
	}
	scratch, err := tx.AcquireEphemeral("act_q", 256, nil)
	if err != nil {
		log.Fatal(err)
	}
	if err := scope.MutateBuffer("kv_pos", 3, []byte{1}); err != nil {
		log.Fatal(err)
	}
	if err := scratch.Release(); err != nil {
		log.Fatal(err)
	}
	if err := tx.Commit(); err != nil {
		log.Fatal(err)
	}

	kvPos, ok := scope.BufferBytes("kv_pos")
	fmt.Printf("seq=%s steps=%d kv_pos=%v ok=%v released=%v\n",
		scope.SeqID(), scope.CommittedSteps(), kvPos, ok, scratch.Released())
	// Output:
	// seq=seq-01 steps=1 kv_pos=[0 0 0 1] ok=true released=true
}

func ExampleStepTransaction_Rollback() {
	scope, err := cudaplan.NewSequencePlanScope("seq-rollback", 1024)
	if err != nil {
		log.Fatal(err)
	}
	defer func() {
		if closeErr := scope.Close(); closeErr != nil {
			log.Fatal(closeErr)
		}
	}()

	if err := scope.RegisterBuffer("kv_cache", cudaplan.RoleReadWriteTransactional, []byte{10, 20, 30, 40}, nil); err != nil {
		log.Fatal(err)
	}

	tx, err := scope.BeginStep()
	if err != nil {
		log.Fatal(err)
	}
	lease, err := tx.AcquireEphemeral("scratch", 64, nil)
	if err != nil {
		log.Fatal(err)
	}
	if err := scope.MutateBuffer("kv_cache", 0, []byte{99, 99}); err != nil {
		log.Fatal(err)
	}
	if err := tx.Rollback(); err != nil {
		log.Fatal(err)
	}

	kv, ok := scope.BufferBytes("kv_cache")
	fmt.Printf("steps=%d kv=%v ok=%v lease_released=%v\n",
		scope.CommittedSteps(), kv, ok, lease.Released())
	// Output:
	// steps=0 kv=[10 20 30 40] ok=true lease_released=true
}
