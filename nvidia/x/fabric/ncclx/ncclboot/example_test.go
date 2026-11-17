package ncclboot_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx/ncclboot"
)

func ExampleConfigFromEnv() {
	env := map[string]string{
		"NCCLBOOT_RANK":       "3",
		"NCCLBOOT_NRANKS":     "8",
		"NCCLBOOT_LOCAL_RANK": "3",
		"NCCLBOOT_ROOT_ADDR":  "10.0.0.1:29517",
	}
	cfg, err := ncclboot.ConfigFromEnv(func(k string) string { return env[k] })
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("rank %d of %d on device %d, root %s\n", cfg.Rank, cfg.NRanks, cfg.LocalRank, cfg.RootAddr)

	_, err = ncclboot.ConfigFromEnv(func(string) string { return "" })
	fmt.Println(err)
	// Output:
	// rank 3 of 8 on device 3, root 10.0.0.1:29517
	// ncclboot: NCCLBOOT_NRANKS not set
}
