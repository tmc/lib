package mega_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func ExamplePublishCandidate() {
	r := registerResources()
	for _, split := range [][2]uint32{{32, 96}, {40, 88}} {
		s, _, _ := mega.GenerateFixture()
		s.Steps[0].Count, s.Steps[1].Count = split[0], split[1]
		c, err := mega.PublishCandidate(&r, s)
		if err != nil {
			fmt.Println(err)
			return
		}
		fmt.Println(c.Status, split, c.Resources.Allocated.Count, c.Resources.PeakLive.Status)
	}
	// Output:
	// protocol feasible [32 96] 64 unavailable
	// protocol feasible [40 88] 64 unavailable
}

func ExampleResources_Validate() {
	r := registerResources()
	fmt.Println(r.Validate()) // Output: <nil>
}
func ExampleCandidate() {
	s, _, _ := mega.GenerateFixture()
	c, _ := mega.PublishCandidate(nil, s)
	fmt.Println(c.Status, c.Resources == nil) // Output: unverified true
}
func ExampleFact() {
	f := mega.Fact{Status: mega.FactUnavailable, Reason: "not recorded"}
	fmt.Println(f.Status, f.Reason) // Output: unavailable not recorded
}
func ExampleFactStatus() {
	fmt.Println(mega.FactUnavailable, mega.FactUnverified, mega.FactAvailable) // Output: unavailable unverified available
}
func ExamplePublicationStatus() {
	fmt.Println(mega.PublicationUnverified, mega.ProtocolFeasible) // Output: unverified protocol feasible
}
