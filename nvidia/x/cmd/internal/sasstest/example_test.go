package sasstest_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cmd/internal/sasstest"
)

func ExampleListing() {
	listing := sasstest.Listing("candidate", "NOP", "EXIT")
	fmt.Println(strings.Count(listing, "\n"))
	// Output: 3
}
