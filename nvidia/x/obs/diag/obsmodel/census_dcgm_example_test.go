package obsmodel_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
	"time"
)

func ExampleNewDCGMReader() {
	// A connection must be supplied; construction never opens one implicitly.
	_, err := obsmodel.NewDCGMReader(0, 0, []obsmodel.Counter{obsmodel.SMActive}, time.Second)
	fmt.Println(err != nil)
	// Output: true
}

func ExampleDCGMReader_Fields() {
	// Field discovery is local. Use a real connected handle before Read.
	r, _ := obsmodel.NewDCGMReader(1, 0, []obsmodel.Counter{obsmodel.SMActive}, time.Second)
	fmt.Println(len(r.Fields()))
	// Output: 1
}

func ExampleDCGMReader_Read() {
	var r obsmodel.DCGMReader
	_, err := r.Read(make([]obsmodel.Reading, 1))
	fmt.Println(err != nil)
	// Output: true
}

func ExampleWatchDCGM() {
	// Supply a connected session and close it even if setup fails.
	_, err := obsmodel.WatchDCGM(nil, "census", 0, []obsmodel.Counter{obsmodel.SMActive}, time.Millisecond, time.Second)
	fmt.Println(err != nil)
	// Output: true
}
