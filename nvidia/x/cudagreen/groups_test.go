package cudagreen

import (
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
)

// An icacheDevice is one device's record in testdata/icache.json: the
// disjoint groups of SMs that share an instruction cache, as measured.
// The file has the shape of kernelbudget's testdata/icache.json, which
// holds the same GB10 record until the device's topology probe emits it;
// this test reads only the fields cudagreen uses.
type icacheDevice struct {
	Device string  `json:"device"`
	Source string  `json:"source"`
	SMs    int     `json:"sms"`
	Groups [][]int `json:"groups"`
}

func readICache(t *testing.T) []icacheDevice {
	t.Helper()
	data, err := os.ReadFile("testdata/icache.json")
	if err != nil {
		t.Fatal(err)
	}
	var devs []icacheDevice
	if err := json.Unmarshal(data, &devs); err != nil {
		t.Fatal(err)
	}
	if len(devs) == 0 {
		t.Fatal("testdata/icache.json lists no device")
	}
	return devs
}

func TestCheckGroupSets(t *testing.T) {
	tests := []struct {
		name string
		sets [][]int
		n    int
		want string // substring of the error; empty means nil
	}{
		{"disjoint", [][]int{{0, 4}, {1, 5}}, 8, ""},
		{"empty set", [][]int{{0}, {}}, 8, "set 1 is empty"},
		{"negative", [][]int{{-1}}, 8, "group -1 of 8"},
		{"beyond split", [][]int{{8}}, 8, "group 8 of 8"},
		{"two sets", [][]int{{0, 4}, {4}}, 8, "group 4 is in sets 0 and 1"},
		{"twice in one", [][]int{{2, 2}}, 8, "group 2 is in sets 0 and 0"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := CheckGroupSets(tt.sets, tt.n)
			if tt.want == "" && err != nil || tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)) {
				t.Errorf("CheckGroupSets(%v, %d) = %v, want %q", tt.sets, tt.n, err, tt.want)
			}
		})
	}
}

func TestClassGroups(t *testing.T) {
	classes := [][]int{{0, 1, 4, 5}, {2, 3, 6, 7}}
	tests := []struct {
		name     string
		groupSMs [][]int
		want     [][]int
		err      string
	}{
		{"pairs", [][]int{{0, 1}, {2, 3}, {4, 5}, {6, 7}}, [][]int{{0, 2}, {1, 3}}, ""},
		{"straddles", [][]int{{0, 1}, {2, 3}, {4, 6}, {5, 7}}, nil, "group 2 holds SMs [4 6] of classes 0 and 1"},
		{"outside", [][]int{{0, 1}, {2, 3}, {8, 9}}, nil, "SM 8 is in no class"},
		{"no SMs", [][]int{{0, 1}, {}}, nil, "group 1 has no SMs"},
		{"class without group", [][]int{{0, 1}, {4, 5}}, nil, "no group lies in class 1"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ClassGroups(tt.groupSMs, classes)
			if tt.err != "" {
				if err == nil || !strings.Contains(err.Error(), tt.err) {
					t.Fatalf("ClassGroups = %v, %v, want error %q", got, err, tt.err)
				}
				return
			}
			if err != nil || !slices.EqualFunc(got, tt.want, slices.Equal) {
				t.Fatalf("ClassGroups = %v, %v, want %v", got, err, tt.want)
			}
		})
	}
	if _, err := ClassGroups(nil, [][]int{{0}, {0}}); err == nil || !strings.Contains(err.Error(), "SM 0 is in classes 0 and 1") {
		t.Errorf("ClassGroups with overlapping classes = %v, want an error", err)
	}
}

// TestClassGroupsGB10 applies the GB10 record to the group layout measured
// on it with IgnoreCoscheduling and a granule of 2 (group i holds SMs 2i
// and 2i+1): each class is the six groups i with i%4 equal to the class.
func TestClassGroupsGB10(t *testing.T) {
	var gb10 *icacheDevice
	for _, d := range readICache(t) {
		if d.Device == "NVIDIA GB10" {
			gb10 = &d
		}
	}
	if gb10 == nil {
		t.Fatal("testdata/icache.json has no NVIDIA GB10 record")
	}
	var groupSMs [][]int
	for i := range gb10.SMs / 2 {
		groupSMs = append(groupSMs, []int{2 * i, 2*i + 1})
	}
	sets, err := ClassGroups(groupSMs, gb10.Groups)
	if err != nil {
		t.Fatal(err)
	}
	for c, set := range sets {
		var want []int
		for i := c; i < gb10.SMs/2; i += 4 {
			want = append(want, i)
		}
		if !slices.Equal(set, want) {
			t.Errorf("class %d: groups %v, want %v", c, set, want)
		}
	}
	if err := CheckGroupSets(sets, len(groupSMs)); err != nil {
		t.Error(err)
	}
}

func ExampleClassGroups() {
	// The SMs of each split group, as GroupSMs reports them, and the
	// measured classes of SMs that share an instruction cache.
	groupSMs := [][]int{{0, 1}, {2, 3}, {4, 5}, {6, 7}}
	classes := [][]int{{0, 1, 4, 5}, {2, 3, 6, 7}}
	sets, err := ClassGroups(groupSMs, classes)
	if err != nil {
		panic(err)
	}
	fmt.Println(sets)
	// Output: [[0 2] [1 3]]
}

func ExampleCheckGroupSets() {
	fmt.Println(CheckGroupSets([][]int{{0, 2}, {1, 3}}, 4))
	fmt.Println(CheckGroupSets([][]int{{0, 2}, {2}}, 4))
	// Output:
	// <nil>
	// cudagreen: group 2 is in sets 0 and 1
}
