package cuptipcsampling

import (
	"errors"
	"fmt"
	"path/filepath"
	"strings"
)

// nvperfHost is the library libcupti opens, by this bare name, the first time
// PC sampling is enabled.
const nvperfHost = "libnvperf_host.so"

// ErrNoStallReasons reports that CUPTI answered the stall-reason inventory
// query with success and no reasons. Sampling cannot be configured from an
// empty inventory. On a GB10 this was the only symptom of libcupti 13.4 or
// 13.5 running against a libnvperf_host.so from another toolkit.
var ErrNoStallReasons = errors.New("cuptipcsampling: CUPTI reported no stall reasons")

// ErrNVPerfMismatch reports that the libnvperf_host.so in the process is not
// the one installed beside the loaded libcupti.
var ErrNVPerfMismatch = errors.New("cuptipcsampling: libnvperf_host.so is not libcupti's own")

// mappedFile returns the first file in a /proc/self/maps table whose base
// name is name or name followed by a version suffix, or "".
func mappedFile(maps, name string) string {
	for line := range strings.SplitSeq(maps, "\n") {
		i := strings.IndexByte(line, '/')
		if i < 0 {
			continue
		}
		path := strings.TrimSuffix(line[i:], " (deleted)")
		if base := filepath.Base(path); base == name || strings.HasPrefix(base, name+".") {
			return path
		}
	}
	return ""
}

// nvperfState describes libnvperf_host.so relative to the mapped libcupti.
type nvperfState struct {
	cupti   string // mapped libcupti, or "" when none is mapped
	sibling string // libnvperf_host.so beside it, whether or not it exists
	mapped  string // mapped libnvperf_host.so, or ""
}

func readNVPerfState(maps string) nvperfState {
	s := nvperfState{cupti: mappedFile(maps, "libcupti.so"), mapped: mappedFile(maps, nvperfHost)}
	if s.cupti != "" {
		s.sibling = filepath.Join(filepath.Dir(s.cupti), nvperfHost)
	}
	return s
}

// check reports a mapped libnvperf_host.so that is not libcupti's sibling,
// where sameFile says whether two paths name one file. It has nothing to say
// when either library is unmapped or libcupti has no sibling.
func (s nvperfState) check(sameFile func(a, b string) (bool, error)) error {
	if s.cupti == "" || s.mapped == "" || s.mapped == s.sibling {
		return nil
	}
	same, err := sameFile(s.mapped, s.sibling)
	if err != nil || same {
		// No sibling to compare with is not a mismatch.
		return nil
	}
	return fmt.Errorf("%w: loaded %s, libcupti is %s", ErrNVPerfMismatch, s.mapped, s.cupti)
}
