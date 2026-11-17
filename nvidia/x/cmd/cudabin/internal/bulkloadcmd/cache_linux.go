package bulkloadcmd

import (
	"os"
	"syscall"
	"unsafe"
)

// resident reports how many pages of the named file are in the page
// cache, with mincore on a mapping of it. It reads no page and evicts none.
func resident(path string) residency {
	f, err := os.Open(path)
	if err != nil {
		return residency{}
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil || fi.Size() == 0 || int64(int(fi.Size())) != fi.Size() {
		return residency{}
	}
	m, err := syscall.Mmap(int(f.Fd()), 0, int(fi.Size()), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return residency{}
	}
	defer syscall.Munmap(m)
	page := os.Getpagesize()
	vec := make([]byte, (len(m)+page-1)/page)
	if _, _, errno := syscall.Syscall(syscall.SYS_MINCORE, uintptr(unsafe.Pointer(&m[0])), uintptr(len(m)), uintptr(unsafe.Pointer(&vec[0]))); errno != 0 {
		return residency{}
	}
	r := residency{known: true, total: len(vec)}
	for _, v := range vec {
		r.pages += int(v & 1)
	}
	return r
}
