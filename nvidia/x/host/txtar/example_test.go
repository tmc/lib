package txtar_test

import (
	"encoding/json"
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/txtar"
)

func Example() {
	raw := []byte("# kernel bundle\n-- b.txt --\nbeta\n-- a.txt --\nalpha\n")
	a := txtar.Parse(raw)
	a.Sort()

	fmt.Printf("files: %d (%s, %s)\n", len(a.Files), a.Files[0].Name, a.Files[1].Name)
	fmt.Printf("digest len: %d\n", len(a.Digest()))
	// Output:
	// files: 2 (a.txt, b.txt)
	// digest len: 64
}

func ExampleArchive_BuildManifest() {
	a := txtar.Parse([]byte("-- kernel.cu --\n__global__ void k() {}\n"))
	raw, err := a.BuildManifest()
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	var m txtar.Manifest
	if err := json.Unmarshal(raw, &m); err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("schema=%s file=%s bytes=%d\n", m.Schema, m.Files[0].Path, m.Files[0].Bytes)
	// Output:
	// schema=txtar-manifest/v1 file=kernel.cu bytes=23
}

func ExampleVFS() {
	seed := txtar.Parse([]byte(`-- host/launch.go --
package host
-- kernel/add.cu --
__global__ void add(float* x) {
    x[0] = 1.0f;
}
`))
	vfs, err := txtar.NewVFS(seed, map[string]txtar.Policy{
		"kernel/add.cu":  {Mode: txtar.ModeWritable},
		"host/launch.go": {Mode: txtar.ModeReadOnly},
		"compiled/":      {Mode: txtar.ModeDerived},
	})
	if err != nil {
		fmt.Println("error:", err)
		return
	}

	res, err := vfs.EditLines("kernel/add.cu", 0, []txtar.LineEdit{
		{StartLine: 2, EndLine: 2, ExpectedOld: "    x[0] = 1.0f;", NewText: "    x[0] = 2.0f;"},
	}, txtar.EditOptions{})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	if err := vfs.SetDerived("compiled/add.ptx", []byte(".version 8.5\n")); err != nil {
		fmt.Println("error:", err)
		return
	}

	snap := vfs.Snapshot("# rev 1\n")
	fmt.Printf("rev: %d, snapshot files: %d\n", res.NewRev, len(snap.Files))
	// Output:
	// rev: 1, snapshot files: 4
}

func ExampleUnifiedDiff() {
	fmt.Print(txtar.UnifiedDiff("old", "new", []byte("before\n"), []byte("after\n")))
	// Output:
	// --- old
	// +++ new
	// @@ -1,1 +1,1 @@
	// -before
	// +after
}
