// Package hfcache finds model files in the local Hugging Face hub cache.
//
// It reads the cache that huggingface_hub writes and never touches the
// network.
//
// Usage:
//
//	mf, err := hfcache.Resolve("meta-llama/Llama-3.2-1B-Instruct")
//	if err != nil {
//		log.Fatal(err)
//	}
//	fmt.Println(mf.SnapshotDir, mf.WeightsPaths)
//
// [SnapshotCache] stages snapshots and publishes revisions under an exclusive
// file lock. [PlanEviction] plans removal of cached files shared by snapshots.
package hfcache
