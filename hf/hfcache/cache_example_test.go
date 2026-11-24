package hfcache_test

import (
	"context"
	"fmt"
	"log"
	"os"
	"strings"
	"time"

	"github.com/tmc/lib/hf/hfcache"
)

func ExampleEntryKey() {
	key := hfcache.EntryKey{
		ModelName:    "ngc/org/model:1.0",
		Revision:     "0123456789abcdef",
		MetadataOnly: true,
	}
	wire := key.String()
	parsed := hfcache.ParseEntryKey(wire)
	fmt.Println(wire)
	fmt.Println(parsed.ModelName, parsed.Revision, parsed.MetadataOnly)
	// Output:
	// mx1:0123456789abcdef:m:ngc/org/model:1.0
	// ngc/org/model:1.0 0123456789abcdef true
}

func ExampleSnapshotCache() {
	dir, err := os.MkdirTemp("", "hf-cache-example")
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(dir)

	cache, err := hfcache.OpenSnapshotCache(dir, "org/tiny")
	if err != nil {
		log.Fatal(err)
	}
	stage, err := cache.BeginStage(context.Background())
	if err != nil {
		log.Fatal(err)
	}
	defer func() { _ = stage.Discard() }()

	if _, err := stage.WriteFile("config.json", strings.NewReader("{}")); err != nil {
		log.Fatal(err)
	}
	commit := "0123456789abcdef0123456789abcdef01234567"
	if _, err := stage.Publish(commit, "main", map[string]int64{"config.json": 2}); err != nil {
		log.Fatal(err)
	}
	if err := cache.WriteInventory(commit, map[string]int64{"config.json": 2}); err != nil {
		log.Fatal(err)
	}
	_, ready := cache.ReadyMetadata(commit)
	ref, err := cache.ReadRef("main")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(ready, ref[:8])
	// Output:
	// true 01234567
}

func ExamplePlanEviction() {
	now := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)
	records := []hfcache.CacheRecord{
		{Key: hfcache.EntryKey{ModelName: "org/a", Revision: "aaa"}, SizeBytes: 100, LastUsedAt: now.Add(-10 * time.Hour), Ready: true},
		{Key: hfcache.EntryKey{ModelName: "org/b", Revision: "bbb"}, SizeBytes: 100, LastUsedAt: now.Add(-1 * time.Hour), Ready: true},
	}
	plan := hfcache.PlanEviction(records, now, hfcache.EvictPolicy{UnusedThreshold: 6 * time.Hour})
	for _, c := range plan {
		fmt.Println(c.Key.ModelName, c.Reason, c.DeleteWholeDir)
	}
	// Output:
	// org/a time_threshold true
}
