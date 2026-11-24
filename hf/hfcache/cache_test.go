package hfcache_test

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/hf/hfcache"
)

const (
	testCommitA = "0123456789abcdef0123456789abcdef01234567"
	testCommitB = "fedcba9876543210fedcba9876543210fedcba98"
)

type failingReader struct {
	prefix []byte
	sent   bool
	err    error
}

func (f *failingReader) Read(p []byte) (int, error) {
	if !f.sent && len(f.prefix) > 0 {
		f.sent = true
		n := copy(p, f.prefix)
		return n, nil
	}
	return 0, f.err
}

func TestEntryKeyRoundTrip(t *testing.T) {
	cases := []struct {
		name     string
		key      hfcache.EntryKey
		wantWire string
	}{
		{
			name:     "bare unpinned full weight",
			key:      hfcache.EntryKey{ModelName: "google-t5/t5-small"},
			wantWire: "google-t5/t5-small",
		},
		{
			name:     "pinned full weight",
			key:      hfcache.EntryKey{ModelName: "org/model", Revision: "abc123"},
			wantWire: "mx1:abc123:-:org/model",
		},
		{
			name:     "unpinned metadata only",
			key:      hfcache.EntryKey{ModelName: "org/model", MetadataOnly: true},
			wantWire: "mx1::m:org/model",
		},
		{
			name:     "pinned metadata only",
			key:      hfcache.EntryKey{ModelName: "org/model", Revision: "abc123", MetadataOnly: true},
			wantWire: "mx1:abc123:m:org/model",
		},
		{
			name:     "gcs path unpinned",
			key:      hfcache.EntryKey{ModelName: "gs://bucket/org/model/rev-1"},
			wantWire: "gs://bucket/org/model/rev-1",
		},
		{
			name:     "mimic mx1 prefix unpinned",
			key:      hfcache.EntryKey{ModelName: "mx1:abc123:m:org/model"},
			wantWire: "mx1::-:mx1:abc123:m:org/model",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gotWire := tc.key.String()
			if gotWire != tc.wantWire {
				t.Errorf("String() = %q, want %q", gotWire, tc.wantWire)
			}
			got := hfcache.ParseEntryKey(gotWire)
			if got != tc.key {
				t.Errorf("ParseEntryKey(%q) = %+v, want %+v", gotWire, got, tc.key)
			}
			if !got.BelongsTo(tc.key.ModelName) {
				t.Errorf("BelongsTo(%q) = false, want true", tc.key.ModelName)
			}
			if got.BelongsTo(tc.key.ModelName + "-other") {
				t.Errorf("BelongsTo(%q) = true, want false", tc.key.ModelName+"-other")
			}
		})
	}
}

func TestEntryKeyAdversarial(t *testing.T) {
	adversarialNames := []string{
		"gs://bucket/models/foo:m:bar",
		"gs://bucket/models/foo#metadata",
		"gs://bucket/models/foo@rev:abc123",
		"ngc/org/model:1.0",
		"mx1:abc123:m:gs://bucket/models/foo",
		"mx1:",
		":::",
	}

	for _, name := range adversarialNames {
		for _, rev := range []string{"", "abc123"} {
			for _, meta := range []bool{false, true} {
				want := hfcache.EntryKey{ModelName: name, Revision: rev, MetadataOnly: meta}
				encoded := want.String()
				got := hfcache.ParseEntryKey(encoded)
				if got != want {
					t.Errorf("entry key round-trip mismatch for %+v (wire %q): got %+v", want, encoded, got)
				}
			}
		}
	}

	// A literal model name that mimics a structured key must not collide with
	// the real structured key.
	mimic := hfcache.EntryKey{ModelName: "mx1:abc123:m:org/model"}
	real := hfcache.EntryKey{ModelName: "org/model", Revision: "abc123", MetadataOnly: true}
	if mimic.String() == real.String() {
		t.Errorf("mimic key %q collided with real key %q", mimic.String(), real.String())
	}

	// Malformed mx1: string with fewer than 3 fields falls back to bare name.
	malformed := "mx1:onlytwo"
	got := hfcache.ParseEntryKey(malformed)
	if got.ModelName != malformed || got.Revision != "" || got.MetadataOnly {
		t.Errorf("ParseEntryKey(%q) = %+v, want bare fallback", malformed, got)
	}
}

func TestWeightClassification(t *testing.T) {
	paths := []string{
		"config.json",
		"model-00001-of-00002.safetensors",
		"tokenizer.json",
		"pytorch_model.bin",
		"tf_model.h5",
		"flax_model.msgpack",
		"model.ckpt.index",
		"weights.iop",
		"weights.gas",
		"model.safetensors.index.json",
		"subdir/tokenizer_config.json",
	}
	wantMeta := []string{
		"config.json",
		"tokenizer.json",
		"model.safetensors.index.json",
		"subdir/tokenizer_config.json",
	}
	wantWeights := []string{
		"model-00001-of-00002.safetensors",
		"pytorch_model.bin",
		"tf_model.h5",
		"flax_model.msgpack",
		"model.ckpt.index",
		"weights.iop",
		"weights.gas",
	}
	gotMeta, gotWeights := hfcache.SplitByWeight(paths)
	if !reflect.DeepEqual(gotMeta, wantMeta) {
		t.Errorf("metadata = %v, want %v", gotMeta, wantMeta)
	}
	if !reflect.DeepEqual(gotWeights, wantWeights) {
		t.Errorf("weights = %v, want %v", gotWeights, wantWeights)
	}
}

func TestRepoIDFromPath(t *testing.T) {
	cases := []struct {
		path   string
		wantID string
		wantOK bool
	}{
		{"/hub/models--meta-llama--Llama-3.2-1B/snapshots/" + testCommitA, "meta-llama/Llama-3.2-1B", true},
		{"/hub/models--google-t5--t5-small/refs/main", "google-t5/t5-small", true},
		{"/hub/models--single/snapshots/" + testCommitA, "single", true},
		{"/hub/not-a-model/snapshots/" + testCommitA, "", false},
		{"/hub/models--/snapshots/" + testCommitA, "", false},
		{"", "", false},
	}
	for _, tc := range cases {
		gotID, gotOK := hfcache.RepoIDFromPath(tc.path)
		if gotOK != tc.wantOK || gotID != tc.wantID {
			t.Errorf("RepoIDFromPath(%q) = (%q, %v), want (%q, %v)", tc.path, gotID, gotOK, tc.wantID, tc.wantOK)
		}
	}
}

func TestSnapshotLocation(t *testing.T) {
	p := filepath.Join("/var/cache/hub", "models--org--model", "snapshots", testCommitA)
	root, commit, ok := hfcache.SnapshotLocation("org/model", p)
	if !ok || root != "/var/cache/hub" || commit != testCommitA {
		t.Fatalf("SnapshotLocation = (%q, %q, %v), want (/var/cache/hub, %q, true)", root, commit, ok, testCommitA)
	}

	// Wrong repo ID.
	if _, _, ok := hfcache.SnapshotLocation("org/other", p); ok {
		t.Error("SnapshotLocation accepted mismatched repoID")
	}
	// Non-40-hex commit.
	short := filepath.Join("/var/cache/hub", "models--org--model", "snapshots", "abc123")
	if _, _, ok := hfcache.SnapshotLocation("org/model", short); ok {
		t.Error("SnapshotLocation accepted non-40-hex commit")
	}
	// Wrong parent dir.
	badParent := filepath.Join("/var/cache/hub", "models--org--model", "refs", testCommitA)
	if _, _, ok := hfcache.SnapshotLocation("org/model", badParent); ok {
		t.Error("SnapshotLocation accepted non-snapshots parent")
	}
}

func TestResolveRevisionIn(t *testing.T) {
	cache := writeCache(t, map[string]string{
		"refs/main": testCommitA + "\n",
		"refs/pr/1": testCommitB + "\n",
		"snapshots/" + testCommitA + "/config.json":       "{}",
		"snapshots/" + testCommitA + "/model.safetensors": "a",
		"snapshots/" + testCommitB + "/config.json":       "{}",
		"snapshots/" + testCommitB + "/model.safetensors": "b",
	})

	// Empty revision delegates to ResolveIn (refs/main).
	mf, err := hfcache.ResolveRevisionIn(cache, repoID, "")
	if err != nil {
		t.Fatalf("ResolveRevisionIn empty: %v", err)
	}
	if filepath.Base(mf.SnapshotDir) != testCommitA {
		t.Errorf("empty revision resolved %s, want %s", filepath.Base(mf.SnapshotDir), testCommitA)
	}

	// Nested ref refs/pr/1.
	mf, err = hfcache.ResolveRevisionIn(cache, repoID, "pr/1")
	if err != nil {
		t.Fatalf("ResolveRevisionIn pr/1: %v", err)
	}
	if filepath.Base(mf.SnapshotDir) != testCommitB {
		t.Errorf("pr/1 resolved %s, want %s", filepath.Base(mf.SnapshotDir), testCommitB)
	}

	// Direct commit hash without matching ref name.
	mf, err = hfcache.ResolveRevisionIn(cache, repoID, testCommitB)
	if err != nil {
		t.Fatalf("ResolveRevisionIn commit: %v", err)
	}
	if filepath.Base(mf.SnapshotDir) != testCommitB {
		t.Errorf("commit resolved %s, want %s", filepath.Base(mf.SnapshotDir), testCommitB)
	}

	// Traversal revision rejected.
	if _, err := hfcache.ResolveRevisionIn(cache, repoID, "../escape"); !errors.Is(err, hfcache.ErrUnsafePath) {
		t.Errorf("traversal revision err = %v, want ErrUnsafePath", err)
	}
}

func TestSnapshotCacheOpenRejectsInvalidRepo(t *testing.T) {
	dir := t.TempDir()
	if _, err := hfcache.OpenSnapshotCache("", "org/model"); err == nil {
		t.Error("OpenSnapshotCache accepted empty cacheDir")
	}
	for _, bad := range []string{"", "../escape", "/abs/path", "org/../model", "org\\model"} {
		if _, err := hfcache.OpenSnapshotCache(dir, bad); err == nil {
			t.Errorf("OpenSnapshotCache accepted invalid repoID %q", bad)
		}
	}
}

func TestSnapshotCacheLock(t *testing.T) {
	cache, err := hfcache.OpenSnapshotCache(t.TempDir(), "org/lock-test")
	if err != nil {
		t.Fatal(err)
	}

	unlock1, err := cache.Lock(context.Background())
	if err != nil {
		t.Fatalf("first Lock: %v", err)
	}

	// Second lock with short timeout must fail with DeadlineExceeded while held.
	ctx, cancel := context.WithTimeout(context.Background(), 40*time.Millisecond)
	defer cancel()
	if unlock2, err := cache.Lock(ctx); err == nil {
		_ = unlock2()
		t.Fatal("second Lock succeeded while first lock was held")
	} else if !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("second Lock err = %v, want DeadlineExceeded", err)
	}

	// Concurrent contender acquires lock as soon as unlock1 runs.
	var acquired atomic.Bool
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		u, lerr := cache.Lock(context.Background())
		if lerr != nil {
			t.Errorf("contender Lock: %v", lerr)
			return
		}
		acquired.Store(true)
		if uerr := u(); uerr != nil {
			t.Errorf("contender unlock: %v", uerr)
		}
	}()

	time.Sleep(15 * time.Millisecond)
	if acquired.Load() {
		t.Fatal("contender acquired lock before release")
	}
	if err := unlock1(); err != nil {
		t.Fatalf("unlock1: %v", err)
	}
	wg.Wait()
	if !acquired.Load() {
		t.Fatal("contender did not acquire lock after release")
	}
}

func TestSnapshotCacheStagePublishAndMerge(t *testing.T) {
	root := t.TempDir()
	cache, err := hfcache.OpenSnapshotCache(root, "org/merge-model")
	if err != nil {
		t.Fatal(err)
	}

	// Stage 1: publish initial snapshot with a weight file.
	stage1, err := cache.BeginStage(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = stage1.Discard() }()

	weightData := []byte("WEIGHT_BYTES_V1")
	n, err := stage1.WriteFile("model.safetensors", bytes.NewReader(weightData))
	if err != nil || n != int64(len(weightData)) {
		t.Fatalf("WriteFile weight = (%d, %v)", n, err)
	}
	snapDir, err := stage1.Publish(testCommitA, "", map[string]int64{
		"model.safetensors": int64(len(weightData)),
	})
	if err != nil {
		t.Fatalf("Publish stage1: %v", err)
	}
	if gotRef, err := cache.ReadRef("main"); err != nil || gotRef != testCommitA {
		t.Fatalf("ReadRef(main) = (%q, %v), want %q", gotRef, err, testCommitA)
	}

	// Stage 2: publish metadata into the SAME commit dir. Must merge without
	// deleting the pre-existing model.safetensors weight file.
	stage2, err := cache.BeginStage(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = stage2.Discard() }()

	cfgData := []byte(`{"arch":"llama"}`)
	if _, err := stage2.WriteFile("config.json", bytes.NewReader(cfgData)); err != nil {
		t.Fatalf("WriteFile config: %v", err)
	}
	if _, err := stage2.WriteFile("sub/tokenizer.json", strings.NewReader("{}")); err != nil {
		t.Fatalf("WriteFile nested tokenizer: %v", err)
	}
	snapDir2, err := stage2.Publish(testCommitA, testCommitA, map[string]int64{
		"config.json":        int64(len(cfgData)),
		"sub/tokenizer.json": 2,
	})
	if err != nil {
		t.Fatalf("Publish stage2: %v", err)
	}
	if snapDir2 != snapDir {
		t.Fatalf("snapDir2 = %q, want %q", snapDir2, snapDir)
	}

	// Pre-existing weights MUST still be present after metadata stage merge.
	gotWeights, err := os.ReadFile(filepath.Join(snapDir, "model.safetensors"))
	if err != nil {
		t.Fatalf("pre-existing weight file deleted by Stage.Publish merge: %v", err)
	}
	if !bytes.Equal(gotWeights, weightData) {
		t.Errorf("weight bytes = %q, want %q", gotWeights, weightData)
	}
	if !cache.HasFiles(testCommitA, map[string]int64{
		"model.safetensors":  int64(len(weightData)),
		"config.json":        int64(len(cfgData)),
		"sub/tokenizer.json": 2,
	}) {
		t.Error("HasFiles returned false after merge")
	}
}

func TestSnapshotCachePatchCommitAndRollback(t *testing.T) {
	cache, err := hfcache.OpenSnapshotCache(t.TempDir(), "org/patch-model")
	if err != nil {
		t.Fatal(err)
	}

	// Seed snapshot with an existing shard.
	stage, err := cache.BeginStage(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	origShard := []byte("ORIGINAL_SHARD_00001")
	if _, err := stage.WriteFile("model-00001.safetensors", bytes.NewReader(origShard)); err != nil {
		t.Fatal(err)
	}
	snapDir, err := stage.Publish(testCommitA, "main", map[string]int64{
		"model-00001.safetensors": int64(len(origShard)),
	})
	if err != nil {
		t.Fatal(err)
	}

	// Patch 1: overwrite shard 1, add shard 2, fail mid-write on shard 3, then Rollback.
	patch1, err := cache.BeginPatch(context.Background(), testCommitA)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := patch1.WriteFile("model-00001.safetensors", strings.NewReader("OVERWRITTEN_V2")); err != nil {
		t.Fatal(err)
	}
	if _, err := patch1.WriteFile("model-00002.safetensors", strings.NewReader("NEW_SHARD_2")); err != nil {
		t.Fatal(err)
	}
	_, werr := patch1.WriteFile("model-00003.safetensors", &failingReader{
		prefix: []byte("PARTIAL"),
		err:    io.ErrUnexpectedEOF,
	})
	if !errors.Is(werr, io.ErrUnexpectedEOF) {
		t.Fatalf("failing WriteFile err = %v, want ErrUnexpectedEOF", werr)
	}
	if err := patch1.Rollback(); err != nil {
		t.Fatalf("Rollback: %v", err)
	}

	// Verify shard 1 was restored byte-for-byte and shard 2/3 do not exist.
	gotShard1, err := os.ReadFile(filepath.Join(snapDir, "model-00001.safetensors"))
	if err != nil {
		t.Fatalf("rollback failed to restore overwritten shard 1: %v", err)
	}
	if !bytes.Equal(gotShard1, origShard) {
		t.Errorf("rollback shard 1 bytes = %q, want %q", gotShard1, origShard)
	}
	for _, absent := range []string{"model-00002.safetensors", "model-00003.safetensors"} {
		if _, err := os.Stat(filepath.Join(snapDir, absent)); !os.IsNotExist(err) {
			t.Errorf("rollback left %s behind (err=%v)", absent, err)
		}
	}

	// Patch 2: overwrite shard 1, add shard 2, Commit.
	patch2, err := cache.BeginPatch(context.Background(), testCommitA)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = patch2.Rollback() }()
	newShard1 := []byte("COMMITTED_SHARD_1")
	if _, err := patch2.WriteFile("model-00001.safetensors", bytes.NewReader(newShard1)); err != nil {
		t.Fatal(err)
	}
	if _, err := patch2.WriteFile("model-00002.safetensors", strings.NewReader("COMMITTED_SHARD_2")); err != nil {
		t.Fatal(err)
	}
	if err := patch2.Commit(); err != nil {
		t.Fatalf("Commit: %v", err)
	}
	// Deferred Rollback after Commit must be a no-op.
	if err := patch2.Rollback(); err != nil {
		t.Fatalf("Rollback after Commit: %v", err)
	}
	gotCommitted, err := os.ReadFile(filepath.Join(snapDir, "model-00001.safetensors"))
	if err != nil || !bytes.Equal(gotCommitted, newShard1) {
		t.Fatalf("post-commit shard 1 = (%q, %v), want %q", gotCommitted, err, newShard1)
	}
}

func TestSnapshotCachePathAndSymlinkGuards(t *testing.T) {
	outside := t.TempDir()
	cacheDir := t.TempDir()
	cache, err := hfcache.OpenSnapshotCache(cacheDir, "org/guard-model")
	if err != nil {
		t.Fatal(err)
	}

	stage, err := cache.BeginStage(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = stage.Discard() }()

	// Negative control: path traversal and unsafe relative paths must be rejected.
	badPaths := []string{
		"../escape.bin",
		"sub/../../escape.bin",
		"/etc/passwd",
		"a\\b.bin",
		"a//b.bin",
		"./config.json",
		"",
		"bad\x00name",
	}
	for _, p := range badPaths {
		if _, err := stage.WriteFile(p, strings.NewReader("x")); !errors.Is(err, hfcache.ErrUnsafePath) {
			t.Errorf("Stage.WriteFile(%q) error = %v, want ErrUnsafePath", p, err)
		}
	}

	// Publish a valid file so we can test symlink escape inside Patch.
	if _, err := stage.WriteFile("config.json", strings.NewReader("{}")); err != nil {
		t.Fatal(err)
	}
	snapDir, err := stage.Publish(testCommitA, "main", map[string]int64{"config.json": 2})
	if err != nil {
		t.Fatal(err)
	}

	// Plant a symlink inside snapshot pointing outside cacheDir.
	escapeLink := filepath.Join(snapDir, "escape")
	if err := os.Symlink(outside, escapeLink); err != nil {
		t.Fatalf("symlink: %v", err)
	}

	patch, err := cache.BeginPatch(context.Background(), testCommitA)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = patch.Rollback() }()

	if _, err := patch.WriteFile("escape/pwn.txt", strings.NewReader("bad")); !errors.Is(err, hfcache.ErrUnsafePath) {
		t.Errorf("Patch.WriteFile through symlink error = %v, want ErrUnsafePath", err)
	}
	if _, err := os.Stat(filepath.Join(outside, "pwn.txt")); !os.IsNotExist(err) {
		t.Errorf("symlink escape created file outside cache root")
	}
}

func TestSnapshotCacheRefsAndCollision(t *testing.T) {
	cache, err := hfcache.OpenSnapshotCache(t.TempDir(), "org/refs-model")
	if err != nil {
		t.Fatal(err)
	}

	if err := cache.WriteRef("foo", testCommitA); err != nil {
		t.Fatalf("WriteRef(foo): %v", err)
	}
	// Idempotent rewrite.
	if err := cache.WriteRef("foo", testCommitA); err != nil {
		t.Fatalf("WriteRef(foo) idempotent: %v", err)
	}
	if got, err := cache.ReadRef("foo"); err != nil || got != testCommitA {
		t.Fatalf("ReadRef(foo) = (%q, %v), want %q", got, err, testCommitA)
	}

	// File-vs-dir collision: "foo" exists as file, so "foo/bar" must fail with ErrRefCollision.
	if err := cache.WriteRef("foo/bar", testCommitB); !errors.Is(err, hfcache.ErrRefCollision) {
		t.Errorf("WriteRef(foo/bar) err = %v, want ErrRefCollision", err)
	}

	// Dir-vs-file collision: "pr/1" creates dir "pr", so "pr" must fail with ErrRefCollision.
	if err := cache.WriteRef("pr/1", testCommitB); err != nil {
		t.Fatalf("WriteRef(pr/1): %v", err)
	}
	if err := cache.WriteRef("pr", testCommitA); !errors.Is(err, hfcache.ErrRefCollision) {
		t.Errorf("WriteRef(pr) err = %v, want ErrRefCollision", err)
	}
}

func TestSnapshotCacheMetadataInventory(t *testing.T) {
	cache, err := hfcache.OpenSnapshotCache(t.TempDir(), "org/meta-model")
	if err != nil {
		t.Fatal(err)
	}

	stage, err := cache.BeginStage(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := stage.WriteFile("config.json", strings.NewReader(`{"ok":true}`)); err != nil {
		t.Fatal(err)
	}
	if _, err := stage.WriteFile("model.safetensors", strings.NewReader("W")); err != nil {
		t.Fatal(err)
	}
	snapDir, err := stage.Publish(testCommitA, "main", map[string]int64{
		"config.json":       11,
		"model.safetensors": 1,
	})
	if err != nil {
		t.Fatal(err)
	}

	// Reject inventory containing weight files.
	if err := cache.WriteInventory(testCommitA, map[string]int64{
		"config.json":       11,
		"model.safetensors": 1,
	}); err == nil {
		t.Error("WriteInventory accepted weight file in metadata inventory")
	}

	// Valid non-weight inventory succeeds and ReadyMetadata returns true.
	if err := cache.WriteInventory(testCommitA, map[string]int64{"config.json": 11}); err != nil {
		t.Fatalf("WriteInventory: %v", err)
	}
	gotDir, ok := cache.ReadyMetadata(testCommitA)
	if !ok || gotDir != snapDir {
		t.Fatalf("ReadyMetadata = (%q, %v), want (%q, true)", gotDir, ok, snapDir)
	}

	// Mutating config.json size invalidates ReadyMetadata.
	if err := os.WriteFile(filepath.Join(snapDir, "config.json"), []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, ok := cache.ReadyMetadata(testCommitA); ok {
		t.Error("ReadyMetadata returned true after config.json size changed")
	}
}

func TestSnapshotCacheDeleteRevisionPreservesSharedBlobs(t *testing.T) {
	cache, err := hfcache.OpenSnapshotCache(t.TempDir(), "org/blob-model")
	if err != nil {
		t.Fatal(err)
	}

	repo := cache.RepoRoot()
	blobsDir := filepath.Join(repo, "blobs")
	snapA := filepath.Join(repo, "snapshots", testCommitA)
	snapB := filepath.Join(repo, "snapshots", testCommitB)
	for _, d := range []string{blobsDir, snapA, snapB} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}

	sharedBlob := filepath.Join(blobsDir, "blob-shared")
	onlyABlob := filepath.Join(blobsDir, "blob-only-a")
	onlyBBlob := filepath.Join(blobsDir, "blob-only-b")
	for _, b := range []string{sharedBlob, onlyABlob, onlyBBlob} {
		if err := os.WriteFile(b, []byte("data"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	// Snapshot A references shared + onlyA; Snapshot B references shared + onlyB.
	links := [][2]string{
		{sharedBlob, filepath.Join(snapA, "config.json")},
		{onlyABlob, filepath.Join(snapA, "model.safetensors")},
		{sharedBlob, filepath.Join(snapB, "config.json")},
		{onlyBBlob, filepath.Join(snapB, "model.safetensors")},
	}
	for _, l := range links {
		if err := os.Symlink(l[0], l[1]); err != nil {
			t.Fatal(err)
		}
	}
	if err := cache.WriteRef("main", testCommitA); err != nil {
		t.Fatal(err)
	}
	if err := cache.WriteRef("v2", testCommitB); err != nil {
		t.Fatal(err)
	}

	reclaimed, err := cache.DeleteRevision(context.Background(), "main")
	if err != nil {
		t.Fatalf("DeleteRevision(main): %v", err)
	}
	if reclaimed != 1 {
		t.Errorf("reclaimed blobs = %d, want 1", reclaimed)
	}
	if _, err := os.Stat(onlyABlob); !os.IsNotExist(err) {
		t.Errorf("unreferenced blob %s was not reclaimed", onlyABlob)
	}
	if _, err := os.Stat(sharedBlob); err != nil {
		t.Errorf("shared blob referenced by surviving snapshot B was deleted: %v", err)
	}
	if _, err := os.Stat(onlyBBlob); err != nil {
		t.Errorf("blob referenced by surviving snapshot B was deleted: %v", err)
	}
	if _, err := cache.ReadRef("main"); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("stale ref main still exists: err=%v", err)
	}

	// Deleting the final surviving revision removes the entire repo directory.
	if _, err := cache.DeleteRevision(context.Background(), "v2"); err != nil {
		t.Fatalf("DeleteRevision(v2): %v", err)
	}
	if _, err := os.Stat(repo); !os.IsNotExist(err) {
		t.Errorf("repo directory %s still exists after last snapshot deleted", repo)
	}
}

func TestPlanEvictionSurvivorAware(t *testing.T) {
	now := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)

	records := []hfcache.CacheRecord{
		// Old pinned revision of model-a, while an unpinned legacy sibling survives.
		{
			Key:        hfcache.EntryKey{ModelName: "org/model-a", Revision: testCommitA},
			SizeBytes:  100,
			LastUsedAt: now.Add(-10 * time.Hour),
			Ready:      true,
		},
		{
			Key:        hfcache.EntryKey{ModelName: "org/model-a"}, // unpinned legacy record
			SizeBytes:  100,
			LastUsedAt: now.Add(-1 * time.Hour),
			Ready:      true,
		},
		// Old revision of model-b whose sibling has a different revision (safe to delete snapshot, not whole dir).
		{
			Key:        hfcache.EntryKey{ModelName: "org/model-b", Revision: testCommitA},
			SizeBytes:  200,
			LastUsedAt: now.Add(-9 * time.Hour),
			Ready:      true,
		},
		{
			Key:        hfcache.EntryKey{ModelName: "org/model-b", Revision: testCommitB},
			SizeBytes:  200,
			LastUsedAt: now.Add(-30 * time.Minute),
			Ready:      true,
		},
		// Sole record of model-c (safe to delete whole dir).
		{
			Key:        hfcache.EntryKey{ModelName: "org/model-c", Revision: testCommitA},
			SizeBytes:  300,
			LastUsedAt: now.Add(-8 * time.Hour),
			Ready:      true,
		},
		// In-progress download for model-d: must NEVER be evicted despite old timestamp.
		{
			Key:        hfcache.EntryKey{ModelName: "org/model-d", Revision: testCommitA},
			SizeBytes:  400,
			LastUsedAt: now.Add(-20 * time.Hour),
			Ready:      false,
		},
	}

	got := hfcache.PlanEviction(records, now, hfcache.EvictPolicy{
		UnusedThreshold: 6 * time.Hour,
	})
	if len(got) != 3 {
		t.Fatalf("PlanEviction returned %d candidates (%+v), want 3", len(got), got)
	}

	// Candidate 0: model-a@commitA — unpinned sibling survives => DeleteSnapshot MUST be false!
	if got[0].Key.ModelName != "org/model-a" || got[0].Reason != hfcache.EvictTimeThreshold {
		t.Errorf("cand[0] = %+v, want org/model-a time_threshold", got[0])
	}
	if got[0].DeleteSnapshot || got[0].DeleteWholeDir {
		t.Errorf("cand[0] marked DeleteSnapshot=%v DeleteWholeDir=%v while unpinned sibling survives; want false/false", got[0].DeleteSnapshot, got[0].DeleteWholeDir)
	}

	// Candidate 1: model-b@commitA — sibling has commitB => DeleteSnapshot=true, DeleteWholeDir=false.
	if got[1].Key.ModelName != "org/model-b" || !got[1].DeleteSnapshot || got[1].DeleteWholeDir {
		t.Errorf("cand[1] = %+v, want DeleteSnapshot=true DeleteWholeDir=false", got[1])
	}

	// Candidate 2: model-c@commitA — no sibling => DeleteSnapshot=true, DeleteWholeDir=true.
	if got[2].Key.ModelName != "org/model-c" || !got[2].DeleteSnapshot || !got[2].DeleteWholeDir {
		t.Errorf("cand[2] = %+v, want DeleteSnapshot=true DeleteWholeDir=true", got[2])
	}

	// Count + byte budget eviction test.
	budgetRecords := []hfcache.CacheRecord{
		{Key: hfcache.EntryKey{ModelName: "m1"}, SizeBytes: 500, LastUsedAt: now.Add(-3 * time.Hour), Ready: true},
		{Key: hfcache.EntryKey{ModelName: "m2"}, SizeBytes: 500, LastUsedAt: now.Add(-2 * time.Hour), Ready: true},
		{Key: hfcache.EntryKey{ModelName: "m3"}, SizeBytes: 500, LastUsedAt: now.Add(-1 * time.Hour), Ready: true},
	}
	budgetGot := hfcache.PlanEviction(budgetRecords, now, hfcache.EvictPolicy{
		MaxEntries: 2,
		MaxBytes:   600,
	})
	if len(budgetGot) != 2 {
		t.Fatalf("budget PlanEviction = %d, want 2", len(budgetGot))
	}
	if budgetGot[0].Key.ModelName != "m1" || budgetGot[0].Reason != hfcache.EvictCountLimit {
		t.Errorf("budgetGot[0] = %+v, want m1 count_limit", budgetGot[0])
	}
	if budgetGot[1].Key.ModelName != "m2" || budgetGot[1].Reason != hfcache.EvictByteBudget {
		t.Errorf("budgetGot[1] = %+v, want m2 byte_budget", budgetGot[1])
	}
}
