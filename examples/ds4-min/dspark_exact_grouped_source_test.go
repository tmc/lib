package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// Exercise the real drafter commit with model-free state and journal doubles.
func TestDSparkExactGroupedCommitSource(t *testing.T) {
	source, err := os.ReadFile("dspark_cuda_draft_linux.go")
	if err != nil {
		t.Fatal(err)
	}
	commit := dsparkSourceFunction(t, string(source), "func (d *cudaDSparkDrafter) CommitDrafts(")
	fixture := `package fixture
import("fmt";"testing")
type runtime struct{pos int}
type journal struct{prefix [32]byte}
type history struct{journal *journal}
type features struct{history *history; token int}
type state struct{epoch uint64; runtime *runtime; dspark *features}
func(s *state)speculativeEpoch()(uint64,error){return s.epoch,nil}
type forward struct{target *state}
type verifier struct{state *state;batched,exactGrouped bool}
type cudaDSparkDrafter struct{
 forward *forward
 verifier *verifier
 prepared,drafted bool
 epoch uint64
 pending,history []int
 discards int
}
func(d *cudaDSparkDrafter)DiscardDrafts()error{d.discards++;return nil}
func dsparkFeaturePrefix(tokens []int)([32]byte,error){
 var prefix [32]byte
 for i,token:=range tokens{prefix[i]=byte(token)}
 return prefix,nil
}
func TestCommit(t *testing.T){
 for _,tc:=range []struct{name string;batched,ordered bool;n int; steps uint64; defect string}{
  {"scalar full",false,false,2,2,""},
  {"ordinary grouped full",true,false,2,4,""},
  {"exact full",true,true,2,1,""},
  {"exact partial",true,true,1,3,""},
  {"exact stale epoch",true,true,2,4,"epoch"},
  {"exact foreign journal",true,true,2,1,"prefix"},
 }{
  t.Run(tc.name,func(t *testing.T){
   initial,drafts:=[]int{1,3,4},[]int{5,7}
   timeline:=append(append([]int(nil),initial...),drafts[:tc.n]...)
   prefix,_:=dsparkFeaturePrefix(timeline)
   if tc.defect=="prefix"{prefix[0]^=1}
   s:=&state{epoch:10+tc.steps,runtime:&runtime{pos:len(timeline)},dspark:&features{history:&history{journal:&journal{prefix:prefix}},token:timeline[len(timeline)-1]}}
   d:=&cudaDSparkDrafter{forward:&forward{target:s},verifier:&verifier{state:s,batched:tc.batched,exactGrouped:tc.ordered},prepared:true,drafted:true,epoch:10,pending:drafts,history:initial}
   err:=d.CommitDrafts(tc.n)
   if (err==nil)!=(tc.defect=="") || (d.discards==1)!=(tc.defect==""){t.Fatal("incorrect draft lifecycle",tc,err,d.discards)}
  })
 }
}
`
	for _, gate := range []struct {
		name, needle, replacement string
	}{
		{name: "source"},
		{"missed exact epoch", "if d.verifier.exactGrouped && n == count {", "if false {"},
		{"weakened journal", " || s.dspark.history.journal.prefix != prefix", " || prefix[0] == 255"},
	} {
		t.Run(gate.name, func(t *testing.T) {
			body := commit
			if gate.needle != "" {
				if strings.Count(body, gate.needle) != 1 {
					t.Fatal("missing mutation site")
				}
				body = strings.Replace(body, gate.needle, gate.replacement, 1)
			}
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "commit_test.go"), []byte(fixture+body), 0o600); err != nil {
				t.Fatal(err)
			}
			cmd := exec.Command("go", "test", "-count=1", "commit_test.go")
			cmd.Dir = dir
			out, err := cmd.CombinedOutput()
			if gate.needle == "" && err != nil || gate.needle != "" && (err == nil || !strings.Contains(string(out), "--- FAIL: TestCommit")) {
				t.Fatalf("commit gate: %v\n%s", err, out)
			}
		})
	}
}
