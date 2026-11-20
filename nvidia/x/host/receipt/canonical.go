package receipt

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"reflect"
	"strconv"
)

// canonicalMembers are the receipt members that must be in canonical form
// when a parity section is present: the members the device-parity gate
// digest reads, and parity itself.
var canonicalMembers = []string{"candidate", "controls", "claim_scope", "claim", "inputs", "oracles", "oracle_agreement", "parity"}

// checkCanonical reports whether the slice-1 members of the receipt bytes
// data are in canonical form (SLICE1 §8): re-encoding the parsed receipt
// gives the same JSON value for each member, member for member. So the
// gate digest, computed over the re-encoded sections, equals JCS over the
// producer's own bytes. The difference names the first member at fault: a
// required member that is absent, an optional member written with its
// default value (which canonical form omits), or a member whose name
// differs in case.
func checkCanonical(data []byte, r *Receipt) error {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	enc, err := json.Marshal(r)
	if err != nil {
		return err
	}
	var got map[string]json.RawMessage
	if err := json.Unmarshal(enc, &got); err != nil {
		return err
	}
	for _, k := range canonicalMembers {
		a, aok := raw[k]
		b, bok := got[k]
		if !aok && !bok {
			continue
		}
		if aok != bok {
			return fmt.Errorf("%s: present in only one of the receipt and its canonical form", k)
		}
		va, err := decodeValue(a)
		if err != nil {
			return fmt.Errorf("%s: %w", k, err)
		}
		vb, err := decodeValue(b)
		if err != nil {
			return fmt.Errorf("%s: %w", k, err)
		}
		if d := firstDiff(k, va, vb); d != "" {
			return errors.New(d)
		}
	}
	return nil
}

// firstDiff returns a description of the first difference between the
// producer's value a and the canonical value b at path at, or "".
func firstDiff(at string, a, b any) string {
	switch a := a.(type) {
	case map[string]any:
		bm, ok := b.(map[string]any)
		if !ok {
			break
		}
		for _, k := range sortedKeys(a) {
			if _, ok := bm[k]; !ok {
				return fmt.Sprintf("%s.%s: member not in canonical form (unknown, misspelled, or an optional member at its default, which is omitted)", at, k)
			}
		}
		for _, k := range sortedKeys(bm) {
			if _, ok := a[k]; !ok {
				return fmt.Sprintf("%s.%s: required member is absent", at, k)
			}
			if d := firstDiff(at+"."+k, a[k], bm[k]); d != "" {
				return d
			}
		}
		return ""
	case []any:
		bs, ok := b.([]any)
		if !ok || len(a) != len(bs) {
			break
		}
		for i := range a {
			if d := firstDiff(fmt.Sprintf("%s[%d]", at, i), a[i], bs[i]); d != "" {
				return d
			}
		}
		return ""
	case json.Number:
		bn, ok := b.(json.Number)
		if !ok {
			break
		}
		x, err1 := strconv.ParseFloat(string(a), 64)
		y, err2 := strconv.ParseFloat(string(bn), 64)
		if err1 == nil && err2 == nil && x == y {
			return ""
		}
	default:
		if reflect.DeepEqual(a, b) {
			return ""
		}
	}
	return fmt.Sprintf("%s: value differs from its canonical form", at)
}

// checkDuplicateKeys reports the first object in the JSON value data that
// repeats a member name. RFC 8785 inputs are I-JSON, which forbids them.
func checkDuplicateKeys(data []byte) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	type frame struct {
		obj  bool
		seen map[string]bool
		key  bool // the next token in an object is a key
	}
	var stack []*frame
	for {
		tok, err := dec.Token()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		var top *frame
		if len(stack) > 0 {
			top = stack[len(stack)-1]
		}
		if top != nil && top.obj && top.key {
			if d, ok := tok.(json.Delim); ok && d == '}' {
				stack = stack[:len(stack)-1]
				continue
			}
			k := tok.(string)
			if top.seen[k] {
				return fmt.Errorf("duplicate member %q", k)
			}
			top.seen[k] = true
			top.key = false
			continue
		}
		if top != nil && top.obj {
			top.key = true // this token is the member's value
		}
		switch tok {
		case json.Delim('{'):
			stack = append(stack, &frame{obj: true, seen: map[string]bool{}, key: true})
		case json.Delim('['):
			stack = append(stack, &frame{})
		case json.Delim(']'):
			stack = stack[:len(stack)-1]
		}
	}
}
