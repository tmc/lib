// SPDX-License-Identifier: Apache-2.0

package grammar

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
)

const maxBoundedArrayItems = 32

// pydanticMetaKeywords are pure JSON Schema / Pydantic v2 metadata annotations
// that do not constrain accepted JSON documents and may be safely ignored.
var pydanticMetaKeywords = map[string]bool{
	"$schema":     true,
	"$id":         true,
	"title":       true,
	"description": true,
	"default":     true,
	"examples":    true,
	"$comment":    true,
	"readOnly":    true,
	"writeOnly":   true,
	"deprecated":  true,
}

// pydanticAllowedKeywords is the complete set of JSON Schema keywords
// recognized by CompilePydanticSchema. Any keyword outside this set causes
// compilation to fail closed.
var pydanticAllowedKeywords = map[string]bool{
	"$schema":              true,
	"$id":                  true,
	"title":                true,
	"description":          true,
	"default":              true,
	"examples":             true,
	"$comment":             true,
	"readOnly":             true,
	"writeOnly":            true,
	"deprecated":           true,
	"$defs":                true,
	"definitions":          true,
	"$ref":                 true,
	"anyOf":                true,
	"oneOf":                true,
	"discriminator":        true,
	"type":                 true,
	"const":                true,
	"enum":                 true,
	"properties":           true,
	"required":             true,
	"additionalProperties": true,
	"items":                true,
	"minItems":             true,
	"maxItems":             true,
}

// CompilePydanticSchema compiles a Pydantic v2 (JSON Schema Draft 2020-12)
// schema into an immutable byte-level [CFG].
//
// Supported schema features:
//   - $defs and definitions with local $ref (including self-recursive and
//     mutually recursive definitions, and root self-reference "#")
//   - anyOf and oneOf unions (including Pydantic Optional[T] and discriminated
//     unions with discriminator)
//   - single type string or multi-type array (e.g. ["string", "null"])
//   - const (any JSON value) and mixed-type enum
//   - object with required and optional properties, empty objects, escaped
//     property names, and additionalProperties (false, true, or sub-schema)
//   - array with items and optional bounded minItems/maxItems (up to 32)
//   - string (RFC 8259 escapes and valid multi-byte UTF-8), integer, number,
//     boolean, null, and unconstrained empty schema {}
//   - Pydantic metadata annotations ($schema, $id, title, description, default,
//     examples, $comment, readOnly, writeOnly, deprecated)
//
// Unsupported constraint keywords (such as not, allOf, patternProperties,
// pattern, format, minLength, minimum) and unresolved $ref targets fail closed
// with a descriptive error.
func CompilePydanticSchema(schemaJSON []byte) (*CFG, error) {
	trimmed := bytes.TrimSpace(schemaJSON)
	if len(trimmed) == 0 {
		return nil, fmt.Errorf("cudagrammar: empty schema")
	}
	var rootVal any
	if err := json.Unmarshal(trimmed, &rootVal); err != nil {
		return nil, fmt.Errorf("cudagrammar: parsing schema: %w", err)
	}

	c := &pydanticCompiler{
		b:        newCFGBuilder(),
		rootRaw:  trimmed,
		defRules: make(map[string]uint32),
	}
	c.initPrimitives()

	rootValRule := c.b.newSynthRule("schema_root")
	c.defRules["#"] = rootValRule
	if err := c.compileIntoRule(rootValRule, trimmed, ""); err != nil {
		return nil, err
	}

	docRule := c.b.internRule("root")
	c.b.defined[docRule] = true
	c.b.addProd(docRule, c.b.ruleSym(c.rWS), c.b.ruleSym(rootValRule), c.b.ruleSym(c.rWS))

	return c.b.build(docRule)
}

// CompilePydanticSchemaString is [CompilePydanticSchema] for a string schema.
func CompilePydanticSchemaString(s string) (*CFG, error) {
	return CompilePydanticSchema([]byte(s))
}

type pydanticCompiler struct {
	b        *cfgBuilder
	rootRaw  []byte
	defRules map[string]uint32

	// Shared JSON primitive rule IDs.
	rWS      uint32
	rNull    uint32
	rBool    uint32
	rInt     uint32
	rNum     uint32
	rStr     uint32
	rJSONVal uint32
	rJSONArr uint32
	rJSONObj uint32
}

func (c *pydanticCompiler) initPrimitives() {
	b := c.b

	// Whitespace (left-recursive for O(1) Earley state per byte).
	var wsBS byteSet
	wsBS.set(' ')
	wsBS.set('\t')
	wsBS.set('\n')
	wsBS.set('\r')
	wsSym := b.addByteSet(wsBS)
	c.rWS = b.newSynthRule("ws")
	b.addProd(c.rWS)
	b.addProd(c.rWS, b.ruleSym(c.rWS), wsSym)

	// null
	c.rNull = b.newSynthRule("null")
	b.addProd(c.rNull, b.literalSyms("null")...)

	// boolean
	c.rBool = b.newSynthRule("bool")
	b.addProd(c.rBool, b.literalSyms("true")...)
	b.addProd(c.rBool, b.literalSyms("false")...)

	// digits (1+) and digitsOpt (0+), both left-recursive.
	digitSym := b.byteRangeSym('0', '9')
	nzDigitSym := b.byteRangeSym('1', '9')

	rDigits := b.newSynthRule("digits")
	b.addProd(rDigits, digitSym)
	b.addProd(rDigits, b.ruleSym(rDigits), digitSym)

	rDigitsOpt := b.newSynthRule("digits_opt")
	b.addProd(rDigitsOpt)
	b.addProd(rDigitsOpt, b.ruleSym(rDigitsOpt), digitSym)

	rSignOpt := b.newSynthRule("neg_opt")
	b.addProd(rSignOpt)
	b.addProd(rSignOpt, b.byteSym('-'))

	rIntMag := b.newSynthRule("int_mag")
	b.addProd(rIntMag, b.byteSym('0'))
	b.addProd(rIntMag, nzDigitSym, b.ruleSym(rDigitsOpt))

	// integer: "-"? ("0" | [1-9] [0-9]*)
	c.rInt = b.newSynthRule("integer")
	b.addProd(c.rInt, b.ruleSym(rSignOpt), b.ruleSym(rIntMag))

	// number: integer ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
	rFracOpt := b.newSynthRule("frac_opt")
	b.addProd(rFracOpt)
	b.addProd(rFracOpt, b.byteSym('.'), b.ruleSym(rDigits))

	var expCharBS byteSet
	expCharBS.set('e')
	expCharBS.set('E')
	expCharSym := b.addByteSet(expCharBS)

	var expSignBS byteSet
	expSignBS.set('+')
	expSignBS.set('-')
	rExpSignOpt := b.newSynthRule("exp_sign_opt")
	b.addProd(rExpSignOpt)
	b.addProd(rExpSignOpt, b.addByteSet(expSignBS))

	rExpOpt := b.newSynthRule("exp_opt")
	b.addProd(rExpOpt)
	b.addProd(rExpOpt, expCharSym, b.ruleSym(rExpSignOpt), b.ruleSym(rDigits))

	c.rNum = b.newSynthRule("number")
	b.addProd(c.rNum, b.ruleSym(c.rInt), b.ruleSym(rFracOpt), b.ruleSym(rExpOpt))

	// string (RFC 8259 with strict valid UTF-8 byte sequences for non-ASCII).
	var plainASCII byteSet
	plainASCII.setRange(0x20, 0x7F)
	plainASCII[byte('"')>>6] &^= 1 << (byte('"') & 63)
	plainASCII[byte('\\')>>6] &^= 1 << (byte('\\') & 63)

	var escBS byteSet
	for _, ch := range []byte{'"', '\\', '/', 'b', 'f', 'n', 'r', 't'} {
		escBS.set(ch)
	}
	var hexBS byteSet
	hexBS.setRange('0', '9')
	hexBS.setRange('a', 'f')
	hexBS.setRange('A', 'F')
	hexSym := b.addByteSet(hexBS)

	rStrChar := b.newSynthRule("str_char")
	b.addProd(rStrChar, b.addByteSet(plainASCII))
	b.addProd(rStrChar, b.byteSym('\\'), b.addByteSet(escBS))
	b.addProd(rStrChar, b.byteSym('\\'), b.byteSym('u'), hexSym, hexSym, hexSym, hexSym)
	b.addProd(rStrChar, b.ruleSym(b.utf8NonASCIIRule()))

	// Left-recursive string content for O(1) Earley state per byte.
	rStrChars := b.newSynthRule("str_chars")
	b.addProd(rStrChars)
	b.addProd(rStrChars, b.ruleSym(rStrChars), b.ruleSym(rStrChar))

	c.rStr = b.newSynthRule("string")
	b.addProd(c.rStr, b.byteSym('"'), b.ruleSym(rStrChars), b.byteSym('"'))

	// Generic JSON value (for additionalProperties: true, untyped items, {}).
	c.rJSONVal = b.newSynthRule("json_value")
	c.rJSONArr = b.newSynthRule("json_array")
	c.rJSONObj = b.newSynthRule("json_object")

	ws := b.ruleSym(c.rWS)
	jv := b.ruleSym(c.rJSONVal)

	// json_array: "[" ws "]" | "[" ws json_value arrTail ws "]"
	rArrTail := b.newSynthRule("json_arr_tail")
	b.addProd(rArrTail)
	b.addProd(rArrTail, b.ruleSym(rArrTail), ws, b.byteSym(','), ws, jv)
	b.addProd(c.rJSONArr, b.byteSym('['), ws, b.byteSym(']'))
	b.addProd(c.rJSONArr, b.byteSym('['), ws, jv, b.ruleSym(rArrTail), ws, b.byteSym(']'))

	// json_object: "{" ws "}" | "{" ws pair objTail ws "}"
	rPair := b.newSynthRule("json_pair")
	b.addProd(rPair, b.ruleSym(c.rStr), ws, b.byteSym(':'), ws, jv)
	rObjTail := b.newSynthRule("json_obj_tail")
	b.addProd(rObjTail)
	b.addProd(rObjTail, b.ruleSym(rObjTail), ws, b.byteSym(','), ws, b.ruleSym(rPair))
	b.addProd(c.rJSONObj, b.byteSym('{'), ws, b.byteSym('}'))
	b.addProd(c.rJSONObj, b.byteSym('{'), ws, b.ruleSym(rPair), b.ruleSym(rObjTail), ws, b.byteSym('}'))

	b.addProd(c.rJSONVal, b.ruleSym(c.rJSONObj))
	b.addProd(c.rJSONVal, b.ruleSym(c.rJSONArr))
	b.addProd(c.rJSONVal, b.ruleSym(c.rStr))
	b.addProd(c.rJSONVal, b.ruleSym(c.rNum))
	b.addProd(c.rJSONVal, b.ruleSym(c.rBool))
	b.addProd(c.rJSONVal, b.ruleSym(c.rNull))
}

func (c *pydanticCompiler) compileSubschema(raw []byte, path string) (cfgSymbol, error) {
	rid := c.b.newSynthRule("node")
	if err := c.compileIntoRule(rid, raw, path); err != nil {
		return cfgSymbol{}, err
	}
	return c.b.ruleSym(rid), nil
}

func (c *pydanticCompiler) compileIntoRule(rid uint32, raw []byte, path string) error {
	where := func(s string) string {
		if path == "" {
			return s
		}
		return s + " at " + path
	}

	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return fmt.Errorf("cudagrammar: empty schema%s", pathSuffix(path))
	}

	// Draft 2020-12 boolean schemas.
	if bytes.Equal(trimmed, []byte("true")) {
		c.b.addProd(rid, c.b.ruleSym(c.rJSONVal))
		return nil
	}
	if bytes.Equal(trimmed, []byte("false")) {
		return unsupportedError(where("unsatisfiable boolean schema false"))
	}

	var fields map[string]json.RawMessage
	if err := json.Unmarshal(trimmed, &fields); err != nil {
		return fmt.Errorf("cudagrammar: parsing schema%s: %w", pathSuffix(path), err)
	}

	for k := range fields {
		if !pydanticAllowedKeywords[k] {
			return unsupportedError(where(k))
		}
	}

	// 1. $ref
	if rawRef, ok := fields["$ref"]; ok {
		for k := range fields {
			if k == "$ref" || k == "$defs" || k == "definitions" || pydanticMetaKeywords[k] {
				continue
			}
			return unsupportedError(where("$ref combined with " + k))
		}
		var ref string
		if err := json.Unmarshal(rawRef, &ref); err != nil {
			return fmt.Errorf("cudagrammar: invalid $ref%s: %w", pathSuffix(path), err)
		}
		sym, err := c.resolveRef(ref, path)
		if err != nil {
			return err
		}
		c.b.addProd(rid, sym)
		return nil
	}

	// 2. anyOf / oneOf
	_, hasAnyOf := fields["anyOf"]
	_, hasOneOf := fields["oneOf"]
	_, hasDisc := fields["discriminator"]
	if hasDisc && !hasAnyOf && !hasOneOf {
		return unsupportedError(where("discriminator without anyOf or oneOf"))
	}
	if hasAnyOf && hasOneOf {
		return unsupportedError(where("both anyOf and oneOf"))
	}
	if hasAnyOf || hasOneOf {
		kw := "anyOf"
		if hasOneOf {
			kw = "oneOf"
		}
		for k := range fields {
			if k == kw || k == "discriminator" || k == "$defs" || k == "definitions" || pydanticMetaKeywords[k] {
				continue
			}
			return unsupportedError(where(kw + " combined with " + k))
		}
		var branches []json.RawMessage
		if err := json.Unmarshal(fields[kw], &branches); err != nil {
			return fmt.Errorf("cudagrammar: parsing %s%s: %w", kw, pathSuffix(path), err)
		}
		if len(branches) == 0 {
			return unsupportedError(where("empty " + kw))
		}
		for i, br := range branches {
			sym, err := c.compileSubschema(br, join(path, fmt.Sprintf("%s[%d]", kw, i)))
			if err != nil {
				return err
			}
			c.b.addProd(rid, sym)
		}
		return nil
	}

	// Parse optional "type" (single string or []string).
	var types []string
	if rawType, ok := fields["type"]; ok {
		var single string
		if err := json.Unmarshal(rawType, &single); err == nil {
			types = []string{single}
		} else {
			var multi []string
			if err := json.Unmarshal(rawType, &multi); err != nil {
				return unsupportedError(where("invalid type"))
			}
			if len(multi) == 0 {
				return unsupportedError(where("empty type array"))
			}
			seen := make(map[string]bool, len(multi))
			for _, t := range multi {
				if !seen[t] {
					seen[t] = true
					types = append(types, t)
				}
			}
		}
		for _, t := range types {
			if !isValidJSONSchemaType(t) {
				return unsupportedError(where("type " + t))
			}
		}
	}

	// 3. const
	if rawConst, ok := fields["const"]; ok {
		for k := range fields {
			if k == "const" || k == "type" || k == "$defs" || k == "definitions" || pydanticMetaKeywords[k] {
				continue
			}
			return unsupportedError(where("const combined with " + k))
		}
		if len(types) > 0 && !rawMatchesAnyType(rawConst, types) {
			return fmt.Errorf("cudagrammar: const value does not match declared type%s", pathSuffix(path))
		}
		syms, err := c.compileJSONLiteral(rawConst, path)
		if err != nil {
			return err
		}
		c.b.addProd(rid, syms...)
		return nil
	}

	// 4. enum
	if rawEnum, ok := fields["enum"]; ok {
		for k := range fields {
			if k == "enum" || k == "type" || k == "$defs" || k == "definitions" || pydanticMetaKeywords[k] {
				continue
			}
			return unsupportedError(where("enum combined with " + k))
		}
		var elems []json.RawMessage
		if err := json.Unmarshal(rawEnum, &elems); err != nil {
			return fmt.Errorf("cudagrammar: parsing enum%s: %w", pathSuffix(path), err)
		}
		if len(elems) == 0 {
			return unsupportedError(where("empty enum"))
		}
		for i, el := range elems {
			if len(types) > 0 && !rawMatchesAnyType(el, types) {
				return fmt.Errorf("cudagrammar: enum[%d] does not match declared type%s", i, pathSuffix(path))
			}
			syms, err := c.compileJSONLiteral(el, join(path, fmt.Sprintf("enum[%d]", i)))
			if err != nil {
				return err
			}
			c.b.addProd(rid, syms...)
		}
		return nil
	}

	hasObjKw := hasAnyKey(fields, "properties", "required", "additionalProperties")
	hasArrKw := hasAnyKey(fields, "items", "minItems", "maxItems")

	// Infer type if omitted but object/array keywords are present.
	if len(types) == 0 {
		switch {
		case hasObjKw && hasArrKw:
			return unsupportedError(where("both object and array keywords without type"))
		case hasObjKw:
			types = []string{"object"}
		case hasArrKw:
			types = []string{"array"}
		default:
			// Unconstrained schema {} (or metadata-only): accepts any valid JSON value.
			c.b.addProd(rid, c.b.ruleSym(c.rJSONVal))
			return nil
		}
	}

	if hasObjKw && !containsString(types, "object") {
		return unsupportedError(where("object keywords on non-object type"))
	}
	if hasArrKw && !containsString(types, "array") {
		return unsupportedError(where("array keywords on non-array type"))
	}

	for _, t := range types {
		switch t {
		case "null":
			c.b.addProd(rid, c.b.ruleSym(c.rNull))
		case "boolean":
			c.b.addProd(rid, c.b.ruleSym(c.rBool))
		case "integer":
			c.b.addProd(rid, c.b.ruleSym(c.rInt))
		case "number":
			c.b.addProd(rid, c.b.ruleSym(c.rNum))
		case "string":
			c.b.addProd(rid, c.b.ruleSym(c.rStr))
		case "array":
			sym, err := c.compileArray(fields, path, where)
			if err != nil {
				return err
			}
			c.b.addProd(rid, sym)
		case "object":
			sym, err := c.compileObject(fields, path, where)
			if err != nil {
				return err
			}
			c.b.addProd(rid, sym)
		default:
			return unsupportedError(where("type " + t))
		}
	}
	return nil
}

func (c *pydanticCompiler) resolveRef(ref, path string) (cfgSymbol, error) {
	if !strings.HasPrefix(ref, "#") {
		return cfgSymbol{}, fmt.Errorf("cudagrammar: unsupported external $ref %q%s", ref, pathSuffix(path))
	}
	if rid, ok := c.defRules[ref]; ok {
		return c.b.ruleSym(rid), nil
	}
	targetRaw, err := resolveJSONPointer(c.rootRaw, ref)
	if err != nil {
		return cfgSymbol{}, fmt.Errorf("cudagrammar: unresolved $ref %q%s: %w", ref, pathSuffix(path), err)
	}
	rid := c.b.newSynthRule("ref")
	c.defRules[ref] = rid
	if err := c.compileIntoRule(rid, targetRaw, ref); err != nil {
		return cfgSymbol{}, err
	}
	return c.b.ruleSym(rid), nil
}

func resolveJSONPointer(rootRaw []byte, pointer string) ([]byte, error) {
	if pointer == "#" {
		return rootRaw, nil
	}
	if !strings.HasPrefix(pointer, "#/") {
		return nil, fmt.Errorf("invalid JSON pointer %q", pointer)
	}
	parts := strings.Split(pointer[2:], "/")
	cur := rootRaw
	for _, seg := range parts {
		// Unescape RFC 6901 tokens: ~1 -> /, ~0 -> ~.
		seg = strings.ReplaceAll(seg, "~1", "/")
		seg = strings.ReplaceAll(seg, "~0", "~")
		var obj map[string]json.RawMessage
		if err := json.Unmarshal(cur, &obj); err != nil {
			return nil, fmt.Errorf("segment %q is not in an object", seg)
		}
		next, ok := obj[seg]
		if !ok {
			return nil, fmt.Errorf("key %q not found", seg)
		}
		cur = next
	}
	return cur, nil
}

func (c *pydanticCompiler) compileArray(fields map[string]json.RawMessage, path string, where func(string) string) (cfgSymbol, error) {
	minItems := 0
	hasMin := false
	if rawMin, ok := fields["minItems"]; ok {
		v, err := parseNonNegInt(rawMin)
		if err != nil {
			return cfgSymbol{}, fmt.Errorf("cudagrammar: invalid minItems%s: %w", pathSuffix(path), err)
		}
		if v > maxBoundedArrayItems {
			return cfgSymbol{}, unsupportedError(where(fmt.Sprintf("minItems=%d exceeds limit %d", v, maxBoundedArrayItems)))
		}
		minItems = v
		hasMin = true
	}

	maxItems := -1
	if rawMax, ok := fields["maxItems"]; ok {
		v, err := parseNonNegInt(rawMax)
		if err != nil {
			return cfgSymbol{}, fmt.Errorf("cudagrammar: invalid maxItems%s: %w", pathSuffix(path), err)
		}
		if v > maxBoundedArrayItems {
			return cfgSymbol{}, unsupportedError(where(fmt.Sprintf("maxItems=%d exceeds limit %d", v, maxBoundedArrayItems)))
		}
		maxItems = v
	}
	if hasMin && maxItems >= 0 && minItems > maxItems {
		return cfgSymbol{}, fmt.Errorf("cudagrammar: minItems (%d) > maxItems (%d)%s", minItems, maxItems, pathSuffix(path))
	}

	var elemSym cfgSymbol
	itemsDisallowed := false
	if rawItems, ok := fields["items"]; ok {
		if bytes.Equal(bytes.TrimSpace(rawItems), []byte("false")) {
			itemsDisallowed = true
		} else {
			var err error
			elemSym, err = c.compileSubschema(rawItems, join(path, "items"))
			if err != nil {
				return cfgSymbol{}, err
			}
		}
	} else {
		elemSym = c.b.ruleSym(c.rJSONVal)
	}

	ws := c.b.ruleSym(c.rWS)
	lbr := c.b.byteSym('[')
	rbr := c.b.byteSym(']')
	comma := c.b.byteSym(',')

	rid := c.b.newSynthRule("arr")
	if itemsDisallowed {
		if minItems > 0 {
			return cfgSymbol{}, unsupportedError(where("array with items=false and minItems > 0"))
		}
		c.b.addProd(rid, lbr, ws, rbr)
		return c.b.ruleSym(rid), nil
	}

	// Bounded maxItems == 0.
	if maxItems == 0 {
		c.b.addProd(rid, lbr, ws, rbr)
		return c.b.ruleSym(rid), nil
	}

	// Allow empty array when minItems == 0.
	if minItems == 0 {
		c.b.addProd(rid, lbr, ws, rbr)
	}

	// Build sequence for at least max(1, minItems) elements.
	firstCount := minItems
	if firstCount == 0 {
		firstCount = 1
	}

	prefix := make([]cfgSymbol, 0, 2+firstCount*4)
	prefix = append(prefix, lbr, ws, elemSym)
	for i := 1; i < firstCount; i++ {
		prefix = append(prefix, ws, comma, ws, elemSym)
	}

	if maxItems < 0 {
		// Unbounded tail: left-recursive for O(1) Earley state per item.
		tail := c.b.newSynthRule("arr_tail")
		c.b.addProd(tail)
		c.b.addProd(tail, c.b.ruleSym(tail), ws, comma, ws, elemSym)
		prefix = append(prefix, c.b.ruleSym(tail), ws, rbr)
		c.b.addProd(rid, prefix...)
		return c.b.ruleSym(rid), nil
	}

	// Bounded remaining optional elements: 0 .. (maxItems - firstCount).
	rem := maxItems - firstCount
	if rem == 0 {
		prefix = append(prefix, ws, rbr)
		c.b.addProd(rid, prefix...)
		return c.b.ruleSym(rid), nil
	}

	optRest := c.b.newSynthRule("arr_opt_0")
	c.b.addProd(optRest)
	for k := 1; k <= rem; k++ {
		nextRest := c.b.newSynthRule("arr_opt")
		c.b.addProd(nextRest)
		c.b.addProd(nextRest, ws, comma, ws, elemSym, c.b.ruleSym(optRest))
		optRest = nextRest
	}
	prefix = append(prefix, c.b.ruleSym(optRest), ws, rbr)
	c.b.addProd(rid, prefix...)
	return c.b.ruleSym(rid), nil
}

func (c *pydanticCompiler) compileObject(fields map[string]json.RawMessage, path string, where func(string) string) (cfgSymbol, error) {
	b := c.b
	ws := b.ruleSym(c.rWS)

	// Parse properties (preserving declaration order).
	var propNames []string
	var propMap map[string]json.RawMessage
	hasProps := false
	if rawProps, ok := fields["properties"]; ok {
		hasProps = true
		var err error
		propNames, err = objectKeys(rawProps)
		if err != nil {
			return cfgSymbol{}, fmt.Errorf("cudagrammar: parsing properties%s: %w", pathSuffix(path), err)
		}
		if err := json.Unmarshal(rawProps, &propMap); err != nil {
			return cfgSymbol{}, fmt.Errorf("cudagrammar: parsing properties%s: %w", pathSuffix(path), err)
		}
	}

	// Parse additionalProperties.
	hasAdd := false
	var addSym cfgSymbol
	if rawAdd, ok := fields["additionalProperties"]; ok {
		trimmed := bytes.TrimSpace(rawAdd)
		switch {
		case bytes.Equal(trimmed, []byte("false")):
			hasAdd = false
		case bytes.Equal(trimmed, []byte("true")):
			hasAdd = true
			addSym = b.ruleSym(c.rJSONVal)
		default:
			var err error
			addSym, err = c.compileSubschema(trimmed, join(path, "additionalProperties"))
			if err != nil {
				return cfgSymbol{}, err
			}
			hasAdd = true
		}
	} else if !hasProps {
		// {"type": "object"} with neither properties nor additionalProperties
		// matches any JSON object (e.g. Pydantic dict / dict[str, Any]).
		hasAdd = true
		addSym = b.ruleSym(c.rJSONVal)
	}

	// Parse required list.
	reqSet := make(map[string]bool)
	if rawReq, ok := fields["required"]; ok {
		var reqList []string
		if err := json.Unmarshal(rawReq, &reqList); err != nil {
			return cfgSymbol{}, fmt.Errorf("cudagrammar: parsing required%s: %w", pathSuffix(path), err)
		}
		for _, r := range reqList {
			reqSet[r] = true
			if _, declared := propMap[r]; !declared {
				if !hasAdd {
					return cfgSymbol{}, unsupportedError(where("required property " + r + " not declared in properties"))
				}
				// Declared via additionalProperties: append as required property.
				propNames = append(propNames, r)
				if propMap == nil {
					propMap = make(map[string]json.RawMessage)
				}
				propMap[r] = nil // sentinel to use addSym
			}
		}
	}

	// Compile each property's member production: ws "<escaped>" ws ":" ws <val>.
	n := len(propNames)
	pairRules := make([]uint32, n)
	for i, name := range propNames {
		var valSym cfgSymbol
		rawProp := propMap[name]
		if rawProp == nil {
			valSym = addSym
		} else {
			var err error
			valSym, err = c.compileSubschema(rawProp, join(path, name))
			if err != nil {
				return cfgSymbol{}, err
			}
		}
		pr := b.newSynthRule("prop")
		keySyms := b.literalSyms(jsonEscapeString(name))
		rhs := make([]cfgSymbol, 0, len(keySyms)+5)
		rhs = append(rhs, ws)
		rhs = append(rhs, keySyms...)
		rhs = append(rhs, ws, b.byteSym(':'), ws, valSym)
		b.addProd(pr, rhs...)
		pairRules[i] = pr
	}

	// Build O(N) 2-state suffix chain (tailEmpty_i, tailComma_i) for i = n down to 0.
	// tailEmpty_i: no member emitted before i (next emitted member has NO leading comma).
	// tailComma_i: at least one member emitted before i (next emitted member needs leading ",").
	tailEmpty := b.newSynthRule("obj_te_end")
	tailComma := b.newSynthRule("obj_tc_end")

	if !hasAdd {
		b.addProd(tailEmpty)
		b.addProd(tailComma)
	} else {
		addPair := b.newSynthRule("add_pair")
		b.addProd(addPair, ws, b.ruleSym(c.rStr), ws, b.byteSym(':'), ws, addSym)

		// Left-recursive extra pairs: addMore ::= ε | addMore ws "," addPair.
		addMore := b.newSynthRule("add_more")
		b.addProd(addMore)
		b.addProd(addMore, b.ruleSym(addMore), ws, b.byteSym(','), b.ruleSym(addPair))

		b.addProd(tailEmpty)
		b.addProd(tailEmpty, b.ruleSym(addPair), b.ruleSym(addMore))
		b.addProd(tailComma, b.ruleSym(addMore))
	}

	for i := n - 1; i >= 0; i-- {
		nextEmpty := tailEmpty
		nextComma := tailComma
		curEmpty := b.newSynthRule("obj_te")
		curComma := b.newSynthRule("obj_tc")
		prSym := b.ruleSym(pairRules[i])

		if reqSet[propNames[i]] {
			b.addProd(curEmpty, prSym, b.ruleSym(nextComma))
			b.addProd(curComma, ws, b.byteSym(','), prSym, b.ruleSym(nextComma))
		} else {
			b.addProd(curEmpty, prSym, b.ruleSym(nextComma))
			b.addProd(curEmpty, b.ruleSym(nextEmpty))
			b.addProd(curComma, ws, b.byteSym(','), prSym, b.ruleSym(nextComma))
			b.addProd(curComma, b.ruleSym(nextComma))
		}

		tailEmpty = curEmpty
		tailComma = curComma
	}

	objRule := b.newSynthRule("obj")
	b.addProd(objRule, b.byteSym('{'), b.ruleSym(tailEmpty), ws, b.byteSym('}'))
	return b.ruleSym(objRule), nil
}

// compileJSONLiteral lowers a concrete JSON constant (from const or enum) into
// CFG symbols accepting that exact JSON value.
func (c *pydanticCompiler) compileJSONLiteral(raw []byte, path string) ([]cfgSymbol, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return nil, fmt.Errorf("cudagrammar: empty literal%s", pathSuffix(path))
	}
	b := c.b
	ws := b.ruleSym(c.rWS)

	switch trimmed[0] {
	case '"':
		var s string
		if err := json.Unmarshal(trimmed, &s); err != nil {
			return nil, fmt.Errorf("cudagrammar: invalid string literal%s: %w", pathSuffix(path), err)
		}
		return b.literalSyms(jsonEscapeString(s)), nil
	case 't', 'f', 'n':
		var v any
		if err := json.Unmarshal(trimmed, &v); err != nil {
			return nil, fmt.Errorf("cudagrammar: invalid literal%s: %w", pathSuffix(path), err)
		}
		return b.literalSyms(string(trimmed)), nil
	case '-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9':
		var num json.Number
		if err := json.Unmarshal(trimmed, &num); err != nil {
			return nil, fmt.Errorf("cudagrammar: invalid number literal%s: %w", pathSuffix(path), err)
		}
		return b.literalSyms(string(trimmed)), nil
	case '[':
		var elems []json.RawMessage
		if err := json.Unmarshal(trimmed, &elems); err != nil {
			return nil, fmt.Errorf("cudagrammar: invalid array literal%s: %w", pathSuffix(path), err)
		}
		syms := []cfgSymbol{b.byteSym('['), ws}
		for i, el := range elems {
			if i > 0 {
				syms = append(syms, ws, b.byteSym(','), ws)
			}
			elSyms, err := c.compileJSONLiteral(el, path)
			if err != nil {
				return nil, err
			}
			syms = append(syms, elSyms...)
		}
		syms = append(syms, ws, b.byteSym(']'))
		return syms, nil
	case '{':
		keys, err := objectKeys(trimmed)
		if err != nil {
			return nil, fmt.Errorf("cudagrammar: invalid object literal%s: %w", pathSuffix(path), err)
		}
		var members map[string]json.RawMessage
		if err := json.Unmarshal(trimmed, &members); err != nil {
			return nil, fmt.Errorf("cudagrammar: invalid object literal%s: %w", pathSuffix(path), err)
		}
		syms := []cfgSymbol{b.byteSym('{'), ws}
		for i, k := range keys {
			if i > 0 {
				syms = append(syms, ws, b.byteSym(','), ws)
			}
			syms = append(syms, b.literalSyms(jsonEscapeString(k))...)
			syms = append(syms, ws, b.byteSym(':'), ws)
			valSyms, err := c.compileJSONLiteral(members[k], path)
			if err != nil {
				return nil, err
			}
			syms = append(syms, valSyms...)
		}
		syms = append(syms, ws, b.byteSym('}'))
		return syms, nil
	default:
		return nil, fmt.Errorf("cudagrammar: unexpected literal byte %q%s", trimmed[0], pathSuffix(path))
	}
}

func jsonEscapeString(s string) string {
	var sb strings.Builder
	sb.Grow(len(s) + 2)
	sb.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			sb.WriteString(`\"`)
		case '\\':
			sb.WriteString(`\\`)
		case '\b':
			sb.WriteString(`\b`)
		case '\f':
			sb.WriteString(`\f`)
		case '\n':
			sb.WriteString(`\n`)
		case '\r':
			sb.WriteString(`\r`)
		case '\t':
			sb.WriteString(`\t`)
		default:
			if r < 0x20 {
				fmt.Fprintf(&sb, `\u%04x`, r)
			} else {
				sb.WriteRune(r)
			}
		}
	}
	sb.WriteByte('"')
	return sb.String()
}

func isValidJSONSchemaType(t string) bool {
	switch t {
	case "object", "array", "string", "integer", "number", "boolean", "null":
		return true
	}
	return false
}

func rawMatchesAnyType(raw []byte, types []string) bool {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return false
	}
	var actual string
	isInt := false
	switch trimmed[0] {
	case '"':
		actual = "string"
	case '{':
		actual = "object"
	case '[':
		actual = "array"
	case 't', 'f':
		actual = "boolean"
	case 'n':
		actual = "null"
	case '-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9':
		actual = "number"
		isInt = !bytes.ContainsAny(trimmed, ".eE")
	default:
		return false
	}
	for _, t := range types {
		if t == actual || (t == "integer" && isInt) {
			return true
		}
	}
	return false
}

func parseNonNegInt(raw []byte) (int, error) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || strings.ContainsAny(trimmed, ".eE+-") {
		return 0, fmt.Errorf("expected non-negative integer, got %q", trimmed)
	}
	v, err := strconv.Atoi(trimmed)
	if err != nil || v < 0 {
		return 0, fmt.Errorf("expected non-negative integer, got %q", trimmed)
	}
	return v, nil
}

func hasAnyKey(m map[string]json.RawMessage, keys ...string) bool {
	for _, k := range keys {
		if _, ok := m[k]; ok {
			return true
		}
	}
	return false
}

func containsString(ss []string, want string) bool {
	for _, s := range ss {
		if s == want {
			return true
		}
	}
	return false
}
