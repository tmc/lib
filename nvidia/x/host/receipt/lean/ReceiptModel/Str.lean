/-!
# String predicates used by validate.go

Each function mirrors one Go standard-library call on a valid UTF-8 string
(`encoding/json` only produces valid UTF-8). Byte-level and rune-level
substring tests agree on valid UTF-8 when the needle is ASCII, which every
needle here is.
-/

namespace ReceiptModel
namespace Str

/-- `unicode.IsSpace`: the Latin-1 spaces plus the Unicode White_Space
property above U+00FF. -/
def goIsSpace (c : Char) : Bool :=
  let n := c.toNat
  n == 0x09 || n == 0x0A || n == 0x0B || n == 0x0C || n == 0x0D || n == 0x20 ||
  n == 0x85 || n == 0xA0 || n == 0x1680 || (0x2000 ≤ n && n ≤ 0x200A) ||
  n == 0x2028 || n == 0x2029 || n == 0x202F || n == 0x205F || n == 0x3000

/-- `strings.TrimSpace(s) == ""`. -/
def blank (s : String) : Bool := s.toList.all goIsSpace

/-- `strings.ContainsAny(s, chars)`. -/
def containsAny (s : String) (chars : List Char) : Bool :=
  s.toList.any (fun c => chars.contains c)

/-- `strings.Contains(s, sub)` for a non-empty `sub`. -/
def contains (s sub : String) : Bool :=
  let n := sub.toList
  let rec go : List Char → Bool
    | [] => false
    | l@(_ :: t) => n.isPrefixOf l || go t
  go s.toList

/-- `hostPathMarkers` in validate.go. -/
def hostPathMarkers : List String :=
  ["/Users/", "/home/", "/Volumes/", "C:\\Users\\", "/var/folders/"]

/-- `containsHostPath`. -/
def hasHostPath (s : String) : Bool := hostPathMarkers.any (contains s)

def isHexLower (c : Char) : Bool :=
  ('0' ≤ c && c ≤ '9') || ('a' ≤ c && c ≤ 'f')

/-- `ValidDigest`: `"sha256:"` followed by 64 lowercase hex digits. -/
def validDigest (s : String) : Bool :=
  let p := "sha256:".toList
  let l := s.toList
  p.isPrefixOf l && (l.drop p.length).length == 64 && (l.drop p.length).all isHexLower

end Str
end ReceiptModel
