package cudas2r

import (
	"fmt"
	"strings"
	"sync"
)

// Status represents the qualification status of a special register.
type Status string

const (
	// StatusMeasured indicates the special register has been verified on hardware.
	StatusMeasured Status = "measured"

	// StatusUnsupported indicates the hardware or toolchain rejects reading this register.
	StatusUnsupported Status = "ErrUnsupported"

	// StatusHardwarePending indicates the register has not yet been probed on this target.
	StatusHardwarePending Status = "ErrHardwarePending"

	// StatusUnmeasured indicates the test executed without reading this counter.
	StatusUnmeasured Status = "Unmeasured"
)

// SRDescriptor describes one SASS special register index (0..255).
type SRDescriptor struct {
	Index       uint8
	Name        string
	PTXName     string
	ReadOnly    bool
	S2R         bool
	S2UR        bool
	CS2R        bool
	Status      Status
	Description string
}

var (
	tableOnce sync.Once
	srTable   [256]SRDescriptor
	byName    map[string]SRDescriptor
)

// rawNames contains the exact SASS special register names decoded from nvdisasm -b SM120.
var rawNames = [256]string{
	0:   "SR_LANEID",
	1:   "SR_CLOCK",
	2:   "SR_VIRTCFG",
	3:   "SR_VIRTID",
	4:   "SR4",
	5:   "SR5",
	6:   "SR6",
	7:   "SR7",
	8:   "SR8",
	9:   "SR9",
	10:  "SR10",
	11:  "SR11",
	12:  "SR12",
	13:  "SR13",
	14:  "SR14",
	15:  "SR_ORDERING_TICKET",
	16:  "SR_PRIM_TYPE",
	17:  "SR_INVOCATION_ID",
	18:  "SR_Y_DIRECTION",
	19:  "SR_THREAD_KILL",
	20:  "SM_SHADER_TYPE",
	21:  "SR_DIRECTCBEWRITEADDRESSLOW",
	22:  "SR_DIRECTCBEWRITEADDRESSHIGH",
	23:  "SR_DIRECTCBEWRITEENABLED",
	24:  "SR_SW_SCRATCH",
	25:  "SR_MACHINE_ID_1",
	26:  "SR_MACHINE_ID_2",
	27:  "SR_MACHINE_ID_3",
	28:  "SR_AFFINITY",
	29:  "SR_INVOCATION_INFO",
	30:  "SR_WSCALEFACTOR_XY",
	31:  "SR_WSCALEFACTOR_Z",
	32:  "SR_TID",
	33:  "SR_TID.X",
	34:  "SR_TID.Y",
	35:  "SR_TID.Z",
	36:  "SR36",
	37:  "SR_CTAID.X",
	38:  "SR_CTAID.Y",
	39:  "SR_CTAID.Z",
	40:  "SR_NTID",
	41:  "SR_CirQueueIncrMinusOne",
	42:  "SR_NLATC",
	43:  "SR43",
	44:  "SR_SM_SPA_VERSION",
	45:  "SR_MULTIPASSSHADERINFO",
	46:  "SR_LWINHI",
	47:  "SR_SWINHI",
	48:  "SR_SWINLO",
	49:  "SR_SWINSZ",
	50:  "SR_SMEMSZ",
	51:  "SR_SMEMBANKS",
	52:  "SR_LWINLO",
	53:  "SR_LWINSZ",
	54:  "SR_LMEMLOSZ",
	55:  "SR_LMEMHIOFF",
	56:  "SR_EQMASK",
	57:  "SR_LTMASK",
	58:  "SR_LEMASK",
	59:  "SR_GTMASK",
	60:  "SR_GEMASK",
	61:  "SR_REGALLOC",
	62:  "SR_BARRIERALLOC",
	63:  "SR63",
	64:  "SR_GLOBALERRORSTATUS",
	65:  "SR_CGAERRORSTATUS",
	66:  "SR_WARPERRORSTATUS",
	67:  "SR_VIRTUALSMID",
	68:  "SR_VIRTUALENGINEID",
	69:  "SR69",
	70:  "SR70",
	71:  "SR71",
	72:  "SR72",
	73:  "SR73",
	74:  "SR74",
	75:  "SR75",
	76:  "SR76",
	77:  "SR77",
	78:  "SR78",
	79:  "SR79",
	80:  "SR_CLOCKLO",
	81:  "SR_CLOCKHI",
	82:  "SR_GLOBALTIMERLO",
	83:  "SR_GLOBALTIMERHI",
	84:  "SR_ESR_PC",
	85:  "SR_ESR_PC_HI",
	86:  "SR86",
	87:  "SR87",
	88:  "SR88",
	89:  "SR89",
	90:  "SR90",
	91:  "SR91",
	92:  "SR92",
	93:  "SR93",
	94:  "SR94",
	95:  "SR95",
	96:  "SR_HWTASKID",
	97:  "SR_CIRCULARQUEUEENTRYINDEX",
	98:  "SR_CIRCULARQUEUEENTRYADDRESSLOW",
	99:  "SR_CIRCULARQUEUEENTRYADDRESSHIGH",
	100: "SR_PM0",
	101: "SR_PM_HI0",
	102: "SR_PM1",
	103: "SR_PM_HI1",
	104: "SR_PM2",
	105: "SR_PM_HI2",
	106: "SR_PM3",
	107: "SR_PM_HI3",
	108: "SR_PM4",
	109: "SR_PM_HI4",
	110: "SR_PM5",
	111: "SR_PM_HI5",
	112: "SR_PM6",
	113: "SR_PM_HI6",
	114: "SR_PM7",
	115: "SR_PM_HI7",
	116: "SR_SNAP_PM0",
	117: "SR_SNAP_PM_HI0",
	118: "SR_SNAP_PM1",
	119: "SR_SNAP_PM_HI1",
	120: "SR_SNAP_PM2",
	121: "SR_SNAP_PM_HI2",
	122: "SR_SNAP_PM3",
	123: "SR_SNAP_PM_HI3",
	124: "SR_SNAP_PM4",
	125: "SR_SNAP_PM_HI4",
	126: "SR_SNAP_PM5",
	127: "SR_SNAP_PM_HI5",
	128: "SR_SNAP_PM6",
	129: "SR_SNAP_PM_HI6",
	130: "SR_SNAP_PM7",
	131: "SR_SNAP_PM_HI7",
	132: "SR_VARIABLE_RATE",
	133: "__HIR0X000",
	134: "SR134",
	135: "SR135",
	136: "SR_CgaCtaId",
	137: "SR_GpcLocalCgaId",
	138: "SR_CgaSize",
	139: "SR_CTARegPoolSz",
	140: "SR140",
	141: "SR_TMemSz",
	142: "SR_CONTEXT_SAVE_ADDR_LO",
	143: "SR_CONTEXT_SAVE_ADDR_HI",
	144: "SR144",
	145: "SR145",
	146: "SR146",
	147: "SR147",
	148: "SR148",
	149: "SR149",
	150: "SR150",
	151: "SR151",
	152: "SR152",
	153: "SR153",
	154: "SR154",
	155: "SR155",
	156: "SR156",
	157: "SR157",
	158: "SR158",
	159: "SR159",
	160: "SR160",
	161: "SR161",
	162: "SR162",
	163: "SR163",
	164: "SR164",
	165: "SR165",
	166: "SR166",
	167: "SR167",
	168: "SR168",
	169: "SR169",
	170: "SR170",
	171: "SR171",
	172: "SR172",
	173: "SR173",
	174: "SR174",
	175: "SR175",
	176: "SR176",
	177: "SR177",
	178: "SR178",
	179: "SR179",
	180: "SR180",
	181: "SR181",
	182: "SR182",
	183: "SR183",
	184: "SR184",
	185: "SR185",
	186: "SR186",
	187: "SR187",
	188: "SR188",
	189: "SR189",
	190: "SR190",
	191: "SR191",
	192: "SR192",
	193: "SR193",
	194: "SR194",
	195: "SR195",
	196: "SR196",
	197: "SR197",
	198: "SR198",
	199: "SR199",
	200: "SR200",
	201: "SR201",
	202: "SR202",
	203: "SR203",
	204: "SR204",
	205: "SR205",
	206: "SR206",
	207: "SR207",
	208: "SR208",
	209: "SR209",
	210: "SR210",
	211: "SR211",
	212: "SR212",
	213: "SR213",
	214: "SR214",
	215: "SR215",
	216: "SR216",
	217: "SR217",
	218: "SR218",
	219: "SR219",
	220: "SR220",
	221: "SR221",
	222: "SR222",
	223: "SR223",
	224: "SR224",
	225: "SR225",
	226: "SR226",
	227: "SR227",
	228: "SR228",
	229: "SR229",
	230: "SR230",
	231: "SR231",
	232: "SR232",
	233: "SR233",
	234: "SR234",
	235: "SR235",
	236: "SR236",
	237: "SR237",
	238: "SR238",
	239: "SR239",
	240: "SR240",
	241: "SR241",
	242: "SR242",
	243: "SR243",
	244: "SR244",
	245: "SR245",
	246: "SR246",
	247: "SR247",
	248: "SR248",
	249: "SR249",
	250: "SR250",
	251: "SR251",
	252: "SR252",
	253: "SR253",
	254: "SR254",
	255: "SRZ",
}

var ptxMapping = map[string]uint8{
	"%laneid":            0,
	"%clock":             1,
	"%clock_lo":          80,
	"%clock_hi":          81,
	"%globaltimer_lo":    82,
	"%globaltimer_hi":    83,
	"%tid":               32,
	"%tid.x":             33,
	"%tid.y":             34,
	"%tid.z":             35,
	"%ctaid.x":           37,
	"%ctaid.y":           38,
	"%ctaid.z":           39,
	"%ntid":              40,
	"%dynamic_smem_size": 49,
	"%total_smem_size":   50,
	"%lanemask_eq":       56,
	"%lanemask_lt":       57,
	"%lanemask_le":       58,
	"%lanemask_gt":       59,
	"%lanemask_ge":       60,
	"%smid":              67,
	"%pm0":               100,
	"%pm0_hi":            101,
	"%pm1":               102,
	"%pm1_hi":            103,
	"%pm2":               104,
	"%pm2_hi":            105,
	"%pm3":               106,
	"%pm3_hi":            107,
	"%pm4":               108,
	"%pm4_hi":            109,
	"%pm5":               110,
	"%pm5_hi":            111,
	"%pm6":               112,
	"%pm6_hi":            113,
	"%pm7":               114,
	"%pm7_hi":            115,
	"%cluster_ctaid":     136,
	"%cluster_nctaid":    138,
}

func initTable() {
	tableOnce.Do(func() {
		byName = make(map[string]SRDescriptor, 256)
		revPTX := make(map[uint8]string, len(ptxMapping))
		for ptx, idx := range ptxMapping {
			revPTX[idx] = ptx
		}

		for i := 0; i < 256; i++ {
			idx := uint8(i)
			name := rawNames[i]
			if name == "" {
				name = fmt.Sprintf("SR%d", i)
			}
			ptx := revPTX[idx]
			// General telemetry registers are read-only.
			desc := SRDescriptor{
				Index:       idx,
				Name:        name,
				PTXName:     ptx,
				ReadOnly:    true,
				S2R:         true,
				S2UR:        true,
				CS2R:        true,
				Status:      StatusHardwarePending,
				Description: describeRegister(name, ptx),
			}
			srTable[i] = desc
			byName[name] = desc
			if ptx != "" {
				byName[ptx] = desc
			}
		}
	})
}

func describeRegister(name, ptx string) string {
	switch {
	case strings.HasPrefix(name, "SR_PM"):
		return "Hardware performance monitor counter"
	case strings.HasPrefix(name, "SR_SNAP_PM"):
		return "Hardware performance monitor counter snapshot"
	case strings.HasPrefix(name, "SR_TID"):
		return "Thread identifier coordinate"
	case strings.HasPrefix(name, "SR_CTAID"):
		return "Block (CTA) identifier coordinate"
	case strings.Contains(name, "CLOCK"):
		return "Hardware cycle counter / clock"
	case strings.Contains(name, "GLOBALTIMER"):
		return "Global synchronized nanosecond hardware timer"
	case strings.Contains(name, "MASK"):
		return "Active lane predicate bitmask"
	case name == "SR_LANEID":
		return "Warp lane index [0..31]"
	case name == "SRZ":
		return "Special zero register (reads as 0)"
	case name == "SR_VIRTUALSMID":
		return "Virtual Streaming Multiprocessor ID"
	case name == "SR_SMEMSZ":
		return "Shared memory capacity in bytes"
	default:
		if ptx != "" {
			return fmt.Sprintf("PTX accessible register (%s)", ptx)
		}
		return "Internal hardware special register"
	}
}

// Table returns the complete 256-entry table of sm_121a special registers.
func Table() [256]SRDescriptor {
	initTable()
	return srTable
}

// LookupByIndex returns the descriptor for special register index.
func LookupByIndex(index uint8) SRDescriptor {
	initTable()
	return srTable[index]
}

// LookupByName returns the descriptor for special register name (SASS or PTX).
func LookupByName(name string) (SRDescriptor, bool) {
	initTable()
	desc, ok := byName[strings.TrimSpace(name)]
	return desc, ok
}

// AuditPTXSpecialRegisters maps all PTX special registers to their SASS SR descriptors.
func AuditPTXSpecialRegisters() map[string]SRDescriptor {
	initTable()
	result := make(map[string]SRDescriptor, len(ptxMapping))
	for ptx, idx := range ptxMapping {
		result[ptx] = srTable[idx]
	}
	return result
}
