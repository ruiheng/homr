import unittest

from homr.model import MultiStaff, Staff, StaffPoint
from homr.system_repair import find_missed_grandstaff_merges
from homr.transformer.vocabulary import EncodedSymbol


def _wide_staff(top: float, unit: float = 10.0, width: float = 1000.0) -> Staff:
    return Staff([
        StaffPoint(100.0, [top + unit * i for i in range(5)], 0),
        StaffPoint(100.0 + width, [top + unit * i for i in range(5)], 0),
    ])


class TestMissedGrandstaffBraceRepair(unittest.TestCase):
    def test_repairs_g2_f4_pair_and_skips_vocals_and_ossia(self) -> None:
        grand1 = _wide_staff(100.0).merge(_wide_staff(200.0))  # gap = 60 (6 units)
        grand2 = _wide_staff(400.0).merge(_wide_staff(500.0))
        # Missed brace with wide ledger-line gap = 100 (10 units > 1.5*6, <= 2.0*6)
        u_missed = _wide_staff(700.0)
        l_missed = _wide_staff(840.0)
        staffs = [
            MultiStaff([grand1], []),
            MultiStaff([grand2], []),
            MultiStaff([u_missed], []),
            MultiStaff([l_missed], []),
        ]
        raw = {
            (0, 0): [EncodedSymbol("clef_G2"), EncodedSymbol("clef_F4")],
            (1, 0): [EncodedSymbol("clef_G2"), EncodedSymbol("clef_F4")],
            (2, 0): [EncodedSymbol("clef_G2")],
            (3, 0): [EncodedSymbol("clef_F4")],
        }
        self.assertEqual([(2, 4)], find_missed_grandstaff_merges(staffs, raw))

        # Same-clef vocal pair (G2, G2) must NOT be merged.
        raw_vocal = dict(raw)
        raw_vocal[3, 0] = [EncodedSymbol("clef_G2")]
        self.assertEqual([], find_missed_grandstaff_merges(staffs, raw_vocal))

        # Miniature ossia pair (unit=6.5 < 0.8*10) must NOT be merged.
        ossia_staffs = [
            MultiStaff([grand1], []),
            MultiStaff([grand2], []),
            MultiStaff([_wide_staff(700.0, unit=6.5)], []),
            MultiStaff([_wide_staff(780.0, unit=6.5)], []),
        ]
        self.assertEqual([], find_missed_grandstaff_merges(ossia_staffs, raw))

    def test_repairs_unmerged_two_staff_row(self) -> None:
        staffs = [
            MultiStaff([_wide_staff(100.0).merge(_wide_staff(200.0))], []),
            MultiStaff([_wide_staff(400.0), _wide_staff(500.0)], [], certain=True),
        ]
        raw = {
            (0, 0): [EncodedSymbol("clef_G2"), EncodedSymbol("clef_F4")],
            (1, 0): [EncodedSymbol("clef_G2")],
            (1, 1): [EncodedSymbol("clef_F4")],
        }
        self.assertEqual([(1, 2)], find_missed_grandstaff_merges(staffs, raw))

    def test_repairs_consecutive_missed_braces_on_tight_page(self) -> None:
        # Inter-system gap (70) is only 1.17x intra-grand gap (60), which pre-decode
        # 0.80 ratio rejects; clef confirmation (G2, F4) cleanly pairs both systems.
        grand1 = _wide_staff(100.0).merge(_wide_staff(200.0))  # y=[100..240], gap=60
        grand2 = _wide_staff(310.0).merge(_wide_staff(410.0))  # y=[310..450], gap=60
        u3, l3 = _wide_staff(520.0), _wide_staff(620.0)  # gap=60, next_gap=70
        u4, l4 = _wide_staff(730.0), _wide_staff(830.0)  # gap=60
        staffs = [
            MultiStaff([grand1], []),
            MultiStaff([grand2], []),
            MultiStaff([u3], []),
            MultiStaff([l3], []),
            MultiStaff([u4], []),
            MultiStaff([l4], []),
        ]
        raw = {
            (0, 0): [EncodedSymbol("clef_G2"), EncodedSymbol("clef_F4")],
            (1, 0): [EncodedSymbol("clef_G2"), EncodedSymbol("clef_F4")],
            (2, 0): [EncodedSymbol("clef_G2")],
            (3, 0): [EncodedSymbol("clef_F4")],
            (4, 0): [EncodedSymbol("clef_G2")],
            (5, 0): [EncodedSymbol("clef_F4")],
        }
        self.assertEqual([(2, 4), (4, 6)], find_missed_grandstaff_merges(staffs, raw))


if __name__ == "__main__":
    unittest.main()
