import unittest
from fractions import Fraction

import numpy as np

from homr.image_utils import crop_image_padded
from homr.music_xml.tokens import reconcile_time_signature_tokens, time_signature_of
from homr.point_mapping import undo_crop
from homr.staff_parsing import _clean_up_voice
from homr.transformer.vocabulary import EncodedSymbol, remove_duplicated_symbols
from homr.triplet_restoration import restore_unmarked_triplets


def _sym(rhythm: str, pitch: str = "C4", pos: str = "upper") -> EncodedSymbol:
    return EncodedSymbol(rhythm, pitch, position=pos)


def _chord(*syms: EncodedSymbol) -> list[EncodedSymbol]:
    out: list[EncodedSymbol] = []
    for i, s in enumerate(syms):
        if i > 0:
            out.append(EncodedSymbol("chord"))
        out.append(s)
    return out


class TestPost34Repairs(unittest.TestCase):
    def test_crop_image_padded_preserves_shape_and_coordinate_roundtrip(self) -> None:
        img = np.full((100, 200), 40, dtype=np.uint8)
        cropped, top_left = crop_image_padded(img, -10, -20, 210, 140)
        self.assertEqual(cropped.shape, (160, 220))
        self.assertEqual(top_left.tolist(), [-10, -20])
        # Out-of-bounds margins are white-padded (255); interior preserves source ink (40).
        self.assertTrue(np.all(cropped[:20, :] == 255))
        self.assertTrue(np.all(cropped[120:, :] == 255))
        self.assertTrue(np.all(cropped[:, :10] == 255))
        self.assertTrue(np.all(cropped[:, 210:] == 255))
        self.assertTrue(np.all(cropped[20:120, 10:210] == 40))
        # Coordinate round-trip via undo_crop.
        back = undo_crop(*top_left)
        self.assertEqual(back((10.0, 20.0)), (0.0, 0.0))
        self.assertEqual(back((15.0, 35.0)), (5.0, 15.0))

    def test_dedup_keeps_shorter_positive_duration_and_preserves_grace(self) -> None:
        # Shared notehead D4 emitted as both note_4 and note_24 on upper: keep note_24
        # so the 16th-triplet chain stays intact.
        syms = [
            _sym("clef_G2", "_", "upper"),
            *(_sym("note_24", "F4", "upper") for _ in range(6)),
            *_chord(_sym("note_4", "D4", "upper"), _sym("note_24", "D4", "upper")),
            *(_sym("note_24", "F4", "upper") for _ in range(5)),
            _sym("barline", "_", "."),
        ]
        cleaned = remove_duplicated_symbols(syms, cleanup_tuplets=False)
        notes = [s for s in cleaned if s.rhythm.startswith("note")]
        self.assertEqual(len(notes), 12)
        self.assertTrue(all(s.rhythm == "note_24" for s in notes))

        # Grace note + main note with identical pitch must not overwrite each other.
        grace_syms = [
            *_chord(_sym("note_16G", "D4", "upper"), _sym("note_4", "D4", "upper")),
            _sym("barline", "_", "."),
        ]
        cleaned_grace = remove_duplicated_symbols(grace_syms, cleanup_tuplets=False)
        grace_rhythms = [s.rhythm for s in cleaned_grace if s.rhythm.startswith("note")]
        self.assertEqual(grace_rhythms, ["note_16G", "note_4"])

    def test_inherited_time_protects_opening_triplets_and_restores_continuation_page(self) -> None:
        # Continuation page in inherited 4/4: bar 1 has explicit 4/4 triplets, bars 2-4 have
        # unmarked 12-eighth triplet bars (plain duration 3/2). Without inherited 4/4,
        # _fix_over_eager_tuplets would strip bar 1's triplets (median=3/2) and bars 2-4
        # would stay 6/4. With inherited_time=("4","4"), bar 1 stays intact and bars 2-4
        # are restored to 4/4 triplets.
        syms: list[EncodedSymbol] = [
            *_chord(_sym("clef_G2", "_", "upper"), _sym("clef_F4", "_", "lower")),
        ]
        # Bar 1: 12 triplet eighths on both staves (duration = 1/1)
        for _ in range(12):
            syms.extend(_chord(_sym("note_12", "G4", "upper"), _sym("note_12", "C3", "lower")))
        syms.append(_sym("barline", "_", "."))
        # Bars 2-4: 12 plain eighths on both staves (unmarked triplets, plain duration = 3/2)
        for _ in range(3):
            for _ in range(12):
                syms.extend(_chord(_sym("note_8", "G4", "upper"), _sym("note_8", "C3", "lower")))
            syms.append(_sym("barline", "_", "."))

        cleaned = _clean_up_voice(syms, inherited_time=("4", "4"))
        note_rhythms = [s.rhythm for s in cleaned if s.rhythm.startswith("note")]
        self.assertEqual(len(note_rhythms), 4 * 24)
        self.assertTrue(all(r == "note_12" for r in note_rhythms))

    def test_inherited_time_does_not_corrupt_plain_shorter_meter_page(self) -> None:
        # Continuation page whose bars are cleanly 3/4 (no triplets): inherited 4/4 must not
        # alter plain 3/4 bars.
        syms: list[EncodedSymbol] = [
            *_chord(_sym("clef_G2", "_", "upper"), _sym("clef_F4", "_", "lower")),
        ]
        for _ in range(4):
            for _ in range(3):
                syms.extend(_chord(_sym("note_4", "E4", "upper"), _sym("note_4", "C3", "lower")))
            syms.append(_sym("barline", "_", "."))

        cleaned = _clean_up_voice(syms, inherited_time=("4", "4"))
        note_rhythms = [s.rhythm for s in cleaned if s.rhythm.startswith("note")]
        self.assertTrue(all(r == "note_4" for r in note_rhythms))

    def test_reconcile_time_signature_downgrades_2bar_additive_grandstaff_section(self) -> None:
        # Additive 6/8 + 4/8 (= 10/8) misread by OCR as timeSignature4/8 for a 2-bar section
        # followed by 9/8: unanimous cross-staff agreement (upper == lower == 5/4) with 0
        # support for 4/8 downgrades timeSignature4/8 -> timeSignature/8, yielding 10/8.
        syms: list[EncodedSymbol] = [
            *_chord(_sym("clef_G2", "_", "upper"), _sym("clef_F4", "_", "lower")),
            _sym("timeSignature4/8", "_", "."),
        ]
        for _ in range(2):
            for _ in range(10):
                syms.extend(_chord(_sym("note_8", "D5", "upper"), _sym("note_8", "G3", "lower")))
            syms.append(_sym("barline", "_", "."))
        syms.append(_sym("timeSignature9/8", "_", "."))
        for _ in range(9):
            syms.extend(_chord(_sym("note_8", "D5", "upper"), _sym("note_8", "G3", "lower")))
        syms.append(_sym("barline", "_", "."))

        reconciled = reconcile_time_signature_tokens(syms)
        ts = [s.rhythm for s in reconciled if s.rhythm.startswith("timeSignature")]
        self.assertEqual(ts, ["timeSignature/8", "timeSignature9/8"])
        self.assertEqual(time_signature_of(ts[0], Fraction(5, 4)), (10, 8))

    def test_reconcile_time_signature_does_not_downgrade_2bar_single_staff(self) -> None:
        # Without cross-staff grand-staff corroboration, a 2-bar section must not downgrade.
        syms: list[EncodedSymbol] = [
            _sym("clef_G2", "_", "upper"),
            _sym("timeSignature4/8", "_", "."),
        ]
        for _ in range(2):
            for _ in range(10):
                syms.append(_sym("note_8", "D5", "upper"))
            syms.append(_sym("barline", "_", "."))

        reconciled = reconcile_time_signature_tokens(syms)
        ts = [s.rhythm for s in reconciled if s.rhythm.startswith("timeSignature")]
        self.assertEqual(ts, ["timeSignature4/8"])

    def test_cross_staff_arpeggio_triplets_restored_in_confirmed_2_4(self) -> None:
        # 2/4 page: bar 1 establishes clean 2/4, bars 2-3 are cross-staff 16th-triplet
        # arpeggios (lower: 3 plain 16ths, upper2: 9 plain 16ths, plus upper accent 8th).
        syms: list[EncodedSymbol] = [
            *_chord(_sym("clef_G2", "_", "upper"), _sym("clef_F4", "_", "lower")),
            _sym("timeSignature2/4", "_", "."),
            *_chord(_sym("note_4", "E5", "upper"), _sym("note_4", "C3", "lower")),
            *_chord(_sym("note_4", "G5", "upper"), _sym("note_4", "G3", "lower")),
            _sym("barline", "_", "."),
        ]
        for _ in range(2):
            for _ in range(3):
                syms.append(_sym("note_16", "C3", "lower"))
            for k in range(9):
                if k == 3:
                    syms.extend(_chord(_sym("note_8", "C6", "upper"), _sym("note_16", "E5", "upper2")))
                else:
                    syms.append(_sym("note_16", "G4", "upper2"))
            syms.append(_sym("barline", "_", "."))

        restored = restore_unmarked_triplets(syms)
        sixteenths = [s.rhythm for s in restored if s.position in ("lower", "upper2") and "16" in s.rhythm]
        triplets = [s.rhythm for s in restored if s.position in ("lower", "upper2") and s.rhythm == "note_24"]
        self.assertEqual(sixteenths, [])
        self.assertEqual(len(triplets), 24)

    def test_simultaneous_two_hand_plain_sixteenths_not_mistaken_for_cross_staff(self) -> None:
        # Simultaneous upper (6 plain 16ths) + lower (6 plain 16ths) in 2/4 are NOT mutually
        # exclusive and must not be turned into cross-staff triplets.
        syms: list[EncodedSymbol] = [
            *_chord(_sym("clef_G2", "_", "upper"), _sym("clef_F4", "_", "lower")),
            _sym("timeSignature2/4", "_", "."),
            *_chord(_sym("note_4", "E5", "upper"), _sym("note_4", "C3", "lower")),
            *_chord(_sym("note_4", "G5", "upper"), _sym("note_4", "G3", "lower")),
            _sym("barline", "_", "."),
        ]
        for _ in range(2):
            for _ in range(6):
                syms.extend(_chord(_sym("note_16", "G4", "upper"), _sym("note_16", "C3", "lower")))
            syms.append(_sym("barline", "_", "."))

        restored = restore_unmarked_triplets(syms)
        triplets = [s for s in restored if s.rhythm == "note_24"]
        self.assertEqual(triplets, [])


if __name__ == "__main__":
    unittest.main()
