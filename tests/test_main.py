import fnmatch
import os
import tempfile
import unittest
from unittest import mock

from homr.main import get_all_image_files_in_folder, main


class TestGetAllImageFilesInFolder(unittest.TestCase):
    def test_case_insensitive_file_system_returns_each_file_once(self) -> None:
        folder = "folder"
        files = [os.path.join(folder, name) for name in ["a.png", "b.PNG", "c.jpg"]]

        def case_insensitive_glob(pattern: str, recursive: bool = False) -> list[str]:
            extension = pattern.rsplit(".", 1)[-1].lower()
            return [f for f in files if fnmatch.fnmatch(f.lower(), f"*.{extension}")]

        with mock.patch("homr.main.glob.glob", side_effect=case_insensitive_glob):
            self.assertEqual(get_all_image_files_in_folder(folder), files)


class TestExitCode(unittest.TestCase):
    def test_failed_image_exits_with_error(self) -> None:
        with (
            tempfile.NamedTemporaryFile(suffix=".png") as image,
            mock.patch("sys.argv", ["homr", "--no-title", image.name]),
            mock.patch("homr.main.download_weights"),
            mock.patch("homr.main.process_image", side_effect=Exception("No noteheads found")),
            self.assertRaises(SystemExit) as exit_info,
        ):
            main()
        self.assertEqual(exit_info.exception.code, 1)


class TestPerPageMode(unittest.TestCase):
    def test_per_page_inherits_time_signatures_without_merging(self) -> None:
        sample_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<score-partwise version="4.0"><part id="P1"><measure number="1">'
            "<attributes><time><beats>3</beats><beat-type>4</beat-type></time></attributes>"
            "</measure></part></score-partwise>"
        )
        seen_inherited: list[object] = []

        def fake_process(
            image_path: str,
            _config: object,
            _args: object,
            inherited_times: object = None,
        ) -> str:
            seen_inherited.append(inherited_times)
            out_path = os.path.splitext(image_path)[0] + ".musicxml"
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(sample_xml)
            return out_path

        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "p01.png")
            p2 = os.path.join(tmp, "p02.png")
            for p in (p1, p2):
                with open(p, "wb") as fh:
                    fh.write(b"png")
            with (
                mock.patch("sys.argv", ["homr", "--no-title", "--per-page", p1, p2]),
                mock.patch("homr.main.download_weights"),
                mock.patch("homr.main.process_image", side_effect=fake_process),
                mock.patch("homr.main.process_concat") as concat_mock,
            ):
                main()
            self.assertEqual(seen_inherited, [None, [("3", "4")]])
            concat_mock.assert_not_called()
            self.assertTrue(os.path.exists(os.path.join(tmp, "p01.musicxml")))
            self.assertTrue(os.path.exists(os.path.join(tmp, "p02.musicxml")))

    def test_per_page_isolates_single_page_error(self) -> None:
        sample_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<score-partwise version="4.0"><part id="P1"><measure number="1">'
            "<attributes><time><beats>6</beats><beat-type>8</beat-type></time></attributes>"
            "</measure></part></score-partwise>"
        )

        def fake_process(
            image_path: str,
            _config: object,
            _args: object,
            _inherited: object = None,
        ) -> str:
            if image_path.endswith("p01.png"):
                raise RuntimeError("corrupt page")
            out_path = os.path.splitext(image_path)[0] + ".musicxml"
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(sample_xml)
            return out_path

        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "p01.png")
            p2 = os.path.join(tmp, "p02.png")
            for p in (p1, p2):
                with open(p, "wb") as fh:
                    fh.write(b"png")
            with (
                mock.patch("sys.argv", ["homr", "--no-title", "--per-page", p1, p2]),
                mock.patch("homr.main.download_weights"),
                mock.patch("homr.main.process_image", side_effect=fake_process),
            ):
                main()
            self.assertFalse(os.path.exists(os.path.join(tmp, "p01.musicxml")))
            self.assertTrue(os.path.exists(os.path.join(tmp, "p02.musicxml")))

    def test_directory_pdf_forwards_per_page_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = os.path.join(tmp, "score.pdf")
            with open(pdf_path, "wb") as fh:
                fh.write(b"%PDF")
            with (
                mock.patch("sys.argv", ["homr", "--no-title", "--per-page", tmp]),
                mock.patch("homr.main.download_weights"),
                mock.patch("homr.main.render_pdf_to_image", return_value=["p1.png", "p2.png"]),
                mock.patch("homr.main.run_homr") as run_mock,
            ):
                main()
            run_mock.assert_called_once()
            self.assertIs(run_mock.call_args.kwargs["merge"], False)
