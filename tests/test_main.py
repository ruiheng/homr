import fnmatch
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from homr.main import (
    NoStaffDetectedError,
    _protocol_stdout,
    get_all_image_files_in_folder,
    main,
)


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


class TestServeMode(unittest.TestCase):
    def test_serve_mode_handles_multiple_jobs_errors_and_shutdown(self) -> None:
        seen_calls: list[tuple[list[str], bool]] = []

        def fake_run_homr(
            images: list[str],
            _config: object,
            _xml_args: object,
            *,
            merge: bool = True,
        ) -> None:
            seen_calls.append((list(images), merge))
            if images[0].endswith("empty.png"):
                raise NoStaffDetectedError("No staffs found")
            if images[0].endswith("boom.png"):
                raise RuntimeError("corrupt")

        with tempfile.TemporaryDirectory() as tmp:
            ok_img = os.path.join(tmp, "ok.png")
            empty_img = os.path.join(tmp, "empty.png")
            boom_img = os.path.join(tmp, "boom.png")
            for p in (ok_img, empty_img, boom_img):
                with open(p, "wb") as fh:
                    fh.write(b"png")

            req_lines = "\n".join(
                [
                    json.dumps({"id": 1, "images": [ok_img], "perPage": True}),
                    json.dumps({"id": 2, "images": [empty_img], "perPage": True}),
                    json.dumps({"id": 3, "images": [boom_img], "perPage": False}),
                    json.dumps({"cmd": "shutdown"}),
                ]
            ) + "\n"
            fake_in = io.StringIO(req_lines)
            fake_out = io.StringIO()
            with (
                mock.patch("sys.argv", ["homr", "--no-title", "--serve"]),
                mock.patch("sys.stdin", fake_in),
                mock.patch("sys.stdout", fake_out),
                mock.patch("homr.main.download_weights"),
                mock.patch("homr.main.run_homr", side_effect=fake_run_homr),
            ):
                main()

            replies = [json.loads(line) for line in fake_out.getvalue().strip().splitlines()]
            self.assertEqual(replies[0], {"ready": True})
            self.assertEqual(replies[1], {"id": 1, "ok": True, "exitCode": 0})
            self.assertEqual(replies[2]["id"], 2)
            self.assertFalse(replies[2]["ok"])
            self.assertEqual(replies[2]["exitCode"], 2)
            self.assertEqual(replies[3]["id"], 3)
            self.assertFalse(replies[3]["ok"])
            self.assertEqual(replies[3]["exitCode"], 1)
            self.assertEqual(replies[4], {"ok": True, "shutdown": True})
            self.assertEqual(
                seen_calls,
                [([ok_img], False), ([empty_img], False), ([boom_img], True)],
            )

    def test_serve_mode_isolates_os_fd1_from_native_noise_and_download_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ok_img = os.path.join(tmp, "ok.png")
            with open(ok_img, "wb") as fh:
                fh.write(b"png")

            proto_path = os.path.join(tmp, "proto.out")
            err_path = os.path.join(tmp, "err.out")

            def noisy_download(*_args: object, **_kwargs: object) -> None:
                os.write(out_fh.fileno(), b"native download noise\n")
                print("python download noise")

            def noisy_run_homr(
                _images: list[str],
                _config: object,
                _xml_args: object,
                *,
                merge: bool = True,
            ) -> None:
                _ = merge
                os.write(out_fh.fileno(), b"native ort/cv2 noise\n")
                print("python inference noise")

            req_lines = (
                json.dumps({"id": 7, "images": [ok_img], "perPage": True})
                + "\n"
                + json.dumps({"cmd": "shutdown"})
                + "\n"
            )
            with (
                open(proto_path, "w+", encoding="utf-8") as out_fh,
                open(err_path, "w+", encoding="utf-8") as err_fh,
                mock.patch("sys.argv", ["homr", "--no-title", "--serve"]),
                mock.patch("sys.stdin", io.StringIO(req_lines)),
                mock.patch("sys.stdout", out_fh),
                mock.patch("sys.stderr", err_fh),
                mock.patch("homr.main.download_weights", side_effect=noisy_download),
                mock.patch("homr.main.run_homr", side_effect=noisy_run_homr),
            ):
                main()
                out_fh.flush()
                err_fh.flush()
                out_fh.seek(0)
                err_fh.seek(0)
                proto_text = out_fh.read()
                err_text = err_fh.read()

            replies = [json.loads(line) for line in proto_text.strip().splitlines()]
            self.assertEqual(
                replies,
                [
                    {"ready": True},
                    {"id": 7, "ok": True, "exitCode": 0},
                    {"ok": True, "shutdown": True},
                ],
            )
            self.assertIn("native download noise", err_text)
            self.assertIn("python download noise", err_text)
            self.assertIn("native ort/cv2 noise", err_text)
            self.assertIn("python inference noise", err_text)

    def test_serve_mode_reconfigures_non_utf8_stdin_for_unicode_paths(self) -> None:
        seen_images: list[list[str]] = []

        def fake_run_homr(
            images: list[str],
            _config: object,
            _xml_args: object,
            *,
            merge: bool = True,
        ) -> None:
            _ = merge
            seen_images.append(list(images))

        with tempfile.TemporaryDirectory() as tmp:
            cn_dir = os.path.join(tmp, "测试曲谱")
            os.makedirs(cn_dir, exist_ok=True)
            cn_img = os.path.join(cn_dir, "卡农.png")
            with open(cn_img, "wb") as fh:
                fh.write(b"png")

            payload = (
                json.dumps({"id": 9, "images": [cn_img], "perPage": True}, ensure_ascii=False)
                + "\n"
                + json.dumps({"cmd": "shutdown"})
                + "\n"
            ).encode("utf-8")
            gbk_stdin = io.TextIOWrapper(io.BytesIO(payload), encoding="gbk")
            fake_out = io.StringIO()
            with (
                mock.patch("sys.argv", ["homr", "--no-title", "--serve"]),
                mock.patch("sys.stdin", gbk_stdin),
                mock.patch("sys.stdout", fake_out),
                mock.patch("homr.main.download_weights"),
                mock.patch("homr.main.run_homr", side_effect=fake_run_homr),
            ):
                main()

            replies = [json.loads(line) for line in fake_out.getvalue().strip().splitlines()]
            self.assertEqual(
                replies,
                [
                    {"ready": True},
                    {"id": 9, "ok": True, "exitCode": 0},
                    {"ok": True, "shutdown": True},
                ],
            )
            self.assertEqual(seen_images, [[cn_img]])

    def test_protocol_stdout_handles_prematurely_closed_stream(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "out.txt")
            err_path = os.path.join(tmp, "err.txt")
            with (
                open(out_path, "w+", encoding="utf-8") as out_fh,
                open(err_path, "w+", encoding="utf-8") as err_fh,
                mock.patch("sys.stdout", out_fh),
                mock.patch("sys.stderr", err_fh),
            ):
                with _protocol_stdout() as proto_out:
                    proto_out.write('{"ready": true}\n')
                    proto_out.close()
            with open(out_path, encoding="utf-8") as fh:
                self.assertEqual(fh.read(), '{"ready": true}\n')
