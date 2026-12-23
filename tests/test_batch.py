import io
import json
import shutil
import sys
import tempfile
import types
import unittest
import zipfile
import importlib.util
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

if importlib.util.find_spec("edge_tts") is None:
    sys.modules["edge_tts"] = types.ModuleType("edge_tts")

from vocalize import main

HAS_AUDIO = importlib.util.find_spec("soundfile") is not None
SR = 40000


@unittest.skipUnless(HAS_AUDIO, "needs numpy and soundfile")
class BatchTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import soundfile as sf

        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        self.folder = folder
        tone = (np.sin(np.arange(SR // 2) / 10) * 0.3).astype("float32")
        quiet = np.zeros(SR, np.float32)
        self.spoken = []

        async def synthesize(engine, text, voice, rate, base):
            self.spoken.append((text, rate))
            if text == "fail":
                raise RuntimeError("boom")
            return text

        def convert(tts_path, out_wav, req):
            # 0.5 s tone, 1 s pause, 0.5 s tone, padded with 1 s of silence.
            sf.write(out_wav, np.concatenate([quiet, tone, quiet, tone, quiet]), SR)
            return out_wav

        def encode_mp3(wav, mp3):
            shutil.copy(wav, mp3)
            return mp3

        for patcher in (
            patch.object(main, "TMP_DIR", folder),
            patch.object(main.tts_engines, "synthesize", new=synthesize),
            patch.object(main.engine, "resolve_model", return_value=("m.pth", "")),
            patch.object(main.engine, "convert", new=convert),
            patch.object(main.engine, "encode_mp3", new=encode_mp3),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(main.app)

    def post(self, lines, **fields):
        body = {"voice": "en-US-AriaNeural", "model": "m", "lines": lines, **fields}
        return self.client.post("/tts/batch", json=body)

    def seconds(self, data):
        import soundfile as sf

        info = sf.info(io.BytesIO(data))
        return info.frames / info.samplerate

    def test_stitches_lines_in_order_with_the_requested_pauses(self):
        lines = [{"text": "one", "rate": 10, "gap_after": 0.5}, {"text": "two"}]
        response = self.post(lines, export_format="wav")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.spoken, [("one", 10), ("two", 0)])
        # Each line: 1 s of tone + 0.12 s pause + 0.1 s of kept edges.
        self.assertAlmostEqual(
            self.seconds(response.content), 0.06 + 1.22 * 2 + 0.5 + 0.15 + 0.3, delta=0.08
        )
        longer = self.post([{**line, "max_pause": 0.5} for line in lines], export_format="wav")
        self.assertAlmostEqual(
            self.seconds(longer.content) - self.seconds(response.content), 0.76, delta=0.05
        )
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_manifest_marks_where_each_line_lands(self):
        import numpy as np
        import soundfile as sf

        response = self.post(
            [{"text": "one", "gap_after": 0.5}, {"text": "two"}],
            output="zip",
            export_format="wav",
        )
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            audio, rate = sf.read(io.BytesIO(archive.read("m.wav")))
            first, second = json.loads(archive.read("manifest.json"))["lines"]
        self.assertAlmostEqual(first["start"], 0.06, delta=0.001)
        self.assertAlmostEqual(second["start"] - first["end"], 0.5, delta=0.001)
        self.assertAlmostEqual(len(audio) / rate - second["end"], 0.15 + 0.3, delta=0.001)
        gap = audio[int(first["end"] * rate) + 1 : int(second["start"] * rate) - 1]
        self.assertEqual(np.abs(gap).max(), 0)

    def test_zip_holds_the_stitched_file_and_each_line(self):
        for ext in ("wav", "mp3"):
            response = self.post(
                [{"text": "one", "id": "intro"}, {"text": "two"}],
                output="zip",
                export_format=ext,
            )
            self.assertEqual(response.headers["content-type"], "application/zip")
            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                self.assertEqual(
                    archive.namelist(),
                    [f"m.{ext}", f"lines/001_intro.{ext}", f"lines/002.{ext}", "manifest.json"],
                )
                manifest = json.loads(archive.read("manifest.json"))
            self.assertEqual(manifest["file"], f"m.{ext}")
            self.assertEqual(manifest["sample_rate"], SR)
            self.assertEqual([line["id"] for line in manifest["lines"]], ["intro", None])
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_failed_line_is_named_and_leaves_nothing_behind(self):
        response = self.post([{"text": "one"}, {"text": "fail"}])
        self.assertEqual(response.status_code, 500)
        self.assertIn("Line 2", response.json()["detail"])
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_invalid_requests(self):
        for lines, fields in (
            ([], {}),
            ([{"text": ""}], {}),
            ([{"text": "a", "id": "../x"}], {}),
            ([{"text": "a"}], {"output": "tar"}),
            ([{"text": "a"}], {"export_format": "flac"}),
        ):
            self.assertEqual(self.post(lines, **fields).status_code, 422, (lines, fields))


if __name__ == "__main__":
    unittest.main()
