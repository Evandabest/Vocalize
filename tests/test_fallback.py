import shutil
import sys
import tempfile
import types
import unittest
import importlib.util
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

if importlib.util.find_spec("edge_tts") is None:
    sys.modules["edge_tts"] = types.ModuleType("edge_tts")

from vocalize import main, tts


class FallbackVoiceTests(unittest.TestCase):
    def test_matches_language_and_gender(self):
        self.assertEqual(tts.fallback_voice("en-US-AndrewNeural"), "am_michael")
        self.assertEqual(tts.fallback_voice("en-GB-SoniaNeural"), "bf_emma")
        for none in ("de-DE-KatjaNeural", "fr-FR-HenriNeural", "nope"):
            self.assertIsNone(tts.fallback_voice(none), none)


class FallbackRequestTests(unittest.TestCase):
    def setUp(self):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        self.calls = []

        async def synthesize(engine, text, voice, rate, base):
            self.calls.append((engine, voice, text))
            if engine == "edge" and text == "two":
                raise RuntimeError("403")
            return text

        def convert(tts_path, out_wav, req):
            Path(out_wav).write_bytes(b"audio")
            return out_wav

        def stitch(takes, out_path):
            Path(out_path).write_bytes(b"audio")
            return [(0, 1)] * len(takes)

        for patcher in (
            patch.object(main, "TMP_DIR", folder),
            patch.object(main.tts_engines, "synthesize", new=synthesize),
            patch.object(main.engine, "resolve_model", return_value=("m.pth", "")),
            patch.object(main.engine, "convert", new=convert),
            patch.object(main, "stitch", new=stitch),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(main.app)

    def post(self, path="/tts", **fields):
        body = {"voice": "en-US-AndrewNeural", "model": "m", "export_format": "wav", **fields}
        return self.client.post(path, json=body)

    def test_failed_edge_request_uses_kokoro(self):
        response = self.post(text="two")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["x-tts-engine"], "kokoro")
        self.assertEqual(self.calls[-1], ("kokoro", "am_michael", "two"))
        self.assertEqual(self.post(text="one").headers["x-tts-engine"], "edge")

    def test_fallback_can_be_chosen_or_turned_off(self):
        self.post(text="two", fallback_voice="am_onyx")
        self.assertEqual(self.calls[-1], ("kokoro", "am_onyx", "two"))
        response = self.post(text="two", fallback=False)
        self.assertEqual(response.status_code, 500)
        self.assertIn("403", response.json()["detail"])
        self.assertEqual(self.post(text="one", fallback_voice="nope").status_code, 422)

    def test_batch_redoes_every_line_with_kokoro(self):
        response = self.post("/tts/batch", lines=[{"text": "one"}, {"text": "two"}])
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["x-tts-engine"], "kokoro")
        self.assertEqual(
            self.calls[-2:], [("kokoro", "am_michael", "one"), ("kokoro", "am_michael", "two")]
        )


if __name__ == "__main__":
    unittest.main()
