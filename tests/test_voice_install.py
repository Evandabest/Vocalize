import importlib.util
import io
import stat
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests
from fastapi.testclient import TestClient

from vocalize import voice_install

# These tests exercise installation without requiring the audio inference stack.
if importlib.util.find_spec("edge_tts") is None:
    with patch.dict(sys.modules, {"edge_tts": types.ModuleType("edge_tts")}):
        from vocalize import main
else:
    from vocalize import main


URL = "https://huggingface.co/Hazza1/DonaldTrump/resolve/main/Trump.zip#?download=true"


def archive_bytes(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files:
            archive.writestr(name, content)
    return buffer.getvalue()


class VoiceInstallationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.voices = Path(self.temp.name) / "voices"
        for module in (voice_install, main, main.engine):
            patcher = patch.object(module, "VOICES_DIR", self.voices)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(main.app)

    def install(self, files, **body):
        data = archive_bytes(files)

        def download(url, target):
            target.write_bytes(data)

        with patch.object(voice_install, "_download", side_effect=download):
            return self.client.post("/voices", json={"url": URL, **body})

    def test_install_nested_model_and_index_then_discover_and_resolve(self):
        response = self.install([("nested/Trump.pth", b"model"), ("nested/added.index", b"index")])
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(response.json(), {"model": "Trump", "has_index": True})
        self.assertIn("Trump", self.client.get("/voices").json()["models"])
        model, index = main.engine.resolve_model("Trump")
        self.assertEqual(Path(model).read_bytes(), b"model")
        self.assertEqual(Path(index).read_bytes(), b"index")
        self.assertEqual(sorted(p.name for p in Path(self.temp.name).iterdir()), ["voices"])

    def test_custom_name_and_no_index(self):
        response = self.install([("awkward name.pth", b"model")], name="my_voice")
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json(), {"model": "my_voice", "has_index": False})

    def test_duplicate_does_not_overwrite(self):
        self.install([("Trump.pth", b"original")])
        response = self.install([("Trump.pth", b"replacement")])
        self.assertEqual(response.status_code, 409)
        self.assertEqual((self.voices / "Trump" / "Trump.pth").read_bytes(), b"original")

    def test_invalid_archives_leave_no_installed_models(self):
        cases = [
            [("../escape.pth", b"bad")],
            [("/escape.pth", b"bad")],
            [("folder\\escape.pth", b"bad")],
            [("readme.txt", b"no model")],
            [("one.pth", b"1"), ("two.pth", b"2")],
            [("one.pth", b"1"), ("one.index", b"a"), ("two.index", b"b")],
            [("empty.pth", b"")],
        ]
        link = zipfile.ZipInfo("link.pth")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        cases.append([(link, b"target")])
        for files in cases:
            with self.subTest(files=files):
                response = self.install(files)
                self.assertEqual(response.status_code, 400, response.text)
                self.assertEqual(list(self.voices.iterdir()), [])

    def test_invalid_zip(self):
        with patch.object(voice_install, "_download", side_effect=lambda url, path: path.write_bytes(b"not a zip")):
            self.assertEqual(self.client.post("/voices", json={"url": URL}).status_code, 400)

    def test_expanded_size_limit(self):
        with patch.object(voice_install, "MAX_EXTRACTED_BYTES", 2):
            response = self.install([("Trump.pth", b"large")])
        self.assertEqual(response.status_code, 413)

    def test_request_validation(self):
        for body in ({}, {"url": URL, "name": "../escape"}, {"url": URL, "name": ""}):
            self.assertEqual(self.client.post("/voices", json=body).status_code, 422)
        for url in ("http://huggingface.co/model.zip", "https://localhost/model.zip", "https://huggingface.co.evil.test/model.zip", "https://[invalid/model.zip"):
            self.assertEqual(self.client.post("/voices", json={"url": url}).status_code, 400)

    def test_download_redirect_and_fragment_removal(self):
        redirect = MagicMock(status_code=302, headers={"Location": "https://cas-bridge.xethub.hf.co/archive"})
        final = MagicMock(status_code=200)
        final.iter_content.return_value = [b"archive"]
        session = MagicMock()
        session.get.side_effect = [self.response_context(redirect), self.response_context(final)]
        with patch.object(voice_install.requests, "Session") as factory:
            factory.return_value.__enter__.return_value = session
            destination = Path(self.temp.name) / "download"
            voice_install._download(URL, destination)
        self.assertEqual(destination.read_bytes(), b"archive")
        self.assertEqual(session.get.call_args_list[0].args[0], URL.split("#")[0])
        self.assertFalse(session.get.call_args.kwargs["allow_redirects"])

    @staticmethod
    def response_context(response):
        context = MagicMock()
        context.__enter__.return_value = response
        return context

    def test_unsafe_redirect_and_download_size(self):
        for response, expected in [
            (MagicMock(status_code=302, headers={"Location": "https://127.0.0.1/private"}), 400),
            (MagicMock(status_code=200), 413),
        ]:
            response.iter_content.return_value = [b"too big"]
            with patch.object(voice_install.requests, "Session") as factory, patch.object(voice_install, "MAX_DOWNLOAD_BYTES", 2):
                factory.return_value.__enter__.return_value.get.return_value = self.response_context(response)
                with self.assertRaises(voice_install.VoiceInstallError) as caught:
                    voice_install._download(URL, Path(self.temp.name) / "download")
            self.assertEqual(caught.exception.status_code, expected)

    def test_network_failure_returns_bad_gateway(self):
        with patch.object(voice_install.requests, "Session") as factory:
            factory.return_value.__enter__.return_value.get.side_effect = requests.Timeout()
            response = self.client.post("/voices", json={"url": URL})
        self.assertEqual(response.status_code, 502)
        self.assertEqual(list(self.voices.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
