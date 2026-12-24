"""Offline translation: sentence splitting, the model downloader, and (if downloaded) the model itself."""
import hashlib
import re

import pytest

from screen_translator import models
from screen_translator.offline import split_sentences


def test_split_sentences():
    assert split_sentences("We have to hurry! The bridge is about to fall.", "en") == [
        "We have to hurry!", "The bridge is about to fall."]
    assert split_sentences("Version 2.4.1 is out. Changes are\napplied immediately.", "en") == [
        "Version 2.4.1 is out.", "Changes are applied immediately."]
    assert split_sentences("Settings", "en") == ["Settings"]
    assert split_sentences("橋が落ちる前に、急いで渡ろう。「本当に？」大丈夫", "ja") == [
        "橋が落ちる前に、急いで渡ろう。", "「本当に？」", "大丈夫"]


def test_model_specs_are_pinned():
    for spec in models.DOWNLOADABLE:
        assert spec.files and spec.size > 100_000_000
        for f in spec.files:
            assert re.fullmatch(r"[0-9a-f]{40}", f.revision)      # a commit, not a branch
            if f.path.endswith((".bin", ".model")):
                assert f.sha256 and len(f.sha256) == 64


class _FakeResponse:
    def __init__(self, data: bytes, status: int):
        self.data, self.status_code = data, status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def iter_content(self, n):
        for i in range(0, len(self.data), 7):
            yield self.data[i:i + 7]


class _FakeSession:
    def __init__(self, files, calls):
        self.files, self.calls = files, calls

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get(self, url, headers=None, stream=False, timeout=None):
        name = url.rsplit("/", 1)[1]
        rng = (headers or {}).get("Range")
        self.calls.append((name, rng))
        data = self.files[name]
        if rng:
            return _FakeResponse(data[int(rng[6:-1]):], 206)
        return _FakeResponse(data, 200)


def test_download_resumes_and_verifies(tmp_path, monkeypatch):
    blob, small = b"model-bytes-" * 50, b'{"a": 1}'
    spec = models.ModelSpec("fake", "fake", (
        models.ModelFile("x/y", "0" * 40, "model.bin", len(blob), hashlib.sha256(blob).hexdigest()),
        models.ModelFile("x/y", "0" * 40, "config.json", len(small)),
    ))
    calls = []
    monkeypatch.setattr(models, "models_root", lambda: tmp_path)
    monkeypatch.setattr(models.requests, "Session", lambda: _FakeSession(
        {"model.bin": blob, "config.json": small}, calls))
    # an earlier, interrupted download left part of the big file behind
    (tmp_path / "fake").mkdir()
    (tmp_path / "fake" / "model.bin.part").write_bytes(blob[:100])
    seen = []
    models.download(spec, lambda d, t: seen.append((d, t)))
    assert models.is_installed(spec)
    assert (tmp_path / "fake" / "model.bin").read_bytes() == blob
    assert ("model.bin", "bytes=100-") in calls          # resumed, not restarted
    assert seen[-1] == (spec.size, spec.size)
    # a corrupted download is rejected and removed
    bad = models.ModelSpec("bad", "bad", (models.ModelFile("x/y", "0" * 40, "model.bin", len(blob), "f" * 64),))
    with pytest.raises(models.DownloadError):
        models.download(bad)
    assert not (tmp_path / "bad" / "model.bin").exists() and not (tmp_path / "bad" / "model.bin.part").exists()


def _installed_model():
    for spec in (models.DEFAULT, *models.MODELS.values()):
        if models.is_installed(spec):
            return spec
    pytest.skip("no offline model downloaded (run: python -m screen_translator.models)")


def test_offline_translation_real_model():
    pytest.importorskip("ctranslate2")
    from screen_translator.offline import OfflineTranslator

    tr = OfflineTranslator(_installed_model())
    zh = tr.translate_batch(["Settings", "We have to hurry! The bridge is about to fall."], "en", "zh-TW")
    ja = tr.translate_batch(["橋が落ちる前に、急いで渡ろう。"], "ja", "zh-TW")
    for text in zh + ja:
        assert re.search(r"[\u4e00-\u9fff]", text), text
        assert not re.search(r"[\u3040-\u30ff]", text), text          # no kana left
    assert "设" not in zh[0] and "桥" not in ja[0]                     # Traditional, not Simplified
    en = tr.translate_batch(["我們得快點，橋快要塌了。"], "zh", "en")
    assert re.search(r"[A-Za-z]{3}", en[0])


def test_unsure_short_text_keeps_the_original():
    # Alone, a name or an exclamation makes NLLB invent a sentence ("KOMONA!" -> "現在我們要做些
    # 什麼？"). Such low-scoring outputs are dropped: the original stays on screen.
    pytest.importorskip("ctranslate2")
    from screen_translator.offline import OfflineTranslator

    tr = OfflineTranslator(_installed_model())
    assert tr.translate_batch(["KOMONA!"], "en", "zh-TW") == ["KOMONA!"]
    out = tr.translate_batch(["Where am I?", "Oh shoot, I fell asleep with the window open, again..."], "en", "zh-TW")
    assert "哪" in out[0]
    assert not out[1].startswith(("，", ",")), out[1]


def test_glossary_spoken_lines():
    from screen_translator import glossary

    conv = lambda t, profile: t   # noqa: E731
    look = lambda t, src="ja": glossary.lookup(t, src, "zh-TW", conv)   # noqa: E731
    assert look("ええっ？!!") == "咦咦？！！"
    assert look("あれ、しまった") == "咦，糟了"
    assert look("…でも？") == "…可是？"
    assert look("待って！") == "等等！"
    assert look("Fan-tas-tic!", "en") == "太棒了！"
    assert look("W-wait...", "en") == "等等…"
    assert look("Oh no! Wait!", "en") == "糟了！等等！"
    # A line of speech takes the spoken sense, a bare label the interface one.
    assert look("No!", "en") == "不！" and look("No", "en") == "否"
    assert look("Help!", "en") == "救命！" and look("Help", "en") == "說明"
    assert look("Need help?", "en") == "需要協助嗎？"
    # Only lines made entirely of known phrases.
    assert look("本当に行くの?") is None
    assert look("Wait for me!", "en") is None
    assert look("待って", "en") is None and look("Wait!", "ja") is None


def test_glossary_only_exact_labels():
    from screen_translator import glossary

    conv = lambda t, profile: f"<{profile}:{t}>"   # noqa: E731 - stands in for OpenCC
    assert glossary.lookup("  Community ", "en", "zh-TW", conv) == "社群"
    assert glossary.lookup("PRIVACY & SECURITY", "auto", "zh-TW", conv) == "隱私權與安全性"
    assert glossary.lookup("Settings", "en", "zh-CN", conv) == "<tw2sp:設定>"
    assert glossary.lookup("Join our community", "en", "zh-TW", conv) is None    # longer text: the model
    assert glossary.lookup("Settings", "en", "ja", conv) is None
    assert glossary.lookup("Settings", "ja", "zh-TW", conv) is None


def test_cjk_punctuation():
    from screen_translator.offline import cjk_punctuation

    assert cjk_punctuation("我們必須趕緊!橋不會長久,衛隊就在後面.", "zh-TW") == "我們必須趕緊！橋不會長久，衛隊就在後面。"
    assert cjk_punctuation("版本 2.4.1 (建置 1187)", "zh-TW") == "版本 2.4.1 (建置 1187)"
    assert cjk_punctuation("時間:10:30", "zh-TW") == "時間:10:30"
    assert cjk_punctuation("待って,まだ.", "ja") == "待って、まだ。"
    assert cjk_punctuation("呼...", "zh-TW") == "呼…"
    assert cjk_punctuation("......那為什麼我能看到科莫納?", "zh-TW") == "……那為什麼我能看到科莫納？"
    assert cjk_punctuation("我宣布這場比賽......開幕!", "zh-TW") == "我宣布這場比賽……開幕！"


def test_worker_downloads_model_on_first_use(tmp_path, monkeypatch, qapp):
    """First run: the worker downloads the model, tells the user how it is going, then loads it."""
    from screen_translator import worker as wmod
    from screen_translator.config import Config
    from screen_translator.offline import OfflineTranslator

    spec = models.ModelSpec("fake", "fake", (models.ModelFile("x/y", "0" * 40, "model.bin", 10),))
    monkeypatch.setattr(models, "models_root", lambda: tmp_path)

    def fake_download(s, progress, cancelled):
        progress(5, 10)
        (tmp_path / "fake").mkdir()
        (tmp_path / "fake" / "model.bin").write_bytes(b"0123456789")
        progress(10, 10)

    monkeypatch.setattr(wmod, "download", fake_download)
    monkeypatch.setattr(wmod.time, "monotonic", iter(range(0, 10_000, 5)).__next__)  # 5 s per call
    w = wmod.Worker(Config(), (0, 0, 100, 100))
    w._engine = OfflineTranslator(spec)
    monkeypatch.setattr(w._engine, "load", lambda: None)
    notices, statuses = [], []
    w.notice.connect(notices.append)
    w.status_changed.connect(statuses.append)
    assert w._prepare_model()
    assert notices[0].startswith("第一次使用") and "下載翻譯模型" in notices[0]
    assert any("%" in n for n in notices) and notices[-1].startswith("翻譯模型下載完成")
    assert statuses[-1] == "翻譯中"


def test_local_models(tmp_path):
    import json

    d = tmp_path / "student-x"
    d.mkdir()
    for name, data in (("model.bin", b"m" * 10), ("config.json", b"{}"), ("sentencepiece.bpe.model", b"s" * 5)):
        (d / name).write_bytes(data)
    (tmp_path / "no-info").mkdir()
    (tmp_path / "no-info" / "model.bin").write_bytes(b"x")
    (tmp_path / "incomplete").mkdir()
    (tmp_path / "incomplete" / models.LOCAL_INFO).write_text("{}", encoding="utf-8")
    assert models.local_models(tmp_path) == []          # student-x has no info file yet
    (d / models.LOCAL_INFO).write_text(json.dumps({
        "label": "Student X", "zh_code": "zho_Hant", "sources": ["auto", "en", "ja"],
        "targets": ["zh-TW", "zh-CN"]}), encoding="utf-8")
    [spec] = models.local_models(tmp_path)
    assert (spec.name, spec.label, spec.zh_code) == ("student-x", "Student X", "zho_Hant")
    assert {f.path for f in spec.files} == {"model.bin", "config.json", "sentencepiece.bpe.model"}
    assert spec.size == 17 and spec.supports("ja", "zh-TW") and not spec.supports("zh", "en")


def test_spec_for_falls_back_when_the_model_cant_translate_the_languages(monkeypatch):
    student = models.ModelSpec("student-x", "Student X", (), zh_code="zho_Hant",
                               sources=("auto", "en", "ja"), targets=("zh-TW", "zh-CN"))
    monkeypatch.setitem(models.MODELS, "student-x", student)
    assert models.spec_for("student-x") is student
    assert models.spec_for("student-x", "ja", "zh-TW") is student
    assert models.spec_for("student-x", "en", "ja") is models.DEFAULT
    assert models.spec_for("student-x", "zh", "zh-TW") is models.DEFAULT
    assert models.spec_for("nllb-200-distilled-600M-int8", "zh", "en") is models.NLLB_600M
