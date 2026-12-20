"""Use the configured language for each utterance, including on a warm model."""

import asyncio
import sys
from unittest.mock import MagicMock

import pytest

from freefall.audio import local_speech
from freefall.audio.stt import make_stt
from freefall.config import Config

CANARY = "canary:180m-flash"
PCM = bytes(6400)


@pytest.fixture
def runtime(monkeypatch):
    # A long enough wave for the recognizer, without the optional ONNX dependencies.
    numpy = MagicMock()
    wave = numpy.frombuffer.return_value.astype.return_value.__truediv__.return_value
    wave.__len__.return_value = len(PCM) // 2
    asr = MagicMock()
    asr.load_model.return_value.recognize.return_value = "test"
    monkeypatch.setitem(sys.modules, "numpy", numpy)
    monkeypatch.setitem(sys.modules, "onnx_asr", asr)
    monkeypatch.setitem(sys.modules, "onnxruntime", MagicMock())
    monkeypatch.setattr(local_speech, "_model", None)
    monkeypatch.setattr(local_speech, "problem", lambda _: None)
    monkeypatch.setenv("FREEFALL_SPEECH_LANGUAGE", "en")
    return asr


def recognize(spec, code):
    stt = make_stt(spec, Config(stt_language=code))
    return asyncio.run(stt.transcribe(PCM, local_speech.RATE))


@pytest.mark.parametrize(
    "code,expected", [("fr-FR", "fr"), ("ES", "es"), ("de_DE", "de"), ("auto", "en"), ("ja", "en")]
)
def test_canary_uses_supported_language_or_system_default(runtime, code, expected):
    assert recognize(CANARY, code) == "test"
    assert runtime.load_model.return_value.recognize.call_args.kwargs["language"] == expected


def test_preloaded_model_does_not_keep_another_requests_language(runtime):
    local_speech._run(CANARY, None)
    for code in ("fr", "es", "", "fr"):
        recognize(CANARY, code)
    assert runtime.load_model.call_count == 1
    calls = runtime.load_model.return_value.recognize.call_args_list
    assert [call.kwargs["language"] for call in calls] == ["fr", "es", "en", "fr"]


def test_parakeet_keeps_its_own_language_detection(runtime):
    recognize("parakeet:v3", "fr")
    assert "language" not in runtime.load_model.return_value.recognize.call_args.kwargs


@pytest.mark.parametrize("spec", ["whisper:small", "whisper:turbo"])
@pytest.mark.parametrize("code,expected", [("tr", "tr"), ("tr+en", "tr"), ("en, tr", "en"), ("pt-BR", "pt")])
def test_whisper_is_told_the_language_and_the_first_of_a_mix(runtime, spec, code, expected):
    recognize(spec, code)
    assert runtime.load_model.return_value.recognize.call_args.kwargs["language"] == expected


@pytest.mark.parametrize("spec", ["whisper:small", "whisper:turbo"])
def test_whisper_detects_when_no_language_is_set(runtime, spec):
    recognize(spec, "auto")
    assert "language" not in runtime.load_model.return_value.recognize.call_args.kwargs


def test_whisper_falls_back_to_detection_for_a_code_it_does_not_know(runtime):
    class LanguageNotSupportedError(Exception):
        pass

    def recognize_once(wave, sample_rate, **kw):
        if "language" in kw:
            raise LanguageNotSupportedError(kw["language"])
        return "detected"

    runtime.load_model.return_value.recognize.side_effect = recognize_once
    assert recognize("whisper:turbo", "xx") == "detected"


def test_mixed_setting_for_canary_uses_the_first_code_it_knows(runtime):
    recognize(CANARY, "fr+en")
    assert runtime.load_model.return_value.recognize.call_args.kwargs["language"] == "fr"
