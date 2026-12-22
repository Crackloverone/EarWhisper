"""真实模型加载兼容性回归测试：epoch 文件名与非 ASCII 路径。"""
from __future__ import annotations

import os

import pytest

from backend.asr import _find_transducer_files
from backend.tts import TTSService


def test_find_transducer_files_supports_epoch_names(tmp_path):
    for name in (
        "encoder-epoch-99-avg-1.onnx",
        "decoder-epoch-99-avg-1.onnx",
        "joiner-epoch-99-avg-1.onnx",
        "tokens.txt",
    ):
        (tmp_path / name).write_bytes(b"x")
    files = _find_transducer_files(tmp_path)
    assert files is not None
    enc, dec, joi, tok = files
    assert enc.name == "encoder-epoch-99-avg-1.onnx"
    assert dec.name == "decoder-epoch-99-avg-1.onnx"
    assert joi.name == "joiner-epoch-99-avg-1.onnx"
    assert tok.name == "tokens.txt"


def test_find_transducer_files_prefers_int8(tmp_path):
    for name in (
        "encoder-epoch-99-avg-1.onnx",
        "encoder-epoch-99-avg-1.int8.onnx",
        "decoder-epoch-99-avg-1.onnx",
        "joiner-epoch-99-avg-1.onnx",
        "tokens.txt",
    ):
        (tmp_path / name).write_bytes(b"x")
    files = _find_transducer_files(tmp_path)
    assert files is not None
    assert files[0].name == "encoder-epoch-99-avg-1.int8.onnx"


@pytest.mark.skipif(os.name != "nt", reason="Windows 原生库路径兼容逻辑")
def test_native_root_maps_non_ascii_dir_to_ascii_junction(tmp_path):
    root = tmp_path / "中文模型目录" / "小雅"
    root.mkdir(parents=True)
    (root / "probe.txt").write_text("ok", encoding="utf-8")
    native = TTSService._native_root(root)
    assert str(native).isascii()
    assert (native / "probe.txt").read_text(encoding="utf-8") == "ok"
    # 再调用一次应复用同一个目录联接
    assert TTSService._native_root(root) == native