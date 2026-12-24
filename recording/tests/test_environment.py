"""The container provides what the generator and the cutter rely on, and keeps the privacy promise (no network)."""

import socket
from pathlib import Path

import av
import cv2
from PIL import ImageFont

CJK = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def test_h264_encoder_and_decoder_exist():
    # The synthetic recordings are H.264, like a phone's recorder writes them.
    assert av.codec.Codec("libx264", "w").name == "libx264"
    assert av.codec.Codec("h264", "r").name == "h264"


def test_opencv_functions_exist():
    for name in ("phaseCorrelate", "createHanningWindow", "Laplacian", "matchTemplate"):
        assert hasattr(cv2, name), name


def test_traditional_chinese_face_exists():
    font = ImageFont.truetype(str(CJK), 20, index=3)
    assert font.getname() == ("Noto Sans CJK TC", "Regular")


def test_the_container_has_no_network():
    # Personal recordings are read in this container; nothing may leave it.
    try:
        socket.create_connection(("pypi.org", 443), timeout=3)
    except OSError:
        return
    raise AssertionError("the container reached the network")
