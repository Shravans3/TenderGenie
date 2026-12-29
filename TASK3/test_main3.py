import io
import struct
from unittest.mock import patch
import unittest
import zlib

import torch
from fastapi import HTTPException, UploadFile
from PIL import Image, ImageDraw
from starlette.datastructures import Headers

import TASK3.main3 as api
from fashion_model import CLASS_NAMES, REJECT_CLASS_INDEX
from fashion_preprocessing import preprocess_image


def make_upload(contents: bytes, content_type: str = "image/png") -> UploadFile:
    return UploadFile(
        filename="upload.png",
        file=io.BytesIO(contents),
        headers=Headers({"content-type": content_type}),
    )


def make_png(size: tuple[int, int] = (28, 28)) -> bytes:
    image = Image.new("L", size, 0)
    ImageDraw.Draw(image).rectangle(
        (size[0] // 4, size[1] // 4, size[0] * 3 // 4, size[1] * 3 // 4),
        fill=255,
    )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def make_png_with_dimensions(size: tuple[int, int]) -> bytes:
    png = bytearray(make_png())
    png[16:24] = struct.pack(">II", *size)
    png[29:33] = struct.pack(">I", zlib.crc32(png[12:29]))
    return bytes(png)


class RejectModel(torch.nn.Module):
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        logits = torch.full((image.shape[0], len(CLASS_NAMES)), -8.0)
        logits[:, REJECT_CLASS_INDEX] = 8.0
        return logits


class PreprocessingTests(unittest.TestCase):
    def test_exif_rotation_is_applied(self) -> None:
        image = Image.new("L", (50, 30), 0)
        ImageDraw.Draw(image).rectangle((30, 10, 39, 13), fill=255)
        exif = image.getexif()
        exif[274] = 6
        image.info["exif"] = exif.tobytes()

        result = preprocess_image(image)
        bounds = result.point(lambda value: 255 if value > 16 else 0).getbbox()

        self.assertIsNotNone(bounds)
        assert bounds is not None
        self.assertGreater(bounds[3] - bounds[1], bounds[2] - bounds[0])

    def test_transparent_black_object_and_light_background_are_normalized(self) -> None:
        image = Image.new("RGBA", (28, 28), (0, 0, 0, 0))
        ImageDraw.Draw(image).rectangle((8, 8, 19, 19), fill=(0, 0, 0, 255))

        result = preprocess_image(image)

        self.assertEqual(result.getpixel((0, 0)), 0)
        self.assertGreater(result.getpixel((14, 14)), 200)

    def test_cropped_object_is_padded_and_centered(self) -> None:
        image = Image.new("L", (60, 40), 0)
        ImageDraw.Draw(image).rectangle((5, 6, 10, 16), fill=255)

        result = preprocess_image(image)
        bounds = result.getbbox()

        self.assertIsNotNone(bounds)
        assert bounds is not None
        self.assertAlmostEqual((bounds[0] + bounds[2] - 1) / 2, 13.5)
        self.assertAlmostEqual((bounds[1] + bounds[3] - 1) / 2, 13.0)

    def test_light_background_is_inverted(self) -> None:
        image = Image.new("L", (40, 40), 240)
        ImageDraw.Draw(image).rectangle((12, 12, 27, 27), fill=30)

        result = preprocess_image(image)

        self.assertLess(result.getpixel((0, 0)), 30)
        self.assertGreater(result.getpixel((14, 14)), 200)


class PredictionTests(unittest.TestCase):
    def test_reject_class_is_rejected_even_with_high_confidence(self) -> None:
        with patch.object(api, "model", RejectModel()), patch.object(
            api, "MAX_UPLOAD_BYTES", 1024
        ):
            result = api.predict(make_upload(make_png()))

        self.assertEqual(result.label, "Not clothing")
        self.assertFalse(result.accepted)
        self.assertGreater(result.confidence, 0.99)

    def test_bad_png_checksum_returns_400(self) -> None:
        corrupted_png = bytearray(make_png())
        corrupted_png[29:33] = b"\x00\x00\x00\x00"
        with patch.object(api, "model", RejectModel()):
            with self.assertRaises(HTTPException) as raised:
                api.predict(make_upload(bytes(corrupted_png)))

        self.assertEqual(raised.exception.status_code, 400)

    def test_upload_byte_limit_returns_413(self) -> None:
        with patch.object(api, "model", RejectModel()), patch.object(
            api, "MAX_UPLOAD_BYTES", 8
        ):
            with self.assertRaises(HTTPException) as raised:
                api.predict(make_upload(make_png()))

        self.assertEqual(raised.exception.status_code, 413)

    def test_pixel_limit_returns_413(self) -> None:
        with patch.object(api, "model", RejectModel()), patch.object(
            api, "MAX_IMAGE_PIXELS", 100
        ):
            with self.assertRaises(HTTPException) as raised:
                api.predict(make_upload(make_png((28, 28))))

        self.assertEqual(raised.exception.status_code, 413)

    def test_decompression_bomb_returns_413(self) -> None:
        oversized_png = make_png_with_dimensions((20_000, 20_000))
        with patch.object(api, "model", RejectModel()):
            with self.assertRaises(HTTPException) as raised:
                api.predict(make_upload(oversized_png))

        self.assertEqual(raised.exception.status_code, 413)

    def test_api_key_is_required_and_compared(self) -> None:
        with patch.object(api, "API_KEY", "expected-key"):
            with self.assertRaises(HTTPException) as missing:
                api.verify_api_key(None)
            with self.assertRaises(HTTPException) as incorrect:
                api.verify_api_key("wrong-key")
            api.verify_api_key("expected-key")

        self.assertEqual(missing.exception.status_code, 401)
        self.assertEqual(incorrect.exception.status_code, 401)

    def test_missing_api_key_configuration_fails_closed(self) -> None:
        with patch.object(api, "API_KEY", ""):
            with self.assertRaises(HTTPException) as raised:
                api.verify_api_key("anything")

        self.assertEqual(raised.exception.status_code, 503)

    def test_health_reports_model_readiness(self) -> None:
        with patch.object(api, "API_KEY", "expected-key"), patch.object(
            api, "model", RejectModel()
        ):
            self.assertEqual(api.health(), {"status": "ok"})
        with patch.object(api, "model", None):
            with self.assertRaises(HTTPException) as raised:
                api.health()

        self.assertEqual(raised.exception.status_code, 503)

    def test_health_reports_missing_api_key_configuration(self) -> None:
        with patch.object(api, "API_KEY", ""), patch.object(api, "model", RejectModel()):
            with self.assertRaises(HTTPException) as raised:
                api.health()

        self.assertEqual(raised.exception.status_code, 503)


if __name__ == "__main__":
    unittest.main()
