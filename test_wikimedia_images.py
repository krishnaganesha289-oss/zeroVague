from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import wikimedia_images


class FakeResponse:
    def __init__(self, body: bytes, content_type: str) -> None:
        self.body = body
        self.headers = {"Content-Type": content_type}

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        return self.body if size < 0 else self.body[:size]


class WikimediaImageTests(unittest.TestCase):
    def test_timeout_returns_a_graceful_error(self) -> None:
        with patch(
            "wikimedia_images.urllib.request.urlopen",
            side_effect=TimeoutError,
        ):
            result = wikimedia_images.search_wikimedia_images("Jaguar car brand")

        self.assertEqual(result["images"], [])
        self.assertIn("timed out", result["error"])

    def test_image_result_includes_verified_bytes_and_attribution(self) -> None:
        api_response = {
            "query": {
                "pages": [
                    {
                        "title": "File:Jaguar car.jpg",
                        "imageinfo": [
                            {
                                "thumburl": "https://thumb.wikimedia.org/thumb.jpg",
                                "extmetadata": {
                                    "Artist": {"value": "<a href='/wiki/User:Jane'>Jane Doe</a>"},
                                    "LicenseShortName": {"value": "CC BY-SA 4.0"},
                                    "LicenseUrl": {
                                        "value": "https://creativecommons.org/licenses/by-sa/4.0/"
                                    },
                                },
                            }
                        ],
                    }
                ]
            }
        }
        with patch(
            "wikimedia_images.urllib.request.urlopen",
            side_effect=[
                FakeResponse(json.dumps(api_response).encode("utf-8"), "application/json"),
                FakeResponse(b"verified image bytes", "image/jpeg"),
            ],
        ):
            result = wikimedia_images.search_wikimedia_images("Jaguar car brand")

        self.assertIsNone(result["error"])
        image = result["images"][0]
        self.assertEqual(image["image_bytes"], b"verified image bytes")
        self.assertEqual(image["content_type"], "image/jpeg")
        self.assertEqual(image["author"], "Jane Doe")
        self.assertEqual(image["license"], "CC BY-SA 4.0")
        self.assertEqual(
            image["license_url"],
            "https://creativecommons.org/licenses/by-sa/4.0/",
        )
        self.assertIn("commons.wikimedia.org/wiki/File%3AJaguar_car.jpg", image["source_url"])

    def test_non_image_thumbnail_is_rejected(self) -> None:
        api_response = {
            "query": {
                "pages": [
                    {
                        "title": "File:Not actually an image",
                        "imageinfo": [
                            {"thumburl": "https://upload.wikimedia.org/not-an-image"}
                        ],
                    }
                ]
            }
        }
        with patch(
            "wikimedia_images.urllib.request.urlopen",
            side_effect=[
                FakeResponse(json.dumps(api_response).encode("utf-8"), "application/json"),
                FakeResponse(b"not an image", "text/html"),
            ],
        ):
            result = wikimedia_images.search_wikimedia_images("test subject")

        self.assertEqual(result["images"], [])
        self.assertIn("verified thumbnails", result["error"])

    def test_thumbnail_hosts_outside_wikimedia_are_not_requested(self) -> None:
        api_response = {
            "query": {
                "pages": [
                    {
                        "title": "File:External URL",
                        "imageinfo": [{"thumburl": "https://example.org/image.jpg"}],
                    }
                ]
            }
        }
        with patch(
            "wikimedia_images.urllib.request.urlopen",
            return_value=FakeResponse(
                json.dumps(api_response).encode("utf-8"),
                "application/json",
            ),
        ) as open_url:
            result = wikimedia_images.search_wikimedia_images("test subject")

        self.assertEqual(result["images"], [])
        self.assertEqual(open_url.call_count, 1)


if __name__ == "__main__":
    unittest.main()
