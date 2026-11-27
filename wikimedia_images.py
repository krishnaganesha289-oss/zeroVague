"""Small, attribution-preserving Wikimedia Commons image search for the demo."""

from __future__ import annotations

import html
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any
from urllib.parse import urlparse


_API_URL = "https://commons.wikimedia.org/w/api.php"
_USER_AGENT = "zeroVagueMentorDemo/1.0"
_MAX_API_BYTES = 1_000_000
_MAX_IMAGE_BYTES = 2_000_000


def _plain_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    decoded = html.unescape(value)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]*>", " ", decoded)).strip()


def _metadata_value(metadata: dict[str, Any], key: str) -> str:
    value = metadata.get(key)
    if isinstance(value, dict):
        value = value.get("value", "")
    return _plain_text(value)


def _timeout_error(exc: BaseException) -> bool:
    return isinstance(exc, TimeoutError) or (
        isinstance(exc, urllib.error.URLError)
        and isinstance(exc.reason, TimeoutError)
    )


def search_wikimedia_images(
    query: str,
    limit: int = 3,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Return verified thumbnail bytes and Commons attribution for a topic."""
    topic = " ".join(query.split())[:160]
    if not topic:
        return {"images": [], "error": "Enter a topic before searching Wikimedia Commons."}

    params = urllib.parse.urlencode(
        {
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "generator": "search",
            "gsrnamespace": 6,
            "gsrsearch": f"filetype:bitmap {topic}",
            "gsrlimit": max(1, min(limit, 5)),
            "prop": "imageinfo",
            "iiprop": "url|mime|extmetadata",
            "iiurlwidth": 640,
        }
    )
    request = urllib.request.Request(
        f"{_API_URL}?{params}",
        headers={"Accept": "application/json", "User-Agent": _USER_AGENT},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read(_MAX_API_BYTES + 1)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        message = (
            "Wikimedia Commons image search timed out."
            if _timeout_error(exc)
            else "Wikimedia Commons could not be reached."
        )
        return {"images": [], "error": message}

    if len(payload) > _MAX_API_BYTES:
        return {"images": [], "error": "Wikimedia Commons returned an oversized search response."}
    try:
        data = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {"images": [], "error": "Wikimedia Commons returned an invalid search response."}

    pages = data.get("query", {}).get("pages", []) if isinstance(data, dict) else []
    if not isinstance(pages, list):
        return {"images": [], "error": "Wikimedia Commons returned an invalid image list."}

    images: list[dict[str, Any]] = []
    thumbnail_timed_out = False
    for page in pages:
        if not isinstance(page, dict):
            continue
        image_info = page.get("imageinfo")
        if not isinstance(image_info, list) or not image_info or not isinstance(image_info[0], dict):
            continue
        info = image_info[0]
        thumbnail_url = info.get("thumburl") or info.get("url")
        if not isinstance(thumbnail_url, str):
            continue
        thumbnail_parts = urlparse(thumbnail_url)
        if (
            thumbnail_parts.scheme != "https"
            or thumbnail_parts.hostname not in {
                "thumb.wikimedia.org",
                "upload.wikimedia.org",
            }
        ):
            continue

        image_request = urllib.request.Request(
            thumbnail_url,
            headers={"Accept": "image/*", "User-Agent": _USER_AGENT},
        )
        try:
            with urllib.request.urlopen(image_request, timeout=timeout) as response:
                content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
                if not content_type.startswith("image/"):
                    continue
                image_bytes = response.read(_MAX_IMAGE_BYTES + 1)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            thumbnail_timed_out = thumbnail_timed_out or _timeout_error(exc)
            continue

        if not image_bytes or len(image_bytes) > _MAX_IMAGE_BYTES:
            continue

        title = _plain_text(page.get("title", "Wikimedia Commons image"))
        metadata = info.get("extmetadata")
        metadata = metadata if isinstance(metadata, dict) else {}
        page_title = str(page.get("title", "")).replace(" ", "_")
        source_url = "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(
            page_title,
            safe="()_'",
        )
        images.append(
            {
                "title": title,
                "image_bytes": image_bytes,
                "content_type": content_type,
                "author": _metadata_value(metadata, "Artist") or "Not listed in Commons metadata",
                "license": _metadata_value(metadata, "LicenseShortName") or "Not listed",
                "license_url": _metadata_value(metadata, "LicenseUrl"),
                "source_url": source_url,
            }
        )
        if len(images) >= max(1, min(limit, 5)):
            break

    if images:
        return {"images": images, "error": None}
    if thumbnail_timed_out:
        return {"images": [], "error": "Wikimedia Commons thumbnail retrieval timed out."}
    return {"images": [], "error": "No usable, verified thumbnails were found on Wikimedia Commons."}
