"""Polite listing collector writing raw JSONL.

Rules: honour robots.txt, wait at least `delay_s` between requests, send a
clear user agent, retry with exponential backoff on 429/5xx, stop on 403.
Seller names and phone numbers are never written; phones are hashed.

The site-specific part (URLs, JSON field paths, CSS selectors) lives in
`scraper.toml`, so a layout change means editing config, not code.
"""

import json
import time
import tomllib
import urllib.error
import urllib.request
import urllib.robotparser
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from bs4 import BeautifulSoup

from carprice.filters import hash_phone

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "scraper.toml"


class Blocked(Exception):
    """The site refused us (403); stop instead of retrying."""


@dataclass
class ScraperConfig:
    base_url: str
    user_agent: str
    delay_s: float = 1.5
    max_retries: int = 3
    json_fields: dict[str, str] = field(default_factory=dict)
    html_selectors: dict[str, str] = field(default_factory=dict)

    @staticmethod
    def load(path: str | Path = DEFAULT_CONFIG) -> "ScraperConfig":
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        cfg = ScraperConfig(**data["site"], json_fields=data["json_fields"],
                            html_selectors=data["html_selectors"])  # fmt: skip
        if cfg.delay_s < 1.0:
            raise ValueError("delay_s must be at least 1 second")
        return cfg


Fetch = Callable[[str, dict], tuple[int, str]]


def urllib_fetch(url: str, headers: dict) -> tuple[int, str]:
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as err:
        return err.code, ""


class PoliteClient:
    def __init__(
        self,
        config: ScraperConfig,
        fetch: Fetch = urllib_fetch,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.config, self.fetch, self.sleep, self.clock = config, fetch, sleep, clock
        self._last = None
        self._robots = None

    def _wait_turn(self) -> None:
        if self._last is not None:
            remaining = self.config.delay_s - (self.clock() - self._last)
            if remaining > 0:
                self.sleep(remaining)
        self._last = self.clock()

    def allowed(self, url: str) -> bool:
        if self._robots is None:
            self._wait_turn()
            status, text = self.fetch(
                self.config.base_url.rstrip("/") + "/robots.txt", self._headers()
            )
            self._robots = urllib.robotparser.RobotFileParser()
            self._robots.parse(text.splitlines() if status == 200 else [])
        return self._robots.can_fetch(self.config.user_agent, url)

    def _headers(self) -> dict:
        return {"User-Agent": self.config.user_agent, "Accept": "application/json, text/html"}

    def get(self, url: str) -> str | None:
        """Body of `url`, or None if robots.txt disallows it or retries ran out."""
        if not self.allowed(url):
            return None
        for attempt in range(self.config.max_retries + 1):
            self._wait_turn()
            status, body = self.fetch(url, self._headers())
            if status == 200:
                return body
            if status == 403:
                raise Blocked(url)
            if status in (429, 500, 502, 503, 504) and attempt < self.config.max_retries:
                self.sleep(self.config.delay_s * 2**attempt)
                continue
            return None
        return None


def _dig(obj, path: str):
    for key in path.split("."):
        if isinstance(obj, dict):
            obj = obj.get(key)
        elif isinstance(obj, list) and key.isdigit() and int(key) < len(obj):
            obj = obj[int(key)]
        else:
            return None
    return obj


def _record(values: dict) -> dict:
    """Build the raw record: phone hashed, seller identity dropped."""
    phone = values.pop("phone", None)
    values.pop("seller_name", None)
    values["phone_hash"] = hash_phone(phone)
    return values


def parse_listing_json(obj: dict, config: ScraperConfig) -> dict:
    values = {name: _dig(obj, path) for name, path in config.json_fields.items()}
    return _record(values)


def parse_listing_html(html: str, config: ScraperConfig) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    values = {}
    for name, selector in config.html_selectors.items():
        node = soup.select_one(selector)
        values[name] = node.get_text(" ", strip=True) if node else None
    return _record(values)


def scrape(urls: list[str], out_path: str | Path, client: PoliteClient) -> dict:
    """Fetch each listing URL and append raw records; never overwrites the file."""
    stats = {"ok": 0, "skipped": 0, "blocked": False}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8", newline="\n") as f:
        for url in urls:
            try:
                body = client.get(url)
            except Blocked:
                stats["blocked"] = True
                break
            if body is None:
                stats["skipped"] += 1
                continue
            stripped = body.lstrip()
            if stripped.startswith("{"):
                rec = parse_listing_json(json.loads(body), client.config)
            else:
                rec = parse_listing_html(body, client.config)
            rec.update(url=url, scraped_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["ok"] += 1
    return stats
