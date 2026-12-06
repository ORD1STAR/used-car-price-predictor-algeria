"""Scraper tests: everything runs on saved sample pages, never on the network."""

import json
from pathlib import Path

import pandas as pd
import pytest

from carprice.clean import clean_listings
from carprice.scraper import (
    Blocked,
    PoliteClient,
    ScraperConfig,
    parse_listing_html,
    parse_listing_json,
    scrape,
)

FIXTURES = Path(__file__).parent / "fixtures" / "scraper"
BASE = "https://www.ouedkniss.com"


@pytest.fixture()
def config():
    return ScraperConfig.load()


class FakeSite:
    """Serves canned responses and records request times from a fake clock."""

    def __init__(self, routes, robots="User-agent: *\nDisallow: /private\n"):
        self.routes = {f"{BASE}/robots.txt": [(200, robots)], **routes}
        self.now = 0.0
        self.calls = []

    def fetch(self, url, headers):
        self.calls.append((self.now, url, headers["User-Agent"]))
        responses = self.routes[url]
        return responses.pop(0) if len(responses) > 1 else responses[0]

    def sleep(self, seconds):
        self.now += seconds

    def clock(self):
        return self.now


def client_for(site, config):
    return PoliteClient(config, fetch=site.fetch, sleep=site.sleep, clock=site.clock)


def test_config_enforces_minimum_delay(tmp_path):
    text = (Path(__file__).parent.parent / "scraper.toml").read_text(encoding="utf-8")
    path = tmp_path / "s.toml"
    path.write_text(text.replace("delay_s = 1.5", "delay_s = 0.2"), encoding="utf-8")
    with pytest.raises(ValueError, match="at least 1 second"):
        ScraperConfig.load(path)


def test_parse_json_drops_identity_and_hashes_phone(config):
    rec = parse_listing_json(json.loads((FIXTURES / "listing.json").read_text("utf-8")), config)
    assert rec["title"] == "Volkswagen Golf 7 Highline 2016"
    assert rec["price_raw"] == "385 millions" and rec["wilaya"] == "Alger"
    assert "phone" not in rec and "seller_name" not in rec
    assert len(rec["phone_hash"]) == 16
    assert "Karim" not in json.dumps(rec) and "0550" not in json.dumps(rec)


def test_parse_html_sample(config):
    rec = parse_listing_html((FIXTURES / "listing.html").read_text("utf-8"), config)
    assert rec["brand"] == "Renault" and rec["model"] == "Clio 4"
    assert rec["price_raw"] == "2 650 000 DA" and rec["mileage"] == "87000"
    assert "Samir" not in json.dumps(rec, ensure_ascii=False)


def test_parsed_records_go_through_cleaning(config):
    raw = [
        parse_listing_json(json.loads((FIXTURES / "listing.json").read_text("utf-8")), config),
        parse_listing_html((FIXTURES / "listing.html").read_text("utf-8"), config),
    ]
    clean, _ = clean_listings(pd.DataFrame(raw), 2026)
    assert list(clean["price"]) == [3_850_000, 2_650_000]
    assert list(clean["wilaya"]) == ["Alger", "Oran"]


def test_polite_delay_user_agent_and_robots(config, tmp_path):
    json_body = (FIXTURES / "listing.json").read_text("utf-8")
    site = FakeSite({f"{BASE}/a/1": [(200, json_body)], f"{BASE}/a/2": [(200, json_body)]})
    urls = [f"{BASE}/a/1", f"{BASE}/private/x", f"{BASE}/a/2"]
    stats = scrape(urls, tmp_path / "raw.jsonl", client_for(site, config))
    assert stats == {"ok": 2, "skipped": 1, "blocked": False}
    times = [t for t, _, _ in site.calls]
    assert all(b - a >= config.delay_s for a, b in zip(times, times[1:], strict=False))
    assert all(ua == config.user_agent for _, _, ua in site.calls)
    assert not any("/private/" in url for _, url, _ in site.calls)


def test_retries_with_backoff_then_succeeds(config):
    site = FakeSite({f"{BASE}/a/1": [(503, ""), (429, ""), (200, "{}")]})
    assert client_for(site, config).get(f"{BASE}/a/1") == "{}"
    assert len([c for c in site.calls if c[1].endswith("/a/1")]) == 3


def test_stops_when_blocked(config, tmp_path):
    site = FakeSite({f"{BASE}/a/1": [(403, "")], f"{BASE}/a/2": [(200, "{}")]})
    stats = scrape([f"{BASE}/a/1", f"{BASE}/a/2"], tmp_path / "r.jsonl", client_for(site, config))
    assert stats["blocked"] is True
    assert not any(url.endswith("/a/2") for _, url, _ in site.calls)
    with pytest.raises(Blocked):
        client_for(FakeSite({f"{BASE}/a/1": [(403, "")]}), config).get(f"{BASE}/a/1")


def test_raw_file_is_appended(config, tmp_path):
    out = tmp_path / "r.jsonl"
    for _ in range(2):
        site = FakeSite({f"{BASE}/a/1": [(200, "{}")]})
        scrape([f"{BASE}/a/1"], out, client_for(site, config))
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2
