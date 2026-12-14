"""
Browser Control — lets JARVIS open a real, visible Google Chrome window,
search the web, and read the result pages so it can give a researched answer.

How it works:
  * Selenium + webdriver-manager (free, no API keys). webdriver-manager
    downloads the chromedriver that matches your installed Chrome.
  * The automated window uses its OWN Chrome profile (inside JARVIS_Workspace),
    separate from your personal Chrome profile/logins/history.
  * Search engines are tried in order: DuckDuckGo, then Bing (if DuckDuckGo
    shows a captcha / returns nothing). Result links are unwrapped to the
    real page URLs.
  * The top pages are then downloaded in parallel and only the paragraphs
    relevant to your question are kept (smarts.select_relevant), so the AI
    summarizes real content instead of one-line snippets.
  * The Chrome window is opened once and reused, so later searches are fast.
"""

import base64
import concurrent.futures
import os
import re
import threading
from html.parser import HTMLParser
from urllib.parse import parse_qs, quote_plus, urlparse

import requests

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager

from smarts import select_relevant

_driver = None
_driver_lock = threading.Lock()


# ----------------------------------------------------------------------------
# Chrome window
# ----------------------------------------------------------------------------
def _profile_dir(workspace_dir: str) -> str:
    path = os.path.join(workspace_dir, "chrome_automation_profile")
    os.makedirs(path, exist_ok=True)
    return path


def get_driver(workspace_dir: str):
    """Lazily launches (or reuses) a real, visible Chrome window dedicated to
    JARVIS's own automation profile. Thread-safe."""
    global _driver
    with _driver_lock:
        if _driver is not None:
            try:
                _ = _driver.window_handles  # cheap liveness check
                return _driver
            except Exception:
                _driver = None

        options = Options()
        options.add_argument(f"--user-data-dir={_profile_dir(workspace_dir)}")
        options.add_argument("--start-maximized")
        options.add_argument("--disable-notifications")
        options.add_argument("--no-first-run")
        options.add_argument("--no-default-browser-check")
        options.add_argument("--lang=en-US")
        options.add_experimental_option("excludeSwitches", ["enable-automation"])
        options.add_experimental_option("useAutomationExtension", False)
        # Stop waiting once the DOM is parsed; don't block on ads/images.
        options.page_load_strategy = "eager"

        service = Service(ChromeDriverManager().install())
        _driver = webdriver.Chrome(service=service, options=options)
        return _driver


def close_driver():
    global _driver
    with _driver_lock:
        if _driver is not None:
            try:
                _driver.quit()
            except Exception:
                pass
            _driver = None


# ----------------------------------------------------------------------------
# Result-link cleanup
# ----------------------------------------------------------------------------
def _real_url(href):
    """Unwrap DuckDuckGo (/l/?uddg=) and Bing (/ck/a?u=a1<base64>) redirects."""
    if not href:
        return href
    if href.startswith("//"):
        href = "https:" + href
    try:
        parsed = urlparse(href)
        q = parse_qs(parsed.query)
        if "uddg" in q:
            return q["uddg"][0]
        if "bing.com" in parsed.netloc and "u" in q:
            u = q["u"][0]
            if u.startswith("a1"):
                b64 = u[2:]
                b64 += "=" * (-len(b64) % 4)
                return base64.urlsafe_b64decode(b64).decode("utf-8", errors="ignore")
    except Exception:
        pass
    return href


# ----------------------------------------------------------------------------
# Searching
# ----------------------------------------------------------------------------
def _scrape_ddg(driver, query: str, max_results: int):
    driver.get("https://duckduckgo.com/html/?q=" + quote_plus(query))
    WebDriverWait(driver, 7).until(
        EC.presence_of_element_located((By.CSS_SELECTOR, "div.result, #links, .anomaly-modal__modal"))
    )
    results = []
    for el in driver.find_elements(By.CSS_SELECTOR, "div.result")[: max_results + 4]:
        if "result--ad" in (el.get_attribute("class") or ""):
            continue
        try:
            title_el = el.find_element(By.CSS_SELECTOR, "a.result__a")
            title = title_el.text.strip()
            link = _real_url(title_el.get_attribute("href"))
        except Exception:
            continue
        if not title or not link:
            continue
        try:
            snippet = el.find_element(By.CSS_SELECTOR, ".result__snippet").text.strip()
        except Exception:
            snippet = ""
        results.append({"title": title, "snippet": snippet, "url": link})
        if len(results) >= max_results:
            break
    return results


def _scrape_bing(driver, query: str, max_results: int):
    driver.get("https://www.bing.com/search?setlang=en&q=" + quote_plus(query))
    WebDriverWait(driver, 8).until(
        EC.presence_of_element_located((By.CSS_SELECTOR, "li.b_algo"))
    )
    results = []
    for el in driver.find_elements(By.CSS_SELECTOR, "li.b_algo")[: max_results + 4]:
        try:
            a = el.find_element(By.CSS_SELECTOR, "h2 a")
            title = a.text.strip()
            link = _real_url(a.get_attribute("href"))
        except Exception:
            continue
        if not title or not link:
            continue
        try:
            snippet = el.find_element(By.CSS_SELECTOR, ".b_caption p, .b_lineclamp2, .b_lineclamp3").text.strip()
        except Exception:
            snippet = ""
        results.append({"title": title, "snippet": snippet, "url": link})
        if len(results) >= max_results:
            break
    return results


def web_search(query: str, workspace_dir: str, max_results: int = 6):
    """Search in the real Chrome window. Returns [{title, snippet, url}, ...].
    Raises only if Chrome itself can't start; a blocked/empty engine just
    falls through to the next one."""
    driver = get_driver(workspace_dir)
    for engine in (_scrape_ddg, _scrape_bing):
        try:
            results = engine(driver, query, max_results)
        except Exception as e:
            print(f"[web-search] {engine.__name__} failed: {str(e)[:120]}")
            results = []
        if results:
            return results
    return []


# ----------------------------------------------------------------------------
# Reading the actual pages
# ----------------------------------------------------------------------------
class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg", "iframe"}
    _KEEP = {"p", "li", "h1", "h2", "h3", "h4", "td", "th", "dd", "dt", "blockquote"}

    def __init__(self):
        super().__init__()
        self.skip = 0
        self.keep = 0
        self.cur = []
        self.blocks = []

    def _flush(self):
        text = "".join(self.cur).strip()
        if text:
            self.blocks.append(text)
        self.cur = []

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self.skip += 1
        elif tag in self._KEEP:
            self._flush()
            self.keep += 1

    def handle_endtag(self, tag):
        if tag in self._SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag in self._KEEP:
            self.keep = max(0, self.keep - 1)
            self._flush()

    def handle_data(self, data):
        if self.skip == 0 and self.keep > 0:
            self.cur.append(data)


_SKIP_DOMAINS = ("youtube.com", "youtu.be", "facebook.com", "instagram.com", "tiktok.com",
                 "twitter.com", "x.com", "pinterest.com", "reddit.com/login")
_UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/124.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}


def _fetch_one(url: str, query: str, max_chars: int, timeout: float) -> str:
    if not url or any(d in url for d in _SKIP_DOMAINS) or url.lower().split("?")[0].endswith(".pdf"):
        return ""
    r = requests.get(url, headers=_UA, timeout=timeout)
    if r.status_code != 200 or "html" not in r.headers.get("content-type", "").lower():
        return ""
    html = r.content[:900_000].decode(r.encoding or "utf-8", errors="ignore")
    ex = _TextExtractor()
    ex.feed(html)
    ex._flush()
    return select_relevant(ex.blocks, query, max_chars)


def fetch_page_texts(urls, query: str = "", max_chars: int = 1500, timeout: float = 5.0,
                     overall_timeout: float = 8.0):
    """Download pages in parallel; return {url: the paragraphs most relevant to
    `query`}. Slow, blocked or non-HTML pages are skipped."""
    out = {}
    if not urls:
        return out
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=min(5, len(urls)))
    futs = {pool.submit(_fetch_one, u, query, max_chars, timeout): u for u in urls}
    done, _pending = concurrent.futures.wait(futs, timeout=overall_timeout)
    for f in done:
        try:
            text = f.result()
        except Exception:
            continue
        if text and len(text) > 80:
            out[futs[f]] = text
    pool.shutdown(wait=False, cancel_futures=True)
    return out