"""HTTP client for SEC EDGAR and the local Ollama server.

SEC requests share one rate limiter (default 8 per second; the SEC allows at most 10), retry with
growing waits on temporary errors (429 and 5xx responses, timeouts), and send the contact string the
SEC asks for from SEC_USER_AGENT. Pass `transport` to replay saved responses in tests.

Environment:
  SEC_USER_AGENT             "Your Name your.email@example.com" (the SEC asks for real contact details)
  SEC_REQUESTS_PER_SECOND    default 8
  OLLAMA_BASE_URL            default http://127.0.0.1:11434
"""

import asyncio
import os
from typing import Optional

import httpx

from agent.algorithms import TokenBucket

DEFAULT_USER_AGENT = "SEC-Dashboard research@example.com"
RETRY_STATUSES = {429, 500, 502, 503, 504}
_shared_limiter = TokenBucket(rate=float(os.getenv("SEC_REQUESTS_PER_SECOND", 8)))


def ollama_base_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")


class SECClient:
    BASE_URL = "https://data.sec.gov"
    EDGAR_URL = "https://efts.sec.gov"
    SEC_GOV = "https://www.sec.gov"

    def __init__(self, transport: Optional[httpx.AsyncBaseTransport] = None, limiter: Optional[TokenBucket] = None,
                 max_attempts: int = 3, backoff_seconds: float = 0.5):
        self.transport = transport
        self.limiter = limiter or _shared_limiter
        self.max_attempts = max_attempts
        self.backoff_seconds = backoff_seconds
        self.requests_made = 0

    @property
    def headers(self) -> dict:
        return {"User-Agent": os.getenv("SEC_USER_AGENT", DEFAULT_USER_AGENT), "Accept-Encoding": "gzip, deflate"}

    async def _get(self, url: str, *, timeout: float = 30, params: Optional[dict] = None,
                   allow_404: bool = False) -> Optional[httpx.Response]:
        for attempt in range(1, self.max_attempts + 1):
            await self.limiter.acquire()
            self.requests_made += 1
            try:
                async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, transport=self.transport) as client:
                    response = await client.get(url, headers=self.headers, params=params)
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt == self.max_attempts:
                    raise
                await asyncio.sleep(self.backoff_seconds * 2 ** (attempt - 1))
                continue
            if response.status_code in RETRY_STATUSES and attempt < self.max_attempts:
                retry_after = response.headers.get("Retry-After", "")
                wait = float(retry_after) if retry_after.isdigit() else self.backoff_seconds * 2 ** (attempt - 1)
                await asyncio.sleep(wait)
                continue
            if allow_404 and response.status_code == 404:
                return None
            response.raise_for_status()
            return response
        return None  # not reached

    async def get_ticker_mapping(self) -> dict:
        return (await self._get(f"{self.SEC_GOV}/files/company_tickers.json")).json()

    async def get_company_submissions(self, cik: str) -> dict:
        return (await self._get(f"{self.BASE_URL}/submissions/CIK{str(cik).zfill(10)}.json")).json()

    async def get_company_submission_file(self, filename: str) -> dict:
        return (await self._get(f"{self.BASE_URL}/submissions/{filename}")).json()

    async def get_company_facts(self, cik: str) -> dict:
        return (await self._get(f"{self.BASE_URL}/api/xbrl/companyfacts/CIK{str(cik).zfill(10)}.json")).json()

    async def get_frames(self, taxonomy: str, tag: str, unit: str, period: str) -> Optional[dict]:
        """One value of a metric for every company in a period, e.g. ("us-gaap", "Revenues", "USD", "CY2024")."""
        response = await self._get(f"{self.BASE_URL}/api/xbrl/frames/{taxonomy}/{tag}/{unit}/{period}.json", allow_404=True)
        return response.json() if response is not None else None

    async def get_filing_document(self, cik: str, accession_number: str, filename: str) -> str:
        clean_accession = accession_number.replace("-", "")
        url = f"{self.SEC_GOV}/Archives/edgar/data/{int(cik)}/{clean_accession}/{filename}"
        return (await self._get(url, timeout=60)).text

    async def get_filing_index(self, cik: str, accession_number: str) -> dict:
        clean_accession = accession_number.replace("-", "")
        response = await self._get(f"{self.SEC_GOV}/Archives/edgar/data/{int(cik)}/{clean_accession}/index.json", allow_404=True)
        return response.json() if response is not None else {}

    async def ask_ollama(self, prompt: str, model: str = "llama3.2") -> dict:
        payload = {"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0.2}, "think": False}
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(f"{ollama_base_url()}/api/generate", json=payload)
            if response.status_code == 400 and "think" in response.text.lower():
                payload.pop("think")  # models without a thinking mode reject the option
                response = await client.post(f"{ollama_base_url()}/api/generate", json=payload)
        response.raise_for_status()
        return response.json()

    async def embed_ollama(self, text: str, model: str = "nomic-embed-text") -> list[float]:
        async with httpx.AsyncClient(timeout=45) as client:
            response = await client.post(f"{ollama_base_url()}/api/embeddings", json={"model": model, "prompt": text})
        response.raise_for_status()
        return response.json().get("embedding", [])

    async def embed_batch(self, texts: list[str], model: str = "nomic-embed-text") -> list[list[float]]:
        """Embed many texts in one request (Ollama's /api/embed); falls back to one request per text."""
        if not texts:
            return []
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(f"{ollama_base_url()}/api/embed", json={"model": model, "input": texts})
        if response.status_code == 404:
            return [await self.embed_ollama(t, model) for t in texts]
        response.raise_for_status()
        return response.json().get("embeddings", [])

    async def search_full_text(self, query: str, form_type: str = "10-K") -> dict:
        params = {"q": query, "dateRange": "custom", "startdt": "2020-01-01", "forms": form_type}
        try:
            response = await self._get(f"{self.EDGAR_URL}/efts/v1/efts/hits.json", params=params, allow_404=True)
        except httpx.HTTPError:
            response = None
        return response.json() if response is not None else {"hits": {"hits": []}}
