"""
Cache-First Lead Generation Proxy
A FastAPI application that caches Wiza API results to reduce costs.
"""

import asyncio
from contextlib import asynccontextmanager
import base64
import contextvars
import hashlib
import hmac
import json
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Optional
from urllib.parse import quote

import anthropic
import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator, Field, AliasChoices
from pydantic_settings import BaseSettings
from sqlalchemy.exc import IntegrityError
from sqlalchemy import BigInteger, Column, String, Text, DateTime, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase


# =============================================================================
# Configuration
# =============================================================================

class Settings(BaseSettings):
    database_url: str
    wiza_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    # Prospecting data providers. Every one with a key configured is walked,
    # in PROVIDER_ORDER — see provider_chain. Adding a key adds a leg; removing
    # one drops that leg and nothing else.
    #
    # The order lives in PROVIDER_ORDER and nowhere else, and it is by cost and
    # capability rather than preference: legs that return masked contacts and
    # charge on reveal come first, because that is how the app bills, and Wiza
    # sits last because its list workflow spends an email credit per search.
    bytemine_api_key: Optional[str] = None
    coldiq_api_key: Optional[str] = None
    getleads_api_key: Optional[str] = None
    crustdata_api_key: Optional[str] = None
    # treg is an all-in-one tool catalog. We use only its routed lead-gen
    # endpoints, while treg itself chooses among the eligible upstream tools.
    # Keep this org-scoped token on the backend: it pays for every customer.
    findymail_api_key: Optional[str] = None
    fiber_api_key: Optional[str] = None
    contactout_api_key: Optional[str] = None
    moltsets_api_key: Optional[str] = None
    enrichso_api_key: Optional[str] = None
    # Monid is a router with a wallet, not a data provider: one key reaches
    # Apollo, ContactOut and Hunter through a single balance. See the Monid
    # section for which tools are routed through it and which deliberately are
    # not.
    # RouterGrowth is the second router here. Its capabilities are routed
    # across several providers with failover inside one call, which is why it
    # fronts verification and people search rather than sitting behind them.
    routergrowth_api_key: Optional[str] = None
    monid_api_key: Optional[str] = None
    # Corrections to the Monid tool table, as JSON mapping a logical name to
    # "provider:endpoint". The live catalog could not be reached from the
    # machine that wrote that table, so this is the knob that fixes a wrong id
    # without a deploy. GET /monid/catalog prints the live spelling.
    monid_endpoint_overrides: Optional[str] = None
    treg_token: Optional[str] = None
    treg_org_id: Optional[str] = None
    treg_base_url: str = "https://treg.to"
    # Used only when the caller has neither X-Customer-ID nor an authenticated
    # identity. Prefer setting this to the product/account slug in server-to-
    # server deployments. Browser traffic otherwise receives a pseudonymous,
    # stable client identifier so Treg calls are never left unattributed.
    treg_default_customer_id: Optional[str] = None
    # Protects the invoice and budget management endpoints below. It is
    # intentionally separate from TREG_TOKEN so callers never receive treg's
    # credential or team-level balance details.
    billing_admin_key: Optional[str] = None
    # Gates the operator endpoints: the cache dumps, the diagnostics probes and
    # the router catalog. Falls back to BILLING_ADMIN_KEY, so a deployment that
    # already set one is protected without adding a variable.
    admin_api_key: Optional[str] = None
    # Keys accepted on the product endpoints, comma-separated so a new one can
    # be rotated in alongside the old without a window where neither works.
    #
    # UNSET MEANS OPEN, and that is deliberate — see require_api_access. It is
    # the opposite default from the operator endpoints, for a reason explained
    # there.
    api_access_keys: Optional[str] = None
    # Browser origins allowed to call this API, comma-separated. Unset keeps
    # the wildcard, but without credentials — see the CORS block.
    cors_allowed_origins: Optional[str] = None
    search_provider: str = "bytemine"
    # ICP parsing is rule-based by default (no API credits needed). Set
    # USE_LLM_PARSER=true (with ANTHROPIC_API_KEY) to also run the LLM and let it
    # fill any gaps the rules miss.
    use_llm_parser: bool = False
    # Search results older than this are treated as cache misses. Set to 0 to
    # disable search-result caching without dropping the cache table.
    search_cache_ttl_seconds: int = 3600

    class Config:
        env_file = ".env"

    # Credentials arrive from a dashboard's paste box, and a stray space or
    # newline on the end survives the round trip. httpx then refuses to build the
    # header at all — "Illegal header value b'Bearer ciq_live_… '" — so every
    # call to that provider fails, while the key still reads as configured and
    # the provider stays in the chain looking healthy.
    #
    # That is exactly what happened to ColdIQ: one trailing space meant it never
    # returned a single lead, and the email verification that runs through it
    # answered "unknown" for every address, for as long as it had been deployed.
    #
    # This applies to every field rather than a named list. The named list said
    # it "cannot be forgotten by the next one" and was then forgotten by the very
    # next one: GetLeads was added with the same trailing space, failed on every
    # call for the same reason, and the validator did not cover it because nobody
    # went back to add it. A list of fields to protect is a list someone has to
    # remember to extend; "*" is not.
    @field_validator("*", mode="after")
    @classmethod
    def _strip_credential(cls, value):
        return value.strip() if isinstance(value, str) else value

    @property
    def async_database_url(self) -> str:
        url = self.database_url
        if url.startswith("postgres://"):
            url = url.replace("postgres://", "postgresql+asyncpg://", 1)
        elif url.startswith("postgresql://"):
            url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
        return url


settings = Settings()

# How long a single reveal may poll. Under the platform gateway's own request
# budget, with room for the legs that run before it.
WIZA_REVEAL_BUDGET_SECONDS = 35.0

# Reveals that were bought and had not finished when the budget ran out, by the
# identity that asked for them. Wiza charges on start, so abandoning one is
# abandoning a purchase: production shows the same people revealed again at
# 01:50, 01:56, 16:35 and 17:06, buying a fresh reveal each time a user retried.
# Capped because it is a process-local courtesy, not a store — a lost entry costs
# one duplicate reveal, which is what happened on every one of them before.
_wiza_pending_reveals: dict = {}
WIZA_PENDING_REVEAL_CAP = 500

# How long a whole /search may spend walking the chain before the legs it has
# not reached yet are skipped.
#
# A waterfall runs its legs one after another, so one slow leg is not a slow
# leg — it is a slow search, and every provider behind it pays for it. GetLeads
# gives up at 50 seconds and answers 502 at about 60, and the retry its own
# error message asks for costs another 60. Production spent 123 seconds on
# those two attempts before Fiber — which answered in under a second — was
# asked anything at all.
#
# The ceiling that matters is not ours. The platform gateway abandons a request
# somewhere past two minutes and returns an opaque 504 with no body, so the
# user loses the whole page including the legs that had already answered. A
# short page now beats a 504 later.
SEARCH_BUDGET_SECONDS = 75.0

# What the legs behind the current one need. A provider that pages in a loop
# must leave this much of the budget for everyone after it, or one slow leg
# quietly becomes the whole search — which is how a 101-second GetLeads walk
# meant Fiber was never asked.
CHAIN_RESERVE_SECONDS = 20.0

# What GetLeads costs when it gives up: it times out its own search at 50
# seconds and answers at about 60. Used to decide whether a retry can finish.
GETLEADS_TIMEOUT_SECONDS = 60.0

# What is left of that budget, for code deep in a leg that cannot see the walk.
_search_deadline = contextvars.ContextVar("search_deadline", default=None)


def search_seconds_left() -> Optional[float]:
    """Seconds until this search must stop, or None when it is not budgeted."""
    deadline = _search_deadline.get()
    return None if deadline is None else deadline - time.monotonic()

WIZA_BASE = "https://wiza.co/api"
CRUSTDATA_BASE = "https://api.crustdata.com"
CRUSTDATA_VERSION = "2025-11-01"
# Bytemine routes every endpoint through one gateway: the real path and method
# travel in the JSON body rather than the URL.
BYTEMINE_GATEWAY = "https://bvjmtgaxijpyasjtaqiv.supabase.co/functions/v1/api-gateway"
TREG_META_VALUE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")

# Default order, best-fit first. Filtered down to configured providers by
# provider_chain().
# getleads sits ahead of coldiq: it filters on industry, headcount and region
# for real, where coldiq can only rank on them. See build_getleads_filters.
# findymail sits late on purpose. Its search is asynchronous — submit, poll,
# then fetch — so it is the slowest leg by a wide margin, and it bills per
# result found. In a sequential waterfall that makes it the right answer only
# once the fast, cheaper providers have come back empty.
# fiber sits right after getleads: it is the only leg that can express this
# product's whole ICP — title, industry, country and headcount — against
# LinkedIn's own vocabulary, and it pages by cursor rather than offset. It is
# billed per profile returned, like getleads, so it goes after the cheaper
# masked-search providers and ahead of the per-record reveal tools.
# contactout sits with fiber in that same per-profile tier and behind it,
# because fiber is the leg already carrying these searches. It is here at all
# for the one thing only getleads could do before: page forward. Every other
# leg answers the same top rows for the same ICP, so once the seen ledger has
# removed them there is nothing left to show; contactout can walk to the next
# page and find people this searcher has not met.
# moltsets sits ahead of getleads, high in the chain, on three counts that no
# other leg has together. It is billed per *call* rather than per profile, so
# a page of 25 costs what a page of 1 does and a miss costs nothing at all.
# Its search rows arrive with a graded work email already on them, so a hit
# here needs no reveal — where a Bytemine or Fiber row is a masked profile
# that costs a second, dearer call to open. And it pages by offset, so it can
# walk past people this searcher has already seen.
# enrichso leads the order. It is the only leg that can express a region, a
# revenue range or a department at all — every other one refuses those — and
# its headcount bounds are numeric, so a band maps exactly rather than to the
# nearest of theirs. Its search is free for the first 50 filter combinations a
# month and 1 credit a row after that, which is cheaper per row than every leg
# below it. Rows come back masked, so a reveal is still a separate call.
#
# This tuple is the whole order. SEARCH_PROVIDER does not reorder it — see
# provider_chain for what that variable used to do and why it stopped.
# routergrowth sits second. Its people search bills $0.002 a call plus
# $0.000374 a person returned and nothing at all on a miss, which makes it the
# cheapest leg here by a wide margin — a 25-row page costs $0.01135 against
# roughly $0.50 for the same rows from ContactOut. It goes after enrichso only
# because enrichso's first rows are free, and ahead of every leg that bills per
# row returned.
PROVIDER_ORDER = ("enrichso", "routergrowth", "bytemine", "crustdata",
                  "moltsets", "getleads", "fiber", "contactout", "treg",
                  "coldiq", "findymail", "wiza")


def provider_configured(name: str) -> bool:
    """True when this provider has the credentials to be called at all."""
    if name == "bytemine":
        return bool(settings.bytemine_api_key)
    if name == "crustdata":
        return bool(settings.crustdata_api_key)
    if name == "coldiq":
        return bool(settings.coldiq_api_key)
    if name == "getleads":
        return bool(settings.getleads_api_key)
    if name == "treg":
        return bool(settings.treg_token)
    if name == "findymail":
        return bool(settings.findymail_api_key)
    if name == "fiber":
        return bool(settings.fiber_api_key)
    if name == "contactout":
        # Either credential puts this leg in the chain: its own key, or the
        # Monid gateway standing in for it. The direct trial key expired, and
        # a leg that drops out of the chain the moment a key lapses is how a
        # provider silently stops contributing.
        return bool(settings.contactout_api_key) or monid_configured()
    if name == "monid":
        return monid_configured()
    if name == "routergrowth":
        return routergrowth_configured()
    if name == "hunter":
        # Hunter has no key of its own here; it is reached through Monid.
        return monid_configured()
    if name == "moltsets":
        return bool(settings.moltsets_api_key)
    if name == "enrichso":
        return bool(settings.enrichso_api_key)
    if name == "wiza":
        return bool(settings.wiza_api_key)
    return False


def provider_chain() -> list[str]:
    """Providers to try for one search, in PROVIDER_ORDER.

    Every configured provider is walked, in one order, decided in one place.
    No provider is designated: an unset key removes a leg rather than breaking
    the request, and a chain of one behaves exactly like the single-provider
    setup this replaced.

    SEARCH_PROVIDER deliberately does not reorder this. It used to hoist its
    provider to the front, which meant the cost order PROVIDER_ORDER documents
    was decided by an environment variable instead — and since the field
    defaults to "bytemine", every search led with Bytemine even on a Railway
    instance where nobody had set it. That skipped the two cheapest legs in the
    chain: enrichso, whose first 50 filter combinations a month are free, and
    routergrowth, at roughly a fortieth of ContactOut per row. The variable is
    still read, but only to report in /health that a provider someone asked for
    has no key — see provider_state.
    """
    return [p for p in PROVIDER_ORDER if provider_configured(p)]


def linkedin_identity(url) -> Optional[str]:
    """The part of a LinkedIn URL that identifies the person.

    One definition, because "have we shown this person already?" is asked in
    several places and every spelling of the same profile has to answer the
    same: http vs https, with or without www, with or without a trailing slash.
    ColdIQ's search returns https and its enrich returns http for the very same
    person, so a raw string comparison misses.
    """
    text = str(url or "").strip().lower()
    if not text or "linkedin.com/" not in text:
        return None
    return text.rstrip("/").split("linkedin.com/")[-1] or None


def _dedupe_key(lead: dict) -> str:
    """The strongest identity a transformed lead offers.

    Providers overlap — the same person can come back from two of them with
    different field names and different completeness — so merged results are
    deduped on what actually identifies a person, in order of how much it
    proves: a LinkedIn URL, then a work email, then name plus company.
    """
    linkedin = linkedin_identity(lead.get("linkedin_url"))
    if linkedin:
        return "li:" + linkedin
    email = str(lead.get("contact_email") or lead.get("business_email") or "").strip().lower()
    if email:
        return "em:" + email
    name = str(lead.get("contact_name") or "").strip().lower()
    company = str(lead.get("company_name") or "").strip().lower()
    return f"nc:{name}|{company}"


def merge_provider_results(buckets: list, transform_for) -> tuple[list, list, int, dict]:
    """Fold every provider's results into one list.

    Returns (raw_rows, leads, total, cursors). Order is round-robin across the
    providers that returned something rather than one provider's whole page
    followed by another's: a merged page should not be all Bytemine at the top
    just because it is first in the chain.

    A duplicate keeps the copy that arrived first under that ordering, and the
    total is summed across providers less the duplicates removed, so it stays
    consistent with what was actually returned.
    """
    seen: set = set()
    raw_rows: list = []
    leads: list = []
    cursors: dict = {}
    duplicates = 0

    for bucket in buckets:
        if bucket.get("next_cursor"):
            cursors[bucket["provider"]] = bucket["next_cursor"]

    live = [b for b in buckets if b.get("profiles")]
    depth = max((len(b["profiles"]) for b in live), default=0)
    for index in range(depth):
        for bucket in live:
            profiles = bucket["profiles"]
            if index >= len(profiles):
                continue
            raw = profiles[index]
            lead = transform_for(bucket["provider"])(raw)
            key = _dedupe_key(lead)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            raw_rows.append(raw)
            leads.append(lead)

    total = max(sum(int(b.get("total") or 0) for b in buckets) - duplicates, len(leads))
    return raw_rows, leads, total, cursors


def encode_cursors(cursors: dict) -> Optional[str]:
    """Pack per-provider cursors into the one opaque string the API exposes.

    Every provider pages independently, so a merged search has one cursor per
    contributor rather than one overall. Callers keep treating `next_cursor` as
    an opaque token they echo back; only this function and its decoder know it
    carries several.
    """
    live = {name: cur for name, cur in (cursors or {}).items() if cur}
    if not live:
        return None
    raw = json.dumps(live, sort_keys=True).encode()
    return "multi:" + base64.urlsafe_b64encode(raw).decode()


def decode_cursors(cursor: Optional[str], chain: list) -> dict:
    """Unpack a cursor into {provider: cursor}.

    A plain string predates the merged search and can only have come from the
    provider that led the chain, so it is handed to that one alone — giving it
    to every provider would ask each to resume from a position in someone
    else's result set.
    """
    if not cursor:
        return {}
    if cursor.startswith("multi:"):
        try:
            decoded = json.loads(base64.urlsafe_b64decode(cursor[6:]).decode())
            if isinstance(decoded, dict):
                return {k: v for k, v in decoded.items() if isinstance(v, str) and v}
        except Exception as exc:
            print(f"WARNING: unreadable cursor ({exc}) — starting from the first page")
            return {}
    return {chain[0]: cursor} if chain else {}


def provider_state() -> tuple[str, bool]:
    """(provider, degraded) — the leg that leads the chain, and whether a
    provider someone asked for is absent from it.

    `degraded` means the provider SEARCH_PROVIDER names is not in the chain at
    all, because its key is missing. That is worth reporting: a key that lapses
    removes a leg silently, and the only other way to notice is to read the
    logs or wonder why results thinned out.

    It is deliberately not "the provider asked for is not leading". In a
    waterfall every configured leg runs, so a provider that is present but not
    first is doing its job, not degrading. Under the old hoist the two readings
    could not disagree — a configured preferred provider was always the head —
    so this is the same signal, stated in terms that survive the chain no
    longer having a designated leader.
    """
    chain = provider_chain()
    preferred = (settings.search_provider or PROVIDER_ORDER[0]).strip().lower()
    head = chain[0] if chain else "none"
    return head, preferred not in chain


def active_provider() -> str:
    """Which data provider to use for this request."""
    return provider_state()[0]


def provider_degraded() -> bool:
    """True when we fell back to Wiza because Crustdata has no key configured."""
    return provider_state()[1]


# =============================================================================
# Wiza Filter Mappings
# =============================================================================

# Our seniority keys -> Wiza job_title_level enum.
# Valid values (per Wiza prospect-search docs): CXO, VP, Director, Manager,
# Senior, Entry, Owner, Partner, Training, Unpaid.
SENIORITY_MAP = {
    "entry":    "Entry",
    "training": "Training",
    "intern":   "Entry",
    "junior":   "Entry",     # Wiza has no "Junior" level; Entry is closest
    "senior":   "Senior",
    "manager":  "Manager",
    "head":     "Manager",
    "director": "Director",
    "partner":  "Partner",
    "vp":       "VP",
    "c_suite":  "CXO",
    "cxo":      "CXO",
    "owner":    "Owner",
    "founder":  "Owner",     # Wiza has no "Founder" level; Owner is closest
}

# Our size keys -> Wiza company_size values (Wiza uses same range strings)
COMPANY_SIZE_MAP = {
    "1-10":       ["1-10"],
    "11-50":      ["11-50"],
    "51-200":     ["51-200"],
    "201-500":    ["201-500"],
    "501-1000":   ["501-1000"],
    "1001-5000":  ["1001-5000"],
    "5001-10000": ["5001-10000"],
    "10001+":     ["10001+"],
}

# Buyer intent -> Wiza funding_stage.v values (valid: pre_seed, seed, series_a,
# series_b, series_c, series_d, series_e-j, other). IPO and Mergers aren't
# funding stages — they map to company_type / funding_type instead (see
# build_wiza_filters).
INTENT_TO_FUNDING = {
    "Funding":    ["pre_seed", "seed", "series_a", "series_b", "series_c",
                   "series_d", "series_e-j"],
    "Investment": ["seed", "series_a", "series_b"],
}

# Company revenue buckets (lo inclusive, hi exclusive) -> Wiza revenue enum.
REVENUE_BUCKETS = [
    (0,        1_000_000,   "$0-$1M"),
    (1_000_000, 10_000_000, "$1M-$10M"),
    (10_000_000, 25_000_000, "$10M-$25M"),
    (25_000_000, 50_000_000, "$25M-$50M"),
    (50_000_000, 100_000_000, "$50M-$100M"),
    (100_000_000, 250_000_000, "$100M-$250M"),
    (250_000_000, 500_000_000, "$250M-$500M"),
    (500_000_000, 1_000_000_000, "$500M-$1B"),
    (1_000_000_000, 10_000_000_000, "$1B-$10B"),
    (10_000_000_000, float("inf"), "$10B+"),
]


def revenue_buckets(rmin, rmax) -> list:
    """Map a min/max USD revenue range to the overlapping Wiza revenue enums."""
    lo_bound = rmin if rmin is not None else 0
    hi_bound = rmax if rmax is not None else float("inf")
    return [label for lo, hi, label in REVENUE_BUCKETS
            if hi > lo_bound and lo < hi_bound]


# Our department labels -> Wiza job_role enum (plain lowercase strings).
JOB_ROLE_MAP = {
    "sales": "sales", "marketing": "marketing", "engineering": "engineering",
    "finance": "finance", "legal": "legal", "operations": "operations",
    "design": "design", "media": "media", "education": "education",
    "health": "health", "healthcare": "health", "trades": "trades",
    "human resources": "human_resources", "hr": "human_resources",
    "real estate": "real_estate", "public relations": "public_relations",
    "pr": "public_relations", "customer service": "customer_service",
    "customer support": "customer_service", "support": "customer_service",
}


def f(value: str, flag: str = "i", bucket: str = None) -> dict:
    """Wiza filter value wrapper.

    Emits both the legacy `f` key (used by the prospect *list* endpoint) and the
    documented `s` key (used by the prospect *search* preview endpoint) so the
    same filter dict works against both. flag 'i' = include, 'e' = exclude.
    """
    d = {"v": value, "f": flag, "s": flag}
    if bucket:
        d["b"] = bucket
    return d


def location_filter(value: str, flag: str = "i") -> dict:
    """Build a Wiza location filter with the required 'b' (bucket) field.

    Wiza wants the value shaped by bucket: country = 'country', state =
    'state, country', city = 'city, state, country'. We can reliably qualify a
    US state ('california' -> 'california, united states'); country is passed
    through and a city is best-effort (Wiza still matches many bare cities).
    """
    value = value.strip()
    loc = value.lower()
    if loc in _COUNTRIES:
        bucket = "country"
    elif loc in _US_STATES or (len(loc) == 2 and loc.isalpha()):
        bucket = "state"
        if loc in _US_STATES and "," not in value:
            value = f"{value}, United States"
    else:
        bucket = "city"
    return f(value, flag, bucket)


_COUNTRIES = {"united states", "us", "usa", "united kingdom", "uk", "canada",
              "australia", "germany", "france", "india", "china", "japan",
              "brazil", "israel", "singapore", "netherlands", "spain", "italy",
              "sweden", "norway", "denmark", "finland", "mexico", "south korea",
              "new zealand", "ireland", "switzerland", "austria", "belgium",
              "portugal", "poland", "czech republic", "ukraine", "russia"}
_US_STATES = {"alabama", "alaska", "arizona", "arkansas", "california", "colorado",
              "connecticut", "delaware", "florida", "georgia", "hawaii", "idaho",
              "illinois", "indiana", "iowa", "kansas", "kentucky", "louisiana",
              "maine", "maryland", "massachusetts", "michigan", "minnesota",
              "mississippi", "missouri", "montana", "nebraska", "nevada",
              "new hampshire", "new jersey", "new mexico", "new york",
              "north carolina", "north dakota", "ohio", "oklahoma", "oregon",
              "pennsylvania", "rhode island", "south carolina", "south dakota",
              "tennessee", "texas", "utah", "vermont", "virginia", "washington",
              "west virginia", "wisconsin", "wyoming"}


# =============================================================================
# Wiza Filter Builder (shared by list search, prospect preview, company search)
# =============================================================================

# Filters to drop one-by-one if Wiza rejects the request, ordered least→most useful
# Filters Wiza may reject outright and that can be dropped without changing who
# the search is for. Retrying without one of these recovers a request Wiza would
# otherwise refuse.
#
# company_size, company_industry and company_location are deliberately NOT here.
# They define the ICP, and dropping them silently returns leads from the wrong
# size, the wrong industry or the wrong country while reporting success — the
# same failure the frontend's progressive fallback used to produce. If Wiza
# refuses one of those, the search fails loudly and the caller sees why.
DROPPABLE = ["job_title_level", "job_role", "skill", "funding_stage", "revenue"]

# Kept for the error message so a refusal names the filter Wiza actually
# rejected rather than failing anonymously.
ICP_DEFINING = ("company_size", "company_industry", "company_location")


# A bare hostname like "workflows.io" or "app.acme-corp.com" (no spaces, has a
# dot, ends in a TLD). Used to tell a domain apart from a plain company name.
_DOMAIN_RE = re.compile(r"^[a-z0-9][a-z0-9.-]*\.[a-z]{2,}$", re.I)
_SUBDOMAIN_PREFIXES = {"www", "app", "mail", "go", "get", "my", "hi", "try"}


def looks_like_domain(value: str) -> bool:
    """True if `value` is a bare domain/URL rather than a company name."""
    v = value.strip()
    if not v or " " in v:
        return False
    host = v.split("//")[-1].split("/")[0].split("@")[-1]
    return bool(_DOMAIN_RE.match(host))


def find_domain_in_text(text: str) -> Optional[str]:
    """Return the first bare domain found in free text, else None.

    Lets a query like "people who work at workflows.io" route to a company
    filter even when the ICP parser is unavailable (e.g. no LLM credits),
    instead of degrading to a keyword/job-title search that never matches.
    """
    for token in re.split(r"[\s,;]+", text.strip()):
        t = token.strip(".,;:!?()[]\"'")
        if looks_like_domain(t):
            return t
    return None


def company_name_from_domain(value: str) -> str:
    """Best-effort company-name token from a domain.

    'workflows.io' -> 'workflows', 'app.acme-corp.com' -> 'acme-corp'. Wiza's
    prospect filters have no company-domain field, so a domain-based "people at
    X" search is approximated with a job_company (company name) text match on
    the domain's second-level label.
    """
    host = value.strip().lower().split("//")[-1].split("/")[0].split("@")[-1]
    labels = [l for l in host.split(".") if l]
    while len(labels) > 2 and labels[0] in _SUBDOMAIN_PREFIXES:
        labels = labels[1:]
    if len(labels) >= 2:
        return labels[-2]
    return labels[0] if labels else value.strip()


def domain_host(value: str) -> str:
    """The registrable host of a domain, TLD kept and subdomains stripped.

    'https://www.workflows.io/x' -> 'workflows.io', 'app.acme-corp.com' ->
    'acme-corp.com'. Used as a job_company candidate because many companies are
    named after their full domain (e.g. the brand is literally 'workflows.io').
    """
    host = value.strip().lower().split("//")[-1].split("/")[0].split("@")[-1]
    labels = [l for l in host.split(".") if l]
    while len(labels) > 2 and labels[0] in _SUBDOMAIN_PREFIXES:
        labels = labels[1:]
    return ".".join(labels) if labels else value.strip().lower()


# =============================================================================
# Rule-based ICP parser (deterministic, no LLM / API credits required)
# =============================================================================

# Country/UK/US abbreviations -> canonical location string.
_LOCATION_ALIASES = {
    "united states": "United States", "u.s.a": "United States", "u.s": "United States",
    "usa": "United States", "us": "United States", "america": "United States",
    "united kingdom": "United Kingdom", "u.k": "United Kingdom", "uk": "United Kingdom",
    "britain": "United Kingdom", "england": "United Kingdom",
}

# Industry keyword -> a Wiza company_industry value. Values MUST come from Wiza's
# documented industry vocabulary (all lowercase). Only high-confidence mappings;
# unknown words are left for the keyword fallback.
_INDUSTRY_MAP = {
    "fintech": "financial services", "financial services": "financial services",
    "finance": "financial services", "banking": "banking",
    "saas": "computer software", "software": "computer software",
    "ai": "computer software", "artificial intelligence": "computer software",
    "machine learning": "computer software",
    "healthcare": "hospital & health care", "health care": "hospital & health care",
    "healthtech": "hospital & health care", "biotech": "biotechnology",
    "biotechnology": "biotechnology", "pharma": "pharmaceuticals",
    "edtech": "e-learning", "education": "education management",
    "ecommerce": "internet", "e-commerce": "internet",
    "cybersecurity": "computer & network security",
    "cyber security": "computer & network security",
    "security": "computer & network security",
    "insurance": "insurance", "insurtech": "insurance",
    "real estate": "real estate", "proptech": "real estate",
    "retail": "retail",
    "marketing": "marketing and advertising", "advertising": "marketing and advertising",
    "media": "media production", "gaming": "computer games", "games": "computer games",
    "crypto": "financial services", "web3": "financial services", "blockchain": "financial services",
    "telecom": "telecommunications", "telecommunications": "telecommunications",
    "logistics": "logistics and supply chain", "supply chain": "logistics and supply chain",
    "hospitality": "hospitality",
    "automotive": "automotive", "energy": "oil & energy", "consulting": "management consulting",
    "nonprofit": "non-profit organization management",
}

# Query terms no provider taxonomy can express.
#
# All three providers classify companies with LinkedIn's industry list, which
# has no AI category — the nearest value is "computer software", meaning every
# software company there is. Mapping "AI SaaS" onto it and stopping there is how
# a search for AI companies returned CEOs at Boeing and VC firms: the word that
# defined the ICP was spent on a filter that cannot carry it.
#
# A term listed here keeps its taxonomy value as a supporting filter *and* is
# emitted as `keywords`. Every provider must then either search it as free text
# or refuse the search outright, so the chain moves to one that can — see
# ProviderUnsupported.
_SEMANTIC_ONLY_TERMS = (
    "artificial intelligence", "computer vision", "machine learning",
    "deep learning", "generative ai", "ai saas", "gen ai", "genai", "mlops",
    "ai/ml", "llms", "llm", "nlp", "ai", "ml",
)


def semantic_terms_in(text: str) -> list[str]:
    """The parts of a query that no industry taxonomy can express.

    Matched longest-first so "ai saas" wins over the bare "ai" inside it, and
    with non-alphanumeric boundaries rather than \\b so that "email", "chair" and
    "retail" do not read as an AI query — which is exactly the collapse that
    made every "AI SaaS" search return generic software leads.
    """
    low = (text or "").lower()
    found: list[str] = []
    for term in sorted(_SEMANTIC_ONLY_TERMS, key=len, reverse=True):
        # The trailing guard also rejects a term that is the stem of a filename.
        # Every pitch in production mentions "llm.txt robot.txt" as an SEO
        # deliverable, and "llm" was matching inside it — so a search for salon
        # owners went out to GetLeads as company_description "llm" and to Fiber
        # as a keyword, narrowing every one of those searches to companies that
        # talk about language models.
        if not re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9]|\.[a-z])", low):
            continue
        # A longer match already covers this one ("ai" inside "ai saas").
        if any(term in seen for seen in found):
            continue
        found.append(term)
    return found


class ProviderUnsupported(Exception):
    """This provider cannot express one of the requested filters.

    Raised instead of quietly dropping it: the chain moves to the next provider,
    which is the whole reason a fallback exists. Silently ignoring the filter
    would return leads outside the requested ICP.
    """

    def __init__(self, field: str, value):
        super().__init__(f"{field}={value!r}")
        self.field = field
        self.value = value

def refuse_unexpressible(p: dict, *fields: str) -> None:
    """Step aside on a stated filter this provider has no field for.

    Silently dropping one returns leads outside the requested ICP while
    reporting a successful search, which is the failure mode this whole file is
    built to avoid — and an audit found four of them still sitting in four
    different builders. Wiza expresses technologies, intent topics and revenue
    bands, so refusing here routes the search to the leg that can answer it
    rather than to a leg that will answer a different question.
    """
    for field in fields:
        if p.get(field):
            raise ProviderUnsupported(field, p[field])




# Wiza's complete, fixed company_industry vocabulary (from the prospect-search
# docs). Anything outside this set is silently ignored by Wiza, so we validate
# against it before sending — see normalize_industry.
WIZA_INDUSTRIES = frozenset({
    "accounting", "airlines/aviation", "alternative dispute resolution",
    "alternative medicine", "animation", "apparel & fashion",
    "architecture & planning", "arts and crafts", "automotive",
    "aviation & aerospace", "banking", "biotechnology", "broadcast media",
    "building materials", "business supplies and equipment", "capital markets",
    "chemicals", "civic & social organization", "civil engineering",
    "commercial real estate", "computer & network security", "computer games",
    "computer hardware", "computer networking", "computer software",
    "construction", "consumer electronics", "consumer goods",
    "consumer services", "cosmetics", "dairy", "defense & space", "design",
    "e-learning", "education management", "electrical/electronic manufacturing",
    "entertainment", "environmental services", "events services",
    "executive office", "facilities services", "farming", "financial services",
    "fine art", "fishery", "food & beverages", "food production", "fund-raising",
    "furniture", "gambling & casinos", "government administration",
    "government relations", "graphic design", "health, wellness and fitness",
    "higher education", "hospital & health care", "hospitality",
    "human resources", "import and export", "individual & family services",
    "industrial automation", "information services",
    "information technology and services", "insurance", "international affairs",
    "international trade and development", "internet", "investment banking",
    "investment management", "judiciary", "law enforcement", "law practice",
    "legal services", "legislative office", "libraries",
    "logistics and supply chain", "luxury goods & jewelry", "machinery",
    "management consulting", "maritime", "market research",
    "marketing and advertising", "mechanical or industrial engineering",
    "media production", "medical devices", "medical practice",
    "mental health care", "military", "mining & metals",
    "motion pictures and film", "museums and institutions", "music",
    "nanotechnology", "newspapers", "non-profit organization management",
    "oil & energy", "online media", "outsourcing/offshoring",
    "package/freight delivery", "packaging and containers",
    "paper & forest products", "performing arts", "pharmaceuticals",
    "philanthropy", "photography", "plastics", "political organization",
    "primary/secondary education", "printing",
    "professional training & coaching", "program development", "public policy",
    "public relations and communications", "public safety", "publishing",
    "railroad manufacture", "ranching", "real estate",
    "recreational facilities and services", "religious institutions",
    "renewables & environment", "research", "restaurants", "retail",
    "security and investigations", "semiconductors", "shipbuilding",
    "sporting goods", "sports", "staffing and recruiting", "supermarkets",
    "telecommunications", "textiles", "think tanks", "tobacco",
    "translation and localization", "transportation/trucking/railroad",
    "utilities", "venture capital & private equity", "veterinary",
    "warehousing", "wholesale", "wine and spirits", "wireless",
    "writing and editing",
})

# Common free-form phrasings (often from the LLM parser) that aren't in
# _INDUSTRY_MAP and don't exactly match Wiza's wording -> the Wiza value.
_INDUSTRY_ALIASES = {
    "software development": "computer software",
    "information technology": "information technology and services",
    "it": "information technology and services",
    "it services": "information technology and services",
    "tech": "computer software", "technology": "computer software",
    "health and wellness": "health, wellness and fitness",
    "health & wellness": "health, wellness and fitness",
    "wellness": "health, wellness and fitness",
    "fitness": "health, wellness and fitness",
    "venture capital": "venture capital & private equity",
    "private equity": "venture capital & private equity",
    "vc": "venture capital & private equity",
    "recruiting": "staffing and recruiting",
    "staffing": "staffing and recruiting",
    "manufacturing": "mechanical or industrial engineering",
    "transportation": "transportation/trucking/railroad",
    "food and beverage": "food & beverages",
    "food & beverage": "food & beverages",
    "aerospace": "aviation & aerospace",
    "defense": "defense & space",
    "renewables": "renewables & environment",
    "renewable energy": "renewables & environment",
    "clean energy": "renewables & environment",
}


def normalize_industry(value: str):
    """Coerce an arbitrary industry string to a valid Wiza company_industry value.

    Wiza silently ignores industries outside its fixed vocabulary, and the
    `industry` field can arrive free-form (Title-Case, out-of-vocab) from the
    LLM parser as well as from the rule-based _INDUSTRY_MAP. Snap it onto the
    documented set. Returns the canonical lowercase value, or None when we can't
    map it confidently — the caller then drops the filter rather than send an
    invalid value that Wiza would ignore.
    """
    if not value:
        return None
    key = value.strip().lower()
    if not key:
        return None
    if key in WIZA_INDUSTRIES:      # already a valid Wiza industry
        return key
    if key in _INDUSTRY_MAP:        # keyword/synonym (fintech -> financial services)
        return _INDUSTRY_MAP[key]
    return _INDUSTRY_ALIASES.get(key)  # common phrasing, else None


# Named company-size tiers -> Wiza size bucket.
_SIZE_TIERS = {
    "smb": "11-50", "small business": "11-50", "small businesses": "11-50",
    "mid-market": "201-500", "midmarket": "201-500", "mid market": "201-500",
    "enterprise": "1001-5000", "enterprises": "1001-5000",
    "large enterprise": "5001-10000",
}

# Detection regex -> our seniority key (ordered strongest first; first hit wins).
_SENIORITY_RULES = [
    (r"\bco-?founders?\b|\bfounders?\b", "founder"),
    (r"\bowners?\b", "owner"),
    (r"\b(c[e-z]?os?|ceos?|ctos?|cfos?|coos?|cmos?|cios?|cisos?|cros?|cpos?|chros?|ccos?|cdos?|csos?|c-suite|chief)\b", "c_suite"),
    (r"\b(svps?|evps?|vps?|vice presidents?)\b", "vp"),
    (r"\bdirectors?\b", "director"),
    (r"\b(heads?|managers?)\b", "manager"),
    (r"\b(senior|sr\.?)\b", "senior"),
    (r"\b(junior|jr\.?|entry[- ]level|interns?)\b", "junior"),
]

_CSUITE_ACRONYMS = r"\b(ceo|cto|cfo|coo|cmo|cio|ciso|cro|cpo|chro|cco|cdo|cso)s?\b"

# Two-word "<function> <role>" and single role nouns for job_title detection.
_ROLE_NOUNS = ("engineer", "developer", "designer", "manager", "director",
               "analyst", "lead", "specialist", "representative", "executive",
               "recruiter", "consultant", "architect", "scientist", "accountant",
               "controller", "marketer", "administrator", "officer", "president")
_TITLE_PHRASES = sorted(
    ["software engineer", "account executive", "account manager", "product manager",
     "project manager", "program manager", "data scientist", "data analyst",
     "business analyst", "financial analyst", "sales development representative",
     "business development representative", "solutions engineer", "sales engineer",
     "product designer", "full stack developer", "co-founder", "cofounder",
     "founder", "owner", "president", "recruiter", "controller", "accountant",
     "consultant", "architect", "engineer", "developer", "designer", "sdr", "bdr"],
    key=len, reverse=True,
)

_DEPARTMENTS = {"sales": "Sales", "marketing": "Marketing", "engineering": "Engineering",
                "product": "Product", "finance": "Finance", "hr": "Human Resources",
                "human resources": "Human Resources", "legal": "Legal",
                "operations": "Operations", "design": "Design", "it": "Information Technology",
                "data": "Data", "support": "Customer Support"}


def _size_bucket(n: int) -> str:
    """Map an employee count to the nearest Wiza size bucket."""
    for ceiling, key in [(10, "1-10"), (50, "11-50"), (200, "51-200"), (500, "201-500"),
                         (1000, "501-1000"), (5000, "1001-5000"), (10000, "5001-10000")]:
        if n <= ceiling:
            return key
    return "10001+"


def _money(num: str, unit: str) -> int:
    mult = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6,
            "b": 1e9, "billion": 1e9}.get(unit.lower(), 1)
    return int(float(num.replace(",", "")) * mult)


def heuristic_parse_icp(text: str) -> dict:
    """Parse a plain-English ICP into Wiza search filters — deterministically,
    with no LLM call. Covers the common phrasings (title, seniority, location,
    company/domain, size, industry, revenue, buyer intent, job change). Anything
    it can't structure falls through to a keyword search.
    """
    orig = (text or "").strip()
    low = orig.lower()
    filters: dict = {}

    # --- Company domain / name -------------------------------------------------
    domain = find_domain_in_text(orig)
    if domain:
        filters["company_domain"] = domain
    else:
        m = re.search(r"(?:\bwork(?:s|ing)?\s+)?(?:\bat\b|@)\s+"
                      r"([A-Z][A-Za-z0-9&.\-]*(?:\s+[A-Z][A-Za-z0-9&.\-]*){0,3})", orig)
        if m:
            cand = re.sub(r"\b(compan(?:y|ies)|startups?|inc\.?|llc|corp\.?)\b.*$", "",
                          m.group(1), flags=re.I).strip()
            cl = cand.lower()
            # "VP Sales at AI SaaS startups" is not a request for a company
            # named "AI SaaS" — the phrase after "at" can just as easily be the
            # segment, and searching it as a company name matches near-nothing.
            if cand and cl not in _INDUSTRY_MAP and cl not in _COUNTRIES \
                    and cl not in _US_STATES and cl not in _LOCATION_ALIASES \
                    and not semantic_terms_in(cand):
                filters["company"] = cand

    # --- Location (people location; "hq/headquartered" -> company_location) ----
    loc = None
    for alias, canon in _LOCATION_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", low):
            loc = canon
            break
    if not loc:
        for name in sorted(_COUNTRIES | _US_STATES, key=len, reverse=True):
            if re.search(rf"\b{re.escape(name)}\b", low):
                loc = name.title()
                break
    if not loc:
        m = re.search(r"\b(?:in|near|based in|located in|from)\s+"
                      r"([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,2})", orig)
        if m and m.group(1).lower() not in _INDUSTRY_MAP:
            loc = m.group(1).strip()
    if loc:
        if re.search(r"\b(hq|headquarter(?:ed|s)?|based out of)\b", low):
            filters["company_location"] = loc
        else:
            filters["location"] = loc

    # --- Seniority -------------------------------------------------------------
    for pattern, key in _SENIORITY_RULES:
        if re.search(pattern, low):
            filters["seniority"] = key
            break

    # --- Job title -------------------------------------------------------------
    title = None
    m = re.search(r"\b(svp|evp|vp|vice president|head|director|manager|lead|chief)\s+of\s+"
                  r"[a-z][a-z ]*?(?=\s+(?:at|in|for|with|who|that|based|located)\b|[.,]|$)", low)
    if m:
        title = orig[m.start():m.end()].strip()
    if not title:
        m = re.search(_CSUITE_ACRONYMS, low)
        if m:
            title = m.group(1).upper()  # group drops any trailing plural 's'
    if not title:
        m = re.search(r"\b([a-z]+)\s+(" + "|".join(_ROLE_NOUNS) + r")s?\b", low)
        if m:
            title = orig[m.start():m.end()].strip()
    if not title:
        for phrase in _TITLE_PHRASES:
            mm = re.search(rf"\b{re.escape(phrase)}s?\b", low)
            if mm:
                title = orig[mm.start():mm.end()].strip()
                break
    if title:
        filters["job_title"] = title
        # Derive a department from a "<X> of <Dept>" title.
        dm = re.search(r"\bof\s+([a-z]+)", title.lower())
        if dm and dm.group(1) in _DEPARTMENTS:
            filters["departments"] = [_DEPARTMENTS[dm.group(1)]]

    # --- Industry (skip when the word is a role modifier, e.g. "software
    #     engineer", "marketing director" — that's a title/department, not an
    #     industry filter) --------------------------------------------------------
    _role_alt = "|".join(_ROLE_NOUNS)
    for kw in sorted(_INDUSTRY_MAP, key=len, reverse=True):
        if re.search(rf"\b{re.escape(kw)}\b(?!\s+(?:{_role_alt})s?\b)", low):
            filters["industry"] = _INDUSTRY_MAP[kw]
            break

    # --- Terms the taxonomy cannot carry --------------------------------------
    # "AI SaaS" resolves to industry=computer software above, which is every
    # software company on earth. Keep that as a supporting filter but also send
    # the defining words as free text, so a provider either searches them or
    # refuses — see _SEMANTIC_ONLY_TERMS.
    semantic = semantic_terms_in(orig)
    if semantic:
        filters["keywords"] = " ".join(semantic)

    # --- Company size ----------------------------------------------------------
    size = None
    for tier in sorted(_SIZE_TIERS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(tier)}\b", low):
            size = _SIZE_TIERS[tier]
            break
    if not size:
        m = re.search(r"(\d[\d,]*)\s*(?:-|to|–)\s*(\d[\d,]*)\s*"
                      r"(?:employees|people|person|headcount|staff|team)", low)
        if m:
            size = _size_bucket(int(m.group(2).replace(",", "")))
        else:
            m = re.search(r"(\d[\d,]*)\s*\+?\s*"
                          r"(?:employees|people|person|headcount|staff)", low)
            if m:
                size = _size_bucket(int(m.group(1).replace(",", "")))
    if size:
        filters["company_size"] = size

    # --- Revenue (only when explicitly about revenue, not funding amounts) -----
    if re.search(r"\b(revenue|arr|turnover)\b", low):
        money = r"\$?\s*(\d[\d,.]*)\s*(k|m|b|thousand|million|billion)\b"
        between = re.search(r"between\s+" + money + r"\s+and\s+" + money, low)
        if between:
            filters["revenue_min"] = _money(between.group(1), between.group(2))
            filters["revenue_max"] = _money(between.group(3), between.group(4))
        else:
            m = re.search(r"(over|above|more than|greater than|>|at least)\s+" + money, low)
            if m:
                filters["revenue_min"] = _money(m.group(2), m.group(3))
            m = re.search(r"(under|below|less than|<|up to)\s+" + money, low)
            if m:
                filters["revenue_max"] = _money(m.group(2), m.group(3))
            if "revenue_min" not in filters and "revenue_max" not in filters:
                m = re.search(money, low)
                if m:
                    filters["revenue_min"] = _money(m.group(1), m.group(2))

    # --- Buyer intent ----------------------------------------------------------
    intent = []
    if re.search(r"\b(series [a-f]|seed|pre-?seed|raised|funding|funded|"
                 r"venture[- ]backed|vc[- ]backed)\b", low):
        intent.append("Funding")
    if re.search(r"\b(ipo|going public|public offering)\b", low):
        intent.append("IPO")
    if re.search(r"\b(merger|m&a|acquisitions?|acquired)\b", low):
        intent.append("Mergers")
    if intent:
        filters["intent_topics"] = intent

    # --- Recent job change -----------------------------------------------------
    if re.search(r"\b(recently (changed|joined|started)|new (role|job|position)|"
                 r"just (joined|started)|changed jobs|job change)\b", low):
        filters["job_change_days"] = 90

    # --- Fallback --------------------------------------------------------------
    if not filters:
        filters["keywords"] = orig

    return filters


def build_wiza_filters(p: dict) -> dict:
    """Translate our internal search params into a Wiza `filters` object.

    Used by both the prospect list workflow (create_prospect_list) and the
    synchronous prospect search preview (/prospects/search). Wiza's prospect
    filters have no company-domain field, so a company_domain (or a `company`
    value that is really a domain) is approximated with a job_company match on
    the domain's root label — see company_name_from_domain.
    """
    fil: dict = {}

    # Job title — free text, Wiza accepts anything here
    if p.get("job_title"):
        fil["job_title"] = [f(p["job_title"])]

    # Wiza has no free-text field. Merging keywords into job_title looked like a
    # workaround but did the opposite of narrowing: Wiza ORs the values in a
    # filter, so job_title=["Founder", "AI SaaS"] matches every Founder
    # anywhere — which is how an AI search returned founders at aerospace and
    # venture firms. Refuse, and let the chain reach a provider with free text.
    if p.get("keywords"):
        raise ProviderUnsupported("keywords", p["keywords"])
    # semantic_query is deliberately NOT refused. It is the sentence the
    # structured filters were parsed out of, not an additional criterion the
    # user stated — those filters are already in this body. Refusing it made
    # Wiza sit out every search from the UI, which always sends a query, so a
    # three-provider chain quietly became a one-provider chain. Wiza cannot rank
    # by the sentence; it searches the filters, which is a real contribution.

    # Seniority — only add if we have a known Wiza level, and only when the job
    # title does not already imply it (see title_supersedes_seniority). Wiza's
    # taxonomy happens to agree with ours on Founder/Owner where Bytemine's and
    # Crustdata's do not, so this leg was not the one losing people — but the
    # filter is redundant here too, and a redundant AND against someone else's
    # taxonomy is exactly the shape of that bug.
    if p.get("seniority") and not title_supersedes_seniority(
            p.get("job_title"), p["seniority"]):
        level = SENIORITY_MAP.get(p["seniority"].lower())
        if level:
            fil["job_title_level"] = [level]

    # job_role is a plain enum array (not {v,s} objects); map our labels to
    # Wiza's role vocabulary and drop anything that isn't a valid role.
    if p.get("departments"):
        roles = [JOB_ROLE_MAP[d.strip().lower()] for d in p["departments"]
                 if d.strip().lower() in JOB_ROLE_MAP]
        if roles:
            fil["job_role"] = list(dict.fromkeys(roles))  # dedupe, keep order

    # Wiza buckets a location as country, state or city. A region is none of
    # those, and location_filter would fall through to the city bucket — the
    # same silent no-match that sent cities:["Europe"] to Bytemine. Refused so
    # the fan-out reaches Crustdata, which does match a region by name.
    for key in ("location", "company_location"):
        if p.get(key) and classify_location(str(p[key]))[0] == "region":
            raise ProviderUnsupported(key, p[key])

    if p.get("location"):
        fil["location"] = [location_filter(p["location"])]

    if p.get("company_location"):
        fil["company_location"] = [location_filter(p["company_location"])]

    # Company: prefer the name; fall back to the domain's root label since Wiza
    # can't filter prospects by domain. A `company` value that is itself a bare
    # domain (e.g. the ICP parser emitting "workflows.io") is treated as one.
    company = p.get("company")
    domain = p.get("company_domain")
    if company and not domain and looks_like_domain(company):
        domain, company = company, None
    # Build OR candidates for the company-name filter. For a domain we can't be
    # sure how the company is recorded, so offer several forms — the resolved
    # name (if any), the full domain ("workflows.io", for domain-named brands),
    # and the root label ("workflows"). Wiza treats multiple job_company values
    # as OR, so any one matching surfaces the company in a single search.
    candidates = []
    if company:
        candidates.append(company)
    if domain:
        candidates.append(domain_host(domain))
        candidates.append(company_name_from_domain(domain))
    seen, values = set(), []
    for c in candidates:
        key = (c or "").strip().lower()
        if key and key not in seen:
            seen.add(key)
            values.append(c)
    if values:
        fil["job_company"] = [f(c) for c in values]

    # company_industry must be one of Wiza's fixed values or Wiza ignores it.
    # An unmappable industry used to be dropped with a log line, which turned a
    # narrow request into a broad search without telling anyone. Refuse instead.
    if p.get("industry"):
        industry = normalize_industry(p["industry"])
        if not industry:
            raise ProviderUnsupported("industry", p["industry"])
        fil["company_industry"] = [f(industry)]

    if p.get("company_size"):
        sizes = COMPANY_SIZE_MAP.get(p["company_size"], [])
        if sizes:
            fil["company_size"] = sizes

    # skill is a plain string array, not {v,s} objects.
    if p.get("technologies"):
        fil["skill"] = list(p["technologies"])

    # Buyer intent. Funding/Investment -> funding_stage ({t, v:[stages]}); IPO ->
    # company_type "public"; Mergers -> funding_type private_equity.
    if p.get("intent_topics"):
        topics = p["intent_topics"]
        stages = []
        for topic in topics:
            stages.extend(INTENT_TO_FUNDING.get(topic, []))
        if stages:
            fil["funding_stage"] = {"t": "any", "v": list(dict.fromkeys(stages))}
        if "IPO" in topics:
            fil["company_type"] = list(dict.fromkeys(fil.get("company_type", []) + ["public"]))
        if "Mergers" in topics:
            fil["funding_type"] = {"t": "any", "v": ["private_equity"]}

    # Revenue -> overlapping Wiza revenue enum buckets (not a min/max object).
    if p.get("revenue_min") or p.get("revenue_max"):
        buckets = revenue_buckets(p.get("revenue_min"), p.get("revenue_max"))
        if buckets:
            fil["revenue"] = buckets

    return fil


# =============================================================================
# Database Models
# =============================================================================

class Base(DeclarativeBase):
    pass


class CachedSearch(Base):
    __tablename__ = "cached_searches"

    search_hash = Column(String(64), primary_key=True)
    search_params = Column(Text, nullable=False)
    results = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class CampaignSeenLead(Base):
    """A durable per-campaign ledger used to prevent resurfacing people."""

    __tablename__ = "campaign_seen_leads"

    campaign_id = Column(String(128), primary_key=True)
    lead_key = Column(String(256), primary_key=True)
    crustdata_person_id = Column(String(64), nullable=True)
    profile_url = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class TregUsage(Base):
    """Local audit copy of Treg's authoritative append-only billing ledger.

    `treg_call_id` makes retries idempotent on our side too. Invoices still use
    treg's usage/by-tag ledger; these rows join a product request to that ledger
    and make support/debugging possible without relying on Treg's call log.
    """

    __tablename__ = "treg_usage"

    treg_call_id = Column(String(128), primary_key=True)
    customer_id = Column(String(128), nullable=False, index=True)
    workspace_id = Column(String(128), nullable=True, index=True)
    feature = Column(String(64), nullable=False)
    endpoint_id = Column(String(128), nullable=False)
    cost_micro = Column(BigInteger, nullable=False, default=0)
    served_by = Column(String(128), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


# =============================================================================
# Database Setup
# =============================================================================

engine = create_async_engine(settings.async_database_url, echo=False)
async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def init_db():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


# =============================================================================
# Treg customer attribution and billing
# =============================================================================

_treg_request_context = contextvars.ContextVar("treg_request_context", default=None)


def _valid_treg_meta_value(name: str, value: Optional[str], required: bool = False) -> Optional[str]:
    value = value.strip() if isinstance(value, str) else value
    if not value:
        if required:
            raise HTTPException(status_code=400, detail=f"Missing X-{name.replace('_', '-').title()}")
        return None
    if not TREG_META_VALUE_RE.fullmatch(value) or "@" in value:
        raise HTTPException(
            status_code=422,
            detail=f"{name} must be 1-128 URL-safe characters and cannot be an email",
        )
    return value


def treg_request_context() -> dict:
    """Return validated server-owned billing context for the current request."""
    ctx = _treg_request_context.get() or {}
    return {
        "customer_id": _valid_treg_meta_value(
            "customer_id", ctx.get("customer_id"), required=True),
        "customer_source": ctx.get("customer_source"),
        "workspace_id": _valid_treg_meta_value(
            "workspace_id", ctx.get("workspace_id")),
        "idempotency_key": ctx.get("idempotency_key"),
    }


def _jwt_subject(authorization: Optional[str]) -> Optional[str]:
    """Read a stable subject from an already-authenticated bearer JWT.

    This does not authenticate the request; that remains the API gateway's job.
    It only avoids making a rotating access token itself the billing identity.
    """
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    token = authorization.split(None, 1)[1].strip()
    parts = token.split(".")
    if len(parts) != 3:
        return None
    try:
        padded = parts[1] + "=" * (-len(parts[1]) % 4)
        claims = json.loads(base64.urlsafe_b64decode(padded).decode())
    except Exception:
        return None
    for key in ("tenant_id", "organization_id", "org_id", "sub", "user_id"):
        value = claims.get(key) if isinstance(claims, dict) else None
        if value:
            return str(value)
    return None


# Identity sources that name one *person*. Only these can scope the seen
# ledger. The others are fine for billing attribution, where a coarse or
# approximate identity still bills someone plausible, and ruinous for the
# ledger, where being wrong in either direction breaks the product:
#
#   "default" is one id shared by every user, so one person's seen list hides
#   everybody else's leads.
#
#   "fingerprint" hashes the caller's address, and the caller is the Supabase
#   edge function rather than the browser. Its egress address is shared by every
#   user at once and changes whenever a worker is recycled — so the ledger both
#   collides between users and silently empties mid-session. An empty ledger
#   makes a cached page look fresh, and the cached page is by definition the
#   people already shown. That is the "each search surfaces previous searches"
#   report, and no amount of fixing the ledger itself could have cured it.
PER_USER_ID_SOURCES = frozenset({"header", "jwt"})


def treg_customer_identity(request: Request) -> tuple[str, str]:
    """Resolve the most specific stable billing identity, and say where from.

    Explicit tenant headers win. Authenticated JWT subjects are next. The final
    fallback is a one-way client fingerprint (never the raw IP or user agent),
    which keeps production searches working and attributable even for the
    current caller that sends no tenant header.

    The source is returned because callers that need a *person* — not merely
    someone to bill — cannot tell the difference from the id alone.
    """
    explicit = request.headers.get("X-Customer-ID")
    if explicit:
        return explicit, "header"

    subject = _jwt_subject(request.headers.get("Authorization"))
    if subject:
        digest = hashlib.sha256(subject.encode()).hexdigest()[:24]
        return f"auth_{digest}", "jwt"

    if settings.treg_default_customer_id:
        return settings.treg_default_customer_id, "default"

    forwarded = (request.headers.get("X-Forwarded-For") or "").split(",", 1)[0].strip()
    peer = forwarded or (request.client.host if request.client else "unknown")
    agent = request.headers.get("User-Agent") or "unknown"
    digest = hashlib.sha256(f"{peer}|{agent}".encode()).hexdigest()[:24]
    return f"anon_{digest}", "fingerprint"


def treg_customer_id_from_request(request: Request) -> str:
    """The billing identity alone, for callers that do not care how it was found."""
    return treg_customer_identity(request)[0]


def _treg_meta_header(ctx: dict, feature: str) -> str:
    tags = [f"customer={ctx['customer_id']}", f"feature={feature}"]
    if ctx.get("workspace_id"):
        tags.insert(1, f"workspace={ctx['workspace_id']}")
    return ", ".join(tags)


async def record_treg_usage(
    *, call_id: Optional[str], ctx: dict, feature: str, endpoint_id: str,
    cost_micro: int, served_by: Optional[str],
) -> None:
    if not call_id:
        return
    try:
        async with async_session() as session:
            values = dict(
                treg_call_id=call_id,
                customer_id=ctx["customer_id"],
                workspace_id=ctx.get("workspace_id"),
                feature=feature,
                endpoint_id=endpoint_id,
                cost_micro=cost_micro,
                served_by=served_by,
            )
            statement = pg_insert(TregUsage).values(**values).on_conflict_do_nothing(
                index_elements=[TregUsage.treg_call_id])
            await session.execute(statement)
            await session.commit()
    except Exception as exc:
        # Treg's ledger remains the billing source of truth. A local audit write
        # must not turn a paid, successful provider response into a user error.
        print(f"WARNING: could not store treg usage row {call_id}: {exc}")


def _safe_treg_error(response: httpx.Response) -> HTTPException:
    """Redact team balance/top-up details while preserving customer cap errors."""
    try:
        body = response.json()
    except Exception:
        body = {}
    error = body.get("error") if isinstance(body, dict) else None
    is_treg_refusal = response.headers.get("X-Treg-Error") == "1"
    if error in ("tag_blocked", "tag_spend_cap_reached"):
        return HTTPException(status_code=response.status_code, detail=body)
    if response.status_code == 422:
        return HTTPException(status_code=422, detail=body.get("detail", "Invalid lead request"))
    if response.status_code == 429:
        return HTTPException(status_code=503, detail="Lead data provider is temporarily rate limited")
    if response.status_code == 402:
        return HTTPException(status_code=503, detail="Lead data provider billing is temporarily unavailable")
    if not is_treg_refusal:
        return HTTPException(
            status_code=response.status_code if response.status_code < 500 else 502,
            detail=body.get("detail", "Upstream lead provider request failed"),
        )
    return HTTPException(
        status_code=response.status_code if response.status_code < 500 else 502,
        detail=body.get("detail", "Lead data provider request failed"),
    )


async def treg_call(
    endpoint_id: str, payload: dict, feature: str, query: Optional[dict] = None,
) -> dict:
    """The only product call path to Treg: tagged, metered and auditable."""
    if not settings.treg_token:
        raise HTTPException(status_code=503, detail="Treg is not configured")
    ctx = treg_request_context()
    headers = {
        "X-Treg-Token": settings.treg_token,
        "X-Treg-Meta": _treg_meta_header(ctx, feature),
        "Content-Type": "application/json",
    }
    if ctx.get("idempotency_key"):
        headers["Idempotency-Key"] = ctx["idempotency_key"]

    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            f"{settings.treg_base_url.rstrip('/')}/call/{endpoint_id}",
            headers=headers,
            params=query,
            json=payload,
        )

    call_id = response.headers.get("X-Treg-Call-Id")
    try:
        cost_micro = int(response.headers.get("X-Treg-Cost-Micro") or 0)
    except ValueError:
        cost_micro = 0
    await record_treg_usage(
        call_id=call_id,
        ctx=ctx,
        feature=feature,
        endpoint_id=endpoint_id,
        cost_micro=cost_micro,
        served_by=response.headers.get("X-Treg-Served-By"),
    )

    if response.is_error:
        raise _safe_treg_error(response)
    try:
        return response.json()
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Treg returned an invalid response") from exc


# =============================================================================
# Pydantic Schemas
# =============================================================================

class SearchRequest(BaseModel):
    query: Optional[str] = None

    # Contact filters
    job_title: Optional[str] = None
    departments: Optional[list[str]] = None
    seniority: Optional[str] = None
    location: Optional[str] = None
    company_location: Optional[str] = None

    # Company filters
    company: Optional[str] = None
    company_domain: Optional[str] = None
    company_size: Optional[str] = None
    industry: Optional[str] = None
    technologies: Optional[list[str]] = None
    keywords: Optional[str] = None

    # Buyer intent — maps to Wiza funding signals
    # Values: Funding, IPO, Mergers, Investment
    intent_topics: Optional[list[str]] = None

    # Revenue range (USD)
    revenue_min: Optional[int] = None
    revenue_max: Optional[int] = None

    # Career change signal
    job_change_days: Optional[int] = None

    # Legacy fields for backwards compatibility
    signals: Optional[list[str]] = None
    signals_since_days: int = 90
    intent_days: int = 90

    limit: int = 10

    # Pagination. Callers page either by number or by cursor; both are accepted
    # because the two halves of the stack disagreed about which to use.
    #
    # The caller sent `offset` and this model did not declare it, so pydantic
    # dropped it: page 2 arrived byte-identical to page 1, produced the same
    # cache key, and was answered from page 1's cached rows. Every page showed
    # the same leads, on every search, and no live call was ever made.
    page: int = 1
    offset: Optional[int] = None

    # Search controls. Cursor is opaque and must be echoed from `next_cursor`.
    cursor: Optional[str] = None
    campaign_id: Optional[str] = None
    exclude_profiles: Optional[list[str]] = None
    refresh: bool = False
    # Broad title-only searches are blocked by default because they were the
    # final, unsafe step in the frontend's progressive fallback. A deliberate
    # title-only search must opt in explicitly.
    allow_broad_search: bool = False

    @property
    def start_offset(self) -> int:
        """Rows to skip, however the caller expressed it."""
        if self.offset is not None:
            return max(self.offset, 0)
        return max(self.page - 1, 0) * max(self.limit, 1)

    @field_validator("keywords", "seniority", "job_title", "location", "company_location",
                     "company", "company_domain", "industry", "company_size", "query", mode="before")
    @classmethod
    def coerce_str(cls, v):
        if isinstance(v, list):
            return ", ".join(str(x) for x in v) if v else None
        return v

    @field_validator("technologies", "departments", "intent_topics", "signals",
                     "exclude_profiles", mode="before")
    @classmethod
    def coerce_list(cls, v):
        if isinstance(v, str):
            return [x.strip() for x in v.split(",") if x.strip()]
        return v

    @field_validator("campaign_id")
    @classmethod
    def validate_campaign_id(cls, v):
        if v is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", v):
            raise ValueError("campaign_id must be 1-128 URL-safe characters")
        return v


class ICPParseRequest(BaseModel):
    # Accept `text` or `query` — edge functions post `{"query": "..."}` (the same
    # key /search uses), so alias it in rather than 422-ing on the missing `text`.
    text: str = Field(validation_alias=AliasChoices("text", "query"))

    model_config = {"populate_by_name": True}


class SearchResponse(BaseModel):
    success: bool = True
    source: str
    from_cache: bool = False
    count: int
    total: int
    leads: list
    data: list
    next_cursor: Optional[str] = None
    campaign_id: Optional[str] = None
    # Which provider actually served this search, and which ones were tried and
    # passed over. Without it a fallback is invisible: the caller cannot tell
    # whether the leads came from the provider it expects, or why the shape of
    # the data changed between two identical-looking searches.
    provider: Optional[str] = None
    provider_attempts: Optional[list] = None
    # How many people the providers returned and this searcher had already been
    # shown. An empty page with a number here is a spent pool, not a bad query
    # — the two look identical to someone staring at a blank result and call
    # for opposite responses.
    suppressed_as_seen: int = 0


# =============================================================================
# Phone numbers
# =============================================================================
#
# Every provider returns a number under a different key, and each of those keys
# already says what kind of line it is — Wiza splits mobile_phone from
# phone_number, Bytemine splits mobile_phone from direct_dial. We were reading
# whichever key happened to be first and throwing that distinction away, so a
# switchboard and a personal mobile arrived indistinguishable.
#
# The distinction is worth keeping for two reasons. A mobile is the more useful
# number to a salesperson. And WhatsApp runs on mobile numbers only, so "is this
# a mobile" is the closest thing to a WhatsApp signal these providers actually
# sell: none of them expose a WhatsApp flag, and checking numbers against
# WhatsApp in bulk is not something its API permits. "mobile" is an honest
# answer to that question; "has WhatsApp" would not be.

_MOBILE_KEYS = ("mobile_phone", "mobile", "cell_phone", "cell", "personal_phone")
_OFFICE_KEYS = ("direct_dial", "phone_number", "work_phone", "office_phone",
                "company_phone", "hq_phone")
# Keys that carry a number without saying which kind it is.
_UNTYPED_KEYS = ("phone", "telephone", "contact_phone")

_PHONE_TYPE_WORDS = (
    ("mobile", "mobile"), ("cell", "mobile"), ("personal", "mobile"),
    ("direct", "office"), ("landline", "office"), ("office", "office"),
    ("work", "office"), ("company", "office"), ("business", "office"),
)


def classify_phone_type(value) -> Optional[str]:
    """Map a provider's line-type word onto "mobile" or "office".

    None when the word is missing or unrecognised — an unknown line type is
    reported as unknown rather than guessed at, because the whole value of the
    field is that "mobile" can be trusted.
    """
    if not value:
        return None
    word = str(value).strip().lower()
    for token, kind in _PHONE_TYPE_WORDS:
        if token in word:
            return kind
    return None


def clean_phone(value) -> Optional[str]:
    """Return a real number, or None for a missing or masked one.

    Bytemine returns withheld numbers as asterisks from search; an unlock that
    fails quietly can leave those in place, and a string of asterisks stored as
    a phone number is worse than an empty field.
    """
    text = str(value).strip() if value is not None else ""
    if not text or "*" in text:
        return None
    return text


def pick_phone(contact: dict) -> tuple:
    """Choose the best number on a provider record and say what kind it is.

    Returns (number, type) with type "mobile", "office", or None when a number
    came with nothing to identify it. A mobile wins over an office line when a
    contact has both.
    """
    c = contact or {}
    mobile = office = untyped = None

    # An array of numbers carries its own per-entry type. Wiza's list search
    # calls it `phones`, Crustdata's enrich calls it `phone_numbers`.
    entries = list(c.get("phones") or []) + list(c.get("phone_numbers") or [])
    for entry in entries:
        if not isinstance(entry, dict):
            number = clean_phone(entry)
            if number and not untyped:
                untyped = number
            continue
        number = clean_phone(entry.get("pretty_number") or entry.get("number"))
        if not number:
            continue
        kind = classify_phone_type(
            entry.get("type") or entry.get("phone_type") or entry.get("line_type"))
        if kind == "mobile" and not mobile:
            mobile = number
        elif kind == "office" and not office:
            office = number
        elif not kind and not untyped:
            untyped = number

    # Flat keys, where the key name is itself the line type.
    for key in _MOBILE_KEYS:
        if not mobile:
            mobile = clean_phone(c.get(key))
    for key in _OFFICE_KEYS:
        if not office:
            office = clean_phone(c.get(key))
    for key in _UNTYPED_KEYS:
        if not untyped:
            untyped = clean_phone(c.get(key))

    if mobile:
        return mobile, "mobile"
    if office:
        return office, "office"
    return untyped, None


# =============================================================================
# Transform
# =============================================================================

def transform_wiza_contact(contact: dict, search_params: dict = None) -> dict:
    """Transform a Wiza contact object to the internal lead format."""
    search_params = search_params or {}

    emails = contact.get("emails") or []
    primary_email = (
        next((e["email"] for e in emails if e.get("type") == "work"), None)
        or (emails[0]["email"] if emails else None)
        or contact.get("email")
    )

    primary_phone, phone_type = pick_phone(contact)

    return {
        "contact_name": contact.get("full_name"),
        "first_name": contact.get("first_name"),
        "last_name": contact.get("last_name"),
        "job_title": contact.get("title"),
        "linkedin_url": contact.get("linkedin"),
        "business_email": primary_email,
        "email_status": contact.get("email_status"),
        "phone": primary_phone,
        "phone_type": phone_type,
        "location": contact.get("location"),
        "company_name": contact.get("name"),
        "company_domain": contact.get("domain"),
        "industry": contact.get("industry") or search_params.get("industry"),
        "company_size": contact.get("size") or search_params.get("company_size"),
        "company_revenue": contact.get("revenue"),
        "company_funding": contact.get("funding"),
        "technologies": search_params.get("technologies"),
        "raw_data": contact,
    }


def transform_reveal_contact(contact: dict) -> dict:
    """Transform a Wiza *individual_reveal* response into the internal lead format.

    The reveal endpoint's schema differs from the list-contacts schema handled by
    transform_wiza_contact:

      * the person's name is in `name` (there are no first_name/last_name fields),
        whereas list contacts put the *company* name in `name`;
      * the company name is in `company`;
      * the LinkedIn URL is in `linkedin_profile_url`;
      * emails carry `email_type` rather than `type`.

    Passing a reveal object through transform_wiza_contact therefore drops
    first/last name and swaps the person's name into company_name. Reveals get
    their own transform to map every field to the right place.
    """
    full_name = contact.get("name") or contact.get("full_name")
    first_name = contact.get("first_name")
    last_name = contact.get("last_name")
    # The reveal schema has no first/last name — derive them from the full name.
    if full_name and not (first_name or last_name):
        parts = full_name.split()
        if len(parts) >= 2:
            first_name, last_name = parts[0], " ".join(parts[1:])
        elif parts:
            first_name = parts[0]

    emails = contact.get("emails") or []
    primary_email = (
        next((e.get("email") for e in emails
              if e.get("email_type") == "work" or e.get("type") == "work"), None)
        or (emails[0].get("email") if emails else None)
        or contact.get("email")
    )

    primary_phone, phone_type = pick_phone(contact)

    return {
        "contact_name": full_name,
        "first_name": first_name,
        "last_name": last_name,
        "job_title": contact.get("title"),
        "linkedin_url": contact.get("linkedin_profile_url") or contact.get("linkedin"),
        "business_email": primary_email,
        "email_status": contact.get("email_status"),
        "phone": primary_phone,
        "phone_type": phone_type,
        "location": contact.get("location"),
        "company_name": contact.get("company") or contact.get("company_name"),
        "company_domain": contact.get("domain") or contact.get("company_domain"),
        "industry": contact.get("industry"),
        "company_size": contact.get("company_size") or contact.get("size"),
        "company_revenue": contact.get("revenue"),
        "company_funding": contact.get("funding"),
        "technologies": None,
        "raw_data": contact,
    }


def generate_search_hash(params: dict) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()


def extract_json_object(text: str) -> dict:
    """Best-effort parse of a JSON object from an LLM response.

    Models sometimes wrap JSON in ```json fences or add a line of prose despite
    being told not to. Try a straight parse first, then fall back to slicing the
    outermost {...} span. Raises json.JSONDecodeError if no object can be found.
    """
    s = text.strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        start, end = s.find("{"), s.rfind("}")
        if start != -1 and end > start:
            return json.loads(s[start:end + 1])
        raise


# =============================================================================
# Wiza Workflow: Create List → Poll → Fetch Contacts
# =============================================================================

def wiza_no_contacts(response: httpx.Response) -> bool:
    """Wiza's empty-export sentinel is a successful zero-result outcome."""
    return (response.status_code == 400
            and "no contacts to export" in response.text.lower())

async def fetch_from_wiza(params: dict) -> list:
    """
    Wiza three-step workflow:
      1. POST /prospects/create_prospect_list  — create enrichment job with filters
      2. GET  /lists/{id}                      — poll until finished_at is set
      3. GET  /lists/{id}/contacts             — fetch enriched contacts
    """
    # Map legacy signals to job_change_days
    if params.get("signals") and not params.get("job_change_days"):
        if any(s in ("job_change", "promotion", "companyChange") for s in params["signals"]):
            params["job_change_days"] = params.get("signals_since_days", 90)

    searchable_fields = (
        "job_title", "departments", "location", "company_location", "industry",
        "company", "company_domain", "company_size", "seniority", "technologies",
        "intent_topics", "keywords", "revenue_min", "revenue_max", "job_change_days",
    )
    if not any(params.get(k) for k in searchable_fields):
        raise HTTPException(status_code=400, detail="At least one search parameter required")

    headers = {
        "Authorization": f"Bearer {settings.wiza_api_key}",
        "Content-Type": "application/json",
    }

    limit = max(min(params.get("limit", 10), 100), 1)
    list_name = f"salesos-{generate_search_hash(params)[:8]}-{int(datetime.utcnow().timestamp())}"

    def make_body(fil: dict) -> dict:
        return {
            "list": {
                "name": list_name,
                "max_profiles": limit,
                "enrichment_level": "partial",
                "email_options": {
                    "accept_work": True,
                    "accept_personal": False,
                    "accept_generic": False,
                },
                "skip_duplicates": True,
            },
            "filters": fil,
        }

    await resolve_company_domain(params)
    filters = build_wiza_filters(params)
    print(f"Wiza initial filters: {json.dumps(filters)}")

    async with httpx.AsyncClient(timeout=60.0) as client:

        # ---- Step 1: Create prospect list (with progressive filter fallback) ----
        create_resp = None
        for _drop_attempt in range(len(DROPPABLE) + 1):
            body = make_body(filters)
            print(f"Wiza create_prospect_list body: {json.dumps(body)}")

            for attempt in range(3):
                create_resp = await client.post(
                    f"{WIZA_BASE}/prospects/create_prospect_list",
                    headers=headers,
                    json=body,
                )
                print(f"Wiza create status: {create_resp.status_code}")
                if create_resp.status_code != 429:
                    break
                wait = 2 ** attempt
                print(f"Rate limited — retrying in {wait}s")
                await asyncio.sleep(wait)

            print(f"Wiza create response: {create_resp.text[:500]}")

            if create_resp.status_code == 429:
                raise HTTPException(status_code=429, detail="Wiza rate limit reached — please try again in a moment")

            if create_resp.status_code in (200, 201):
                break  # success

            # On error try dropping a filter and retry
            err_text = create_resp.text.lower()
            dropped = False
            for key in DROPPABLE:
                if key in filters and (key in err_text or "invalid" in err_text or "parameter" in err_text):
                    print(f"Dropping filter '{key}' and retrying")
                    del filters[key]
                    dropped = True
                    break
            if not dropped:
                # Nothing droppable is left. If Wiza is objecting to a filter
                # that defines the ICP, say which one instead of failing
                # anonymously — and never retry without it.
                blamed = [k for k in ICP_DEFINING if k in filters and k in err_text]
                if blamed:
                    raise HTTPException(
                        status_code=422,
                        detail=(f"Wiza rejected {', '.join(blamed)}, which defines this "
                                "search. Dropping it would return leads outside the "
                                "requested profile, so the search was not broadened."),
                    )
                raise HTTPException(
                    status_code=create_resp.status_code,
                    detail=f"Wiza list creation error: {create_resp.text}",
                )

        list_id = create_resp.json().get("data", {}).get("id")
        if not list_id:
            print("Wiza returned no list ID")
            return []

        print(f"Wiza list created: id={list_id}")

        # ---- Step 2: Poll until finished ----
        max_polls = 30
        poll_delay = 5.0

        for poll_num in range(max_polls):
            await asyncio.sleep(poll_delay)

            poll_resp = await client.get(
                f"{WIZA_BASE}/lists/{list_id}",
                headers=headers,
            )
            print(f"Wiza poll #{poll_num + 1} status: {poll_resp.status_code}")

            if poll_resp.status_code not in (200, 201):
                print(f"Wiza poll error: {poll_resp.text[:200]}")
                break

            list_data = poll_resp.json().get("data", {})
            finished_at = list_data.get("finished_at")
            list_status = list_data.get("status", "")

            print(f"Wiza list status: {list_status}, finished_at: {finished_at}")

            if finished_at or list_status in ("complete", "finished", "done"):
                print(f"Wiza list finished after {poll_num + 1} poll(s)")
                break

            if list_status in ("failed", "error"):
                print(f"Wiza list failed: {list_data}")
                return []

            poll_delay = min(poll_delay * 1.2, 15.0)

        # ---- Step 3: Fetch contacts ----
        contacts_resp = await client.get(
            f"{WIZA_BASE}/lists/{list_id}/contacts",
            headers=headers,
            params={"segment": "valid"},
        )
        print(f"Wiza contacts status: {contacts_resp.status_code}")
        print(f"Wiza contacts response: {contacts_resp.text[:400]}")

        # Wiza reports an empty completed list as HTTP 400. That is a valid
        # zero-result search, not a broken provider and not a reason to retry a
        # second export segment that will return the same response.
        if wiza_no_contacts(contacts_resp):
            print("Wiza returned 0 contacts")
            return []

        if contacts_resp.status_code not in (200, 201):
            # Try fetching all contacts if "valid" segment returns nothing
            contacts_resp = await client.get(
                f"{WIZA_BASE}/lists/{list_id}/contacts",
                headers=headers,
                params={"segment": "people"},
            )

        if contacts_resp.status_code not in (200, 201):
            return []

        contacts = contacts_resp.json().get("data", [])
        print(f"Wiza returned {len(contacts)} contacts")
        return contacts


# =============================================================================
# Wiza: Prospect Search Preview (synchronous, no enrichment/email credits)
# =============================================================================

async def wiza_prospect_search(params: dict, size: int) -> dict:
    """Synchronous prospect search preview via POST /prospects/search.

    Returns {"total": int, "profiles": [...]} where profiles carry
    full_name, job_title, job_company_name, job_company_website, industry and
    location_name. Unlike the list workflow this is instant and does not spend
    email credits — ideal for "how many match" counts and quick previews.

    Progressively drops droppable filters if Wiza rejects the request.
    """
    searchable_fields = (
        "job_title", "departments", "location", "company_location", "industry",
        "company", "company_domain", "company_size", "seniority", "technologies",
        "intent_topics", "keywords", "revenue_min", "revenue_max", "job_change_days",
    )
    if not any(params.get(k) for k in searchable_fields):
        raise HTTPException(status_code=400, detail="At least one search parameter required")

    headers = {
        "Authorization": f"Bearer {settings.wiza_api_key}",
        "Content-Type": "application/json",
    }

    await resolve_company_domain(params)
    filters = build_wiza_filters(params)
    size = max(min(size, 30), 0)

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = None
        for _drop_attempt in range(len(DROPPABLE) + 1):
            # No `size`. Wiza rejects it outright now — "The size parameter is
            # not allowed" — and it is the only field in this body besides the
            # filters, so every call carrying it 400ed. Company autocomplete
            # runs through here, which is why searching for a company by name
            # returned nothing at all.
            #
            # The cap is applied to what comes back instead. That is where it
            # always mattered: `size` was never a billing control on this
            # endpoint, which is credit-free.
            body = {"filters": filters}
            print(f"Wiza prospect search body: {json.dumps(body)}")

            for attempt in range(3):
                resp = await client.post(
                    f"{WIZA_BASE}/prospects/search", headers=headers, json=body,
                )
                if resp.status_code != 429:
                    break
                wait = 2 ** attempt
                print(f"Rate limited — retrying in {wait}s")
                await asyncio.sleep(wait)

            print(f"Wiza prospect search status: {resp.status_code} {resp.text[:300]}")

            if resp.status_code == 429:
                raise HTTPException(status_code=429, detail="Wiza rate limit reached — please try again in a moment")
            if resp.status_code in (200, 201):
                data = resp.json().get("data", {}) or {}
                profiles = data.get("profiles") or []
                if size and len(profiles) > size:
                    data = {**data, "profiles": profiles[:size]}
                return data

            # Error → try dropping a filter and retry
            err_text = resp.text.lower()
            dropped = False
            for key in DROPPABLE:
                # "parameter" alone used to be enough to blame a filter, so a
                # complaint about a body field sent us dropping the user's
                # criteria one at a time to fix something they had not asked
                # for. The filter has to be named.
                if key in filters and (key in err_text or "invalid" in err_text):
                    print(f"Dropping filter '{key}' and retrying")
                    del filters[key]
                    dropped = True
                    break
            if not dropped:
                # Same rule as the list workflow: an ICP-defining filter is
                # never dropped to make a request succeed.
                blamed = [k for k in ICP_DEFINING if k in filters and k in err_text]
                if blamed:
                    raise HTTPException(
                        status_code=422,
                        detail=(f"Wiza rejected {', '.join(blamed)}, which defines this "
                                "search. Dropping it would return leads outside the "
                                "requested profile, so the search was not broadened."),
                    )
                raise HTTPException(
                    status_code=resp.status_code,
                    detail=f"Wiza prospect search error: {resp.text}",
                )

        # Exhausted droppable filters
        raise HTTPException(status_code=resp.status_code if resp else 502,
                            detail="Wiza prospect search failed after dropping optional filters")


# =============================================================================
# Wiza: Company Enrichment (domain / name / LinkedIn -> firmographics)
# =============================================================================

async def wiza_company_enrich(payload: dict) -> Optional[dict]:
    """Enrich a single company via POST /company_enrichments (2 credits).

    Accepts any of company_name, company_domain, company_linkedin_id,
    company_linkedin_slug. Returns the raw company object, or None if Wiza
    found no data.
    """
    headers = {
        "Authorization": f"Bearer {settings.wiza_api_key}",
        "Content-Type": "application/json",
    }

    print(f"Wiza company enrichment request: {json.dumps(payload)}")

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = None
        for attempt in range(3):
            resp = await client.post(
                f"{WIZA_BASE}/company_enrichments", headers=headers, json=payload,
            )
            if resp.status_code != 429:
                break
            wait = 2 ** attempt
            print(f"Rate limited — retrying in {wait}s")
            await asyncio.sleep(wait)

        print(f"Wiza company enrich status: {resp.status_code} {resp.text[:300]}")

        if resp.status_code == 429:
            raise HTTPException(status_code=429, detail="Wiza rate limit reached — please try again in a moment")
        if resp.status_code == 404:
            return None
        if resp.status_code not in (200, 201):
            raise HTTPException(
                status_code=resp.status_code,
                detail=f"Wiza company enrichment error: {resp.text}",
            )

        data = resp.json().get("data") or {}
        # Wiza returns an empty/blank object when nothing is found
        if not data or not (data.get("company_name") or data.get("domain")):
            return None
        return data


async def resolve_company_domain(params: dict) -> None:
    """Turn a company_domain into a concrete `company` name for people search.

    Wiza's prospect filters can't target a company by domain, so a domain-only
    search is resolved to the company's real name via company enrichment — the
    same domain->company step Wiza's own Company tab does — and that exact name
    drives the job_company filter. Falls back to the domain's root label if
    enrichment finds nothing. Mutates `params` in place. Runs only on cache
    miss (from inside the Wiza fetchers), so it costs at most 2 credits per
    unique search, not per request.
    """
    domain = params.get("company_domain")
    company = params.get("company")
    # The ICP parser / frontend often puts the bare domain in the `company`
    # field too (e.g. company="workflows.io"). A domain isn't a usable company
    # name, so treat it as the domain to resolve rather than an already-resolved
    # company — otherwise we'd skip enrichment and text-match the raw domain,
    # which matches none of the company's actual employees.
    if company and looks_like_domain(company):
        domain = domain or company
        company = None
        params["company"] = None
    if not domain or company:
        return
    name = None
    try:
        enriched = await wiza_company_enrich({"company_domain": domain})
        if enriched:
            name = enriched.get("company_name")
    except HTTPException as exc:
        print(f"Domain resolve: company enrich failed for {domain} ({exc.detail})")
    if name:
        # Exact company entity — the same domain->company step Wiza's Company tab
        # runs. Use the canonical name alone and drop the domain so
        # build_wiza_filters doesn't also OR-in the root-label form, which pulls
        # in unrelated firms that merely share the word (e.g. "workflows").
        params["company"] = name
        params["company_domain"] = None
        print(f"Domain resolve: {domain} -> company '{name}' (exact)")
    else:
        # Enrichment found nothing — keep the domain so build_wiza_filters can
        # fall back to the root-label / full-domain job_company forms.
        params["company_domain"] = domain
        print(f"Domain resolve: {domain} -> no company match, using domain forms")


# =============================================================================
# Company / preview transforms
# =============================================================================

def transform_preview_profile(profile: dict) -> dict:
    """Transform a /prospects/search preview profile to the internal lead shape."""
    return {
        "contact_name": profile.get("full_name"),
        "job_title": profile.get("job_title"),
        "linkedin_url": profile.get("linkedin_url"),
        "location": profile.get("location_name"),
        "company_name": profile.get("job_company_name"),
        "company_domain": profile.get("job_company_website"),
        "industry": profile.get("industry"),
        "raw_data": profile,
    }


def transform_wiza_company(c: dict) -> dict:
    """Normalize a Wiza company_enrichments object to a clean company shape."""
    return {
        "company_name": c.get("company_name"),
        "company_domain": c.get("domain"),
        "industry": c.get("company_industry"),
        "company_size": c.get("company_size_range") or c.get("company_size"),
        "employee_count": c.get("company_size"),
        "revenue_range": c.get("company_revenue_range"),
        "founded": c.get("company_founded"),
        "company_type": c.get("company_type"),
        "description": c.get("company_description"),
        "funding": c.get("company_funding"),
        "last_funding_round": c.get("company_last_funding_round"),
        "last_funding_amount": c.get("company_last_funding_amount"),
        "last_funding_at": c.get("company_last_funding_at"),
        "ticker": c.get("company_ticker"),
        "location": c.get("company_location"),
        "country": c.get("company_country"),
        "region": c.get("company_region"),
        "locality": c.get("company_locality"),
        "postal_code": c.get("company_postal_code"),
        "street": c.get("company_street"),
        "linkedin": c.get("company_linkedin"),
        "linkedin_id": c.get("company_linkedin_id"),
        "twitter": c.get("company_twitter"),
        "facebook": c.get("company_facebook"),
        "raw_data": c,
    }


def aggregate_companies(profiles: list) -> list:
    """Roll up prospect-search preview profiles into unique companies with
    a few sample contacts each. Used by /company/search."""
    companies: dict = {}
    for p in profiles:
        name = p.get("job_company_name")
        domain = p.get("job_company_website")
        key = (domain or name or "").strip().lower()
        if not key:
            continue
        if key not in companies:
            companies[key] = {
                "company_name": name,
                "company_domain": domain,
                "industry": p.get("industry"),
                "location": p.get("location_name"),
                "matched_contacts": 0,
                "sample_contacts": [],
            }
        entry = companies[key]
        entry["matched_contacts"] += 1
        if len(entry["sample_contacts"]) < 5:
            entry["sample_contacts"].append({
                "contact_name": p.get("full_name"),
                "job_title": p.get("job_title"),
                "linkedin_url": p.get("linkedin_url"),
            })
    return sorted(companies.values(), key=lambda c: c["matched_contacts"], reverse=True)


# =============================================================================
# Bytemine provider  (first in the chain — masked search, reveal on unlock)
# =============================================================================

# Bytemine's seniority vocabulary. "C-Team" is the canonical spelling; the API
# also accepts C-Level/C-Suite/CXO aliases, but sending the canonical value
# keeps what we send and what we log identical.
_BM_SENIORITY = {
    "founder": "Owner", "owner": "Owner", "partner": "Partner",
    "cxo": "C-Team", "c-level": "C-Team", "c-suite": "C-Team", "c_suite": "C-Team",
    "executive": "C-Team", "chief": "C-Team",
    "vp": "VP", "vice president": "VP",
    "director": "Director", "head": "Director",
    "manager": "Manager", "senior": "Senior",
    "entry": "Entry", "junior": "Entry", "intern": "Training", "training": "Training",
}

# Bytemine's employee bands. Note the top band is "10000+", not the "10001+"
# Wiza uses — sending the wrong string filters nothing.
_BM_EMPLOYEE_BANDS = [
    (1, 10, "1-10"), (11, 50, "11-50"), (51, 200, "51-200"),
    (201, 500, "201-500"), (501, 1000, "501-1000"),
    (1001, 5000, "1001-5000"), (5001, 10000, "5001-10000"),
]
_BM_TOP_BAND = "10000+"

# Named separately from the parser's _US_STATES (full lowercase names, line ~262)
# which this used to shadow at module scope.
_US_STATE_CODES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL",
    "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT",
    "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI",
    "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "DC",
}

_US_STATE_NAME_TO_CODE = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR",
    "california": "CA", "colorado": "CO", "connecticut": "CT", "delaware": "DE",
    "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID",
    "illinois": "IL", "indiana": "IN", "iowa": "IA", "kansas": "KS",
    "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD",
    "massachusetts": "MA", "michigan": "MI", "minnesota": "MN",
    "mississippi": "MS", "missouri": "MO", "montana": "MT", "nebraska": "NE",
    "nevada": "NV", "new hampshire": "NH", "new jersey": "NJ",
    "new mexico": "NM", "new york": "NY", "north carolina": "NC",
    "north dakota": "ND", "ohio": "OH", "oklahoma": "OK", "oregon": "OR",
    "pennsylvania": "PA", "rhode island": "RI", "south carolina": "SC",
    "south dakota": "SD", "tennessee": "TN", "texas": "TX", "utah": "UT",
    "vermont": "VT", "virginia": "VA", "washington": "WA",
    "west virginia": "WV", "wisconsin": "WI", "wyoming": "WY",
    "district of columbia": "DC",
}


# Country name (or code) -> ISO 3166 alpha-2. /contacts/search has no country
# field, so these are refused there rather than searched as a city called
# "Germany"; /b2b-search does have one and uses the code.
_BM_COUNTRY_CODE = {
    "us": "US", "usa": "US", "u.s.": "US", "u.s.a.": "US",
    "united states": "US", "america": "US",
    "gb": "GB", "uk": "GB", "united kingdom": "GB", "great britain": "GB",
    "britain": "GB", "england": "GB", "scotland": "GB", "wales": "GB",
    "ca": "CA", "canada": "CA", "au": "AU", "australia": "AU",
    "de": "DE", "germany": "DE", "fr": "FR", "france": "FR",
    "es": "ES", "spain": "ES", "it": "IT", "italy": "IT",
    "nl": "NL", "netherlands": "NL", "se": "SE", "sweden": "SE",
    "no": "NO", "norway": "NO", "dk": "DK", "denmark": "DK",
    "fi": "FI", "finland": "FI", "ch": "CH", "switzerland": "CH",
    "at": "AT", "austria": "AT", "be": "BE", "belgium": "BE",
    "ie": "IE", "ireland": "IE", "in": "IN", "india": "IN",
    "sg": "SG", "singapore": "SG", "il": "IL", "israel": "IL",
    "br": "BR", "brazil": "BR", "mx": "MX", "mexico": "MX",
    "ar": "AR", "argentina": "AR", "co": "CO", "colombia": "CO",
    "cl": "CL", "chile": "CL", "jp": "JP", "japan": "JP",
    "kr": "KR", "south korea": "KR", "korea": "KR",
    "cn": "CN", "china": "CN", "tw": "TW", "taiwan": "TW",
    "nz": "NZ", "new zealand": "NZ", "za": "ZA", "south africa": "ZA",
    "ng": "NG", "nigeria": "NG", "ke": "KE", "kenya": "KE",
    "pl": "PL", "poland": "PL", "pt": "PT", "portugal": "PT",
    "cz": "CZ", "czechia": "CZ", "czech republic": "CZ",
    "ro": "RO", "romania": "RO", "hu": "HU", "hungary": "HU",
    "ua": "UA", "ukraine": "UA", "ae": "AE", "united arab emirates": "AE",
    "sa": "SA", "saudi arabia": "SA", "tr": "TR", "turkey": "TR",
    "ru": "RU", "russia": "RU",
    # Everything below was missing, and a country missing from this map is not
    # refused — classify_location falls through to "city", because any token
    # longer than two characters that is not a US state is read as one. So a
    # search for Lithuania went out as cities:["Lithuania"] to GetLeads, a
    # 25-mile radius around a free-form city called "Lithuania" to Fiber, and
    # city:"Lithuania" to MoltSets. No person's city is "Lithuania", so all
    # three answered zero while reporting success, and the user saw an empty
    # page for a market that is full of people.
    #
    # Names only, deliberately. The frontend's normalizeCountry passes a
    # country it does not know through unchanged, which is exactly how the
    # name arrives here; a two-letter token always comes from its own map and
    # already resolves. Adding two-letter aliases here would also quietly
    # reassign "MT", "PA", "MA", "TN", "AZ" and "ID" away from the US states
    # that share them, which is a different decision than fixing this bug.
    "lithuania": "LT", "latvia": "LV", "estonia": "EE",
    "greece": "GR", "slovakia": "SK", "slovenia": "SI", "croatia": "HR",
    "serbia": "RS", "bulgaria": "BG", "iceland": "IS", "luxembourg": "LU",
    "malta": "MT", "cyprus": "CY", "belarus": "BY",
    "vietnam": "VN", "viet nam": "VN", "thailand": "TH", "malaysia": "MY",
    "indonesia": "ID", "philippines": "PH", "the philippines": "PH",
    "hong kong": "HK", "pakistan": "PK", "bangladesh": "BD",
    "sri lanka": "LK", "nepal": "NP", "kazakhstan": "KZ",
    "armenia": "AM", "azerbaijan": "AZ",
    "egypt": "EG", "morocco": "MA", "tunisia": "TN", "algeria": "DZ",
    "ghana": "GH", "ethiopia": "ET", "tanzania": "TZ", "uganda": "UG",
    "zimbabwe": "ZW", "zambia": "ZM", "senegal": "SN", "cameroon": "CM",
    "peru": "PE", "ecuador": "EC", "venezuela": "VE", "uruguay": "UY",
    "paraguay": "PY", "bolivia": "BO", "panama": "PA", "guatemala": "GT",
    "costa rica": "CR", "jamaica": "JM",
    "qatar": "QA", "kuwait": "KW", "bahrain": "BH", "oman": "OM",
    "jordan": "JO", "lebanon": "LB", "iraq": "IQ",
}

# Two-letter codes that name a US state *and* a country we recognise — CA, DE,
# IN, IL and so on. They are read as countries, because that is what produces
# them: fetch-external-leads sets `location` from normalizeCountry(), so a
# two-letter location is always an ISO country code. Reading "CA" as California
# meant every search for Canada came back from the wrong continent. A US state
# arrives by name ("Texas"), which is unambiguous.
#
# Derived rather than listed: written by hand it drifts from the country map it
# describes, and a code in one but not the other is a silent misread.
#
# Derived from the map's *keys*, not its values. A code only reaches the country
# branch when the map can be looked up by it, and the two are not the same set:
# adding Lithuania, Malta, Panama and the rest put MT, PA, MA, TN, AZ and ID
# among the values while their two-letter spellings were deliberately left out,
# because those tokens mean the US state to anyone typing them. Reading values
# here claimed six codes resolved to countries when they still resolve to
# states — describing behaviour the code does not have.
_STATE_CODE_IS_ALSO_A_COUNTRY = _US_STATE_CODES & {
    _alias.upper() for _alias in _BM_COUNTRY_CODE if len(_alias) == 2
}

# Reverse lookups, for providers whose filters take names where classify_location
# hands back a code. Derived from the maps above rather than written out again,
# so a country added in one place cannot go missing here.
#
# The longest spelling of each code wins, because the aliases are abbreviations
# of the real name: "us", "usa" and "united states" all map to US, and only the
# last of those is what a country-name filter will match.
_GL_COUNTRY_NAME: dict = {}
for _name, _code in sorted(_BM_COUNTRY_CODE.items(), key=lambda kv: -len(kv[0])):
    _GL_COUNTRY_NAME.setdefault(_code, _name.title())

# Where "longest spelling wins" picks the wrong one. The rule works because the
# short forms are abbreviations, but an alias can be *longer* than the real
# name — "viet nam" beats "vietnam", "the philippines" beats "philippines" —
# and these names are sent to GetLeads and MoltSets as exact-match filters, so
# the wrong spelling is a market that silently returns nobody. Title-casing is
# wrong for the same reason wherever a name carries a lowercase connective.
_GL_COUNTRY_NAME.update({
    "VN": "Vietnam",
    "PH": "Philippines",
})
_US_STATE_CODE_TO_NAME = {
    _code: _name.title() for _name, _code in _US_STATE_NAME_TO_CODE.items()
}


# Continents and multi-country regions. An ICP routinely names one — "founders
# in Europe", "APAC", "the Nordics" — and none of these providers has a field
# for it: they filter by country, state or city.
#
# Without this set they fell through to "city", so "Europe" was sent as
# cities:["Europe"] to Bytemine and city:"Europe" to /b2b-search. No company is
# in a city called Europe, so those searches returned total_companies 0 while
# reporting success. A region has to be recognised as a region precisely so it
# can be refused: the fan-out then reaches Crustdata, whose location field is a
# text match over the full location string and does match "Europe".
_REGIONS = frozenset({
    "africa", "americas", "antarctica", "asia", "asia pacific", "asia-pacific",
    "apac", "anz", "australasia", "benelux", "british isles", "caribbean",
    "central america", "central asia", "cis", "dach", "eastern europe", "emea",
    "europe", "eu", "european union", "iberia", "latam", "latin america",
    "mena", "middle east", "middle east and africa", "nordics", "nordic",
    "north america", "northern europe", "oceania", "scandinavia",
    "south america", "south asia", "southeast asia", "south east asia",
    "sub-saharan africa", "western europe", "worldwide", "global",
})


def classify_location(token: str) -> tuple[str, str]:
    """Read one location string as a region, US state, country or city.

    Returns (kind, value) where kind is "region" (a continent or multi-country
    bloc, no provider has a field for it), "state" (2-letter code), "country"
    (ISO alpha-2), "city" (the token as given), or "unknown" for a two-letter
    token that is neither a state nor a country we recognise.

    Regions are checked first: "Europe" is not a city, and treating it as one
    is a filter that matches nothing while looking like it worked.

    State names are checked before country codes so "Georgia" the state and "GA"
    the code do not collide, and two-letter codes resolve to countries — see
    _STATE_CODE_IS_ALSO_A_COUNTRY for why.
    """
    token = (token or "").strip()
    lowered = token.lower()
    upper = token.upper()

    if lowered in _REGIONS:
        return "region", token
    state_code = _US_STATE_NAME_TO_CODE.get(lowered)
    if state_code:
        return "state", state_code
    if lowered in _BM_COUNTRY_CODE:
        return "country", _BM_COUNTRY_CODE[lowered]
    if upper in _US_STATE_CODES:
        return "state", upper
    if len(token) > 2:
        return "city", token
    return "unknown", token


# One seniority idea, several spellings. _SENIORITY_RULES emits canonical keys
# while callers hand us whatever the parser or the caller wrote, so both sides
# are folded onto the same word before being compared. Without this, "CEO" +
# seniority "cxo" reads as two different criteria when it is one.
#
# founder and owner are deliberately the same bucket: every provider here maps
# them to a single level (Bytemine "Owner", Crustdata "Owner", ColdIQ "owner"),
# so a title of "Founder" does imply a stated seniority of "owner".
_CANONICAL_SENIORITY = {
    "founder": "owner", "co-founder": "owner", "cofounder": "owner",
    "owner": "owner", "partner": "partner",
    "cxo": "c_suite", "c-level": "c_suite", "c-suite": "c_suite",
    "c_suite": "c_suite", "executive": "c_suite", "chief": "c_suite",
    "vp": "vp", "vice president": "vp", "svp": "vp", "evp": "vp",
    "director": "director", "head": "manager", "manager": "manager",
    "senior": "senior", "sr": "senior",
    "entry": "junior", "junior": "junior", "intern": "junior",
    "training": "junior",
}


def _canonical_seniority(value: str) -> str:
    key = (value or "").strip().lower()
    return _CANONICAL_SENIORITY.get(key, key)


def title_supersedes_seniority(job_title: str, seniority: str) -> bool:
    """True when the job title already speaks to level, so don't also filter on it.

    Two cases, one answer.

    **The title agrees.** One word in the request produced both: "AI SaaS
    founders" runs through _SENIORITY_RULES to seniority="founder" and through
    _TITLE_PHRASES to job_title="Founder". The user stated one criterion and we
    send two, ANDed. That costs nothing only if the provider agrees with us
    about which band a "Founder" sits in. Bytemine and Crustdata do not: both
    returned zero for every `title ~ "Founder" AND seniority = Owner` search in
    production, while Wiza — whose taxonomy happens to agree — returned real
    people for the identical query. The provider was not out of data; the
    second filter removed everyone the first one found.

    **The title disagrees.** From production: an ICP of "Founders, Heads of
    Sales, or VPs of Sales" fans out to one search per title, and every one of
    them carries the seniority the parser read off the word *Founders*:

        job_title="VP of Sales", seniority="owner"

    Nobody asked for a VP of Sales who is also an owner. The seniority is a
    leftover from a sibling search. ANDing it either returns nobody or returns
    whoever the provider's taxonomy happens to put in both buckets, which is
    the "leads nothing like what I searched for" report.

    Both cases resolve the same way: the title is the more specific statement
    and the one the user actually typed, so it wins. This cannot widen the
    search past what was asked — the title filter still carries the level word
    — it only stops us asserting a second, weaker claim on top of it.

    A title with no level in it (an "Account Executive", an "Engineer") states
    nothing to supersede, so a seniority sent with one is a real criterion and
    is kept.
    """
    if not job_title or not seniority:
        return False
    title = str(job_title).strip().lower()
    return any(re.search(pattern, title) for pattern, _ in _SENIORITY_RULES)


def bytemine_employee_band(size: str):
    """Map a headcount range onto a Bytemine employee band, or None.

    Accepts the "N-M" / "N+" shapes the rest of the pipeline uses and picks the
    band containing the range's floor. Returns None when there is no number to
    read, so the caller can decline the search rather than drop the filter.
    """
    if not size:
        return None
    numbers = [int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", str(size))]
    if not numbers:
        return None
    floor = min(numbers)
    for low, high, band in _BM_EMPLOYEE_BANDS:
        if floor <= high:
            return band
    return _BM_TOP_BAND


# =============================================================================
# GetLeads  (https://app.getleads.io)
# =============================================================================
#
# The first provider in the chain that can express a whole ICP as hard filters.
# Bytemine has no country field, Crustdata matches location as loose text, and
# ColdIQ has no industry or headcount field at all — which is why a search for
# "founders at 1-10 employee AI SaaS" came back with a Software Engineer at
# Google. /api/v1/contacts/search filters on industry, headcount band, seniority
# and geography together, so the stated segment is actually applied.
#
# It also has what nothing else in the chain has: a real `offset`. Repeat leads
# on ColdIQ have to be filtered out after the fact because its API cannot skip;
# here page two is page two.
#
# Cost: 1 credit per record *returned* by search, so this leg is billed like
# Wiza rather than like the reveal-on-unlock providers — it is capped to the
# page size and never over-fetches speculatively. `/search/count` is free, which
# is why the count is what gets logged rather than a second billed call.

GETLEADS_BASE = "https://app.getleads.io"

# How many pages a single search will walk looking for people it has not shown
# before. Each page is a round trip and is billed per record returned, so this
# is deliberately small: three depths of "everyone here is already seen" is a
# genuine no-new-results answer, not a reason to keep paying to page.
GETLEADS_MAX_PAGES = 3

# Their documented job-level enum: C-Team, VP, Director, Manager, Staff, Other.
# Only mappings the docs evidence are listed. "founder" and "owner" have no
# level of their own — the docs put founders under the CEO/Founder *persona*,
# and their own decision-maker lookup treats C-Team as the top level — so they
# map there. Anything unmapped is omitted rather than guessed: the job title
# filter still narrows the search.
_GL_SENIORITY = {
    "cxo": "C-Team", "c-level": "C-Team", "c-suite": "C-Team",
    "c_suite": "C-Team", "executive": "C-Team", "chief": "C-Team",
    "founder": "C-Team", "owner": "C-Team",
    "vp": "VP", "vice president": "VP", "svp": "VP", "evp": "VP",
    "director": "Director",
    "manager": "Manager", "head": "Manager",
}

# Their `regions` enum, and the continents they accept separately. This is the
# only provider in the chain with a field for either, which is what makes a
# search for "Europe" answerable here instead of merely refused.
_GL_REGION = {
    "emea": "EMEA", "apac": "APAC", "asia pacific": "APAC",
    "asia-pacific": "APAC", "anz": "APAC", "australasia": "APAC",
    "latam": "LATAM", "latin america": "LATAM",
    "noram": "NORAM", "north america": "NORAM", "americas": "NORAM",
}
_GL_CONTINENT = {
    "europe": "Europe", "asia": "Asia", "africa": "Africa",
    "south america": "South America", "oceania": "Oceania",
    "antarctica": "Antarctica",
}


def build_getleads_filters(p: dict) -> dict:
    """Translate internal search params into a GetLeads `filters` object.

    Almost nothing is refused here, because almost everything is expressible —
    which is the point of adding it. Industry reuses the LinkedIn spellings
    Bytemine needs (`_BM_INDUSTRY`): GetLeads documents its `industries` filter
    as LinkedIn's 441 categories, the same vocabulary.
    """
    f: dict = {}

    refuse_unexpressible(p, "technologies", "intent_topics",
                         "revenue_min", "revenue_max")

    if p.get("job_title"):
        f["job_titles"] = [p["job_title"]]
    if p.get("seniority") and not title_supersedes_seniority(
            p.get("job_title"), p["seniority"]):
        mapped = _GL_SENIORITY.get(str(p["seniority"]).strip().lower())
        if mapped:
            f["seniority"] = [mapped]
    if p.get("departments"):
        depts = p["departments"]
        f["job_functions"] = depts if isinstance(depts, list) else [depts]

    if p.get("industry"):
        # Their validator names the vocabulary in its own 400: "Valid values: IT
        # Services and IT Consulting, Hospitals and Health Care, ...". That is
        # current LinkedIn, not the classic spelling Bytemine takes, and the
        # difference is not cosmetic — "Food & Beverages" is a 400 that drops
        # this leg out of the search.
        mapped = modern_linkedin_industry(p["industry"])
        if not mapped:
            raise ProviderUnsupported("industry", p["industry"])
        f["industries"] = [mapped]

    # Numeric bounds rather than the band labels: the server maps a range onto
    # its headcount bands, so we do not have to guess how it spells "1 to 10".
    if p.get("company_size"):
        lo, hi = _size_bounds(p["company_size"])
        if lo is None and hi is None:
            raise ProviderUnsupported("company_size", p["company_size"])
        if lo is not None:
            f["employees_min"] = lo
        if hi is not None:
            f["employees_max"] = hi

    domain = p.get("company_domain")
    company = p.get("company")
    if company and not domain and looks_like_domain(company):
        domain, company = company, None
    if domain:
        f["domains"] = [domain_host(domain)]
    elif company:
        f["company_name"] = company

    # A segment phrase belongs against the company's own description of itself,
    # which is where "AI SaaS" is actually written down.
    #
    # semantic_keywords are the same kind of phrase recovered from the user's
    # sentence when the frontend's parser folded it into an industry and dropped
    # the rest. This leg is usually the one that actually returns rows, so
    # without them a search for "B2B AI SaaS founders" was answered with any
    # founder at any small software company anywhere.
    segment = p.get("keywords") or p.get("semantic_keywords")
    if segment:
        f["company_description"] = str(segment)

    location = p.get("location") or p.get("company_location")
    if location:
        token = str(location)
        lowered = token.strip().lower()
        kind, value = classify_location(token)
        if kind == "region":
            if lowered in _GL_REGION:
                f["regions"] = [_GL_REGION[lowered]]
            elif lowered in _GL_CONTINENT:
                f["continents"] = [_GL_CONTINENT[lowered]]
            else:
                raise ProviderUnsupported("location", location)
        elif kind == "country":
            # Their filter takes country *names*; classify_location hands back
            # an ISO-2 code, so it is turned back into the name it came from.
            f["countries"] = [_GL_COUNTRY_NAME.get(value, token)]
        elif kind == "state":
            f["states"] = [_US_STATE_CODE_TO_NAME.get(value, value)]
        elif kind == "city":
            f["cities"] = [token]
        else:
            raise ProviderUnsupported("location", location)

    if not f:
        raise HTTPException(status_code=400, detail="At least one search parameter required")
    return f


def transform_getleads_contact(record: dict) -> dict:
    """Map one GetLeads contact row onto our lead shape.

    Their contact rows come from the same index the enrichment endpoints read,
    so the documented field names (first_name, last_name, email_address,
    cellphone, domain_org, org_company_name, person_country_name) are the ones
    read first; the camelCase convenience keys their responses also carry are
    accepted as fallbacks.
    """
    r = record or {}

    def pick(*names):
        for name in names:
            value = r.get(name)
            if value not in (None, ""):
                return value
        return None

    first = pick("first_name", "firstName") or ""
    last = pick("last_name", "lastName") or ""
    name = pick("full_name", "fullName", "name") or f"{first} {last}".strip()
    email = pick("email_address", "emailAddress", "email")
    phone, phone_type = pick_phone(r)
    if not phone:
        phone = clean_phone(pick("cellphone", "cellPhone", "phone_number"))
        phone_type = "mobile" if phone else None

    return {
        "contact_name": name or None,
        "first_name": first or None,
        "last_name": last or None,
        "job_title": pick("title", "job_title", "jobTitle", "position"),
        "company_name": pick("org_company_name", "company_name", "companyName",
                             "organization"),
        "company_domain": domain_host(
            pick("domain_org", "company_domain", "domain", "website") or "") or None,
        "business_email": email,
        # Their own verification verdict, carried through so the reveal-time
        # check can tell "already known bad" from "not yet checked".
        "email_status": pick("email_status", "emailStatus"),
        "phone": phone,
        "phone_type": phone_type,
        "phone_available": bool(phone),
        "linkedin_url": pick("person_linkedin_url", "linkedin_url", "linkedinUrl",
                             "profileUrl"),
        "industry": pick("industry", "org_industry", "company_industry"),
        "country": pick("person_country_name", "country", "countryName"),
        "provider": "getleads",
    }


def transform_treg_person(record: dict, search_params: dict = None) -> dict:
    """Normalize Treg's routed people output without depending on its child.

    Routed endpoints return a stable top-level person shape, but `raw` remains
    provider-native. The fallbacks below tolerate both so adding a new child to
    Treg does not require another provider implementation here.
    """
    r = record or {}
    search_params = search_params or {}

    def pick(*names):
        for name in names:
            value = r.get(name)
            if value not in (None, "", [], {}):
                return value
        return None

    first = pick("first_name", "firstName")
    last = pick("last_name", "lastName")
    name = pick("full_name", "fullName", "name") or " ".join(
        part for part in (first, last) if part)
    company = pick("company", "company_name", "companyName", "organization")
    if isinstance(company, dict):
        company_name = company.get("name")
        company_domain = company.get("domain") or company.get("website")
        company_industry = company.get("industry")
        company_headcount = company.get("employeeCount") or company.get("employee_count")
    else:
        company_name = company
        company_domain = pick("company_domain", "companyDomain", "domain", "website")
        company_industry = None
        company_headcount = None
    phone, phone_type = pick_phone(r)
    location = pick("location", "country")
    if isinstance(location, dict):
        location = ", ".join(
            str(location.get(key)) for key in ("city", "state", "country")
            if location.get(key)) or None

    return {
        "contact_name": name or None,
        "first_name": first,
        "last_name": last,
        "job_title": pick("title", "job_title", "jobTitle", "position"),
        "linkedin_url": pick("linkedin_url", "linkedinUrl", "linkedin", "profile_url"),
        "business_email": pick("email", "business_email", "work_email"),
        "email_status": pick("email_status", "emailStatus"),
        "phone": phone,
        "phone_type": phone_type,
        "location": location,
        "company_name": company_name,
        "company_domain": domain_host(company_domain or "") or None,
        "industry": (pick("industry", "company_industry") or company_industry
                     or search_params.get("industry")),
        "company_size": (pick("company_size", "headcount")
                         or (_size_bucket(company_headcount) if company_headcount else None)
                         or search_params.get("company_size")),
        "company_headcount": company_headcount,
        "company_revenue": pick("revenue", "company_revenue"),
        "company_funding": pick("funding", "company_funding"),
        "technologies": pick("technologies") or search_params.get("technologies"),
        "provider": "treg",
        "raw_data": r,
    }


def build_treg_people_search(params: dict, limit: int) -> dict:
    """Map the filters supported by Treg's routed lead-search capability."""
    unsupported = [
        field for field in (
            "departments", "company_size", "technologies", "intent_topics",
            "revenue_min", "revenue_max", "job_change_days", "signals",
        ) if params.get(field)
    ]
    if unsupported:
        raise ProviderUnsupported(", ".join(unsupported), "requested")

    location = params.get("location") or params.get("company_location")
    location_kind, normalized_location = classify_location(location) if location else (None, None)
    payload = {
        "q": params.get("query") or params.get("company"),
        "company_domain": params.get("company_domain"),
        "title": params.get("job_title"),
        "country": normalized_location if location_kind == "country" else None,
        "location": normalized_location if location_kind != "country" else None,
        "limit": max(min(int(limit or 10), 100), 1),
    }
    keywords = []
    if params.get("keywords"):
        keywords.extend(x.strip() for x in str(params["keywords"]).split(",") if x.strip())
    if params.get("industry"):
        keywords.append(str(params["industry"]))
    if params.get("seniority"):
        keywords.append(str(params["seniority"]))
    if keywords:
        payload["keywords"] = list(dict.fromkeys(keywords))
    return {k: v for k, v in payload.items() if v not in (None, "", [])}


def build_treg_leadsforge_search(params: dict, limit: int) -> dict:
    """Build an exact firmographic search for Treg's LeadsForge endpoint."""
    unsupported = [
        field for field in (
            "intent_topics", "revenue_min", "revenue_max", "job_change_days", "signals",
        ) if params.get(field)
    ]
    if unsupported:
        raise ProviderUnsupported(", ".join(unsupported), "requested")

    payload: dict = {"limit": max(min(int(limit or 10), 100), 1)}
    if params.get("company_domain"):
        payload["companyDomains"] = {"include": [domain_host(params["company_domain"])]}
    elif params.get("company"):
        payload["companyNames"] = {"include": [params["company"]]}
    if params.get("company_size"):
        low, high = _size_bounds(params["company_size"])
        if low is None and high is None:
            raise ProviderUnsupported("company_size", params["company_size"])
        payload["companyEmployeeNumberRange"] = {
            key: value for key, value in (("min", low), ("max", high))
            if value is not None
        }
    if params.get("industry"):
        payload["companyIndustries"] = {"include": [str(params["industry"]).lower()]}
    if params.get("technologies"):
        payload["companyTechnologies"] = {"any": params["technologies"]}
    if params.get("keywords"):
        payload["companyKeywords"] = {"include": [params["keywords"]]}
    if params.get("job_title"):
        payload["leadJobTitles"] = {"include": [params["job_title"]]}
    if params.get("seniority"):
        payload["leadSeniorities"] = {"include": [_canonical_seniority(params["seniority"])]}
    if params.get("departments"):
        payload["leadDepartments"] = {"include": params["departments"]}
    if params.get("location"):
        payload["leadLocations"] = {"include": [params["location"]]}
    if params.get("company_location"):
        payload["companyLocations"] = {"include": [params["company_location"]]}
    payload["companyRequired"] = True
    return payload


def treg_search_plan(params: dict, limit: int) -> tuple[str, dict]:
    """Choose the Treg lead endpoint that can express the requested ICP."""
    needs_firmographics = any(
        params.get(field) for field in ("company_size", "technologies", "departments"))
    if needs_firmographics:
        return "leadsforge.people.search", build_treg_leadsforge_search(params, limit)
    return "treg.people.search", build_treg_people_search(params, limit)


async def treg_person_search(params: dict, limit: int, cursor: str = None) -> dict:
    endpoint_id, payload = treg_search_plan(params, limit)
    data = await treg_call(
        endpoint_id, payload, "lead-search", query={"cursor": cursor} if cursor else None)
    if endpoint_id == "leadsforge.people.search":
        people = data.get("leads") or [] if isinstance(data, dict) else []
        total = len(people)
        next_cursor = data.get("cursor") if isinstance(data, dict) else None
    else:
        output = data.get("output") if isinstance(data, dict) else None
        output = output if isinstance(output, dict) else {}
        people = output.get("people") or []
        total = output.get("total") or len(people)
        next_cursor = output.get("next_cursor")
    if not isinstance(people, list):
        people = []
    return {
        "profiles": people,
        "total": total,
        "next_cursor": next_cursor,
    }


async def getleads_call(path: str, body: dict) -> dict:
    """POST to GetLeads and return the parsed body, mapping their errors onto ours."""
    headers = {
        "Authorization": f"Bearer {settings.getleads_api_key or ''}",
        "Content-Type": "application/json",
    }
    async with httpx.AsyncClient(timeout=90.0) as client:
        resp = await client.post(f"{GETLEADS_BASE}{path}", headers=headers, json=body)

    print(f"GetLeads {path} status: {resp.status_code} {resp.text[:300]}")
    if resp.status_code == 401:
        raise HTTPException(status_code=502, detail="GetLeads rejected the API key")
    if resp.status_code == 402:
        raise HTTPException(
            status_code=402,
            detail="GetLeads credits exhausted — top up to keep searching")
    if resp.status_code == 429:
        raise HTTPException(status_code=429,
                            detail="GetLeads rate limit — try again in a moment")
    if resp.status_code not in (200, 201, 202):
        raise HTTPException(
            status_code=resp.status_code if resp.status_code < 500 else 502,
            detail=f"GetLeads error: {resp.text[:300]}")
    try:
        payload = resp.json()
    except ValueError:
        raise HTTPException(status_code=502, detail="GetLeads returned a non-JSON body")

    # GetLeads does not answer 402 when the account is spent. It answers a
    # cheerful 200 with `credits_exhausted: true`, zero contacts and a discount
    # code — which reads to the chain as "no such people", and read that way for
    # a whole production log. Latched like any other empty account, so the walk
    # stops paying a round trip to hear it.
    if isinstance(payload, dict):
        provider_note_exhausted("getleads", bool(payload.get("credits_exhausted")),
                                "GetLeads")
        balance_seen_in_reply("getleads", payload)
    return payload


def _getleads_timed_out(failure: HTTPException) -> bool:
    """True for the 502 GetLeads returns when a search runs past its 50s budget."""
    return "search_timeout" in str(getattr(failure, "detail", ""))


async def getleads_person_search(params: dict, limit: int, offset: int = 0) -> dict:
    """Search the GetLeads contact index.

    Billed per record returned, so `limit` is the page size and nothing more:
    this leg never over-fetches to compensate for filtering, because unlike
    ColdIQ it does not have to — `offset` moves to genuinely new rows.
    """
    body = {
        "filters": build_getleads_filters(params),
        "limit": max(min(limit, 50000), 1),
        "offset": max(offset, 0),
        # Without this one prolific company can fill a whole page.
        "max_per_company": 3,
    }
    print(f"GetLeads search body: {json.dumps(body)[:400]}")
    try:
        if provider_out_of_credits("getleads"):
            return {"profiles": [], "total": 0, "next_offset": None}
        data = await getleads_call("/api/v1/contacts/search", body)
    except HTTPException as failure:
        # "Search timed out after 50s. Narrow the query (add filters such as
        # seniority, job_functions, industries, or countries; reduce limit; or
        # lower/remove max_per_company) and retry." Their own message names the
        # remedy, and query_credits_used is 0 on a timeout, so the retry is
        # free. max_per_company is ours rather than the user's — dropping it can
        # let one company fill the page, which is a worse page than no page.
        if not _getleads_timed_out(failure) or "max_per_company" not in body:
            raise
        # The first attempt already spent ~60 seconds. A second one that cannot
        # finish inside the search's remaining budget does not buy a page — it
        # spends the time the legs behind this one need, and they are the ones
        # that will actually answer.
        left = search_seconds_left()
        if left is not None and left < GETLEADS_TIMEOUT_SECONDS:
            print(f"GetLeads timed out with {int(left)}s of the search budget left — "
                  "not retrying, the rest of the chain needs that time")
            raise
        print("GetLeads timed out — retrying once without max_per_company, "
              "which is the narrowing its own error suggests")
        narrowed = {k: v for k, v in body.items() if k != "max_per_company"}
        data = await getleads_call("/api/v1/contacts/search", narrowed)

    contacts = data.get("contacts") or data.get("results") or data.get("data") or []
    contacts = [c for c in contacts if isinstance(c, dict)]
    if contacts:
        print(f"GetLeads record keys: {sorted(contacts[0].keys())[:25]}")

    return {
        "profiles": contacts,
        "total": data.get("total_available") or len(contacts),
        "next_offset": data.get("next_offset") if data.get("has_more") else None,
    }


async def fetch_from_getleads(params: dict) -> list:
    """People-search fetcher for /search — returns raw GetLeads contact rows."""
    limit = max(min(params.get("limit", 10), 100), 1)
    data = await getleads_person_search(params, limit)
    return data["profiles"]


# =============================================================================
# Findymail  (https://app.findymail.com)
# =============================================================================
#
# Three different jobs, and the useful ones are not the search.
#
# Its synchronous endpoints answer two problems this chain has right now.
# /api/search/business-profile turns a LinkedIn URL into a verified email —
# which is exactly what a ColdIQ lead is missing, since that provider can
# return a person as nothing but a profile URL and a headline. And /api/verify
# is a second deliverability checker, which matters because ColdIQ is both the
# only verifier and the thing that runs out of credits.
#
# Both are charged only on success ("uses one finder credit if a verified email
# is found"), so a miss costs nothing and they can be tried freely.
#
# Its search — Intellimatch — is asynchronous: submit a natural-language query,
# get a hash, poll for completion, then page the results. That is a poor fit for
# a request a user is waiting on, so the leg is bounded (see FINDYMAIL_POLL_*)
# and sits late in the waterfall.

FINDYMAIL_BASE = "https://app.findymail.com"

# How long a live search will wait for an Intellimatch task. Findymail queues
# these; a large export can take minutes, which no one is going to sit through.
# On a timeout the hash is logged so the same task can be collected later rather
# than re-run — the credits are already spent either way.
FINDYMAIL_POLL_SECONDS = 25.0
FINDYMAIL_POLL_INTERVAL = 2.5


async def findymail_call(method: str, path: str, *, json_body: dict = None,
                         params: dict = None) -> tuple:
    """Call Findymail. Returns (status_code, parsed body or None).

    Returns rather than raises for the outcomes that are ordinary here: 402 out
    of credits and 423 subscription paused are states of their account, not
    failures of this request, and a leg that raises on them takes the whole
    search down with it.
    """
    # Same latch as ColdIQ and Fiber: 402 is a state of the account, and an
    # account that has been empty since yesterday will be empty in a minute.
    # 423 is a paused subscription, which is even less likely to fix itself
    # between two searches.
    if provider_out_of_credits("findymail"):
        return 402, None

    headers = {
        "Authorization": f"Bearer {settings.findymail_api_key or ''}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.request(
                method, f"{FINDYMAIL_BASE}{path}",
                headers=headers, json=json_body, params=params)
    except httpx.HTTPError as exc:
        print(f"Findymail {path} unreachable: {exc}")
        return 0, None

    provider_note_exhausted("findymail", resp.status_code in (402, 423), "Findymail")
    if resp.status_code != 200:
        print(f"Findymail {path} status: {resp.status_code} {resp.text[:200]}")
    try:
        return resp.status_code, resp.json()
    except ValueError:
        # /api/verify documents a text/plain body holding JSON.
        try:
            return resp.status_code, json.loads(resp.text)
        except ValueError:
            return resp.status_code, None


def findymail_domain_for(domain: str = None, company: str = None) -> Optional[str]:
    """A real mail domain for /api/search/name, or None when we only have a name.

    /api/search/name matches a person against a company's mail domain, so it
    needs an actual domain. Falling back to the company name sent it strings
    like "Uncapped", which cannot resolve: the leg was a guaranteed miss on
    every lead we knew only by name, which is most of them. Worse than wasted —
    a garbage domain that did match would hand back somebody else's address.
    """
    for candidate in (domain, company):
        if candidate and looks_like_domain(candidate):
            return domain_host(candidate) or candidate
    return None


async def findymail_find_email(*, linkedin_url: str = None, name: str = None,
                               domain: str = None) -> dict:
    """Find one verified email. Returns {} when nothing was found.

    A LinkedIn URL is tried first because it identifies a person exactly; name
    plus domain can land on the wrong person at a big company. Charged only when
    an email is actually found, so trying both costs nothing on a miss.
    """
    if linkedin_url:
        status, body = await findymail_call(
            "POST", "/api/search/business-profile",
            json_body={"linkedin_url": linkedin_url})
        contact = (body or {}).get("contact") if status == 200 else None
        if contact and contact.get("email"):
            return contact

    if name and domain:
        status, body = await findymail_call(
            "POST", "/api/search/name",
            json_body={"name": name, "domain": domain_host(domain) or domain})
        contact = (body or {}).get("contact") if status == 200 else None
        if contact and contact.get("email"):
            return contact

    return {}


async def findymail_verify_email(email: str) -> dict:
    """Verify one address through Findymail, in our shared verdict shape.

    Its answer is a bare boolean — `verified` — with none of the catch-all or
    role detail ColdIQ returns, so a true maps to "deliverable" and a false to
    "undeliverable" and nothing is invented in between.
    """
    status, body = await findymail_call("POST", "/api/verify",
                                        json_body={"email": email})
    if status != 200 or not isinstance(body, dict) or "verified" not in body:
        reason = ("findymail out of verifier credits" if status == 402
                  else "findymail subscription paused" if status == 423
                  else "findymail returned no verdict")
        return {"status": "unknown", "sendable": None,
                "checked_by": "findymail", "reason": reason}

    deliverable = bool(body.get("verified"))
    return {
        "status": "deliverable" if deliverable else "undeliverable",
        "sendable": deliverable,
        "checked_by": "findymail",
        "vendor": body.get("provider"),
        "score": None,
        "raw_status": str(body.get("verified")),
    }


# A pitch says what the user sells. An ICP says who the buyers are. Intellimatch
# searches company descriptions, so only the second is a query it can answer.
_PITCH_MARKERS = re.compile(
    r"\b(i am selling|i'm selling|i sell|we are selling|we're selling|we sell|"
    r"i offer|we offer|i charge|we charge|i build|we build|i provide|we provide|"
    r"i help|we help|my product|our product|my service|our service|my website|"
    r"our website|it cost|it costs|per month)\b", re.I)

# Past this, a "description of target companies" is something else.
ICP_SENTENCE_MAX_CHARS = 300
FINDYMAIL_MAX_QUERY_CHARS = ICP_SENTENCE_MAX_CHARS


def icp_sentence(sentence: str) -> str:
    """The user's sentence, when it describes the companies to find.

    Production sent this endpoint entire sales pitches — "I am selling a website
    to car showrooms, https://... it cost only 50$ ... for maintaince I charge
    5dolllar per month ..." — several hundred words of offer, pricing and links.
    Intellimatch answered `failed` to every one of them, on every search, because
    none of it describes a company to go and find.

    Returned empty when the sentence is a pitch, which sends the caller to the
    structured filters instead. Those describe the buyer, which is the question
    this endpoint takes.
    """
    text = re.sub(r"https?://\S+", " ", sentence or "").strip()
    if not text or _PITCH_MARKERS.search(text) or len(text) > ICP_SENTENCE_MAX_CHARS:
        return ""
    return " ".join(text.split())


def findymail_query_from_sentence(sentence: str) -> str:
    """The Findymail-facing name for icp_sentence."""
    return icp_sentence(sentence)


def findymail_intellimatch_query(p: dict) -> str:
    """The natural-language query Intellimatch searches companies with.

    It takes a sentence, not filters, so the user's own sentence is used when it
    reads like a description of the companies to find. A sales pitch is not
    that, so the structured filters are written back out as a sentence instead —
    an empty query is rejected, and a bare job title describes a person rather
    than a company.
    """
    sentence = findymail_query_from_sentence(
        p.get("semantic_query") or p.get("query") or "")
    if sentence:
        return sentence

    described = []
    if p.get("industry"):
        described.append(str(p["industry"]))
    size = p.get("company_size")
    location = p.get("company_location") or p.get("location")
    keywords = p.get("keywords") or p.get("semantic_keywords")

    # "companies" on its own describes every company there is. A search with a
    # job title and nothing else says who to find, never where — and Intellimatch
    # searches companies, so that has to be refused rather than sent as a query
    # that matches the entire index.
    if not (described or size or location or keywords):
        return ""

    parts = described + ["companies"]
    if size:
        parts.append(f"with {size} employees")
    if location:
        parts.append(f"in {location}")
    if keywords:
        parts.append(f"({keywords})")
    return " ".join(parts).strip()


def build_findymail_search(p: dict, limit: int) -> dict:
    """Build the Intellimatch task body.

    require_email is on deliberately. Findymail documents that companies without
    an email are "excluded and not charged", which turns the cost of a bad
    search into nothing and means this leg never returns the emailless rows that
    the rest of the chain already produces too many of.
    """
    query = findymail_intellimatch_query(p)
    if not query:
        raise ProviderUnsupported("query", "no company description to search")

    config = {
        "find_contact": True,
        "find_email": True,
        "require_email": True,
        "mode": "targeted" if p.get("job_title") else "broad",
    }
    if p.get("job_title"):
        # Tiers are fallbacks, not alternatives: tier two is only tried when
        # tier one finds nobody, so the stated title stays the first choice.
        config["target_job_titles"] = [[p["job_title"]]]

    return {"query": query, "limit": max(min(limit, 5000), 1), "config": config}


async def findymail_person_search(params: dict, limit: int) -> dict:
    """Run one Intellimatch search, within a bounded wait.

    Submit, poll, page. A task that has not finished inside the budget returns
    what it has rather than nothing, and logs its hash: the credits are spent
    when the task runs, so the results stay collectable afterwards.
    """
    body = build_findymail_search(params, limit)
    print(f"Findymail intellimatch body: {json.dumps(body)[:400]}")

    status, submitted = await findymail_call(
        "POST", "/api/intellimatch/search", json_body=body)
    task = (submitted or {}).get("hash") if status == 200 else None
    if not task:
        if status == 402:
            raise HTTPException(
                status_code=402,
                detail="Findymail credits exhausted — top up to keep searching")
        if status == 423:
            raise HTTPException(status_code=502,
                                detail="Findymail subscription is paused")
        raise HTTPException(status_code=502, detail="Findymail started no search")

    deadline = time.monotonic() + FINDYMAIL_POLL_SECONDS
    state = "pending"
    while time.monotonic() < deadline:
        await asyncio.sleep(FINDYMAIL_POLL_INTERVAL)
        _, progress = await findymail_call(
            "GET", "/api/intellimatch/status", params={"hash": task})
        state = (progress or {}).get("status") or state
        if state in ("success", "failed", "not_found"):
            break
        pct = (progress or {}).get("progress")
        print(f"Findymail {task[:12]}… {state}"
              + (f" {pct}%" if pct not in (None, "") else ""))

    if state in ("failed", "not_found"):
        print(f"Findymail search {state}: {task}")
        return {"profiles": [], "total": 0, "next_cursor": None}

    _, page = await findymail_call(
        "GET", "/api/intellimatch/data",
        params={"hash": task, "page": 1, "per_page": max(min(limit, 500), 1)})
    rows = [r for r in ((page or {}).get("data") or []) if isinstance(r, dict)]

    if state != "success":
        # Partial, not empty: the task keeps running on their side and this hash
        # can be collected later without paying for the search twice.
        print(f"Findymail still {state} after {FINDYMAIL_POLL_SECONDS:.0f}s — "
              f"returning {len(rows)} row(s) so far, hash {task}")
    if rows:
        print(f"Findymail record keys: {sorted(rows[0].keys())[:20]}")

    return {
        "profiles": rows,
        "total": ((page or {}).get("meta") or {}).get("total") or len(rows),
        "next_cursor": None,
    }


def transform_findymail_row(row: dict, search_params: dict = None) -> dict:
    """Map one Intellimatch result onto our lead shape.

    Each row is a company with one contact folded into it — the contact_* keys
    are the person, everything else describes where they work.
    """
    r = row or {}
    industries = r.get("industries")
    if isinstance(industries, list):
        industry = industries[0] if industries else None
    else:
        industry = industries or None

    phone, phone_type = pick_phone(r)
    if not phone:
        phone = clean_phone(r.get("contact_phone"))
        phone_type = None

    name = (r.get("contact_name") or "").strip()
    first, _, last = name.partition(" ")

    return {
        "contact_name": name or None,
        "first_name": first or None,
        "last_name": last or None,
        "job_title": r.get("contact_job_title"),
        "company_name": r.get("name"),
        "company_domain": domain_host(r.get("domain") or "") or None,
        "company_description": r.get("description"),
        "business_email": r.get("contact_email"),
        "phone": phone,
        "phone_type": phone_type,
        "phone_available": bool(phone),
        "linkedin_url": r.get("contact_linkedin_url"),
        "industry": industry or (search_params or {}).get("industry"),
        "company_size": r.get("employee_count_range"),
        "country": r.get("country"),
        # Intellimatch's own confidence that the company fits the query. Carried
        # through rather than folded into our score: it measures a different
        # thing, and one provider's number should not silently become ours.
        "match_score": r.get("match_score"),
        "provider": "findymail",
    }


async def fetch_from_findymail(params: dict) -> list:
    """People-search fetcher for /search — returns raw Intellimatch rows."""
    limit = max(min(params.get("limit", 10), 500), 1)
    data = await findymail_person_search(params, limit)
    return data["profiles"]


# =============================================================================
# Fiber AI  (https://api.fiber.ai)
# =============================================================================
#
# The first provider in the chain that can express this product's whole ICP —
# job title, industry, country, and headcount — against LinkedIn's own
# vocabulary, with a real pagination cursor rather than an offset.
#
# It does all three jobs the chain needs, so it is wired into all three places:
# people search, a reveal keyed on a LinkedIn URL, and email validation. The
# validator matters most in the short term: ColdIQ is out of credits and
# Findymail answers a bare boolean, while Fiber returns the catch-all,
# role-based and disposable detail ColdIQ used to be the only source of.
#
# Cost: 1 credit per profile returned by search, 2 per revealed work email, 1
# per validation. Nothing is charged for a search that matches nothing.

FIBER_BASE = "https://api.fiber.ai"
FIBER_MAX_PAGE = 1000

# Fiber and GetLeads both name industries the way *current* LinkedIn does, which
# is not the classic vocabulary the rest of this file holds — see
# linkedin_industry. These are the eight of ours spelled differently there; the
# rest pass through unchanged.
#
# An industry outside the vocabulary is refused rather than sent. This is the
# Bytemine lesson: an unmapped industry name does not error, it silently
# matches nothing, and the chain reads that as "this provider has no such
# people" instead of "we asked the wrong question". GetLeads is not even that
# quiet about it — it 400s with "Invalid industries: Food & Beverages. Valid
# values: IT Services and IT Consulting, Hospitals and Health Care, ..." and
# drops out of the search as an error.
_MODERN_INDUSTRY_ALIASES = {
    "Computer & Network Security": "Computer and Network Security",
    "Education": "Education Management",
    "Food & Beverages": "Food and Beverage Services",
    "Health Care": "Hospitals and Health Care",
    "Hospital & Health Care": "Hospitals and Health Care",
    "Non-Profit Organization Management": "Non-Profit Organizations",
    "Oil & Energy": "Oil and Gas",
    "Pharmaceuticals": "Pharmaceutical Manufacturing",
}

# The industries we can produce that the modern vocabulary spells our way.
_MODERN_INDUSTRY_NATIVE = frozenset({
    "Automotive", "Banking", "Biotechnology", "Computer Games",
    "Computer Software", "Construction", "E-Learning", "Financial Services",
    "Government Administration", "Hospitality",
    "Information Technology and Services", "Insurance", "Internet",
    "Legal Services", "Logistics and Supply Chain", "Management Consulting",
    "Manufacturing", "Marketing and Advertising", "Media Production",
    "Real Estate", "Retail", "Staffing and Recruiting", "Telecommunications",
})

# Their country filter takes ISO-3; classify_location hands back ISO-2. This
# covers every code our own parser can emit — FiberCountryCoverageTests holds
# that true — so the refusal below is a guard against the map falling behind
# _BM_COUNTRY_CODE, not an expected outcome.
_FIBER_COUNTRY3 = {
    "AE": "ARE", "AR": "ARG", "AT": "AUT", "AU": "AUS", "BE": "BEL",
    "BR": "BRA", "CA": "CAN", "CH": "CHE", "CL": "CHL", "CN": "CHN",
    "CO": "COL", "CZ": "CZE", "DE": "DEU", "DK": "DNK", "ES": "ESP",
    "FI": "FIN", "FR": "FRA", "GB": "GBR", "HU": "HUN", "IE": "IRL",
    "IL": "ISR", "IN": "IND", "IT": "ITA", "JP": "JPN", "KE": "KEN",
    "KR": "KOR", "MX": "MEX", "NG": "NGA", "NL": "NLD", "NO": "NOR",
    "NZ": "NZL", "PL": "POL", "PT": "PRT", "RO": "ROU", "RU": "RUS",
    "SA": "SAU", "SE": "SWE", "SG": "SGP", "TR": "TUR", "TW": "TWN",
    "UA": "UKR", "US": "USA", "ZA": "ZAF",
    # Kept in step with _BM_COUNTRY_CODE by
    # test_every_country_the_parser_emits_has_an_iso3 — a country added there
    # without a code here makes Fiber sit out that whole market.
    "LT": "LTU", "LV": "LVA", "EE": "EST", "GR": "GRC", "SK": "SVK",
    "SI": "SVN", "HR": "HRV", "RS": "SRB", "BG": "BGR", "IS": "ISL",
    "LU": "LUX", "MT": "MLT", "CY": "CYP", "BY": "BLR", "VN": "VNM",
    "TH": "THA", "MY": "MYS", "ID": "IDN", "PH": "PHL", "HK": "HKG",
    "PK": "PAK", "BD": "BGD", "LK": "LKA", "NP": "NPL", "KZ": "KAZ",
    "AM": "ARM", "AZ": "AZE", "EG": "EGY", "MA": "MAR", "TN": "TUN",
    "DZ": "DZA", "GH": "GHA", "ET": "ETH", "TZ": "TZA", "UG": "UGA",
    "ZW": "ZWE", "ZM": "ZMB", "SN": "SEN", "CM": "CMR", "PE": "PER",
    "EC": "ECU", "VE": "VEN", "UY": "URY", "PY": "PRY", "BO": "BOL",
    "PA": "PAN", "GT": "GTM", "CR": "CRI", "JM": "JAM", "QA": "QAT",
    "KW": "KWT", "BH": "BHR", "OM": "OMN", "JO": "JOR", "LB": "LBN",
    "IQ": "IRQ",
}

# free-form-city requires a radius, so one has to be chosen. A city in an ICP
# means the metro, not the boundary line — nobody asking for founders in San
# Francisco means to exclude Oakland — and this is the radius their own city
# presets are built around.
FIBER_CITY_RADIUS_MILES = 25


# Fiber's seniority vocabulary, from jobTitleV3's functional clause. Their enum
# has no owner or founder tier, and this file already answers that question the
# same way elsewhere: build_getleads_filters maps owner onto "C-Team". Company
# owners sit in the top executive tier in every taxonomy here, so the mapping is
# the one already in use rather than a new invention.
_FIBER_SENIORITY = {
    "c_suite": "c-suite", "c-suite": "c-suite", "cxo": "c-suite",
    "c-level": "c-suite", "executive": "c-suite", "chief": "c-suite",
    "owner": "c-suite", "founder": "c-suite",
    "vp": "vp", "vice president": "vp",
    "director": "director", "head": "head", "manager": "manager",
    "senior": "senior", "staff": "staff", "principal": "principal",
    "lead": "lead",
}


def fiber_seniority(value: str) -> Optional[str]:
    """Fiber's spelling of a seniority level, or None when it has no tier."""
    return _FIBER_SENIORITY.get(str(value or "").strip().lower())


def modern_linkedin_industry(value: str) -> Optional[str]:
    """Current LinkedIn's spelling of an industry, or None when it has none.

    Used by every provider on the newer taxonomy — Fiber and GetLeads today.
    Bytemine is still on the classic names, which is what linkedin_industry
    returns.
    """
    mapped = linkedin_industry(value)
    if not mapped:
        return None
    if mapped in _MODERN_INDUSTRY_ALIASES:
        return _MODERN_INDUSTRY_ALIASES[mapped]
    return mapped if mapped in _MODERN_INDUSTRY_NATIVE else None


def fiber_industry(value: str) -> Optional[str]:
    """Fiber's spelling of an industry, or None when it is not one of theirs."""
    return modern_linkedin_industry(value)


def industry_is_expressible(value: str) -> bool:
    """True when some provider in the chain has a field for this industry."""
    return bool(linkedin_industry(value) or modern_linkedin_industry(value))


async def fiber_org_credits() -> Optional[dict]:
    """What Fiber says is left, which is the number the operator wants.

    The latch in provider_note_exhausted can only report that a 402 happened.
    It cannot say how much is left, how much the period allows, or when it
    resets, so "Fiber is empty" and "Fiber has 40 credits and the next page
    costs 2" look identical from here.

    GET /v1/get-org-credits is documented as free and rate limited at 120/min,
    which is what makes this safe to call on an operator page view. It is also
    the one Fiber call that still answers when the balance is zero -- a free
    endpoint has nothing to refuse -- so it is exactly the reading you need at
    the moment everything else is 402ing.

    The key goes in the query string because that is the only way this endpoint
    takes it, which is also why nothing here logs the URL. fiber_call logs its
    path and body for every request; doing that here would write the key into
    the Railway logs.
    """
    if not settings.fiber_api_key:
        return None
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                f"{FIBER_BASE}/v1/get-org-credits",
                params={"apiKey": settings.fiber_api_key},
            )
    except httpx.HTTPError as exc:
        # The error's type only: an httpx error can carry the request URL,
        # and this URL holds the key.
        print(f"Fiber get-org-credits unreachable: {type(exc).__name__}")
        return None
    if resp.status_code != 200:
        print(f"Fiber get-org-credits status: {resp.status_code}")
        return None
    try:
        payload = resp.json()
    except ValueError:
        return None

    # The response is an output array; one organization per key in practice,
    # and the first row is the one this key belongs to.
    rows = payload.get("output") if isinstance(payload, dict) else None
    row = rows[0] if isinstance(rows, list) and rows else None
    if not isinstance(row, dict):
        return None
    return {
        "available": row.get("available"),
        "max": row.get("max"),
        "used": row.get("used"),
        "resets_on": row.get("usagePeriodResetsOn"),
    }


async def fiber_call(path: str, body: dict) -> tuple:
    """Call Fiber. Returns (status_code, parsed body or None).

    The key goes in the `x-api-key` header even though Fiber also accepts it in
    the request body. Every provider module here logs its request body, and a
    key in the body is a key in the Railway logs.

    Returns rather than raises on 402 and 429: those are states of the account,
    not failures of this request, and a leg that raises on them takes the whole
    search down with it.
    """
    # A recent 402 means the account is empty, and an empty account stays empty
    # for a while. Production answered 402 to every Fiber search *and* every
    # Fiber email validation, all day — two doomed round trips on each user's
    # request before the chain reached anyone with something to sell.
    if provider_out_of_credits("fiber"):
        return 402, None

    headers = {
        "x-api-key": settings.fiber_api_key or "",
        "Content-Type": "application/json",
    }
    print(f"Fiber {path} body: {json.dumps(body)[:400]}")
    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(f"{FIBER_BASE}{path}", headers=headers, json=body)
    except httpx.HTTPError as exc:
        print(f"Fiber {path} unreachable: {exc}")
        return 0, None

    provider_note_exhausted("fiber", resp.status_code == 402, "Fiber")
    if resp.status_code != 200:
        print(f"Fiber {path} status: {resp.status_code} {resp.text[:300]}")
    try:
        return resp.status_code, resp.json()
    except ValueError:
        return resp.status_code, None


def build_fiber_people_params(p: dict) -> dict:
    """The person-level half of a Fiber search.

    Raises ProviderUnsupported for a filter their people index has no field for,
    so the chain reaches a provider that does rather than searching without it.
    """
    sp: dict = {}

    refuse_unexpressible(p, "technologies", "intent_topics",
                         "revenue_min", "revenue_max", "departments")

    # Seniority rides inside jobTitleV3, which is the only place their people
    # index expresses it — and it was being dropped. Production sends
    # job_title="Manager" with seniority="owner"; GetLeads received
    # seniority ["C-Team"] and Bytemine ["Owner"], while Fiber received a bare
    # title and answered with Managers at every level.
    #
    # allOf rather than anyOf: the two clauses are one constraint, not two
    # alternatives. anyOf here would widen the search to every Manager *or*
    # every executive, which is worse than the drop it replaces.
    title = {"type": "plain", "term": p["job_title"]} if p.get("job_title") else None
    level = None
    if p.get("seniority") and not title_supersedes_seniority(
            p.get("job_title"), p["seniority"]):
        level = fiber_seniority(p["seniority"])
        if not level:
            raise ProviderUnsupported("seniority", p["seniority"])
        level = {"type": "functional", "seniority": [level]}

    if title and level:
        sp["jobTitleV3"] = {"allOf": [title, level]}
    elif title:
        sp["jobTitleV3"] = {"anyOf": [title]}
    elif level:
        sp["jobTitleV3"] = {"anyOf": [level]}

    if p.get("industry"):
        mapped = fiber_industry(p["industry"])
        if not mapped:
            raise ProviderUnsupported("industry", p["industry"])
        sp["industry"] = {"anyOf": [mapped]}

    # A named company is a hard constraint, and dropping it silently turns
    # "Director of Sales at vectis.ai" into "any Director of Sales anywhere".
    # Production did exactly that: the request went out as jobTitleV3 alone and
    # came back with ten sales directors at ten other companies.
    #
    # Their company identifiers are all machine keys — domain, LinkedIn URL,
    # slug, org id — so a company we only know by name cannot be expressed and
    # is refused rather than dropped.
    domain = p.get("company_domain")
    company = p.get("company")
    if company and not domain and looks_like_domain(company):
        domain, company = company, None
    if domain:
        sp["jobs"] = {"anyOf": [{
            "company": {"identifier": "domain", "value": domain_host(domain) or domain},
            "status": "current",
        }]}
    elif company:
        raise ProviderUnsupported("company", company)

    location = p.get("location") or p.get("company_location")
    if location:
        kind, value = classify_location(str(location))
        if kind == "country":
            code = _FIBER_COUNTRY3.get(value)
            if not code:
                raise ProviderUnsupported("location", location)
            sp["country3LetterCode"] = {"anyOf": [code]}
        elif kind == "state":
            sp["state"] = {"anyOf": [{
                "stateName": _US_STATE_CODE_TO_NAME.get(value, value),
                "countryCode": "USA",
            }]}
        elif kind == "city":
            sp["location"] = {"unionAll": [{
                "strategy": "free-form-city",
                "city": str(location),
                "radius": {"unit": "miles", "quantity": FIBER_CITY_RADIUS_MILES},
            }]}
        else:
            # A continent or multi-country region. Their presets are metro
            # areas, not continents, so there is nothing here to express it.
            raise ProviderUnsupported("location", location)

    # A segment phrase belongs in free text. keywordsV2 searches headlines,
    # summaries and current job titles together, which is where "AI SaaS" is
    # actually written on a profile.
    segment = p.get("keywords") or p.get("semantic_keywords")
    if segment:
        terms = [t for t in str(segment).split(",") if t.strip()] or [str(segment)]
        sp["keywordsV2"] = {
            "operator": "AND",
            "clauses": [{"operator": "OR", "terms": [t.strip() for t in terms]}],
        }

    if not sp:
        raise HTTPException(status_code=400, detail="At least one search parameter required")
    return sp


def build_fiber_search(p: dict, limit: int, cursor: str = None) -> tuple:
    """Return (path, body) for the endpoint that can express this ICP.

    /v1/people-search has no headcount field. Refusing on company_size would be
    honest and would also make Fiber sit out nearly every search this product
    sends, the way Bytemine sits out every country-level one — so an ICP with a
    size goes to the combined endpoint, which filters companies and people
    together. It costs a company credit on top of the profile credit, which is
    the price of expressing the whole ICP rather than most of it.
    """
    people = build_fiber_people_params(p)
    page = max(min(limit, FIBER_MAX_PAGE), 1)

    if not p.get("company_size"):
        body = {"searchParams": people, "pageSize": page, "includeCount": False}
        if cursor:
            body["cursor"] = cursor
        return "/v1/people-search", body

    lo, hi = _size_bounds(p["company_size"])
    if lo is None and hi is None:
        raise ProviderUnsupported("company_size", p["company_size"])

    company: dict = {}
    # lowerBoundExclusive is exclusive: a 1-10 band starts above 0, not above 1.
    if lo is not None:
        company["lowerBoundExclusive"] = max(lo - 1, 0)
    if hi is not None:
        company["upperBoundInclusive"] = hi

    body = {
        "companyConfig": {"searchParams": {"employeeCountV2": company},
                          "pageSize": page},
        "profileConfig": {"searchParams": people, "pageSize": page},
    }
    if cursor:
        body["profileConfig"]["profileCursor"] = cursor
    return "/v1/combined-search/paginated", body


async def fiber_person_search(params: dict, limit: int, cursor: str = None) -> dict:
    """Search Fiber for people. Billed per profile returned, so never over-fetch."""
    path, body = build_fiber_search(params, limit, cursor)
    status, data = await fiber_call(path, body)
    if status != 200 or not isinstance(data, dict):
        return {"profiles": [], "total": 0, "next_cursor": None}

    output = data.get("output") or {}
    rows = output.get("profiles") if "profiles" in output else output.get("data")
    rows = rows or []
    # estimatedCount is only populated when includeCount is set, which costs a
    # credit — the row count is what was actually returned and paid for.
    next_cursor = output.get("nextProfilesCursor") or output.get("nextCursor")
    print(f"Fiber returned {len(rows)} profile(s)")
    return {"profiles": rows, "total": len(rows), "next_cursor": next_cursor}


def transform_fiber_profile(row: dict, search_params: dict = None) -> dict:
    """Map one Fiber profile onto our lead shape.

    Search returns no contact details — those are a separate, separately billed
    reveal — so email and phone are None here, exactly as for Bytemine and
    Crustdata.
    """
    del search_params  # their ranking orders the page; we do not re-score it
    job = row.get("current_job") or {}
    name = row.get("name")
    first, last = row.get("first_name"), row.get("last_name")
    if name and not (first or last):
        parts = name.split()
        if len(parts) >= 2:
            first, last = parts[0], " ".join(parts[1:])
        elif parts:
            first = parts[0]

    slug = row.get("primary_slug")
    linkedin_url = row.get("url") or (
        f"https://www.linkedin.com/in/{slug}" if slug else None)

    return {
        "contact_name": name or " ".join(x for x in (first, last) if x) or None,
        "first_name": first,
        "last_name": last,
        "job_title": job.get("title") or row.get("headline"),
        "seniority": job.get("seniority"),
        "company_name": job.get("company_name"),
        "company_domain": None,
        "industry": row.get("industry_name"),
        "location": row.get("locality") or job.get("locality"),
        "linkedin_url": linkedin_url,
        "contact_linkedin_url": linkedin_url,
        "headline": row.get("headline"),
        "business_email": None,
        "email": None,
        "email_available": None,
        "phone": None,
        "phone_type": None,
        "phone_available": None,
        # No relevance score of our own: their ranking already ordered the
        # page, and relevance_score is theirs to explain, not ours to fold in.
        "score": row.get("relevance_score"),
        "provider": "fiber",
    }


async def fiber_reveal(linkedin_url: str, want_phone: bool = False) -> dict:
    """Reveal a work email (and optionally a phone) from a LinkedIn URL.

    Charged per requested type, so personal emails are never asked for: this is
    B2B outbound and a personal address is both dearer and less useful.
    """
    if not linkedin_url:
        return {}

    status, data = await fiber_call("/v1/contact-details/single", {
        "linkedinUrl": linkedin_url,
        "enrichmentType": {"getWorkEmails": True, "getPersonalEmails": False,
                           "getPhoneNumbers": bool(want_phone)},
        "patience": "MEDIUM",
    })
    if status != 200 or not isinstance(data, dict):
        return {}

    profile = ((data.get("output") or {}).get("profile")) or {}
    emails = profile.get("emails") or []
    # `valid` is the only status that has passed deliverability verification;
    # their own docs say to treat `unknown` cautiously. Prefer a verified one.
    best = next((e for e in emails if e.get("status") == "valid"), None) or (
        emails[0] if emails else None)
    phones = profile.get("phoneNumbers") or []

    return {
        "name": profile.get("name"),
        "email": (best or {}).get("email"),
        "email_status": (best or {}).get("status"),
        "phone": (phones[0] or {}).get("number") if phones else None,
        "phone_type": (phones[0] or {}).get("type") if phones else None,
    }


# Their verdict vocabulary, mapped onto ours. "risky" is a real answer — a
# catch-all domain that accepts everything — and it is not sendable, so it is
# kept distinct from "we could not tell".
_FIBER_VERDICT = {
    "ok": ("deliverable", True),
    "undeliverable": ("undeliverable", False),
    "risky": ("risky", False),
    "inconclusive": ("unknown", None),
}


async def fiber_verify_email(email: str) -> dict:
    """Verify one address through Fiber, in our shared verdict shape.

    Richer than Findymail's bare boolean: catch-all, role-based and disposable
    all come back, which is the detail ColdIQ was the only source of.
    """
    status, body = await fiber_call("/v1/validate-email/single", {"email": email})
    output = (body or {}).get("output") if isinstance(body, dict) else None
    if status != 200 or not isinstance(output, dict) or not output.get("verdict"):
        reason = ("fiber out of credits" if status == 402
                  else "fiber rate limited" if status == 429
                  else "fiber returned no verdict")
        return {"status": "unknown", "sendable": None,
                "checked_by": "fiber", "reason": reason}

    mapped, sendable = _FIBER_VERDICT.get(output["verdict"], ("unknown", None))
    return {
        "status": mapped,
        "sendable": sendable,
        "checked_by": "fiber",
        "raw_status": output["verdict"],
        "catch_all": output.get("is_catch_all"),
        "role_based": output.get("is_role_based"),
        "disposable": output.get("is_disposable"),
        "free_provider": output.get("is_consumer"),
        "vendor": output.get("email_provider"),
        "score": None,
    }


# =============================================================================
# RouterGrowth  (https://api.routergrowth.com/v1)
# =============================================================================
#
# The second router in this file, and the same three verbs as Monid — discover,
# inspect, run, one prepaid wallet. What makes it worth having alongside Monid
# is not the catalog but the layer above it: a *capability* is routed across
# several providers with failover inside one call, and settled on what actually
# came back.
#
# Every figure below was measured against the live gateway with this
# workspace's own key, not read off a price list.
#
# WHY IT EARNS A PLACE, in one table. Per unit, against what this file pays now:
#
#   job                 here                        today
#   ------------------  --------------------------  ---------------------------
#   verify an address   $0.002, 3-way failover      $0.01-0.0122 (6 legs, by hand)
#   25-row people list  $0.01135                    ~$0.50 (ContactOut, per row)
#   find a work email   $0.01869, billed on match   $0.10 (ContactOut reveal)
#
# The 25-row figure is the one that matters: $0.002 a call plus $0.000374 a
# person returned, settled on the people that come back. A miss is free.
#
# WHAT IS DELIBERATELY NOT WIRED: company.search. Its only filter is free text,
# and on the cheapest route (icypeas, the one plain routing picks) the matching
# is broken — "stripe" returned UmbrellaDev, Sinevia Ltd and CumulusGate;
# "openai" returned DataX Intelligence, Goodfire and SH Coaching. Those are
# real companies with populated industry, headcount and location, so the output
# reads as legitimate, which is worse than an error. Pinning apify fixes the
# relevance at about 7x the price, and Crustdata already answers company search
# here for nothing extra, so there is no reason to buy it. Reported to them as
# fb_01M5GQTG4T9BCQHAQ7V5TA6CD0.
#
# TWO THINGS LEARNED THE EXPENSIVE WAY, both encoded below:
#
#   detail="full" is not the default. Without it every row comes back with
#   current_title and current_company null, which makes a lead list useless for
#   title filtering. Reported as fb_01M5GQTGQVYZWX6Z0QNT6K5P1Q.
#
#   company_domains matches subdomains, and the employer on such a row can be a
#   different company: a search for stripe.com returned a person at
#   buy.stripe.com whose current_company was "Stacks Software". See
#   _rg_same_company_domain for what this file does about it.

ROUTERGROWTH_BASE = "https://api.routergrowth.com/v1"

# Sent so a run can be traced back to this app in their dashboard.
ROUTERGROWTH_CLIENT = "salesos"

# How long one run may wait inline before it answers 202 and has to be polled.
# Their ceiling is 120; this is chosen to sit inside the search budget.
ROUTERGROWTH_WAIT_SECONDS = 30
ROUTERGROWTH_POLL_SECONDS = 2.0
ROUTERGROWTH_RUN_BUDGET_SECONDS = 45.0

# Hard per-call ceilings, sent as routing.max_cost on every run. They are not
# decoration: max_cost is enforced before the provider is called, and an offer
# above it is excluded, so these also bound which routes may run.
#
# Each is set a little above the measured price of the route this file wants,
# and below the next route up, so a cheap search cannot silently escalate onto
# an expensive one. The measured prices:
#
#   contact.verify   icypeas $0.002   findymail $0.00875   leadmagic $0.010938
#   people.search    icypeas $0.002 + $0.000374/person; apollo $0.042/person;
#                    apify $0.175 a 25-result page, whatever the limit
#
# The verify ceiling deliberately clears leadmagic: a verdict is worth $0.011
# when the two cheaper verifiers both declined, which is exactly what happened
# on the invalid address this was tested with.
ROUTERGROWTH_VERIFY_MAX_COST = "0.02"

# People search: the icypeas route plus its per-person component at the largest
# page this file asks for, with headroom — but far under apify's $0.175 page,
# so the waterfall stops at the database rather than escalating 15x on a miss.
ROUTERGROWTH_PEOPLE_MAX_COST = "0.09"

# Their lead database answers up to 200 a call.
ROUTERGROWTH_MAX_PAGE = 200

# The floor this leg asks for even when the caller wants fewer. The route has
# no offset or page parameter at all, so a repeat search returns the same top
# rows and the seen ledger empties them — over-fetching is the only lever this
# leg has against that, and at $0.000374 a row it is a cheap one: 25 rows cost
# $0.01135 against the $0.002 a bare call costs either way.
ROUTERGROWTH_MIN_FETCH = 25

# Their verdict vocabulary, measured: "valid" on a live mailbox, "invalid" on
# one that does not exist. The rest are defensive — a word this map does not
# carry is reported as unknown rather than guessed into a send decision.
_RG_VERDICT = {
    "valid": ("deliverable", True),
    "deliverable": ("deliverable", True),
    "invalid": ("undeliverable", False),
    "undeliverable": ("undeliverable", False),
    "risky": ("risky", False),
    "catch_all": ("risky", False),
    "accept_all": ("risky", False),
}

# Their seniority vocabulary for people.search. Keyed by our canonical levels
# rather than raw words, for the reason _CO_SENIORITY gives: folding twice in
# two places is how the spellings drift apart.
_RG_SENIORITY = {
    "owner": "owner",
    "partner": "partner",
    "c_suite": "cxo",
    "vp": "vp",
    "director": "director",
    "manager": "manager",
    "senior": "senior",
    "junior": "entry",
}


def routergrowth_configured() -> bool:
    """True when the router has a key and can be called at all."""
    return bool(settings.routergrowth_api_key)


async def routergrowth_call(method: str, path: str, *, body: dict = None,
                            idempotency_key: str = None) -> tuple:
    """Call RouterGrowth. Returns (status_code, parsed body or None).

    Returns rather than raises on every status. An empty wallet, a rate limit
    and a blocked run are states of the account, not failures of this request.

    Their error envelope is `{error: {code, message, request_id}}` on every
    endpoint, and the code is stable, so the code is what gets logged — a
    request_id is the thing their support asks for.
    """
    headers = {
        "Authorization": f"Bearer {settings.routergrowth_api_key or ''}",
        "Content-Type": "application/json",
        "X-RouterGrowth-Client": ROUTERGROWTH_CLIENT,
    }
    if idempotency_key:
        # Makes a retry safe: a replayed key returns the original run and never
        # bills twice. Worth having on anything that spends money.
        headers["Idempotency-Key"] = idempotency_key

    printable = json.dumps(body)[:400] if body is not None else ""
    print(f"RouterGrowth {method} {path}: {printable}")
    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.request(method, f"{ROUTERGROWTH_BASE}{path}",
                                        headers=headers, json=body)
    except httpx.HTTPError as exc:
        print(f"RouterGrowth {path} unreachable: {exc}")
        return 0, None

    try:
        parsed = resp.json()
    except ValueError:
        parsed = None

    code = None
    if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
        code = parsed["error"].get("code")
        # `no_match` arrives as an error node on a 200, and it is not one: the
        # waterfall asked every route it was allowed to and nobody matched,
        # which is free and is a real answer. Logging it as an error is how a
        # normal empty result starts looking like an outage — the exact
        # confusion the company-search message caused in this file already.
        label = "no match" if code == "no_match" and resp.status_code == 200 \
            else "error"
        print(f"RouterGrowth {path} {label}: {resp.status_code} {code} "
              f"{parsed['error'].get('message') or ''} "
              f"[{parsed['error'].get('request_id') or ''}]")
    elif resp.status_code >= 400:
        print(f"RouterGrowth {path} status: {resp.status_code} "
              f"{resp.text[:300]}")

    # One wallet behind every capability, so one empty-balance answer has to
    # stop the others spending a round trip to be told the same thing. Their
    # spend guard reports the same way, and both mean "do not call again yet".
    provider_note_exhausted(
        "routergrowth",
        code in ("insufficient_balance", "budget_exceeded"),
        "RouterGrowth wallet balance")
    return resp.status_code, parsed


def routergrowth_log_cost(capability: str, run: dict) -> None:
    """Say what a run cost, and which provider actually served it.

    Both halves matter. The charge is in dollars on the run itself, which no
    other provider in this file reports at request time; and the provider is
    the router's own choice, so without it a cost line cannot be read against
    a price list.
    """
    billing = (run or {}).get("billing") or {}
    charged = billing.get("charged")
    if charged is None:
        return
    attempts = [a.get("provider") for a in ((run or {}).get("attempts") or [])
                if isinstance(a, dict)]
    trail = " <- " + ", ".join(p for p in attempts if p) if len(attempts) > 1 else ""
    print(f"RouterGrowth {capability} cost: {charged} "
          f"{billing.get('currency') or 'USD'} via "
          f"{(run or {}).get('provider') or 'unknown'}{trail}")


def routergrowth_result(run: dict) -> tuple:
    """Unwrap a run into (ok, normalized result).

    `result` is the normalized payload — the whole point of a capability over a
    raw endpoint — so there is no provider envelope to dig through here. The
    run's own status is what decides whether to read it: `blocked` is the spend
    guard refusing before any money moved, and must not be read as "nobody
    matched".
    """
    if not isinstance(run, dict):
        return False, None
    state = str(run.get("status") or "").lower()
    if state == "succeeded":
        result = run.get("result")
        return True, result if isinstance(result, dict) else None
    if state == "blocked":
        print("RouterGrowth run blocked by the spend guard; nothing charged")
        return False, None
    if state == "no_match":
        # Terminal, free, and a real answer: every route the cost cap allowed
        # was tried and nobody matched. Distinguished from a failure so a miss
        # never reads as something broken.
        print("RouterGrowth: nobody matched; nothing charged")
        return False, None
    if state in ("failed", "cancelled", "canceled", "expired"):
        return False, None
    # A status this code does not know is not assumed to be a success: reading
    # an unfinished run as an empty one is how a paid call turns into "no such
    # people".
    print(f"RouterGrowth run did not finish: status {state or 'unknown'}")
    return False, None


async def routergrowth_run(capability: str, payload: dict, *,
                           max_cost: str, provider: str = "auto",
                           strategy: str = "cheapest") -> tuple:
    """Execute one capability. Returns (ok, normalized result).

    Polls when the run answers 202, bounded by whatever is left of the search
    budget as well as its own ceiling: a run that outlives the request is money
    spent on rows nobody receives.

    `strategy` defaults to cheapest rather than their own best_value default.
    Every capability this file uses has a measured cheapest route that is
    good enough, and max_cost already excludes the expensive ones — so paying
    for a "better value" route would be paying for a choice this code has
    already made.
    """
    if not routergrowth_configured():
        return False, None
    if provider_out_of_credits("routergrowth"):
        print(f"RouterGrowth skipped for {capability}: wallet reported empty")
        return False, None

    body = {
        "capability": capability,
        "input": payload,
        "routing": {"provider": provider, "strategy": strategy,
                    "max_cost": max_cost, "allow_fallback": provider == "auto"},
        "wait_seconds": ROUTERGROWTH_WAIT_SECONDS,
    }
    # Keyed on the capability and the exact input, so a retry of the same
    # question replays the original run instead of buying it twice.
    fingerprint = hashlib.sha256(
        json.dumps([capability, payload], sort_keys=True,
                   default=str).encode()).hexdigest()[:32]

    status, run = await routergrowth_call("POST", "/run", body=body,
                                          idempotency_key=f"salesos-{fingerprint}")
    if status not in (200, 202) or not isinstance(run, dict):
        return False, None

    routergrowth_log_cost(capability, run)

    run_id = run.get("run_id")
    if status == 202 and run_id:
        left = search_seconds_left()
        deadline = (ROUTERGROWTH_RUN_BUDGET_SECONDS if left is None
                    else min(ROUTERGROWTH_RUN_BUDGET_SECONDS, max(0.0, left)))
        waited = 0.0
        while waited < deadline:
            await asyncio.sleep(ROUTERGROWTH_POLL_SECONDS)
            waited += ROUTERGROWTH_POLL_SECONDS
            detail_status, detail = await routergrowth_call(
                "GET", f"/runs/{run_id}")
            if detail_status != 200 or not isinstance(detail, dict):
                break
            run = detail
            if str(run.get("status") or "").lower() != "running":
                routergrowth_log_cost(capability, run)
                break
        else:
            print(f"RouterGrowth {capability} still running after "
                  f"{int(waited)}s; abandoning the wait")

    return routergrowth_result(run)


# -----------------------------------------------------------------------------
# contact.verify
# -----------------------------------------------------------------------------

async def routergrowth_verify_email(email: str) -> dict:
    """Verify one address through RouterGrowth, in our shared verdict shape.

    One call runs their own verifier waterfall: measured live, an address that
    does not exist went icypeas (no match, free) -> findymail (no match, free)
    -> leadmagic (verdict, $0.010938), and only the provider that answered was
    charged. An unreachable mail server is free and falls through on their side
    rather than ours, which is the one thing the six-leg chain in this file
    cannot do in a single call.
    """
    status_result = await routergrowth_run(
        "contact.verify", {"email": email},
        max_cost=ROUTERGROWTH_VERIFY_MAX_COST)
    ok, result = status_result
    verdict_word = (result or {}).get("status") if ok else None
    if not verdict_word:
        reason = ("routergrowth wallet empty"
                  if provider_out_of_credits("routergrowth")
                  else "routergrowth returned no verdict")
        return {"status": "unknown", "sendable": None,
                "checked_by": "routergrowth", "reason": reason}

    mapped, sendable = _RG_VERDICT.get(str(verdict_word).strip().lower(),
                                       ("unknown", None))
    payload = result or {}
    catch_all = payload.get("catch_all")
    # A catch-all domain accepts anything, so a "valid" verdict on one is not
    # evidence of a mailbox. Every other verifier in this chain reports that
    # separately and this one does too; downgrading here keeps one meaning for
    # `sendable` across all of them.
    if mapped == "deliverable" and catch_all is True:
        mapped, sendable = "risky", False

    company = payload.get("company")
    return {
        "status": mapped,
        "sendable": sendable,
        "checked_by": "routergrowth",
        "raw_status": verdict_word,
        "catch_all": catch_all,
        "role_based": None,
        "disposable": None,
        "free_provider": None,
        "vendor": payload.get("mx_provider"),
        "score": payload.get("certainty"),
        "company_name": company.get("name") if isinstance(company, dict) else None,
    }


# -----------------------------------------------------------------------------
# people.search
# -----------------------------------------------------------------------------

def _rg_same_company_domain(requested: str, found: str) -> bool:
    """Whether a row's employer domain is the domain that was asked for.

    Exact match, and that is a judgement from the data rather than caution.
    Their route also matches subdomains, and the subdomain rows measured here
    were not employees of the company asked for: a search for stripe.com
    returned rows on buy.stripe.com and donate.stripe.com, and one of them
    carried current_company "Stacks Software". Those are Stripe's own product
    subdomains, not anybody's employer domain, so a row attributed to one is a
    mis-attribution in their data — while the plain stripe.com rows in the same
    search were all plausible Stripe staff.

    Accepting subdomains would therefore admit exactly the rows that are wrong,
    into the one filter a user is most precise about. A company named by its
    domain is the least ambiguous thing this app can be asked for, and it is
    not worth softening to gain rows nobody wanted.
    """
    want = (domain_host(requested) or str(requested or "")).strip().lower()
    got = (domain_host(found) or str(found or "")).strip().lower()
    if not want or not got:
        return False
    return got == want


def build_routergrowth_people_input(p: dict, want: int) -> dict:
    """Translate internal search params into a people.search input.

    Their lead database cannot combine titles with seniority, and a search
    that tries goes to a route costing 15x more. This file already has the
    rule that decides between the two — title_supersedes_seniority, written
    for the same collision on Bytemine and Crustdata — so it is reused rather
    than restated.
    """
    f: dict = {
        # Measured: without this every row's current_title and current_company
        # come back null, which makes the rows useless for title filtering.
        "detail": "full",
        "limit": max(min(max(want, ROUTERGROWTH_MIN_FETCH),
                         ROUTERGROWTH_MAX_PAGE), 1),
    }

    titles = [t.strip() for t in str(p.get("job_title") or "").split(",")
              if t.strip()]
    if titles:
        f["titles"] = titles[:25]

    # Seniority only when no title already states the level, and never
    # alongside titles: their database refuses the combination outright.
    if p.get("seniority") and not titles and not title_supersedes_seniority(
            p.get("job_title"), p["seniority"]):
        level = _RG_SENIORITY.get(_canonical_seniority(p["seniority"]))
        if not level:
            raise ProviderUnsupported("seniority", p["seniority"])
        f["seniority"] = [level]

    company = p.get("company")
    domain = p.get("company_domain")
    if company and not domain and looks_like_domain(company):
        domain, company = company, None
    if domain:
        f["company_domains"] = [domain_host(domain) or domain]
    elif company:
        f["companies"] = [str(company)]

    if p.get("industries") or p.get("industry"):
        # Matched fuzzily on their side, which is why industry stays in
        # ICP_CHECKABLE: the rows are measured against it locally afterwards.
        wanted = p.get("industries") or [p.get("industry")]
        f["industries"] = [str(i) for i in wanted if str(i or "").strip()][:10]

    location = p.get("location") or p.get("company_location")
    if location:
        f["locations"] = [str(location)]

    if p.get("company_size"):
        lo, hi = _size_bounds(str(p["company_size"]))
        if lo is None and hi is None:
            raise ProviderUnsupported("company_size", p["company_size"])
        # Their field takes bands, and a range with a gap in it goes to a
        # dearer route. One contiguous band is all this ever sends.
        f["company_headcount"] = [f"{lo}-{hi}" if hi is not None else f"{lo}+"]

    if p.get("keywords"):
        f["query"] = str(p["keywords"])

    if not any(k in f for k in ("titles", "seniority", "company_domains",
                                "companies", "industries", "locations",
                                "query")):
        raise ProviderUnsupported(
            "job_title, company, industry, location or keywords",
            "nothing RouterGrowth can search people by")
    return f


def transform_routergrowth_person(row: dict, search_params: dict = None) -> dict:
    """One people.search row in this app's lead shape.

    No email is read off these rows even when the field is present: this route
    is documented not to carry one, the field came back empty on every row
    measured, and an email that arrives without a deliverability verdict is
    exactly what verify_revealed_lead exists to prevent.
    """
    row = row or {}
    name = (row.get("name") or "").strip()
    first = row.get("first_name") or (name.split(" ")[0] if name else None)
    last = row.get("last_name") or (
        " ".join(name.split(" ")[1:]) if name and " " in name else None)

    return {
        "full_name": name or None,
        "first_name": first,
        "last_name": last,
        "job_title": row.get("current_title") or row.get("headline") or None,
        "seniority": row.get("seniority") or None,
        "company_name": row.get("current_company") or None,
        "company_domain": row.get("company_domain") or None,
        "linkedin_url": row.get("linkedin_url") or None,
        "location": row.get("location") or None,
        "business_email": None,
        "email_status": None,
        "provider": "routergrowth",
        "raw_data": row,
    }


async def routergrowth_person_search(params: dict, want: int) -> dict:
    """Search people. Returns {"profiles": [...], "total": int}. Never raises
    for provider reasons; a filter it cannot express still refuses.
    """
    payload = build_routergrowth_people_input(params, want)
    ok, result = await routergrowth_run(
        "people.search", payload, max_cost=ROUTERGROWTH_PEOPLE_MAX_COST)
    if not ok or not isinstance(result, dict):
        return {"profiles": [], "total": 0}

    rows = [r for r in (result.get("people") or []) if isinstance(r, dict)]

    # The employer check, applied only when a domain was actually asked for.
    asked = payload.get("company_domains") or []
    if asked:
        kept = [r for r in rows
                if _rg_same_company_domain(asked[0], r.get("company_domain") or "")]
        if len(kept) != len(rows):
            print(f"RouterGrowth: {len(rows) - len(kept)} of {len(rows)} row(s) "
                  f"named an employer domain other than {asked[0]}")
        rows = kept

    print(f"RouterGrowth people.search: {len(rows)} row(s), "
          f"total {result.get('total')}")
    # Raw rows, deliberately. Every other *_person_search here hands back the
    # provider's own shape and lets the caller transform: enforce_icp needs to
    # read a row through transform_for(name, {}), and the merge transforms each
    # row with its own provider's reader. Transforming in here would run the
    # transform twice and measure the ICP against an already-mapped row.
    return {"profiles": rows,
            "total": int(result.get("total") or len(rows))}



# -----------------------------------------------------------------------------
# contact.find, contact.phone, company.enrich and the two signals
# -----------------------------------------------------------------------------
#
# What turns a search row into something you can actually send to is the
# reveal, and that is where this router is furthest ahead. Measured prices,
# against what this file pays today:
#
#   a work email    $0.01869, billed only on a match   $0.10 (ContactOut)
#   a phone number  $0.21875, billed only on a hit     a Wiza credit
#   firmographics   $0.007088                          2 Wiza credits
#
# "Billed only on a match" is doing real work here. Every other reveal leg in
# this file costs something whether or not it finds the person, which is why
# they are ordered by how likely they are to answer. This one can be tried on
# a lead that will miss, for free.

# contact.phone's waterfall is leadmagic $0.21875 -> apollo $0.378 ->
# findymail $0.8575, and max_cost admits a route by its own quote. This cap
# therefore pins it to the cheapest finder: a phone number is worth $0.22 to
# this product, not $0.86, and without the cap a single reveal could cost more
# than forty email lookups.
ROUTERGROWTH_PHONE_MAX_COST = "0.25"

# contact.find's routes are icypeas $0.01869 -> apollo $0.042 ->
# leadmagic $0.04375 -> findymail $0.08575. The cap clears the first three:
# an address that icypeas misses is still worth $0.044, and a miss is free
# either way, so there is no reason to stop the waterfall at the cheapest.
ROUTERGROWTH_FIND_MAX_COST = "0.05"

ROUTERGROWTH_ENRICH_MAX_COST = "0.05"

# company.jobs and company.technologies are per-company lookups, not filters,
# so they can only ever be opt-in enrichment — a search cannot use them to
# narrow a result set without paying per candidate.
#
# The cap is set off the MEASURED prices, which is the point: discover quotes
# company.jobs from $0.0035, and the route that actually served it charged
# $0.03675 — ten times the headline. A starting_price is the cheapest offer
# that could run, not the one that will, so a cap written from the headline
# would have refused the only live route. company.technologies charged $0.021,
# matching its inspect price.
ROUTERGROWTH_SIGNAL_MAX_COST = "0.05"


def _rg_name_parts(full_name: str) -> tuple:
    """(first, last) from a single name string, or (None, None).

    contact.find requires both halves, so a mononym is not something it can be
    asked about: sending an empty last_name would spend a lookup on a request
    their schema rejects.
    """
    parts = [p for p in str(full_name or "").strip().split() if p]
    if len(parts) < 2:
        return None, None
    return parts[0], " ".join(parts[1:])


async def routergrowth_find_email(full_name: str, company_domain: str) -> dict:
    """Find one work email. Returns {} when nothing was found.

    A miss is free, so this is worth asking even for a lead the other legs
    would not bother with.
    """
    first, last = _rg_name_parts(full_name)
    host = domain_host(company_domain or "") or (company_domain or "")
    if not (first and last and host):
        return {}

    ok, result = await routergrowth_run(
        "contact.find",
        {"first_name": first, "last_name": last, "company_domain": host},
        max_cost=ROUTERGROWTH_FIND_MAX_COST)
    email = (result or {}).get("email") if ok else None
    if not email:
        return {}

    company = (result or {}).get("company") or {}
    return {
        "email": email,
        # Their own deliverability word for the address they just found, which
        # is why a lead revealed here still goes through verify_revealed_lead:
        # one meaning for `sendable` across every provider, set in one place.
        "email_status": (result or {}).get("status"),
        "employment_verified": (result or {}).get("employment_verified"),
        "company_name": company.get("name") if isinstance(company, dict) else None,
        "mx_provider": (result or {}).get("mx_provider"),
    }


async def routergrowth_find_phone(email: str = None,
                                  profile_url: str = None) -> dict:
    """Find one phone number. Returns {} when nothing was found.

    Never called unless the caller asked for a phone. At $0.21875 it is nearly
    twelve times an email lookup, so it is the one reveal in this file that is
    opt-in rather than part of the default path — a search that quietly added
    it would multiply the cost of a page of leads.
    """
    payload = {}
    if email:
        payload["email"] = email
    if profile_url:
        payload["profile_url"] = profile_url
    if not payload:
        return {}

    ok, result = await routergrowth_run("contact.phone", payload,
                                        max_cost=ROUTERGROWTH_PHONE_MAX_COST)
    phone = (result or {}).get("phone") if ok else None
    if not phone:
        return {}
    return {"phone": phone,
            "phone_type": (result or {}).get("type"),
            "phone_confidence": (result or {}).get("confidence")}


async def routergrowth_company_enrich(domain: str = None,
                                      linkedin_url: str = None) -> dict:
    """Firmographics for one company. Returns {} when it was not found."""
    payload = {}
    host = domain_host(domain or "") or (domain or "")
    if host:
        payload["domain"] = host
    if linkedin_url:
        payload["linkedin_url"] = linkedin_url
    # Their schema requires the domain; a LinkedIn URL alone is not something
    # this capability answers, so it is not asked.
    if not payload.get("domain"):
        return {}

    ok, result = await routergrowth_run("company.enrich", payload,
                                        max_cost=ROUTERGROWTH_ENRICH_MAX_COST)
    return result if (ok and isinstance(result, dict)) else {}


def transform_routergrowth_company(result: dict) -> dict:
    """One company.enrich result in the shape /company/enrich returns.

    Their payload nests the identity under `company` and lifts the
    firmographics to the top level, so both are read rather than assuming one
    shape.
    """
    result = result or {}
    company = result.get("company") if isinstance(result.get("company"), dict) else {}
    name = company.get("name") or result.get("name")
    domain = company.get("domain") or result.get("domain")
    location = result.get("location")
    if isinstance(location, dict):
        location = ", ".join(str(v) for v in
                             (location.get("city"), location.get("country"))
                             if v) or None

    return {
        "company_name": name,
        "company_domain": domain_host(domain or "") or domain or None,
        "industry": result.get("industry"),
        "employee_count": result.get("employee_count"),
        "employee_range": result.get("employee_range"),
        "founded_year": result.get("founded"),
        "annual_revenue": result.get("revenue"),
        "funding": result.get("funding"),
        "location": location,
        "specialties": result.get("specialties"),
        "competitors": result.get("competitors"),
        "company_linkedin_url": company.get("linkedin_url")
            or result.get("linkedin_url"),
        "provider": "routergrowth",
    }


async def routergrowth_company_signals(domain: str, *, jobs: bool = False,
                                       technologies: bool = False) -> dict:
    """Hiring and technology signals for one company, each opt-in.

    These are the two things this app has never been able to answer. Every
    search leg here refuses a `technologies` filter outright, and nothing in
    the file could say what a company is hiring for.

    They stay opt-in because of what they are: per-company lookups, not
    filters. Using either to narrow a search would mean paying for a lookup on
    every candidate before knowing whether it qualifies, which is the opposite
    of how the rest of this chain spends money.
    """
    host = domain_host(domain or "") or (domain or "")
    if not host:
        return {}

    signals: dict = {}
    if jobs:
        ok, result = await routergrowth_run(
            "company.jobs", {"domain": host},
            max_cost=ROUTERGROWTH_SIGNAL_MAX_COST)
        if ok and isinstance(result, dict):
            openings = result.get("jobs")
            signals["open_jobs"] = openings if isinstance(openings, list) else []
            signals["open_jobs_count"] = (len(signals["open_jobs"])
                                          if isinstance(openings, list) else None)
    if technologies:
        ok, result = await routergrowth_run(
            "company.technologies", {"domain": host},
            max_cost=ROUTERGROWTH_SIGNAL_MAX_COST)
        if ok and isinstance(result, dict):
            stack = (result.get("technologies") or result.get("stack"))
            signals["technologies"] = stack if isinstance(stack, list) else []
    return signals


async def routergrowth_reveal(request) -> dict:
    """Reveal one lead through RouterGrowth. Returns {} when nothing was found.

    Email first, and a phone only when the caller asked: see
    routergrowth_find_phone for why that one is not free to add.
    """
    contact = await routergrowth_find_email(request.full_name,
                                            request.company_domain)
    if not contact:
        return {}

    if getattr(request, "want_phone", False):
        phone = await routergrowth_find_phone(
            email=contact.get("email"), profile_url=request.linkedin_url)
        contact.update(phone)
    return contact


# =============================================================================
# Monid  (https://api.monid.ai)
# =============================================================================
#
# Monid is not a data provider. It is a router with a wallet in front of other
# people's APIs — "OpenRouter for agent tools" in their own words — and that
# distinction drives every design choice below.
#
# Three verbs, and only the third one costs money:
#
#   POST /v1/discover   rank the whole catalog by what the job is   free
#   POST /v1/inspect    one endpoint's price, schema and health     free
#   POST /v1/run        execute it against the vendor               billed
#
# A run names a vendor endpoint by `provider` and `endpoint`, and `endpoint` is
# the vendor's own wire path with the leading slash stripped: ContactOut's
# GET /v1/email/verify is `contactout` + `v1/email/verify`, Apollo's
# POST /people/match is `apollo` + `people/match`. That is the catalog's own
# canonical key, so it is what we send.
#
# WHY THIS LEG EXISTS AT ALL, given eleven providers already:
#
#   1. ContactOut. The direct ContactOut trial key is dead, and Monid carries
#      all twenty of its endpoints. Routing rather than removing keeps the
#      filter builder, the transform and the paging that leg already had —
#      contactout_call is the only thing that changes.
#   2. Apollo. 230M people, and a filter surface no other leg here has:
#      technologies in use, and what the employer is actively hiring for.
#      Every current leg refuses `technologies` outright. Apollo honours it.
#      Its people search is also free — 0 Apollo credits — so a search that
#      finds nobody costs nothing.
#   3. Hunter. One more independent email verifier behind the five we have.
#
# WHAT IS DELIBERATELY NOT ROUTED HERE: anything we already hold a working
# direct key for. A router charges a margin, and paying it for Enrich.so or
# Fiber data we can fetch ourselves would be paying twice for one row.
#
# BILLING, AND WHY A MISS IS SAFE: the engine settles usage on the raw vendor
# response before any output mapping, so a vendor error, an unmatched company
# and an unresolved person each "complete as data and settle at zero". That is
# strictly better than the per-row legs (Fiber, GetLeads, ContactOut direct),
# where an off-ICP row still bills. It is the reason this leg can afford to sit
# early in the chain.
#
# WHAT COULD NOT BE VERIFIED FROM HERE: api.monid.ai is blocked by this
# environment's egress policy, so no call below has been made against the live
# gateway. The contract is read from their own MIT-licensed CLI
# (github.com/monid-ai/cli, src/api/client.ts) and the endpoint ids from the
# compiled catalog in github.com/monid-ai/connectors. Their live catalog is
# larger than that public lock file and not identically keyed — the published
# example skills call a `tikhub` provider that is absent from it — so an id
# here can be right about the vendor and wrong about the key. Two things make
# that recoverable without a deploy: MONID_ENDPOINT_OVERRIDES, and
# GET /monid/catalog, which answers whoami, balance and discover so the live
# spelling can be read off the gateway itself.

MONID_BASE = "https://api.monid.ai"

# Named so support can see which client a run came from, the way their CLI
# sends "cli". It is not auth and carries nothing sensitive.
MONID_CLIENT = "salesos"

# A run may answer terminally on the POST, or come back READY/RUNNING for a
# vendor that is slow. Their CLI polls; so do we, inside the search budget
# rather than on a fixed sleep, because a reveal that outlives the request is
# money spent on a row nobody receives.
MONID_POLL_SECONDS = 2.0
MONID_RUN_BUDGET_SECONDS = 30.0

# Mirrors TERMINAL_RUN_STATUSES in their CLI (src/api/types.ts). Polling stops
# on any of these; everything else is still in flight.
_MONID_TERMINAL = frozenset({"COMPLETED", "FAILED", "BLOCKED", "STOPPED",
                             "TIMED_OUT"})

# How long a tool that answered 404 NOT_FOUND is left alone. A 404 from the
# gateway means this id is not in the live catalog — a wrong guess, or a tool
# that was withdrawn — and retrying it on every search would spend a round trip
# per search forever to learn the same thing. It is held off rather than
# disabled permanently so that a catalog addition is picked up without a
# restart.
MONID_UNKNOWN_TOOL_SECONDS = 1800.0

_monid_unknown_tools: dict[str, float] = {}

# The logical tools this file asks for, as (provider, endpoint) pairs in the
# catalog's canonical spelling. Keyed by a name this codebase chooses, so a
# vendor rename is one line here rather than a search-and-replace.
# Every pair below was confirmed against the live gateway with /v1/inspect,
# which is free, and each price is the one inspect reported.
#
# The spelling is the vendor's wire path INCLUDING its leading slash. That is
# the gateway's own key — its discover results and its own curl hints both use
# it — and it is the one thing the compiled catalog in monid-ai/connectors does
# differently, since ids.lock.json stores the same paths stripped. Registering
# the stripped form is why the first live run had all eight ids answering 404.
_MONID_TOOLS = {
    # Apollo: people search is free, and returns previews plus a person id
    # rather than contact details. people/match turns one into a full record
    # and is the only billed half.
    "apollo_people_search": ("apollo", "/mixed_people/api_search"),      # $0
    "apollo_people_match": ("apollo", "/people/match"),                  # $0.026
    # 30M companies, and the only company index in this file that can be
    # searched by name, domain OR keyword. Billed per call rather than per
    # row, so asking for ten suggestions costs the same as asking for one.
    "apollo_company_search": ("apollo", "/mixed_companies/search"),      # $0.026/call
    # ContactOut, work-email variants. Their catalog splits each shared wire
    # path into a work-email and a personal-email id, because the two spend
    # different credits; this app asks for work addresses. The personal-email
    # reveal is twice the price of the work one, which is the other reason not
    # to let that choice travel in a parameter.
    "contactout_people_search": ("contactout", "/v1/people/search/work-email"),    # $0.02
    "contactout_people_linkedin": ("contactout", "/v1/people/linkedin/work-email"),  # $0.10
    "contactout_people_enrich": ("contactout", "/v1/people/enrich/work-email"),    # $0.02
    "contactout_email_verify": ("contactout", "/v1/email/verify"),       # $0.01/result
    # Hunter's base URL already carries /v2, so its wire path is the bare
    # endpoint name. "/v2/email-verifier" is a 404 on this catalog.
    "hunter_email_verifier": ("hunterio", "/email-verifier"),            # $0.01225/result
}

# Apollo's /organizations/job_postings is deliberately absent: it is in the
# public connector repo but not in this gateway's live catalog (404 on
# inspect). The hiring-signal filters on Apollo's people search do not need it.


def _monid_endpoint(value: str) -> str:
    """The gateway's spelling of an endpoint id: the wire path, slash and all.

    Normalising towards the slash rather than away from it is deliberate. It
    is what the live catalog keys on, and it means an operator correcting a
    tool through MONID_ENDPOINT_OVERRIDES gets a working value whether or not
    they happen to include it.
    """
    bare = str(value or "").strip()
    if not bare:
        return ""
    return bare if bare.startswith("/") else "/" + bare


def monid_configured() -> bool:
    """True when the gateway has a key and can be called at all."""
    return bool(settings.monid_api_key)


def _monid_overrides() -> dict:
    """Operator corrections to the tool table, read off the environment.

    This exists because the live catalog could not be reached from the machine
    that wrote _MONID_TOOLS. The value is JSON mapping a logical name to
    "provider:endpoint" or to a two-item list. A malformed value is ignored
    with a log line rather than raised: a typo in an env var should not take
    the whole process down at import time.
    """
    raw = (settings.monid_endpoint_overrides or "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        print(f"MONID_ENDPOINT_OVERRIDES is not valid JSON, ignoring it: {exc}")
        return {}
    if not isinstance(parsed, dict):
        print("MONID_ENDPOINT_OVERRIDES must be a JSON object, ignoring it")
        return {}

    fixed = {}
    for name, value in parsed.items():
        if isinstance(value, str) and ":" in value:
            provider, _, endpoint = value.partition(":")
        elif isinstance(value, (list, tuple)) and len(value) == 2:
            provider, endpoint = value[0], value[1]
        else:
            print(f"MONID_ENDPOINT_OVERRIDES[{name}] is not "
                  f"'provider:endpoint', ignoring it")
            continue
        fixed[str(name)] = (str(provider).strip(), _monid_endpoint(endpoint))
    return fixed


def monid_tool(name: str) -> Optional[tuple]:
    """The (provider, endpoint) for a logical tool, or None when unknown."""
    override = _monid_overrides().get(name)
    if override:
        return override
    pair = _MONID_TOOLS.get(name)
    if not pair:
        return None
    provider, endpoint = pair
    return provider, _monid_endpoint(endpoint)


def monid_tool_available(name: str) -> bool:
    """False while this tool is being left alone after a 404 from the gateway."""
    until = _monid_unknown_tools.get(name)
    if not until:
        return True
    if time.monotonic() >= until:
        _monid_unknown_tools.pop(name, None)
        return True
    return False


def monid_note_unknown_tool(name: str, provider: str, endpoint: str) -> None:
    """Remember that the gateway does not know this id, and say so once."""
    _monid_unknown_tools[name] = time.monotonic() + MONID_UNKNOWN_TOOL_SECONDS
    print(f"Monid does not know {provider}/{endpoint} ({name}); holding it off "
          f"for {int(MONID_UNKNOWN_TOOL_SECONDS / 60)}m. Correct it with "
          f"MONID_ENDPOINT_OVERRIDES once GET /monid/catalog shows the live "
          f"spelling.")


async def monid_call(method: str, path: str, *, body: dict = None) -> tuple:
    """Call the Monid gateway. Returns (status_code, parsed body or None).

    Returns rather than raises on every status. Out of balance, rate limited
    and an unknown tool are states of the account or the catalog, not failures
    of this request, and a leg that raises on them takes the whole search down.

    The body is parsed defensively, status first. Their own CLI carries a
    comment about why: a proxy in front of the gateway answers 5xx with an
    HTML error page, and parsing before reading the status turned a plain 502
    into "Unexpected token '<'" and threw the status away, so an upstream blip
    read as a broken client.
    """
    headers = {
        "Authorization": f"Bearer {settings.monid_api_key or ''}",
        "Content-Type": "application/json",
        "X-Monid-Client": MONID_CLIENT,
    }
    printable = json.dumps(body)[:400] if body is not None else ""
    print(f"Monid {method} {path}: {printable}")
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.request(method, f"{MONID_BASE}{path}",
                                        headers=headers, json=body)
    except httpx.HTTPError as exc:
        print(f"Monid {path} unreachable: {exc}")
        return 0, None

    try:
        parsed = resp.json()
    except ValueError:
        parsed = None

    if resp.status_code != 200:
        detail = ""
        if isinstance(parsed, dict):
            error = parsed.get("error")
            if isinstance(error, dict):
                detail = f"{error.get('code') or ''} {error.get('message') or ''}".strip()
            detail = detail or str(parsed.get("message") or "")
        print(f"Monid {path} status: {resp.status_code} "
              f"{detail or resp.text[:300]}")

    # 402 is the wallet, not this endpoint. Latching it stops every other leg
    # routed through the gateway from spending a round trip to be told the same
    # thing, exactly as the ColdIQ latch does.
    provider_note_exhausted("monid", resp.status_code == 402,
                            "Monid wallet balance")
    return resp.status_code, parsed


def monid_vendor_answer(run: dict) -> tuple:
    """Unwrap a run into (vendor HTTP status, vendor payload).

    The point of this shape is that a caller cannot tell it apart from a direct
    call to the vendor, which is what lets ContactOut's existing filter
    builder, transform and paging keep working unchanged when the transport
    moves behind the gateway.

    A run that never reached the vendor has no vendor status to report, so the
    run's own failure is mapped onto one: BLOCKED is a control refusing to
    spend (402, the same thing the wallet says), and FAILED or TIMED_OUT are
    upstream failures (502).
    """
    if not isinstance(run, dict):
        return 0, None

    answer = run.get("providerResponse")
    answer = answer if isinstance(answer, dict) else {}
    status = int(answer.get("httpStatus") or 0)

    # `output` is where the vendor payload actually lives — on the synchronous
    # run and on a run read back by id alike — while providerResponse carries
    # nothing but {"httpStatus": n}.
    #
    # This cost a silent zero. An earlier version read `data` off
    # providerResponse and matched on it first, so every successful routed
    # call answered (200, None): a ContactOut search returned HTTP 200 with no
    # rows, which reads from the outside as "ContactOut has nobody like that"
    # rather than as a bug. `data` is still read as a fallback in case some
    # endpoint does carry it.
    payload = run.get("output")
    if payload is None:
        payload = answer.get("data")

    if status >= 400:
        # A vendor error: 404 is ContactOut's "nothing for this person", which
        # the reveal already treats as an empty answer rather than a failure.
        return status, answer.get("error") or payload
    if status:
        return status, payload
    if payload is not None:
        return 200, payload

    # No vendor status at all means the run never reached the vendor, so its
    # own failure is mapped onto one: BLOCKED is a control refusing to spend
    # (what the wallet says), FAILED or TIMED_OUT are upstream failures.
    state = str(run.get("status") or "").upper()
    if state == "BLOCKED":
        return 402, None
    if state in ("FAILED", "TIMED_OUT", "STOPPED"):
        return 502, None
    return 0, None


def monid_log_cost(name: str, run: dict) -> None:
    """Say what a run cost, when the gateway reported one.

    Every other leg here bills in credits nobody can see at request time. This
    one answers in dollars on the run itself, so the one place that knows is
    the only place that can write it down.
    """
    cost = (run or {}).get("cost")
    if isinstance(cost, dict) and cost.get("value") is not None:
        try:
            value = float(cost.get("value") or 0)
        except (TypeError, ValueError):
            return
        print(f"Monid {name} cost: {value:.4f} "
              f"{cost.get('currency') or 'USD'}")
        return

    # A synchronous run carries no `cost` — only a run read back by id does.
    # What it does carry is billing.reportedCost, which is the same number in
    # its own unit, so the line is printed with that unit rather than assumed
    # to be dollars. A real one read 26000 MICRO_DOLLAR for a $0.026 call, so
    # printing that figure as USD would overstate the spend a millionfold, and
    # this log line is the only place the spend is visible at all.
    reported = ((run or {}).get("billing") or {}).get("reportedCost")
    if isinstance(reported, dict) and reported.get("value") is not None:
        try:
            value = float(reported.get("value") or 0)
        except (TypeError, ValueError):
            return
        unit = reported.get("unit") or reported.get("currency") or "USD"
        billed = (run or {}).get("billedUnits")
        suffix = f" over {billed} billed unit(s)" if billed is not None else ""
        print(f"Monid {name} cost: {value:g} {unit}{suffix}")


async def monid_run(name: str, *, body: dict = None, query: dict = None,
                    path_params: dict = None) -> tuple:
    """Execute one catalog tool. Returns (vendor HTTP status, vendor payload).

    Polls while the run is still in flight, bounded by whatever is left of the
    search budget as well as its own ceiling — a run that outlives the request
    is money spent on a row nobody receives.
    """
    if not monid_configured():
        return 0, None
    if provider_out_of_credits("monid"):
        print(f"Monid skipped for {name}: wallet reported empty")
        return 402, None
    if not monid_tool_available(name):
        return 404, None

    pair = monid_tool(name)
    if not pair:
        print(f"Monid has no tool registered as {name}")
        return 404, None
    provider, endpoint = pair

    request: dict = {"provider": provider, "endpoint": endpoint}
    sent: dict = {}
    if body:
        sent["body"] = body
    if query:
        sent["queryParams"] = query
    if path_params:
        sent["pathParams"] = path_params
    if sent:
        request["input"] = sent

    status, run = await monid_call("POST", "/v1/run", body=request)
    if status == 404:
        monid_note_unknown_tool(name, provider, endpoint)
        return 404, None
    if status != 200 or not isinstance(run, dict):
        return status, None

    monid_log_cost(name, run)
    state = str(run.get("status") or "").upper()
    run_id = run.get("runId")

    if state not in _MONID_TERMINAL and run_id:
        # search_seconds_left() is None outside a budgeted search — a reveal
        # called from /enrich rather than from the chain — and min() against
        # None raises. An unbudgeted call gets this leg's own ceiling.
        left = search_seconds_left()
        deadline = (MONID_RUN_BUDGET_SECONDS if left is None
                    else min(MONID_RUN_BUDGET_SECONDS, max(0.0, left)))
        waited = 0.0
        while waited < deadline:
            await asyncio.sleep(MONID_POLL_SECONDS)
            waited += MONID_POLL_SECONDS
            detail_status, detail = await monid_call(
                "GET", f"/v1/runs/{run_id}")
            if detail_status != 200 or not isinstance(detail, dict):
                break
            run = detail
            state = str(run.get("status") or "").upper()
            if state in _MONID_TERMINAL:
                monid_log_cost(name, run)
                break
        else:
            print(f"Monid {name} still {state or 'in flight'} after "
                  f"{int(waited)}s; abandoning the wait")

    return monid_vendor_answer(run)


async def monid_discover(query: str, limit: int = 10) -> tuple:
    """Rank the live catalog for a job. Free, per their own pricing.

    Used by GET /monid/catalog rather than by any search leg: discovery per
    search would add a round trip to every request to re-learn something that
    changes on the order of weeks.
    """
    return await monid_call("POST", "/v1/discover",
                            body={"query": query, "limit": limit})



# -----------------------------------------------------------------------------
# Apollo company search, routed through Monid
# -----------------------------------------------------------------------------
#
# /company/search had exactly one real provider behind it — Wiza, rolled up out
# of a people search — and when that stopped returning profiles the endpoint
# answered `success: true, count: 0` for every query in production. Searching
# for "stripe" by name and by domain both came back empty, which reads as "no
# such company" rather than as an outage.
#
# Apollo is the fix for three reasons:
#
#   1. It is a company index, not a people search rolled up. A company with no
#      contacts in the index still exists, which the Wiza path cannot express.
#   2. It can be searched by name, by domain OR by keyword. The keyword case is
#      the one that was refused outright before.
#   3. It bills $0.026 per CALL, not per row, so asking for ten suggestions
#      costs the same as asking for one.
#
# Keyword search here is legitimate in a way it is not for people: matching a
# COMPANY on "payments infrastructure" is the question being asked, where using
# a keyword tag as a stand-in for an industry taxonomy on a person would answer
# a different question. See build_enrichso_filters for that distinction.

# Their documented ceiling: 100 per page, 500 pages.
APOLLO_COMPANY_MAX_PAGE = 100


def build_apollo_company_filters(p: dict) -> dict:
    """Translate internal search params into /mixed_companies/search params.

    The schema is the live one, read off the gateway's own `inspect` rather
    than from the published connector repo.
    """
    f: dict = {}

    company = p.get("company")
    domain = p.get("company_domain")
    # The frontend and the ICP parser both put a bare domain in `company`
    # sometimes, and a domain is not a name Apollo will match.
    if company and not domain and looks_like_domain(company):
        domain, company = company, None

    if domain:
        host = domain_host(domain) or domain
        f["q_organization_domains_list[]"] = [host]
    if company:
        # A single string, not a list — the one filter here that is scalar.
        f["q_organization_name"] = str(company)

    if p.get("keywords"):
        tags = [t.strip() for t in str(p["keywords"]).split(",") if t.strip()]
        if tags:
            f["q_organization_keyword_tags[]"] = tags[:25]

    location = p.get("company_location") or p.get("location")
    if location:
        f["organization_locations[]"] = [str(location)]

    if p.get("company_size"):
        lo, hi = _size_bounds(str(p["company_size"]))
        if lo is not None:
            # Their format is a "lower,upper" string per band. An open-ended
            # top band is sent with their own documented ceiling rather than
            # left blank, which they reject.
            f["organization_num_employees_ranges[]"] = [
                f"{lo},{hi if hi is not None else 1000000}"]

    if p.get("revenue_min") is not None:
        f["revenue_range[min]"] = int(p["revenue_min"])
    if p.get("revenue_max") is not None:
        f["revenue_range[max]"] = int(p["revenue_max"])

    # Technologies, which no other company path here can express at all.
    if p.get("technologies"):
        uids = [str(t).strip().lower().replace(" ", "_").replace(".", "_")
                for t in p["technologies"] if str(t or "").strip()]
        if uids:
            f["currently_using_any_of_technology_uids[]"] = uids[:25]

    # Industry is deliberately absent: Apollo's company search has no industry
    # filter, only keyword tags, and a keyword is not a taxonomy. An industry
    # stated by the user is left to a leg that can actually express it rather
    # than quietly reinterpreted here.
    if not f:
        raise ProviderUnsupported("company, company_domain or keywords",
                                  "nothing Apollo can search companies by")
    return f


def transform_apollo_company(org: dict) -> dict:
    """One Apollo organization in the shape /company/search returns.

    `matched_contacts` is 0 and `sample_contacts` empty on purpose: this is a
    company index, so there are no people attached to the row. Reporting a
    fabricated count would make these rows sort against the Wiza ones as if
    they carried contacts they do not.
    """
    domain = org.get("primary_domain") or domain_host(org.get("website_url") or "")
    revenue = org.get("organization_revenue")
    return {
        "company_name": org.get("name"),
        "company_domain": domain or None,
        "industry": None,
        "location": None,
        "company_linkedin_url": org.get("linkedin_url"),
        "company_website": org.get("website_url"),
        "founded_year": org.get("founded_year"),
        "annual_revenue": revenue,
        "logo_url": org.get("logo_url"),
        "apollo_organization_id": org.get("id"),
        "provider": "apollo",
        "matched_contacts": 0,
        "sample_contacts": [],
    }


def apollo_company_rows(payload: dict) -> list:
    """The organizations out of one company-search response.

    Two keys carry them — `organizations` and `accounts` — and a live response
    carried both. Accounts are the ones already in the workspace's CRM, so they
    are read as a fallback rather than merged: the same company appearing twice
    would read as two suggestions for one business.
    """
    data = payload or {}
    for key in ("organizations", "accounts"):
        rows = data.get(key)
        if isinstance(rows, list) and rows:
            return [r for r in rows if isinstance(r, dict)]
    return []


async def monid_apollo_company_search(params: dict, size: int) -> list:
    """Search Apollo's company index through the gateway. Never raises."""
    query = build_apollo_company_filters(params)
    query["per_page"] = max(min(size or 10, APOLLO_COMPANY_MAX_PAGE), 1)
    query["page"] = 1

    status, data = await monid_run("apollo_company_search", query=query)
    if status != 200 or not isinstance(data, dict):
        print(f"Apollo company search unavailable: status {status}")
        return []
    rows = apollo_company_rows(data)
    print(f"Apollo company search: {len(rows)} company row(s)")
    return [transform_apollo_company(r) for r in rows]


# =============================================================================
# ContactOut  (https://api.contactout.com)
# =============================================================================
#
# The broadest single filter set in the chain: title, seniority, industry,
# headcount, location, named company or domain, and free-text keyword all in
# one request — and, unlike most legs here, real numbered paging.
#
# That last part is why it is worth having. The repeat-lead defect this file
# has been chasing for weeks has one shape: a provider with no offset answers
# the same top rows for the same ICP, the seen ledger removes them, and the
# user is handed nothing. Only GetLeads could walk past that. ContactOut can
# too, one page of up to 25 at a time, so a search whose first page is entirely
# people this searcher has met already can go and find the ones they have not.
#
# Cost: 1 search credit per profile *returned*, so page_size is always exactly
# what is still missing from the page, never a speculative over-fetch. Contact
# details are a separate, separately billed call — reveal_info stays false on
# search, exactly as Bytemine, Crustdata and Fiber keep search and reveal
# apart. Email and phone credits are only spent by contactout_reveal.

CONTACTOUT_BASE = "https://api.contactout.com"

# Their hard ceiling on page_size; the API rejects anything above it.
CONTACTOUT_MAX_PAGE = 25

# How far this leg will page looking for people this searcher has not been
# shown. Bounded for the same reason GetLeads is: every page is a round trip
# and every returned profile is a credit, so a fully-seen page depth is a real
# "nothing new here" answer rather than a reason to walk their whole index.
CONTACTOUT_MAX_PAGES = 3

# Their seniority vocabulary, keyed by our canonical levels rather than by the
# raw words a parser might emit — _canonical_seniority already folds "cxo",
# "c-suite", "chief" and "executive" onto one key, and doing that fold twice in
# two places is how the spellings drift apart.
#
# "vice president" rather than "vp" is from their own documented example; the
# rest follow LinkedIn's seniority tiers, which is the vocabulary their filter
# is built on. A level with no entry here is refused rather than guessed at: an
# enum value they do not recognise either 400s the whole leg or matches nobody,
# and both read from the outside as "ContactOut has no such people".
_CO_SENIORITY = {
    "owner": "owner",
    "partner": "partner",
    "c_suite": "c-level",
    "vp": "vice president",
    "director": "director",
    "manager": "manager",
    "senior": "senior",
    "junior": "entry",
}

# Their headcount bands, which are LinkedIn's, spelled with underscores.
# Exact-match only: our labels come from one fixed list (see COMPANY_SIZE_MAP
# in the frontend's icp-vocab), and a band that is not one of theirs cannot be
# expressed without widening the ICP the user stated.
_CO_COMPANY_SIZE = {
    "1-10": "1_10", "11-50": "11_50", "51-200": "51_200",
    "201-500": "201_500", "501-1000": "501_1000",
    "1001-5000": "1001_5000", "5001-10000": "5001_10000",
    "10001+": "10001",
}


def contactout_seniority(value: str) -> Optional[str]:
    """ContactOut's spelling of a seniority level, or None when it has no tier."""
    return _CO_SENIORITY.get(_canonical_seniority(value))


def contactout_industry(value: str) -> Optional[str]:
    """ContactOut's spelling of an industry, or None when it is not one of theirs.

    Their documented examples — "Computer Software", "Computer Networking" —
    are classic LinkedIn industry names, the same vocabulary Bytemine and
    Crustdata use, not the current one Fiber and GetLeads are on.
    """
    return linkedin_industry(value)


# Which Monid tool answers each ContactOut wire path. Only the paths this file
# actually calls are listed: a path with no entry has no routed equivalent and
# is reported as such rather than guessed at.
_CO_MONID_TOOLS = {
    "/v1/people/search": "contactout_people_search",
    "/v1/people/linkedin": "contactout_people_linkedin",
    "/v1/people/enrich": "contactout_people_enrich",
    "/v1/email/verify": "contactout_email_verify",
}

# Parameters that only exist to pick between the work-email and personal-email
# behaviours of a shared wire path. Monid's catalog splits that choice into two
# separate endpoint ids instead, and we always ask for the work-email one, so
# sending the parameter as well is at best redundant. It is dropped rather than
# forwarded because the catalog's input schemas are strict: an unexpected
# parameter can fail the whole run, and losing a reveal to a parameter that
# changes nothing is the kind of silent zero this file keeps having to chase.
_CO_MONID_DROP = frozenset({"email_type"})


def contactout_routed_via_monid() -> bool:
    """True when ContactOut calls should travel through the Monid gateway.

    A working direct key always wins: it is one hop instead of two and carries
    no router margin. Routing is what happens when there is no direct key —
    which is the live situation, the direct ContactOut key having been a trial
    that has since expired.
    """
    return not settings.contactout_api_key and monid_configured()


async def contactout_call_via_monid(method: str, path: str, *,
                                    params: dict = None,
                                    body: dict = None) -> tuple:
    """Run one ContactOut call through Monid, answering as ContactOut would.

    The return shape is deliberately indistinguishable from a direct call, so
    build_contactout_filters, transform_contactout_profile, the paging in the
    search leg and contactout_reveal all keep working untouched. Routing a
    provider should be a transport change and nothing else.
    """
    tool = _CO_MONID_TOOLS.get(path)
    if not tool:
        print(f"ContactOut {path} has no Monid equivalent registered")
        return 0, None

    query = {k: v for k, v in (params or {}).items()
             if k not in _CO_MONID_DROP} or None
    return await monid_run(tool, body=body, query=query)


async def contactout_call(method: str, path: str, *, params: dict = None,
                          body: dict = None) -> tuple:
    """Call ContactOut. Returns (status_code, parsed body or None).

    The token travels in the `token` header, never in a query string: this
    file logs every request it makes, and a credential in a URL is a
    credential in the Railway logs.

    Returns rather than raises on 403 and 429 — out of credits and rate
    limited are states of the account, not failures of this request, and a leg
    that raises on them takes the whole search down with it.
    """
    if contactout_routed_via_monid():
        return await contactout_call_via_monid(method, path, params=params,
                                               body=body)

    headers = {
        "token": settings.contactout_api_key or "",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    printable = json.dumps(body)[:400] if body is not None else json.dumps(params or {})
    print(f"ContactOut {method} {path}: {printable}")
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.request(method, f"{CONTACTOUT_BASE}{path}",
                                        headers=headers, params=params, json=body)
    except httpx.HTTPError as exc:
        print(f"ContactOut {path} unreachable: {exc}")
        return 0, None

    if resp.status_code != 200:
        print(f"ContactOut {path} status: {resp.status_code} {resp.text[:300]}")
    try:
        return resp.status_code, resp.json()
    except ValueError:
        return resp.status_code, None


def build_contactout_filters(p: dict) -> dict:
    """Translate internal search params into a ContactOut /people/search body.

    Raises ProviderUnsupported for a filter their people index has no field
    for, so the chain reaches a provider that does rather than searching
    without it.
    """
    body: dict = {}

    # No technology, intent-signal or revenue filters on their people index.
    # `departments` looks like it should map onto job_function, but their
    # accepted values are a fixed enum we have not been given, and sending a
    # function they do not recognise is the silent-empty-search failure this
    # whole file is built to avoid.
    refuse_unexpressible(p, "technologies", "intent_topics",
                         "revenue_min", "revenue_max", "departments")

    if p.get("job_title"):
        body["job_title"] = [p["job_title"]]
        # Their default is current roles only, which is what an ICP means.
        body["current_titles_only"] = True

    # See title_supersedes_seniority: a title that already states a level makes
    # the seniority filter an AND against the same criterion, which is what
    # emptied Bytemine and Crustdata searches for "Founder" + Owner.
    if p.get("seniority") and not title_supersedes_seniority(
            p.get("job_title"), p["seniority"]):
        level = contactout_seniority(p["seniority"])
        if not level:
            raise ProviderUnsupported("seniority", p["seniority"])
        body["seniority"] = [level]

    if p.get("industry"):
        mapped = contactout_industry(p["industry"])
        if not mapped:
            raise ProviderUnsupported("industry", p["industry"])
        body["industry"] = [mapped]

    if p.get("company_size"):
        band = _CO_COMPANY_SIZE.get(str(p["company_size"]).strip())
        if not band:
            raise ProviderUnsupported("company_size", p["company_size"])
        body["company_size"] = [band]

    # A domain is the exact constraint; a name is the fuzzy one. Unlike Fiber,
    # ContactOut takes both, so a company we only know by name is still
    # expressible here rather than refused.
    company = p.get("company")
    domain = p.get("company_domain")
    if company and not domain and looks_like_domain(company):
        domain, company = company, None
    if domain:
        body["domain"] = [domain_host(domain) or domain]
    elif company:
        body["company"] = [company]
        body["current_company_only"] = True

    location = p.get("location") or p.get("company_location")
    if location:
        kind, value = classify_location(str(location))
        if kind == "country":
            name = _GL_COUNTRY_NAME.get(value)
            if not name:
                raise ProviderUnsupported("location", location)
            body["location"] = [name]
        elif kind == "state":
            body["location"] = [
                f"{_US_STATE_CODE_TO_NAME.get(value, value)}, United States"]
        elif kind == "city":
            body["location"] = [str(location)]
        else:
            # A continent or a two-letter token that is neither a state nor a
            # country. Their location filter is a place, not a bloc.
            raise ProviderUnsupported("location", location)

    # Their keyword field searches the whole profile, which is where a segment
    # phrase like "AI SaaS" is actually written — no industry taxonomy has it.
    segment = p.get("keywords") or p.get("semantic_keywords")
    if segment:
        body["keyword"] = str(segment)

    if not body:
        raise HTTPException(status_code=400, detail="At least one search parameter required")
    return body


def contactout_profile_rows(payload: dict) -> list:
    """Flatten their profiles envelope into a list of rows.

    Two shapes from the same endpoint: on a hit `profiles` is an *object keyed
    by LinkedIn URL*, and on a miss it is an empty *array*. Reading the hit
    shape as a list yields the URLs and none of the people; reading the miss
    shape as a dict raises. Both are handled here, once.

    The URL is the key, so it lives outside the profile object — and a row that
    does not carry its own LinkedIn URL is a row the seen ledger cannot
    identify and the merge cannot dedupe. It is copied in as `linkedin_url`,
    which is also what `_profile_url` reads.
    """
    profiles = (payload or {}).get("profiles")
    if isinstance(profiles, dict):
        rows = []
        for url, row in profiles.items():
            if not isinstance(row, dict):
                continue
            rows.append({**row, "linkedin_url": row.get("linkedin_url") or url})
        return rows
    if isinstance(profiles, list):
        return [r for r in profiles if isinstance(r, dict)]
    return []


async def contactout_person_search(params: dict, limit: int, page: int = 1) -> dict:
    """Search ContactOut for people. Billed per profile returned.

    `page_size` is exactly what the caller still needs, capped at their
    ceiling of 25 — every profile that comes back is a search credit, so there
    is no such thing as a harmless over-fetch here.
    """
    body = build_contactout_filters(params)
    body["page"] = max(int(page or 1), 1)
    body["page_size"] = max(min(int(limit or 10), CONTACTOUT_MAX_PAGE), 1)
    # Explicit rather than relying on their default: contact details are a
    # separate call with a separate credit pool, and a default that flips
    # spends the customer's email credits on every search.
    body["reveal_info"] = False

    status, data = await contactout_call("POST", "/v1/people/search", body=body)

    if status != 200 or not isinstance(data, dict):
        # Their 400/401 pair is documented the other way round from the usual
        # convention, so neither status alone says whether this was the
        # credentials or the request. The message does: when it names a filter
        # we actually sent, this leg cannot express that filter and should step
        # aside rather than take its bad request to the caller as an outage.
        message = str((data or {}).get("message") or "").lower() if isinstance(data, dict) else ""
        if status in (400, 401) and message:
            for field in ("seniority", "industry", "company_size", "job_title",
                          "location", "keyword", "domain", "company"):
                if field in message and field in body:
                    raise ProviderUnsupported(field, body[field])
        if status == 403:
            print("ContactOut is out of credits or the endpoint is not enabled "
                  "for this token — skipping this leg")
        return {"profiles": [], "total": 0, "next_page": None}

    rows = contactout_profile_rows(data)
    metadata = data.get("metadata") or {}
    total = int(metadata.get("total_results") or len(rows))
    page_now = int(metadata.get("page") or body["page"])
    # They report no page count, so "is there another page" is arithmetic on
    # what has been walked so far rather than a flag to trust.
    next_page = page_now + 1 if rows and page_now * body["page_size"] < total else None
    print(f"ContactOut returned {len(rows)} profile(s) on page {page_now} of ~{total}")
    return {"profiles": rows, "total": total, "next_page": next_page}


def transform_contactout_profile(row: dict, search_params: dict = None) -> dict:
    """Map one ContactOut profile onto our lead shape.

    Search runs with reveal_info false, so there is no email or phone here —
    `contact_availability` says whether a reveal would find one, which is worth
    surfacing and is not the same thing as having it.
    """
    del search_params  # their ranking orders the page; we do not re-score it
    company = row.get("company") or {}
    available = row.get("contact_availability") or {}
    # reveal_info=false on search, but the same transform reads a row that came
    # back from a reveal path, and dropping an address that is already paid for
    # would mean paying for it twice.
    contact = row.get("contact_info") or {}
    work = contact.get("work_emails") or []
    emails = work or contact.get("emails") or []
    phones = contact.get("phones") or []

    name = row.get("full_name")
    first, last = None, None
    if name:
        parts = name.split()
        if len(parts) >= 2:
            first, last = parts[0], " ".join(parts[1:])
        elif parts:
            first = parts[0]

    vanity = row.get("li_vanity")
    linkedin_url = row.get("linkedin_url") or (
        f"https://www.linkedin.com/in/{vanity}" if vanity else None)

    return {
        "contact_name": name,
        "first_name": first,
        "last_name": last,
        "job_title": row.get("title") or row.get("headline"),
        "seniority": row.get("seniority"),
        "company_name": company.get("name"),
        "company_domain": domain_host(company.get("domain") or "") or None,
        "industry": company.get("industry") or row.get("industry"),
        "location": row.get("location") or row.get("country"),
        "linkedin_url": linkedin_url,
        "contact_linkedin_url": linkedin_url,
        "headline": row.get("headline"),
        "business_email": emails[0] if emails else None,
        "email": emails[0] if emails else None,
        "email_available": (available.get("work_email")
                            if "work_email" in available else None),
        "phone": phones[0] if phones else None,
        "phone_type": None,
        "phone_available": (available.get("phone")
                            if "phone" in available else None),
        "score": None,
        "provider": "contactout",
    }


async def contactout_reveal(linkedin_url: str, want_phone: bool = False) -> dict:
    """Reveal a work email (and optionally a phone) from a LinkedIn URL.

    `email_type=work` is sent deliberately: their docs say real-time work-email
    verification only runs when it is explicitly asked for, and without it the
    call also returns personal addresses — dearer, and worth less for B2B
    outbound.
    """
    if not linkedin_url:
        return {}

    params = {"profile": linkedin_url, "email_type": "work"}
    if want_phone:
        params["include_phone"] = "true"
    status, data = await contactout_call("GET", "/v1/people/linkedin", params=params)
    # 404 is their "we have nothing for this person", not an error.
    if status != 200 or not isinstance(data, dict):
        return {}

    # Their empty shape for the profile endpoints is `"profile": []` — an
    # array where the hit is an object, the same trap the search envelope sets.
    profile = data.get("profile")
    if not isinstance(profile, dict):
        return {}
    return _contactout_contact(profile)


def _contactout_contact(profile: dict) -> dict:
    """Pull our reveal shape out of one of their profile objects.

    Shared because their profile endpoints disagree with themselves about
    casing: the People Enrich example is snake_case and array-valued
    (`work_email: [...]`), while that same endpoint's response *table*
    describes camelCase scalars (`workEmail`), which is what the email-enrich
    endpoint actually returns. Reading only one spelling means a reveal that
    was paid for and then discarded, so both are read here, once.
    """
    def first(*keys):
        for key in keys:
            value = profile.get(key)
            if isinstance(value, list):
                if value:
                    return value[0]
            elif value:
                return value
        return None

    email = first("work_email", "workEmail", "email")
    phone = first("phone")

    # Verification status arrives either as a dict keyed by address or as a
    # bare word, depending on which endpoint answered.
    statuses = profile.get("work_email_status")
    verified = profile.get("workEmailStatus")
    if email and isinstance(statuses, dict):
        verified = statuses.get(email)
    verified = str(verified or "").strip().lower() or None

    return {
        "name": first("full_name", "fullName"),
        "email": email,
        "email_status": verified,
        "phone": phone,
        "phone_type": None,
    }


async def contactout_enrich(request) -> dict:
    """Reveal from whatever identifiers the caller has, not just a URL.

    Most reveals in this product do not arrive with a LinkedIn URL — they
    arrive as a name and a company, which is the shape ColdIQ and Wiza catch.
    Their contact-info endpoint cannot answer that; this one can.

    Kept behind the URL path rather than replacing it: a reveal keyed on a URL
    costs an email credit here and an email credit *plus a search credit*
    there, so the cheaper call goes first and this one picks up what it cannot
    take.
    """
    payload: dict = {}
    if request.linkedin_url:
        payload["linkedin_url"] = request.linkedin_url
    if request.email:
        payload["email"] = request.email
    if request.full_name:
        payload["full_name"] = request.full_name
    if request.company:
        payload["company"] = [request.company]
    if request.company_domain:
        payload["company_domain"] = [domain_host(request.company_domain)
                                     or request.company_domain]

    # Their documented matching rule: one primary identifier, or a name plus at
    # least one secondary. Checked before the call rather than after, because a
    # request that cannot match is a round trip that can only return 404 —
    # and while this endpoint bills on a hit, the latency is spent either way.
    primary = any(payload.get(k) for k in ("linkedin_url", "email", "phone"))
    secondary = any(payload.get(k) for k in ("company", "company_domain",
                                             "location", "education"))
    if not primary and not (payload.get("full_name") and secondary):
        return {}

    # Contact details are opt-in on this endpoint and cost nothing when left
    # out — which would make the whole call pointless here. Work emails only:
    # this is B2B outbound.
    payload["include"] = ["work_email", "phone"]

    status, data = await contactout_call("POST", "/v1/people/enrich", body=payload)
    if status != 200 or not isinstance(data, dict):
        return {}
    profile = data.get("profile")
    if not isinstance(profile, dict):
        return {}
    return _contactout_contact(profile)


# Their verdict vocabulary, mapped onto ours. accept_all is a catch-all domain:
# a real answer, and not a sendable one, so it stays distinct from "we could
# not tell" for the same reason Fiber's "risky" does.
_CONTACTOUT_VERDICT = {
    "valid": ("deliverable", True),
    "invalid": ("undeliverable", False),
    "accept_all": ("risky", False),
    "disposable": ("undeliverable", False),
    "unknown": ("unknown", None),
}


async def contactout_verify_email(email: str) -> dict:
    """Verify one address through ContactOut, in our shared verdict shape."""
    status, body = await contactout_call("GET", "/v1/email/verify",
                                         params={"email": email})
    verdict = ((body or {}).get("data") or {}).get("status") if isinstance(body, dict) else None
    if status != 200 or not verdict:
        reason = ("contactout out of credits" if status == 403
                  else "contactout rate limited" if status == 429
                  else "contactout returned no verdict")
        return {"status": "unknown", "sendable": None,
                "checked_by": "contactout", "reason": reason}

    mapped, sendable = _CONTACTOUT_VERDICT.get(str(verdict).lower(), ("unknown", None))
    return {
        "status": mapped,
        "sendable": sendable,
        "checked_by": "contactout",
        "raw_status": verdict,
        "catch_all": str(verdict).lower() == "accept_all",
        "role_based": None,
        "disposable": str(verdict).lower() == "disposable",
        "free_provider": None,
        "vendor": None,
        "score": None,
    }


# =============================================================================
# MoltSets  (https://api.moltsets.com)
# =============================================================================
#
# Three things make this leg different from everything else in the chain.
#
# It is billed **per call**, not per profile: one token for a search of up to
# 25 people, and nothing at all for a search that matches nobody. Every other
# leg here charges for each row it hands back, which is why they are all
# wrapped in over-fetch arithmetic. This one is not.
#
# Its search rows **already carry a work email**, graded A-F for send safety.
# A hit here is a lead that needs no reveal at all, where a Bytemine or Fiber
# row is a masked profile that costs a second, dearer call to open.
#
# And it has a real `offset`, so — like GetLeads and ContactOut — it can walk
# past the people this searcher has already been shown rather than returning
# the same top rows and letting the ledger empty the page.
#
# Against that: a Fair Use policy with rolling 5-hour and 1-week *record*
# windows, so the thing to conserve here is rows returned, not money.

MOLTSETS_BASE = "https://api.moltsets.com/api/v1/tools"

# Their hard ceiling on `limit`.
MOLTSETS_MAX_PAGE = 25

# How far this leg will page looking for someone new. Same bound and the same
# reasoning as GetLeads and ContactOut: every page is a round trip, and rows
# returned come out of a Fair Use window.
MOLTSETS_MAX_PAGES = 3

# Required on every request. Without it they answer 403 `forbidden` *before*
# authentication is even checked, so a missing User-Agent looks exactly like a
# bad key. httpx sets one by default, but the default is the httpx version,
# which would put this integration's identity at the mercy of a dependency
# bump — and this file has already been bitten once by a header that silently
# stopped being what it looked like.
MOLTSETS_USER_AGENT = "SalesOS/1.0"

# Their seniority enum, keyed by our canonical levels. Note "C Suite" — a
# space, not a hyphen, and their docs call that out specifically.
#
# Unlike most provider vocabularies this one has a tier for every level we can
# emit, so there is nothing here to refuse.
_MS_SENIORITY = {
    "owner": "Owner",
    "partner": "Partner",
    "c_suite": "C Suite",
    "vp": "VP",
    "director": "Director",
    "manager": "Manager",
    "senior": "Senior",
    "junior": "Entry",
}

# Their headcount bands, which are *not* ours. They split our 11-50 into two
# bands and collapse everything above 5000 into one, so three of our eight
# labels have no exact expression here:
#
#   11-50        spans their 11-20 and 21-50, and the field takes one string
#   5001-10000   only reachable as 5001+, which also holds 10001 and up
#   10001+       likewise
#
# Those three are refused rather than widened. Sending 5001+ for an ICP that
# said 5001-10000 returns companies the user excluded while reporting a
# successful search, which is the failure this file exists to prevent — and
# refusing routes the search to Fiber or GetLeads, which express it exactly.
_MS_EMPLOYEE_RANGE = {
    "1-10": "1-10",
    "51-200": "51-200",
    "201-500": "201-500",
    "501-1000": "501-1000",
    "1001-5000": "1001-5000",
}

# Their `linkedin_industry` vocabulary, which is LinkedIn's *current* industry
# list — not the one modern_linkedin_industry returns.
#
# Production proved the difference. `linkedin_industry: "Computer Software"`
# went out on every software search and matched nothing, while ContactOut
# answered the same ICP with 131 people. "Computer Software" is the *classic*
# LinkedIn name; the 2022 taxonomy renamed it "Software Development", which is
# the spelling MoltSets' own docs use. Same for "Education Management", which
# is now "Education Administration Programs".
#
# So this map holds only labels MoltSets themselves evidence — six named in
# their filter docs, two more in their example response (`E-Learning
# Providers`, `IT Services and IT Consulting`). Everything else goes to the 22
# buckets below, which their docs enumerate in full and are therefore certain.
# A guessed label here is not a near miss, it is zero rows.
#
# modern_linkedin_industry is deliberately not reused: Fiber and GetLeads have
# their own documented vocabularies built on it, and correcting it for them is
# a separate change against evidence this log does not contain.
_MS_LINKEDIN_INDUSTRY = {
    "computer software": "Software Development",
    "information technology and services": "IT Services and IT Consulting",
    "hospitality": "Hospitality",
    "legal services": "Legal Services",
    "law practice": "Legal Services",
    "health, wellness and fitness": "Wellness and Fitness Services",
    "construction": "Construction",
    "staffing and recruiting": "Staffing and Recruiting",
    "e-learning": "E-Learning Providers",
}

# Their 22 industry buckets, from our lowercase vocabulary. The default rather
# than the fallback: this list is enumerated in full in their docs, so every
# value here is one they accept. `linkedin_industry` above is finer but only
# trustworthy for the labels they spell out, and a filter that matches nothing
# is worse than one that matches a wider bucket — the ICP's industry is still
# applied either way.
_MS_INDUSTRY = {
    "computer software": "Information Technology",
    "information technology and services": "Information Technology",
    "internet": "Information Technology",
    "computer & network security": "Information Technology",
    "financial services": "Finance and Banking",
    "banking": "Finance and Banking",
    "insurance": "Finance and Banking",
    "accounting": "Finance and Banking",
    "hospital & health care": "Health and Pharmaceuticals",
    "pharmaceuticals": "Health and Pharmaceuticals",
    "medical devices": "Health and Pharmaceuticals",
    "marketing and advertising": "Marketing & Advertising",
    "real estate": "Real Estate",
    "commercial real estate": "Real Estate",
    "education management": "Education",
    "higher education": "Education",
    "e-learning": "Education",
    "staffing and recruiting": "Professional and Business Services",
    "management consulting": "Professional and Business Services",
    "legal services": "Professional and Business Services",
    "law practice": "Professional and Business Services",
    "construction": "Construction",
    "automotive": "Automotive",
    "food & beverages": "Food and Beverage",
    "food production": "Food and Beverage",
    "restaurants": "Food and Beverage",
    "media production": "Media and Publishing",
    "publishing": "Media and Publishing",
    "entertainment": "Creative Arts and Entertainment",
    "motion pictures and film": "Creative Arts and Entertainment",
    "design": "Creative Arts and Entertainment",
    "telecommunications": "Telecommunications",
    "wireless": "Telecommunications",
    "logistics and supply chain": "Transportation and Logistics",
    "transportation/trucking/railroad": "Transportation and Logistics",
    "manufacturing": "Manufacturing",
    "machinery": "Manufacturing",
    "retail": "Retail",
    "supermarkets": "Retail",
    "oil & energy": "Energy",
    "renewables & environment": "Energy",
    "utilities": "Utilities",
    "government administration": "Government and Public Administration",
    "nonprofit organization management": "Non-Profit and Social Services",
    "non-profit organization management": "Non-Profit and Social Services",
    "hospitality": "Tourism and Hospitality",
    "leisure, travel & tourism": "Tourism and Hospitality",
    "farming": "Agriculture",
    "agriculture": "Agriculture",
}

# Their department enum, which doubles as functional_area — the docs say the
# two share their underlying data and to send one or the other, never both.
_MS_DEPARTMENT = {
    "operations": "Operations",
    "sales": "Sales",
    "information technology": "Information Technology",
    "it": "Information Technology",
    "engineering": "Engineering",
    "education": "Education",
    "finance": "Finance",
    "medical & health": "Medical & Health",
    "health": "Medical & Health",
    "medical": "Medical & Health",
    "marketing": "Marketing",
    "human resources": "Human Resources",
    "hr": "Human Resources",
    "people": "Human Resources",
    "design": "Design",
    "consulting": "Consulting",
    "legal": "Legal",
}

# Their A-F send-safety grade, mapped onto our verdict shape.
#
# It grades the *mailbox*, not whether the address belongs to the person we
# looked up — their docs are emphatic about that, and it is the difference
# between "safe to send" and "this is the right person". We only ever ask them
# about an address they themselves returned, so the identity half is already
# their answer and this reads purely as deliverability.
#
# F and D are opposite ends rather than neighbouring tiers: F is *no evidence*
# and D is *negative evidence*. A missing grade reads as F, per their docs.
_MS_RISK = {
    "A": ("deliverable", True),
    "B": ("deliverable", True),
    "C": ("risky", False),
    "D": ("undeliverable", False),
    "F": ("unknown", None),
}


def moltsets_risk_verdict(grade) -> dict:
    """One MoltSets risk grade in our shared verdict shape."""
    key = str(grade or "").strip().upper()
    mapped, sendable = _MS_RISK.get(key, ("unknown", None))
    return {
        "status": mapped,
        "sendable": sendable,
        "checked_by": "moltsets",
        "raw_status": key or None,
        "catch_all": key == "C",
        "role_based": None,
        "disposable": None,
        "free_provider": None,
        "vendor": None,
        "score": None,
        "reason": None if key else "moltsets returned no grade",
    }


async def moltsets_call(tool: str, body: dict) -> tuple:
    """Call one MoltSets tool. Returns (status_code, parsed body or None).

    Returns rather than raises on 402 and 429 — out of tokens and Fair Use
    window exhausted are states of the account, not failures of this request,
    and a leg that raises on them takes the whole search down with it.
    """
    headers = {
        "Authorization": f"Bearer {settings.moltsets_api_key or ''}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": MOLTSETS_USER_AGENT,
    }
    print(f"MoltSets {tool}: {json.dumps(body)[:400]}")
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(f"{MOLTSETS_BASE}/{tool}", headers=headers, json=body)
    except httpx.HTTPError as exc:
        print(f"MoltSets {tool} unreachable: {exc}")
        return 0, None

    if resp.status_code != 200:
        print(f"MoltSets {tool} status: {resp.status_code} {resp.text[:300]}")
    try:
        return resp.status_code, resp.json()
    except ValueError:
        return resp.status_code, None


def moltsets_results(payload):
    """The `results` of a MoltSets call, or None when it found nothing.

    Their miss is **HTTP 200** with `status: "not_found"` — the docs say to
    read `status`, not the status code, and the only 404 they issue is for an
    unknown tool name. Treating 200 as a hit would hand the rest of the
    pipeline a payload full of nulls and call it a person.
    """
    if not isinstance(payload, dict):
        return None
    if str(payload.get("status") or "").strip().lower() != "ok":
        return None
    return payload.get("results")


def moltsets_search_rows(payload) -> tuple:
    """Return (rows, total) from a search envelope.

    `results` is itself an object holding `results` and `total`, so the rows
    are two levels down. Reading one level gets you the wrapper, whose
    truthiness is not the question anyone meant to ask.
    """
    results = moltsets_results(payload)
    if not isinstance(results, dict):
        return [], 0
    rows = results.get("results")
    rows = [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []
    return rows, int(results.get("total") or len(rows))


def moltsets_industry(value: str) -> Optional[str]:
    """(field, value) is decided by the caller; this is the bucket fallback."""
    return _MS_INDUSTRY.get(str(value or "").strip().lower())


def build_moltsets_filters(p: dict) -> dict:
    """Translate internal search params into a /search_people body.

    Raises ProviderUnsupported for a filter their index has no field for, or
    has only a wider one for, so the chain reaches a provider that can express
    it exactly rather than answering a different question.
    """
    body: dict = {}

    # No technology or intent-signal fields on their people index. Revenue is
    # a seven-band enum where ours is a raw currency range, and picking the
    # band an arbitrary min/max falls into is a widening, not a translation.
    refuse_unexpressible(p, "technologies", "intent_topics",
                         "revenue_min", "revenue_max")

    if p.get("job_title"):
        # Their `title` matches the title field alone. The docs are explicit
        # that a role in `query` is diluted across names and company names and
        # only needs most of its terms — "Account Executive" there also
        # returns Account Managers.
        body["title"] = p["job_title"]

    # See title_supersedes_seniority: a title that already states a level and
    # a seniority filter are one criterion sent as two.
    if p.get("seniority") and not title_supersedes_seniority(
            p.get("job_title"), p["seniority"]):
        level = _MS_SENIORITY.get(_canonical_seniority(p["seniority"]))
        if not level:
            raise ProviderUnsupported("seniority", p["seniority"])
        body["seniority"] = level

    if p.get("industry"):
        # A label their docs actually name wins, because it is finer. Otherwise
        # one of the 22 enumerated buckets. Never a guessed LinkedIn label —
        # see _MS_LINKEDIN_INDUSTRY for what that cost in production.
        key = str(p["industry"]).strip().lower()
        label = _MS_LINKEDIN_INDUSTRY.get(key)
        bucket = moltsets_industry(p["industry"])
        if label:
            body["linkedin_industry"] = label
        elif bucket:
            body["industry"] = bucket
        else:
            raise ProviderUnsupported("industry", p["industry"])

    if p.get("company_size"):
        band = _MS_EMPLOYEE_RANGE.get(str(p["company_size"]).strip())
        if not band:
            raise ProviderUnsupported("company_size", p["company_size"])
        body["employee_range"] = band

    if p.get("departments"):
        first = next((d for d in p["departments"] if d), None)
        mapped = _MS_DEPARTMENT.get(str(first or "").strip().lower())
        if not mapped:
            raise ProviderUnsupported("departments", p["departments"])
        # department and functional_area share their underlying data — their
        # docs say to send one or the other, never both.
        body["department"] = mapped

    company = p.get("company")
    domain = p.get("company_domain")
    if company and not domain and looks_like_domain(company):
        domain, company = company, None
    if domain:
        # They normalise a full URL to a bare host themselves, but this file
        # already holds one definition of that and two would drift.
        body["company_domain"] = domain_host(domain) or domain
    elif company:
        body["company"] = company

    location = p.get("location") or p.get("company_location")
    if location:
        kind, value = classify_location(str(location))
        if kind == "country":
            name = _GL_COUNTRY_NAME.get(value)
            if not name:
                raise ProviderUnsupported("location", location)
            body["country"] = name
        elif kind == "state":
            # Their state filter wants the full name, never an abbreviation,
            # and pairs with a country for precision.
            body["state"] = _US_STATE_CODE_TO_NAME.get(value, value)
            body["country"] = "United States"
        elif kind == "city":
            # Exact stored city only — it does not reach the suburbs, which
            # their docs flag as the reason to prefer state or country for a
            # metro-area search. Sent as given; a miss here is a miss, and the
            # chain still has legs with radius search.
            body["city"] = str(location)
        else:
            raise ProviderUnsupported("location", location)

    # `query` is not a company-description field. It searches full_name,
    # first_name, last_name, company name, title and headline, and their docs
    # say multi-word queries distribute terms across those fields — so it wants
    # one phrase, matched against a person.
    #
    # Production sent it four concepts at once: "managed print services, audio
    # visual solutions, Education tools and technologies, digital signage
    # solutions". Nobody's name, title or headline is all four of those, so
    # every one of those searches returned zero. A single phrase ("ai saas") is
    # what the field is for; a list is a question it cannot be asked, and there
    # is no second free-text field to spread it over, so it is refused and the
    # legs that do have one — Fiber's keywordsV2, GetLeads' company_description
    # — answer instead.
    segment = p.get("keywords") or p.get("semantic_keywords")
    if segment:
        terms = [t.strip() for t in str(segment).split(",") if t.strip()]
        if len(terms) > 1:
            raise ProviderUnsupported("keywords", segment)
        body["query"] = terms[0] if terms else str(segment)

    if not body:
        raise HTTPException(status_code=400, detail="At least one search parameter required")
    return body


async def moltsets_person_search(params: dict, limit: int, offset: int = 0,
                                 exclude_domains: list = None) -> dict:
    """Search MoltSets for people.

    Billed one token per call rather than per row, so unlike every other leg
    here there is no over-fetch to economise on — but rows returned come out
    of a Fair Use record window, so the page asked for is still the page
    needed.
    """
    body = build_moltsets_filters(params)
    body["limit"] = max(min(int(limit or 10), MOLTSETS_MAX_PAGE), 1)
    body["offset"] = max(int(offset or 0), 0)
    if exclude_domains:
        # Their docs: excluded records consume no tokens and no Fair Use
        # records, so suppressing server-side is strictly cheaper than
        # filtering the rows after they arrive.
        body["exclude_company_domain"] = exclude_domains[:50]

    status, data = await moltsets_call("search_people", body)

    if status != 200 or not isinstance(data, dict):
        if status == 402:
            print("MoltSets is out of tokens — skipping this leg")
        elif status == 429:
            retry = ((data or {}).get("metadata") or {}).get("retry_after")
            print(f"MoltSets Fair Use window exhausted"
                  f"{f' — retry in {retry}s' if retry else ''}")
        elif status == 403:
            print("MoltSets refused the request: check the User-Agent header, "
                  "the plan, and that the account is active")
        elif status == 422:
            # A value outside an enum. Their message names it, and this leg
            # cannot express whatever it named, so step aside rather than
            # report an outage to the caller.
            message = str(((data or {}).get("error") or {}).get("message") or "").lower()
            for field in ("seniority", "industry", "employee_range",
                          "revenue_range", "department", "country", "state"):
                if field in message and field in body:
                    raise ProviderUnsupported(field, body[field])
        return {"profiles": [], "total": 0}

    rows, total = moltsets_search_rows(data)
    print(f"MoltSets returned {len(rows)} profile(s) at offset {body['offset']} "
          f"of ~{total}")
    return {"profiles": rows, "total": total}


def transform_moltsets_profile(row: dict, search_params: dict = None) -> dict:
    """Map one MoltSets search row onto our lead shape.

    Unlike the masked-search providers, a row here arrives with a work email
    already on it and already graded — so this transform carries it through
    rather than leaving the contact fields for a separate reveal to fill.
    """
    del search_params  # their _score ordered the page; we do not re-score it
    company = row.get("company") or {}

    # functional_area comes back as a list on a search row and as a plain
    # string on the reverse lookups, for the same underlying field.
    area = row.get("functional_area")
    if isinstance(area, list):
        area = next((a for a in area if a), None)

    location = ", ".join(str(part) for part in
                         (row.get("city"), row.get("state"), row.get("country"))
                         if part) or None

    email = row.get("business_email")
    grade = row.get("business_email_risk_score")

    return {
        "contact_name": row.get("full_name"),
        "first_name": row.get("first_name"),
        "last_name": row.get("last_name"),
        "job_title": row.get("title") or row.get("headline"),
        "seniority": row.get("seniority"),
        "department": area,
        "company_name": company.get("name"),
        "company_domain": domain_host(company.get("domain") or "") or None,
        "industry": row.get("current_industry") or company.get("industry"),
        "location": location,
        "linkedin_url": row.get("linkedin_url"),
        "contact_linkedin_url": row.get("linkedin_url"),
        "headline": row.get("headline"),
        "business_email": email,
        "email": email,
        "email_available": bool(email) or None,
        "email_status": grade,
        "phone": None,
        "phone_type": None,
        # Their phone data is a separate, much scarcer allowance — see
        # moltsets_reveal — so a search row never claims to know.
        "phone_available": None,
        "score": row.get("_score"),
        "provider": "moltsets",
    }


async def moltsets_reveal(linkedin_url: str = None, name: str = None,
                          domain: str = None) -> dict:
    """Reveal a graded work email, from a LinkedIn URL or a name plus a domain.

    Two tools, because they take different inputs and the richer one needs a
    URL. Phones are deliberately not asked for: `linkedin_to_mobile_phone`
    spends a *phone token*, an allowance of 10 to 250 a month depending on
    plan, where an email costs one ordinary token. Spending the month's phones
    on routine reveals would empty it in a day, and the other legs in this
    chain already return phone numbers.
    """
    if linkedin_url:
        status, data = await moltsets_call("reverse_linkedin_lookup",
                                           {"linkedin_url": linkedin_url})
        results = moltsets_results(data) if status == 200 else None
        if isinstance(results, dict):
            company = results.get("company") or {}
            return {
                "name": results.get("full_name"),
                "email": results.get("business_email"),
                "email_status": results.get("business_email_risk_score"),
                "job_title": results.get("title"),
                "company_name": company.get("name"),
                "company_domain": domain_host(company.get("website_url") or "") or None,
                "linkedin_url": results.get("linkedin_url") or linkedin_url,
            }
        return {}

    if name and domain:
        status, data = await moltsets_call(
            "search_business_email_by_name",
            {"name": name, "company": domain_host(domain) or domain})
        results = moltsets_results(data) if status == 200 else None
        if isinstance(results, dict) and results.get("email"):
            return {
                "name": name,
                "email": results.get("email"),
                "email_status": results.get("risk_score"),
                "linkedin_url": results.get("linkedin_url"),
            }
    return {}


# =============================================================================
# Enrich.so  (https://dev.enrich.so/api/v3)
# =============================================================================
#
# The widest filter surface in the chain by a long way — 138 fields across
# person, company and insight dimensions. Three of them are things *no other
# leg here can express at all*, and which this file currently refuses outright:
#
#   continent / countryRegion   every other leg refuses a region (see _REGIONS),
#                               so "founders in Europe" has never reached a
#                               provider that could answer it. This one has
#                               Europe, Asia, APAC, EMEA, LATAM and NORAM as
#                               first-class values.
#   revenueMin / revenueMax     a real numeric range, where every other leg has
#                               either nothing or a fixed band, so
#                               refuse_unexpressible has been dropping revenue
#                               out of every search that carried one.
#   employeeCountMin / Max      numeric, so any headcount band maps exactly. No
#                               11-50 spanning two of their bands, which is the
#                               thing MoltSets has to refuse.
#
# It also takes jobTitle as a 25-value multi-select, so one call can cover a
# whole ICP's title list rather than the fan-out's one-search-per-title.
#
# Billing, which governs everything below:
#   search    50 free searches a month; the first 75 results of a free search
#             are free at any page size, then 1 credit per result. The same page
#             is not charged twice within 24 hours. Every response reports
#             meta.creditsUsed, meta.isFreeQuery and meta.freeQueriesRemaining.
#   count     free — no credits and no free-search quota.
#   reveal    10 credits for an email, **525 for a phone**, 10 for a personal
#             email. See enrichso_reveal: that one number governs this leg.
#   validate  1 credit, and nothing at all when the verdict is `risky`.
#
# Search returns preview fields only — no email, no phone — so this sits in the
# masked tier with Bytemine and Crustdata rather than with MoltSets and
# ContactOut, whose rows arrive with an address already on them.

ENRICHSO_BASE = "https://dev.enrich.so/api/v3"

# Their hard ceiling on pageSize.
ENRICHSO_MAX_PAGE = 100

# How far this leg will page looking for someone new. Their own offset cap is
# (page - 1) x pageSize < 500,000, deeper than anything else here, so this
# bound is ours rather than theirs: each page past the first is a round trip,
# and past the free allowance it is a credit per row.
ENRICHSO_MAX_PAGES = 3

# How long a reveal may be polled. Their guidance is every two seconds; the
# ceiling has to fit inside the gateway budget with room for the legs that ran
# before it, the same reasoning as WIZA_REVEAL_BUDGET_SECONDS.
ENRICHSO_REVEAL_BUDGET_SECONDS = 30.0
ENRICHSO_REVEAL_POLL_SECONDS = 2.0

# Their seniority vocabulary, complete. Six values, all six printed in their
# filter-options index rather than linked away, so none of this is guessed.
#
# There is no owner, founder or partner tier; "C-Team" is where those go. That
# is not an invention either — build_getleads_filters already maps owner onto
# the same spelling, because GetLeads uses this same vocabulary.
_ES_JOB_LEVEL = {
    "owner": "C-Team",
    "partner": "C-Team",
    "c_suite": "C-Team",
    "vp": "VP",
    "director": "Director",
    "manager": "Manager",
    "senior": "Staff",
    "junior": "Staff",
}

# Their 22 job functions, verbatim. This is what lets `departments` be
# expressed at all — nearly every other leg refuses it.
_ES_JOB_FUNCTION = {
    "advertising": "Advertising & Marketing",
    "marketing": "Advertising & Marketing",
    "creative": "Art, Culture and Creative Professionals",
    "design": "Art, Culture and Creative Professionals",
    "construction": "Construction",
    "customer service": "Customer/Client Service",
    "customer success": "Customer/Client Service",
    "support": "Customer/Client Service",
    "education": "Education",
    "engineering": "Engineering",
    "finance": "Finance & Accounting",
    "accounting": "Finance & Accounting",
    "management": "General Business & Management",
    "general management": "General Business & Management",
    "healthcare": "Healthcare & Human Services",
    "health": "Healthcare & Human Services",
    "human resources": "Human Resources",
    "hr": "Human Resources",
    "people": "Human Resources",
    "information technology": "Information Technology",
    "it": "Information Technology",
    "legal": "Legal",
    "manufacturing": "Manufacturing & Production",
    "production": "Manufacturing & Production",
    "operations": "Operations",
    "public administration": "Public Administration & Safety",
    "purchasing": "Purchasing",
    "procurement": "Purchasing",
    "research": "Research & Development",
    "r&d": "Research & Development",
    "sales": "Sales & Business Development",
    "business development": "Sales & Business Development",
    "science": "Science",
    "supply chain": "Supply Chain & Logistics",
    "logistics": "Supply Chain & Logistics",
    "writing": "Writing/Editing",
}

# Our industry vocabulary mapped onto their 454 LinkedIn industry values.
#
# Every target below was checked against the real list, which matters more here
# than anywhere else in this file: their docs say in as many words that "an
# unknown value is not an error — it just matches nothing". That is the silent
# zero this file keeps being bitten by.
#
# It is why "Computer Software" does not appear. It is not one of their values;
# the current LinkedIn taxonomy calls it "Software Development" — the identical
# trap that made MoltSets return zero rows for days while ContactOut answered
# the same ICP with 131 people.
#
# Several of ours map to more than one of theirs. linkedinIndustry is a
# multi-select of up to 20 whose values are OR-ed, so that is a wider net
# rather than a conflict, and it is the honest reading: our "marketing and
# advertising" really is both of their marketing buckets.
_ES_INDUSTRY = {
    "computer software": ["Software Development"],
    "information technology and services": ["IT Services and IT Consulting"],
    "internet": ["Information and Internet"],
    "computer games": ["Computer Games"],
    "computer & network security": ["Computer and Network Security"],
    "financial services": ["Financial Services"],
    "banking": ["Banking"],
    "insurance": ["Insurance"],
    "accounting": ["Accounting"],
    "hospital & health care": ["Hospitals and Health Care"],
    "health care": ["Hospitals and Health Care"],
    "pharmaceuticals": ["Pharmaceutical Manufacturing"],
    "biotechnology": ["Biotechnology"],
    "marketing and advertising": ["Advertising Services", "Marketing Services"],
    "real estate": ["Real Estate"],
    "education": ["Education"],
    "education management": ["Education Management"],
    "e-learning": ["E-learning"],
    "staffing and recruiting": ["Staffing and Recruiting"],
    "management consulting": ["Business Consulting and Services"],
    "legal services": ["Legal Services"],
    "construction": ["Construction"],
    "automotive": ["Automotive"],
    "food & beverages": ["Food and Beverages"],
    "media production": ["Media Production"],
    "telecommunications": ["Telecommunications"],
    "logistics and supply chain": ["Logistics", "Supply Chain and Storage"],
    "manufacturing": ["Manufacturing"],
    "retail": ["Retail"],
    "oil & energy": ["Oil and Gas"],
    "utilities": ["Utilities"],
    "government administration": ["Government Administration"],
    "non-profit organization management": ["Non-profit Organization Management"],
    "nonprofit organization management": ["Non-profit Organization Management"],
    "hospitality": ["Hospitality"],
}

# The regions this file has always had to refuse, and what they are called
# here. Their continent list is Africa, Antarctica, Asia, Europe, North
# America, Oceania and South America; their countryRegion list is APAC, EMEA,
# LATAM and NORAM. Both are verbatim from the filter-options index.
#
# A region in _REGIONS that is not below stays refused. "benelux", "dach" and
# "the nordics" are groupings neither field has, and a near miss would silently
# match nothing rather than fail.
_ES_CONTINENT = {
    "africa": "Africa", "antarctica": "Antarctica", "asia": "Asia",
    "europe": "Europe", "north america": "North America",
    "oceania": "Oceania", "australasia": "Oceania",
    "south america": "South America",
}
_ES_COUNTRY_REGION = {
    "apac": "APAC", "asia pacific": "APAC", "asia-pacific": "APAC",
    "emea": "EMEA", "middle east and africa": "EMEA",
    "latam": "LATAM", "latin america": "LATAM",
    "noram": "NORAM",
}

# Their email-validation verdicts, mapped onto our shared shape. `risky` is a
# real answer and a free one — their docs say an address is not charged for
# when the verdict is risky — and it is not sendable, so it stays distinct from
# "nobody could tell", exactly as Fiber's "risky" and ContactOut's
# "accept_all" do.
_ES_VERDICT = {
    "valid": ("deliverable", True),
    "invalid": ("undeliverable", False),
    "risky": ("risky", False),
}


async def enrichso_call(method: str, path: str, *, body: dict = None,
                        params: dict = None, timeout: float = 60.0) -> tuple:
    """Call Enrich.so. Returns (status_code, parsed body or None).

    The key travels in `x-api-key`. They also accept it as a Bearer token; the
    header is used because this file logs every request body it sends, and a
    credential has no business being anywhere near that.

    Returns rather than raises on 402 and 429 — out of credits and rate limited
    are states of the account, not failures of this request, and a leg that
    raises on them takes the whole search down with it.
    """
    if provider_out_of_credits("enrichso"):
        return 402, None

    headers = {
        "x-api-key": settings.enrichso_api_key or "",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    printable = json.dumps(body)[:400] if body is not None else json.dumps(params or {})
    print(f"Enrich.so {method} {path}: {printable}")
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.request(method, f"{ENRICHSO_BASE}{path}",
                                        headers=headers, json=body, params=params)
    except httpx.HTTPError as exc:
        print(f"Enrich.so {path} unreachable: {exc}")
        return 0, None

    provider_note_exhausted("enrichso", resp.status_code == 402, "Enrich.so")
    if resp.status_code != 200:
        print(f"Enrich.so {path} status: {resp.status_code} {resp.text[:300]}")
    try:
        return resp.status_code, resp.json()
    except ValueError:
        return resp.status_code, None


def build_enrichso_filters(p: dict) -> dict:
    """Translate internal search params into a /lead-finder/search filter set.

    Refuses far less than any other builder here, because this index genuinely
    expresses more. What it does refuse, it refuses because an unknown value is
    not rejected by their API — it silently matches nothing, which is worse
    than stepping aside.
    """
    f: dict = {}

    # Their technographic filters are enumerated vocabularies (6 CRM values, 49
    # martech categories, and so on). Our `technologies` is free text, and an
    # unmatched value here matches nothing rather than erroring — so a guess
    # would read as "no such companies". aboutUs would accept the word as a
    # keyword, but "mentions Salesforce in its About" is a different question
    # from "uses Salesforce", and answering a different question is the one
    # thing this chain must not do.
    refuse_unexpressible(p, "technologies", "intent_topics")

    if p.get("job_title"):
        # A 25-value multi-select, and our job_title may already be a list
        # flattened to a comma string by SearchRequest.coerce_str.
        titles = [t.strip() for t in str(p["job_title"]).split(",") if t.strip()]
        if titles:
            f["jobTitle"] = titles[:25]
        f["jobIsCurrent"] = True

    # See title_supersedes_seniority: a title that already states a level and a
    # seniority filter are one criterion sent as two, which is what emptied
    # Bytemine and Crustdata for "Founder" + Owner.
    if p.get("seniority") and not title_supersedes_seniority(
            p.get("job_title"), p["seniority"]):
        level = _ES_JOB_LEVEL.get(_canonical_seniority(p["seniority"]))
        if not level:
            raise ProviderUnsupported("seniority", p["seniority"])
        f["jobLevel"] = [level]

    if p.get("industry"):
        mapped = _ES_INDUSTRY.get(str(p["industry"]).strip().lower())
        if not mapped:
            raise ProviderUnsupported("industry", p["industry"])
        f["linkedinIndustry"] = mapped[:20]

    if p.get("departments"):
        wanted = []
        for dept in p["departments"]:
            got = _ES_JOB_FUNCTION.get(str(dept or "").strip().lower())
            if got and got not in wanted:
                wanted.append(got)
        if not wanted:
            raise ProviderUnsupported("departments", p["departments"])
        f["jobFunction"] = wanted[:26]

    # Numeric bounds, so a band maps exactly rather than to the nearest of
    # theirs. This is the only leg here that can say 11-50 and mean it.
    if p.get("company_size"):
        lo, hi = _size_bounds(str(p["company_size"]))
        if lo is None and hi is None:
            raise ProviderUnsupported("company_size", p["company_size"])
        if lo is not None:
            f["employeeCountMin"] = lo
        if hi is not None:
            f["employeeCountMax"] = hi

    # Likewise revenue, which every other leg in this chain refuses outright.
    if p.get("revenue_min") is not None:
        f["revenueMin"] = int(p["revenue_min"])
    if p.get("revenue_max") is not None:
        f["revenueMax"] = int(p["revenue_max"])

    company = p.get("company")
    domain = p.get("company_domain")
    if company and not domain and looks_like_domain(company):
        domain, company = company, None
    if domain:
        f["domain"] = [domain_host(domain) or domain]
    elif company:
        f["companyName"] = [company]
        f["companyNameMode"] = "contains"

    location = p.get("location") or p.get("company_location")
    if location:
        kind, value = classify_location(str(location))
        token = str(location).strip().lower()
        if kind == "region":
            # The branch no other leg has. A region reaching a provider that
            # can express it is the whole reason this leg sits high.
            if token in _ES_CONTINENT:
                f["continent"] = [_ES_CONTINENT[token]]
            elif token in _ES_COUNTRY_REGION:
                f["countryRegion"] = [_ES_COUNTRY_REGION[token]]
            else:
                raise ProviderUnsupported("location", location)
        elif kind == "country":
            name = _GL_COUNTRY_NAME.get(value)
            if not name:
                raise ProviderUnsupported("location", location)
            f["countryName"] = [name]
        elif kind == "state":
            f["stateName"] = [_US_STATE_CODE_TO_NAME.get(value, value)]
            f["countryName"] = ["United States"]
        elif kind == "city":
            f["city"] = str(location)
        else:
            raise ProviderUnsupported("location", location)

    # personHeadline and aboutUs are contains matches that accept any keyword —
    # their docs single those out as the exception to exact matching. A segment
    # phrase has a real home here instead of being refused.
    segment = p.get("keywords") or p.get("semantic_keywords")
    if segment:
        terms = [t.strip() for t in str(segment).split(",") if t.strip()]
        if terms:
            f["personHeadline"] = terms[:10]

    if not f:
        raise HTTPException(status_code=400, detail="At least one search parameter required")
    return f


def enrichso_rows(payload) -> tuple:
    """Return (rows, total) from a lead-finder search envelope."""
    if not isinstance(payload, dict) or not payload.get("success"):
        return [], 0
    data = payload.get("data") or {}
    rows = data.get("results")
    rows = [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []
    pagination = data.get("pagination") or {}
    return rows, int(pagination.get("totalResults") or len(rows))


async def enrichso_person_search(params: dict, limit: int, page: int = 1,
                                 exclude_titles: list = None) -> dict:
    """Search Enrich.so's lead finder. Preview fields only — reveal is separate."""
    body = {
        "filters": build_enrichso_filters(params),
        "page": max(int(page or 1), 1),
        "pageSize": max(min(int(limit or 10), ENRICHSO_MAX_PAGE), 1),
    }
    if exclude_titles:
        # Only personHeadline, companyHeadline, aboutUs, domain and jobTitle are
        # supported here, so this is the one exclusion their API will take.
        body["excludeFilters"] = {"jobTitle": exclude_titles[:25]}

    status, data = await enrichso_call("POST", "/lead-finder/search", body=body)
    if status != 200:
        if status == 402:
            print("Enrich.so is out of credits — skipping this leg")
        return {"profiles": [], "total": 0, "has_more": False}

    rows, total = enrichso_rows(data)
    meta = (data or {}).get("meta") or {}
    withheld = meta.get("resultsWithheld") or 0
    print(f"Enrich.so returned {len(rows)} lead(s) on page {body['page']} of "
          f"~{total} (credits {meta.get('creditsUsed', 0)}, free query "
          f"{meta.get('isFreeQuery')}, {meta.get('freeQueriesRemaining')} free "
          f"searches left)")
    if withheld:
        # Part of the page was free and the rest could not be paid for. Saying
        # so is the difference between a short page and a wrong one.
        print(f"Enrich.so withheld {withheld} result(s) it could not charge for")
    return {"profiles": rows, "total": total,
            "has_more": bool(((data or {}).get("data") or {})
                             .get("pagination", {}).get("hasMore"))}


def transform_enrichso_lead(row: dict, search_params: dict = None) -> dict:
    """Map one Enrich.so preview row onto our lead shape.

    Search returns no contact details — those are a separate, separately billed
    reveal — so email and phone are None here, as for Bytemine and Crustdata.
    """
    del search_params  # their ranking orders the page; we do not re-score it

    first, last = row.get("firstName"), row.get("lastName")
    name = " ".join(x for x in (first, last) if x) or None
    location = ", ".join(str(x) for x in (row.get("city"), row.get("stateName"),
                                          row.get("countryName")) if x) or None
    headcount = row.get("employeeCount")

    return {
        "contact_name": name,
        "first_name": first,
        "last_name": last,
        "job_title": row.get("jobTitle") or row.get("linkedinHeadline"),
        "seniority": row.get("jobLevel"),
        "department": row.get("jobFunction"),
        "company_name": row.get("companyName"),
        "company_domain": domain_host(row.get("domain") or "") or None,
        # They return SIC and NAICS descriptions rather than the LinkedIn
        # industry that was searched on, so the row names its sector in a third
        # vocabulary again. industry_bucket spans all of them.
        "industry": (row.get("industrySicDescription")
                     or row.get("industryNaicsDescription")),
        "location": location,
        "country": row.get("countryName"),
        "state": row.get("stateName"),
        "city": row.get("city"),
        "company_headcount": headcount,
        "company_size": _size_bucket(headcount) if headcount else None,
        "linkedin_url": row.get("linkedinUrl"),
        "contact_linkedin_url": row.get("linkedinUrl"),
        "headline": row.get("linkedinHeadline"),
        "business_email": None,
        "email": None,
        "email_available": None,
        "phone": None,
        "phone_type": None,
        "phone_available": None,
        "score": None,
        # Their own stable identifier, and what /lead-finder/reveal takes.
        "enrichso_id": row.get("id"),
        "provider": "enrichso",
    }


async def enrichso_reveal_ids(lead_ids: list, want_phone: bool = False) -> dict:
    """Reveal contact details for Enrich.so leads. Returns {id: contact}.

    `fields` is always sent explicitly, and this is the single most expensive
    detail in this provider: it **defaults to ["email", "phone"]** when omitted,
    and a phone costs 525 credits against an email's 10. Letting the default
    stand would bill 535 credits a lead instead of 10 — 52 times over — and
    would turn a 100,000-credit balance into about 190 reveals rather than
    10,000. Phones are therefore opt-in here and off by default; the other legs
    in this chain already return phone numbers.
    """
    ids = [i for i in (lead_ids or []) if i]
    if not ids:
        return {}

    fields = ["email", "phone"] if want_phone else ["email"]
    status, data = await enrichso_call(
        "POST", "/lead-finder/reveal",
        body={"leads": [{"id": i} for i in ids[:25]], "fields": fields})
    job_id = ((data or {}).get("data") or {}).get("jobId") if status == 200 else None
    if not job_id:
        return {}

    reserved = ((data or {}).get("data") or {}).get("creditsReserved")
    print(f"Enrich.so reveal {job_id}: {len(ids[:25])} lead(s), fields={fields}, "
          f"{reserved} credit(s) reserved")

    deadline = time.monotonic() + ENRICHSO_REVEAL_BUDGET_SECONDS
    while time.monotonic() < deadline:
        await asyncio.sleep(ENRICHSO_REVEAL_POLL_SECONDS)
        status, poll = await enrichso_call(
            "GET", f"/lead-finder/reveal-jobs/{job_id}", timeout=30.0)
        state = ((poll or {}).get("data") or {}).get("status")
        if status != 200 or state == "failed":
            print(f"Enrich.so reveal {job_id} failed: "
                  f"{((poll or {}).get('data') or {}).get('error')}")
            return {}
        if state != "completed":
            continue
        results = (((poll or {}).get("data") or {}).get("results") or {})
        revealed = results.get("revealed") or []
        print(f"Enrich.so reveal {job_id} complete: {len(revealed)} revealed, "
              f"{results.get('creditsUsed')} credit(s) used")
        return {r.get("id"): r for r in revealed if isinstance(r, dict) and r.get("id")}

    # Polling is free, so giving up costs only the reveal already reserved.
    print(f"Enrich.so reveal {job_id} did not finish within "
          f"{int(ENRICHSO_REVEAL_BUDGET_SECONDS)}s — leaving it to finish")
    return {}


async def enrichso_find_email(first: str, last: str, domain: str) -> dict:
    """Find a work email from a name and a company domain.

    10 credits, and nothing when no email is found — their docs are explicit
    that `found: false` is not charged for, which makes this a free miss and
    worth reaching for.
    """
    if not (first and last and domain):
        return {}
    status, data = await enrichso_call("POST", "/email-finder", body={
        "firstName": first, "lastName": last,
        "domain": domain_host(domain) or domain})
    found = (data or {}).get("data") or {}
    if status != 200 or not found.get("found") or not found.get("email"):
        return {}
    return {
        "email": found.get("email"),
        "email_status": found.get("confidence"),
        "catch_all": found.get("isCatchAll"),
    }


async def enrichso_verify_email(email: str) -> dict:
    """Verify one address through Enrich.so, in our shared verdict shape."""
    status, data = await enrichso_call("POST", "/email-validation",
                                       body={"email": email})
    result = ((data or {}).get("data") or {}).get("result") if status == 200 else None
    if not result:
        reason = ("enrichso out of credits" if status == 402
                  else "enrichso rate limited" if status == 429
                  else "enrichso returned no verdict")
        return {"status": "unknown", "sendable": None,
                "checked_by": "enrichso", "reason": reason}

    payload = (data or {}).get("data") or {}
    mapped, sendable = _ES_VERDICT.get(str(result).lower(), ("unknown", None))
    return {
        "status": mapped,
        "sendable": sendable,
        "checked_by": "enrichso",
        "raw_status": result,
        "catch_all": payload.get("isCatchAll"),
        "role_based": None,
        "disposable": None,
        "free_provider": None,
        "vendor": payload.get("provider"),
        "score": payload.get("confidence"),
    }


# =============================================================================
# ColdIQ  (https://api.coldiq.com)
# =============================================================================
#
# ColdIQ is a meta-provider: one API in front of Apollo, Prospeo, Wiza and
# others, with its own managed waterfall behind `provider: "auto"`. That means
# it can return the same person our own Wiza leg returns — the merge dedupes on
# LinkedIn URL, email, then name+company, so an overlap costs a duplicate call
# rather than a duplicate lead.
#
# Its people search is deliberately narrow: it finds decision-makers *at
# companies*, keyed on domain or LinkedIn company URL, plus title, seniority and
# location. There is no industry filter and no headcount filter on the input, so
# an ICP stated in those terms cannot be applied exactly — see
# build_coldiq_filters, which sends them as ranking hints and flags the rows.
#
# It has a second job here that the other three providers do not: /v1/email/verify
# is the deliverability check every revealed email goes through, whichever
# provider sourced it (see coldiq_verify_email and verify_revealed_lead).

COLDIQ_BASE = "https://api.coldiq.com"

# How far past the requested page to fetch, to leave room for already-seen rows
# to be filtered out. ColdIQ has no exclusion field, so the filtering happens
# here; it also bills per record returned, so this cannot be generous. Three
# pages' worth is the compromise — enough to clear a page of repeats, far short
# of the "one row per person ever seen" that made a 6-lead search ask for 56.
COLDIQ_OVERFETCH = 3

# ColdIQ's documented seniority vocabulary, from the FindPeopleInput examples
# ("c_suite", "vp"). Ours is mapped onto it; anything unmapped is left out
# rather than guessed, and the title filter still narrows the search.
_CIQ_SENIORITY = {
    "c_suite": "c_suite", "cxo": "c_suite", "c-level": "c_suite",
    "c-suite": "c_suite", "executive": "c_suite",
    "vp": "vp", "vice president": "vp",
    "director": "director",
    "manager": "manager",
    "senior": "senior",
    "entry": "entry", "junior": "entry",
    "owner": "owner", "founder": "owner",
    "partner": "partner",
}


def build_coldiq_filters(p: dict) -> dict:
    """Translate internal search params into a ColdIQ FindPeopleInput.

    Raises ProviderUnsupported for the filters its input has no field for.
    `industry` and `company_size` are the significant ones: an ICP that names a
    segment or a headcount band cannot be expressed here, and returning
    whoever matched the remaining filters would be answering a different
    question.
    """
    body: dict = {}
    refuse_unexpressible(p, "technologies", "intent_topics",
                         "revenue_min", "revenue_max", "departments")

    if p.get("job_title"):
        body["job_titles"] = [p["job_title"]]
    if p.get("keywords"):
        body["keywords"] = [p["keywords"]]

    if p.get("seniority") and not title_supersedes_seniority(
            p.get("job_title"), p["seniority"]):
        mapped = _CIQ_SENIORITY.get(str(p["seniority"]).strip().lower())
        if mapped:
            body["seniorities"] = [mapped]

    # Domain is the filter ColdIQ is built around — it finds people *at* a
    # company. A bare company name is not accepted, so it is not sent.
    domain = p.get("company_domain")
    company = p.get("company")
    if company and not domain and looks_like_domain(company):
        domain, company = company, None
    if domain:
        body["company_domains"] = [domain_host(domain)]
    elif company:
        raise ProviderUnsupported("company", company)

    # `locations` takes ISO-2 codes or country names, for the *person*.
    location = p.get("location") or p.get("company_location")
    if location:
        kind, value = classify_location(str(location))
        if kind == "country":
            body["locations"] = [value]
        elif kind in ("state", "city"):
            # A sub-national place would be read as a country name and silently
            # match nothing; the whole point of the filter is to narrow.
            raise ProviderUnsupported("location", location)
        else:
            raise ProviderUnsupported("location", location)

    # Neither has a field on FindPeopleInput, but refusing outright made ColdIQ
    # inert: nearly every real search names an industry or a headcount band, so
    # it sat out every one and contributed nothing at all.
    #
    # They go in as keywords instead, which is a ranking hint to ColdIQ's own
    # provider waterfall rather than a hard filter. That is a real weakening —
    # a ColdIQ result is title/seniority/location-exact but only
    # segment-*probable* — so its rows are flagged (see transform_coldiq_profile)
    # and the caller can tell them apart from a row that matched a stated
    # industry outright.
    hints: list = []
    if p.get("industry"):
        hints.append(str(p["industry"]))
    if p.get("company_size"):
        hints.append(f"{p['company_size']} employees")
    if hints:
        body["keywords"] = list(dict.fromkeys((body.get("keywords") or []) + hints))
        body["_unverified_dimensions"] = [
            d for d in ("industry", "company_size") if p.get(d)
        ]

    # Titles, seniorities, locations and domains are the filters ColdIQ applies
    # exactly. With none of them there is nothing holding the search to the ICP
    # at all — keywords alone would return whoever the waterfall liked.
    anchored = any(body.get(k) for k in
                   ("job_titles", "seniorities", "locations", "company_domains"))
    if not anchored:
        raise ProviderUnsupported("industry" if p.get("industry") else "company_size",
                                  p.get("industry") or p.get("company_size"))

    if not body:
        raise HTTPException(status_code=400, detail="At least one search parameter required")
    return body


# Corporate suffixes that mark the tail of a headline as a company rather than
# more of the job title. "Owner, WitWerx, Inc." is a company; "Engineer, Senior"
# is not, and guessing on a bare comma would invent employers.
_COMPANY_SUFFIX = re.compile(
    r"\b(inc|llc|ltd|limited|corp|corporation|co|gmbh|ag|bv|nv|sa|srl|spa|plc|"
    r"pty|llp|lp|group|holdings|labs|studio|studios|agency|partners)\b\.?$",
    re.IGNORECASE,
)


def name_from_linkedin_url(url: str) -> Optional[str]:
    """Recover a display name from a LinkedIn profile slug.

    "/in/seb-hall" is "Seb Hall"; "/in/mark-lucovsky-5280034" is Mark Lucovsky
    with LinkedIn's disambiguating id on the end, which is dropped. A slug that
    is one unbroken token ("juliendanjou") cannot be split into a name and is
    left alone rather than mangled.
    """
    if not url:
        return None
    match = re.search(r"/(?:in|pub)/([^/?#]+)", str(url))
    if not match:
        return None
    parts = [p for p in match.group(1).split("-") if p]
    # Trailing hash-like fragments are LinkedIn's, not the person's.
    while parts and any(ch.isdigit() for ch in parts[-1]):
        parts.pop()
    if len(parts) < 2:
        return None
    return " ".join(p.capitalize() for p in parts)


def read_headline_record(profile: dict) -> tuple:
    """Pull a name, job title and company out of a search-result headline.

    ColdIQ's `provider: "auto"` waterfall can answer a people search from a live
    LinkedIn profile search, which returns snippets rather than person records:

        {"title": "Seb Hall - Founder @ Cloud Employee | Helping US & UK ...",
         "linkedin_url": "https://www.linkedin.com/in/seb-hall"}

    Two fields, and the name is glued to the front of `title`. Read literally
    that produced a lead with no name, no company, and the whole headline as the
    job title — which the frontend then dropped for having neither name nor
    company, so a search the logs reported as "coldiq returned 6 leads" showed
    the user nothing.

    Returns (name, job_title, company), any of which may be None. Nothing is
    guessed: the company is only taken from an explicit "@"/"at" marker or a
    tail that names a corporate form.
    """
    p = profile or {}
    raw = str(p.get("title") or p.get("headline") or "").strip()
    linked_name = name_from_linkedin_url(p.get("linkedin_url") or p.get("linkedinUrl"))

    if not raw:
        return linked_name, None, None

    # "<Name> - <headline>". Only the first separator splits: a headline can
    # contain more of them ("Founder - building X - hiring").
    name, sep, headline = raw.partition(" - ")
    if not sep:
        # No separator: the whole string is a headline, or it is just a title.
        name, headline = None, raw
    name = (name or "").strip() or None

    # A "name" of four or more words is a headline that happened to contain a
    # dash, not somebody's name.
    if name and len(name.split()) > 3:
        name, headline = None, raw

    # Everything after a pipe is positioning copy, not a role.
    headline = headline.split("|")[0].strip()

    company = None
    for marker in (" @ ", " at "):
        if marker in headline:
            headline, _, company = headline.partition(marker)
            headline, company = headline.strip(), company.strip()
            break
    else:
        # "Owner, WitWerx, Inc." — only when the tail names a corporate form.
        head, comma, tail = headline.partition(", ")
        if comma and _COMPANY_SUFFIX.search(tail.strip()):
            headline, company = head.strip(), tail.strip()
        elif comma:
            # A comma with nothing company-shaped after it still ends the title.
            headline = head.strip()

    return (name or linked_name), (headline or None), (company or None)


def transform_coldiq_profile(profile: dict, search_params: dict = None) -> dict:
    """Map one ColdIQ record onto our lead shape.

    Read tolerantly on purpose. ColdIQ's OpenAPI declares the search response as
    `data: nullable` with the description "Normalized, provider-agnostic
    result" — the per-person field names are not in the spec, and the API is
    unreachable from CI, so the exact keys cannot be confirmed here. Every
    spelling ColdIQ uses for the same idea elsewhere in its own schemas
    (first_name/last_name, full_name, linkedin_url, company_name, domain) is
    accepted, and `coldiq_person_search` logs the keys of the first record it
    ever sees so the real shape is one production search away.

    That log is what turned up the case this now handles: the waterfall can
    answer from a live LinkedIn profile search, whose records are only
    {title, linkedin_url} with the name glued to the front of the title. Those
    fields are read first where they exist, and read_headline_record fills the
    gaps only where they do not — a proper person record is unaffected.
    """
    p = profile or {}
    first = p.get("first_name") or p.get("firstName") or ""
    last = p.get("last_name") or p.get("lastName") or ""
    name = (p.get("full_name") or p.get("fullName") or p.get("name")
            or f"{first} {last}".strip())
    company = (p.get("company_name") or p.get("companyName") or p.get("company")
               or p.get("organization") or "")
    if isinstance(company, dict):
        company = company.get("name") or company.get("company_name") or ""
    job_title = (p.get("job_title") or p.get("jobTitle") or p.get("position")
                 or "")
    phone, phone_type = pick_phone(p)

    # Only for the thin shape: every structured field above wins outright.
    if not (name and company and job_title):
        headline_name, headline_title, headline_company = read_headline_record(p)
        name = name or headline_name or ""
        job_title = job_title or headline_title or ""
        company = company or headline_company or ""
    # `title` is the raw headline on a thin record and a real job title on a
    # full one, so it is only trusted after the headline reader has had a look.
    job_title = job_title or p.get("title") or ""

    return {
        "contact_name": name or None,
        "first_name": first or None,
        "last_name": last or None,
        "job_title": job_title or None,
        "company_name": company or None,
        "company_domain": domain_host(
            p.get("company_domain") or p.get("domain") or p.get("website") or ""
        ) or None,
        "business_email": p.get("email") or p.get("work_email") or p.get("business_email") or None,
        "phone": phone,
        "phone_type": phone_type,
        "phone_available": bool(phone),
        "linkedin_url": p.get("linkedin_url") or p.get("linkedinUrl")
                        or p.get("profile_url") or p.get("linkedin") or None,
        "industry": p.get("industry") or p.get("company_industry") or None,
        "country": p.get("country") or p.get("location") or None,
        "provider": "coldiq",
        # Which stated ICP dimensions ColdIQ could only rank by, not filter on.
        # Empty for a search it matched exactly.
        "unverified_dimensions": profile.get("_unverified_dimensions") or [],
    }


async def coldiq_person_search(params: dict, limit: int) -> dict:
    """Call ColdIQ POST /v1/people/search and return raw records.

    `fields: "compact"` is the documented default and the shape our transform
    reads. `provider: "auto"` uses ColdIQ's own managed waterfall — pinning a
    single vendor would make this leg a second, worse copy of a provider we
    already call directly.
    """
    if coldiq_out_of_credits():
        raise HTTPException(
            status_code=402,
            detail="ColdIQ credits exhausted — top up the ColdIQ account to keep searching")

    search_input = {**build_coldiq_filters(params), "limit": max(min(limit, 100), 1)}
    # Internal marker, not an API field: which ICP dimensions went in as a
    # keyword hint rather than a hard filter. Popped before the request and
    # carried onto the returned rows so a caller can see they are
    # segment-probable rather than segment-exact.
    unverified = search_input.pop("_unverified_dimensions", [])

    body = {
        "input": search_input,
        "provider": "auto",
        "fields": "compact",
    }
    headers = {
        "Authorization": f"Bearer {settings.coldiq_api_key or ''}",
        "Content-Type": "application/json",
    }
    print(f"ColdIQ people search body: {json.dumps(body)[:400]}")

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            f"{COLDIQ_BASE}/v1/people/search", headers=headers, json=body,
        )
        print(f"ColdIQ search status: {resp.status_code} {resp.text[:300]}")
        coldiq_note_status(resp.status_code)
        if resp.status_code == 401:
            raise HTTPException(status_code=502, detail="ColdIQ rejected the API key")
        if resp.status_code == 402:
            raise HTTPException(
                status_code=402,
                detail="ColdIQ credits exhausted — top up the ColdIQ account to keep searching",
            )
        if resp.status_code not in (200, 201):
            raise HTTPException(
                status_code=resp.status_code if resp.status_code < 500 else 502,
                detail=f"ColdIQ search error: {resp.text[:300]}",
            )
        data = resp.json()

    # `data` for a single call, `results` for a bulk one. Accept a bare list too:
    # the spec types neither, so the shape is confirmed by what arrives.
    payload = data.get("data") if isinstance(data, dict) else data
    if payload is None and isinstance(data, dict):
        payload = data.get("results")
    if isinstance(payload, dict):
        payload = (payload.get("people") or payload.get("contacts")
                   or payload.get("results") or payload.get("data") or [])
    profiles = [x for x in (payload or []) if isinstance(x, dict)]
    if unverified:
        for record in profiles:
            record["_unverified_dimensions"] = unverified

    # Shape only, never values — this is how the documented-but-untyped record
    # gets confirmed from a real response instead of from a guess.
    if profiles:
        print(f"ColdIQ record keys: {sorted(profiles[0].keys())}")
    else:
        print("ColdIQ returned no usable records; "
              f"top-level keys were {sorted(data.keys()) if isinstance(data, dict) else type(data).__name__}")

    meta = data.get("_meta") if isinstance(data, dict) else None
    if meta:
        print(f"ColdIQ _meta: {json.dumps(meta)[:200]}")

    return {"profiles": profiles, "total": len(profiles), "next_cursor": None}


async def fetch_from_coldiq(params: dict) -> list:
    """People-search fetcher for /search — returns raw ColdIQ records.

    Records that cannot become a lead are dropped here rather than counted.
    A lead needs a name or a company: the frontend shows nothing for a row with
    neither, so counting them made the log say "coldiq returned 6 leads" for a
    search the user saw as empty. The count and the screen have to agree, or the
    logs point away from the bug instead of at it.
    """
    limit = max(min(params.get("limit", 10), 100), 1)
    data = await coldiq_person_search(params, limit)

    usable, dropped = [], 0
    for record in data["profiles"]:
        lead = transform_coldiq_profile(record, params)
        if lead.get("contact_name") or lead.get("company_name"):
            usable.append(record)
        else:
            dropped += 1
    if dropped:
        print(f"ColdIQ dropped {dropped} record(s) with no name or company")
    return usable


async def coldiq_reveal(request: "EnrichRequest") -> dict:
    """Reveal one ColdIQ lead: find the email, enrich the profile if that misses.

    /v1/email/find is tried first because it is "charged only on a found, valid
    email" — a miss costs nothing, where /v1/person/enrich is charged whether or
    not it turns up contact details. On a miss we fall back to the enrich call,
    which still returns title/company/location and sometimes an email the finder
    would not commit to.

    Returns our lead shape, or {} when neither call produced anything.
    """
    identity: dict = {}
    if request.linkedin_url:
        identity["linkedin_url"] = request.linkedin_url
    if request.full_name:
        parts = request.full_name.split(" ")
        identity["first_name"] = parts[0]
        if len(parts) > 1:
            identity["last_name"] = " ".join(parts[1:])
    if request.company_domain:
        identity["domain"] = domain_host(request.company_domain)
    elif request.company:
        identity["company_name"] = request.company

    # PersonIdentity needs a LinkedIn URL, or a name paired with a company.
    findable = bool(identity.get("linkedin_url") or (
        identity.get("first_name") and
        (identity.get("domain") or identity.get("company_name"))))

    record: dict = {}
    if findable:
        found = await coldiq_verb("/v1/email/find", identity)
        if isinstance(found, dict):
            record = found

    if not record.get("email") and (identity or request.email):
        enrich_identity = dict(identity)
        if request.email:
            enrich_identity["email"] = request.email
        enriched = await coldiq_verb("/v1/person/enrich", enrich_identity)
        if isinstance(enriched, dict):
            # The finder's email wins if it had one; otherwise take everything.
            record = {**enriched, **{k: v for k, v in record.items() if v}}

    if not record:
        return {}
    return transform_coldiq_profile(record)


# ColdIQ answers 402 for every call once the balance runs out, and it answers it
# slowly: three doomed round trips per enrich and one per search, 1-3 seconds
# each, on every request the product serves. The balance is a fact the 402
# itself reports, so there is no reason to keep asking.
#
# Latched rather than permanent: a top-up should bring the provider back without
# a deploy, so the latch simply expires and the next call finds out.
#
# It backs off, because "expires and finds out" costs a real user's request the
# 1-3 seconds of a doomed round trip, and an account that has been empty since
# yesterday will be empty in fifteen minutes too. Production has re-asked the
# same balance of 0.1102 four times an hour, all day. Each consecutive 402
# doubles the wait; any answer that is not a 402 resets it, so a top-up is
# noticed within the hour without a deploy and without the provider being
# probed on the user's time all day.
COLDIQ_EXHAUSTED_SECONDS = 900.0
COLDIQ_EXHAUSTED_MAX_SECONDS = 3600.0

# One latch per provider, because ColdIQ was never the only one out of credit.
# A production log has Fiber answering 402 to every search *and* every email
# validation, Findymail 402 to every lookup, and GetLeads returning
# `credits_exhausted: true` — none of them latched, so each user's search paid
# for three doomed round trips before reaching a provider with something to
# sell. The reasoning that justified the ColdIQ latch was never specific to
# ColdIQ; only the state was.
_exhausted_until: dict = {}
_exhausted_streak: dict = {}
# Wall clock, unlike _exhausted_until, which is monotonic and so cannot answer
# "since when". The operator's question is "how long has this been empty" and a
# monotonic deadline only answers "how much longer until we retry".
_exhausted_since: dict = {}


def provider_note_exhausted(provider: str, exhausted: bool, label: str = None) -> None:
    """Latch or clear a provider's out-of-credit state.

    `exhausted` rather than a status code, because they do not all say it the
    same way: ColdIQ, Fiber and Findymail answer 402, while GetLeads answers a
    cheerful 200 carrying `credits_exhausted: true`.

    Each consecutive exhausted answer doubles the wait; any other answer resets
    it, so a top-up is noticed within the hour, without a deploy, and without
    the provider being probed on a user's time all day.
    """
    if not exhausted:
        _exhausted_streak[provider] = 0
        _exhausted_since.pop(provider, None)
        return

    streak = _exhausted_streak.get(provider, 0) + 1
    _exhausted_since.setdefault(provider, time.time())
    _exhausted_streak[provider] = streak
    wait = min(COLDIQ_EXHAUSTED_SECONDS * (2 ** (streak - 1)),
               COLDIQ_EXHAUSTED_MAX_SECONDS)
    _exhausted_until[provider] = time.monotonic() + wait
    print(f"{label or provider} is out of credits — skipping it for "
          f"{int(wait // 60)} minutes"
          + (f" (empty for {streak} checks running)" if streak > 1 else ""))


def provider_out_of_credits(provider: str) -> bool:
    """True while a recent exhausted answer says there is nothing to spend."""
    return time.monotonic() < _exhausted_until.get(provider, 0.0)


def coldiq_note_status(status: int) -> None:
    """Record a 402 so the next few calls can skip the round trip."""
    provider_note_exhausted("coldiq", status == 402, "ColdIQ")


def coldiq_out_of_credits() -> bool:
    """True while a recent 402 says there is nothing to spend."""
    return provider_out_of_credits("coldiq")


async def coldiq_verb(path: str, identity: dict) -> Optional[dict]:
    """POST one record to a ColdIQ GTM verb and return its normalized `data`.

    Every verb shares the same envelope — {input, provider, ...} in, a
    VerbResponse out — so one caller covers find/enrich/verify. Returns None on
    anything that is not a usable result, including 404 ("No usable result found
    across providers"), which is a legitimate miss rather than an error.
    """
    if coldiq_out_of_credits():
        return None

    body = {"input": identity, "provider": "auto"}
    headers = {
        "Authorization": f"Bearer {settings.coldiq_api_key or ''}",
        "Content-Type": "application/json",
    }
    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(f"{COLDIQ_BASE}{path}", headers=headers, json=body)
    except httpx.HTTPError as exc:
        print(f"ColdIQ {path} unreachable: {exc}")
        return None

    print(f"ColdIQ {path} status: {resp.status_code} {resp.text[:300]}")
    coldiq_note_status(resp.status_code)
    if resp.status_code == 404:
        return None
    if resp.status_code not in (200, 201):
        return None
    try:
        payload = resp.json()
    except ValueError:
        return None

    data = payload.get("data") if isinstance(payload, dict) else payload
    if data is None and isinstance(payload, dict):
        results = payload.get("results")
        if isinstance(results, list) and results:
            data = results[0]
    if isinstance(data, dict):
        meta = payload.get("_meta") if isinstance(payload, dict) else None
        if isinstance(meta, dict):
            data.setdefault("_meta", meta)
        return data
    return None


# =============================================================================
# Email verification  (ColdIQ, over every provider's leads)
# =============================================================================
#
# Every provider we call sells contact data, and none of them agree on what a
# usable email is: Bytemine and Crustdata hand back whatever their index holds,
# Wiza grades its own reveals, and ColdIQ's search inherits whichever vendor its
# waterfall picked. Sending on that mix is how a domain's reputation gets spent.
#
# So one check sits in front of all four: whatever the reveal produced goes
# through ColdIQ /v1/email/verify before it is returned, and the verdict rides on
# the lead. The check is advisory, never destructive — an address that comes back
# undeliverable is still returned, flagged, because the caller may already have
# it and needs to be told it is bad rather than told nothing.

# ColdIQ's documented verification states (from the bulk-results `state` filter):
# deliverable, risky, undeliverable, unknown. Vendors behind the waterfall spell
# the same verdicts a dozen ways, so their spellings are mapped onto those four
# plus catch_all, which ColdIQ documents as conclusive and sendable.
_CIQ_VERDICT = {
    "deliverable": "deliverable", "valid": "deliverable", "verified": "deliverable",
    "ok": "deliverable", "safe": "deliverable", "good": "deliverable",
    "undeliverable": "undeliverable", "invalid": "undeliverable",
    "bad": "undeliverable", "bounced": "undeliverable", "not_found": "undeliverable",
    "catch_all": "catch_all", "catch-all": "catch_all", "catchall": "catch_all",
    "accept_all": "catch_all", "accept-all": "catch_all",
    "risky": "risky", "disposable": "risky", "role": "risky", "role_based": "risky",
    "spam_trap": "risky", "unverifiable": "risky",
    "unknown": "unknown", "pending": "unknown", "none": "unknown",
}

# What may be sent. catch_all and risky are sendable on purpose: ColdIQ's own
# bulk docs call them conclusive, and refusing them would drop most addresses at
# companies that run a catch-all server, which is a large share of B2B.
_CIQ_SENDABLE = {"deliverable": True, "catch_all": True, "risky": True,
                 "undeliverable": False, "unknown": None}


def read_coldiq_verdict(data: dict) -> dict:
    """Normalize one /v1/email/verify result into our verification shape.

    Untyped in the spec (`data: nullable`), so this reads every spelling ColdIQ's
    own schemas use for the idea — status/state/result/email_status — and treats
    an unrecognized one as `unknown` rather than as a pass or a fail.
    """
    d = data or {}
    raw = (d.get("status") or d.get("state") or d.get("result")
           or d.get("email_status") or d.get("verification_status")
           or d.get("deliverability") or "")
    if isinstance(raw, bool):
        raw = "deliverable" if raw else "undeliverable"
    status = _CIQ_VERDICT.get(str(raw).strip().lower().replace(" ", "_"), "unknown")

    # A verdict-less result that still says the address is a catch-all or a role
    # account is not "unknown" — those are the two flags worth carrying.
    if status == "unknown":
        if d.get("catch_all") or d.get("is_catch_all") or d.get("accept_all"):
            status = "catch_all"
        elif d.get("disposable") or d.get("is_disposable") or d.get("is_role"):
            status = "risky"

    meta = d.get("_meta") if isinstance(d.get("_meta"), dict) else {}
    score = d.get("score") or d.get("confidence")
    return {
        "status": status,
        "sendable": _CIQ_SENDABLE.get(status),
        "checked_by": "coldiq",
        "vendor": meta.get("provider") or d.get("provider"),
        "score": score if isinstance(score, (int, float)) else None,
        "raw_status": str(raw) or None,
    }


async def coldiq_verify_email(email: str) -> dict:
    """Verify one address. Never raises: a failed check is `unknown`, not an error.

    Verification is a quality gate on a reveal that has already been paid for. If
    ColdIQ is down, out of credits or unconfigured, the right outcome is the lead
    with an honest "we could not check this" on it — not a 502 that loses the
    reveal the user was charged for.
    """
    if not email or "@" not in email:
        return {"status": "unverified", "sendable": None, "checked_by": None,
                "reason": "no email to check"}
    if not provider_configured("coldiq"):
        return {"status": "unverified", "sendable": None, "checked_by": None,
                "reason": "coldiq not configured"}

    data = await coldiq_verb("/v1/email/verify", {"email": email})
    if data is None:
        return {"status": "unknown", "sendable": None, "checked_by": "coldiq",
                "reason": "coldiq returned no verdict"}
    verdict = read_coldiq_verdict(data)
    verdict["checked_at"] = datetime.now(timezone.utc).isoformat()
    return verdict


VERIFY_CACHE_TTL_SECONDS = 30 * 24 * 3600


def verify_identity_key(email: str) -> str:
    """One key per address, shared by every caller and every customer.

    Whether a mailbox exists is not a fact about who asked, so a verdict bought
    for one search answers the next one free. Thirty days, because mailboxes go
    stale slowly.
    """
    return generate_search_hash({"_kind": "verify", "email": email})


# Hunter's own verdict vocabulary. `result` is the field to read, not `status`:
# `status` mixes a deliverability verdict with facts about the mailbox
# ("webmail", "accept_all", "disposable"), while `result` is exactly the
# three-way answer this app stores.
_HUNTER_VERDICT = {
    "deliverable": ("deliverable", True),
    "undeliverable": ("undeliverable", False),
    "risky": ("risky", False),
}


async def hunter_verify_email(email: str) -> dict:
    """Verify one address through Hunter, routed via Monid, in our verdict shape.

    Hunter has no key of its own in this deployment — it is reached through the
    gateway, which is the only reason it can be added at all. Its verifier can
    answer asynchronously (their catalog gives it a 180s ceiling with a poll),
    and monid_run already waits inside the search budget, so nothing extra is
    needed here.

    It reports more about a mailbox than any other checker in this waterfall:
    catch-all, disposable, webmail and an SMTP check, which is the argument for
    having it behind the five that came before.
    """
    status, data = await monid_run("hunter_email_verifier",
                                   query={"email": email})
    payload = ((data or {}).get("data") or {}) if status == 200 else {}
    result = payload.get("result")
    if not result:
        reason = ("hunter unavailable through monid" if status == 404
                  else "monid wallet empty" if status == 402
                  else "hunter rate limited" if status == 429
                  else "hunter returned no verdict")
        return {"status": "unknown", "sendable": None,
                "checked_by": "hunter", "reason": reason}

    mapped, sendable = _HUNTER_VERDICT.get(str(result).lower(),
                                           ("unknown", None))
    return {
        "status": mapped,
        "sendable": sendable,
        "checked_by": "hunter",
        "raw_status": result,
        "catch_all": payload.get("accept_all"),
        "role_based": None,
        "disposable": payload.get("disposable"),
        "free_provider": payload.get("webmail"),
        "vendor": "hunter",
        "score": payload.get("score"),
    }


async def verify_email_address(email: str) -> dict:
    """Run the verification waterfall over one address. Never raises.

    ColdIQ is the primary checker, but it is also the thing that runs out of
    credits — production spent weeks answering "unknown" for every address
    because of it. Findymail answers the same question and bills separately,
    so a verdict ColdIQ could not reach is worth one more attempt rather than
    being reported as unknown.

    Fiber is asked before Findymail because it answers the same question with
    ColdIQ's detail — catch-all, role-based, disposable — where Findymail
    returns a bare boolean. Both are only reached when ColdIQ could not
    answer; a verdict ColdIQ actually reached is never second-guessed.
    ContactOut sits between them: it separates a catch-all domain from a
    genuine mailbox, which Findymail's bare boolean cannot, but it does not
    report role-based or disposable the way Fiber does.

    Hunter is last, and only because it is newest here rather than weakest —
    it reports catch-all, disposable, webmail and an SMTP check, which is more
    than anything above it. It is reached through the Monid gateway rather than
    its own key, so it costs a router margin the others do not; last is where
    that is cheapest, since it is only asked when five checkers in front of it
    have all declined to answer.

    An inconclusive verdict is never cached. Caching "unknown" would turn one
    provider outage into thirty days of not asking again, which is how the
    credits-exhausted weeks stayed invisible for as long as they did.
    """
    email = (email or "").strip().lower()
    if not email:
        return {"status": "unverified", "sendable": None, "checked_by": None,
                "reason": "no email to check"}

    key = verify_identity_key(email)
    stored = await cache_lookup(key, VERIFY_CACHE_TTL_SECONDS)
    if stored:
        try:
            remembered = json.loads(stored.results)
        except ValueError:
            remembered = None
        if isinstance(remembered, list) and remembered:
            cached_verdict = dict(remembered[0])
            cached_verdict["from_cache"] = True
            return cached_verdict

    verdict = await coldiq_verify_email(email)

    for name, check in (("routergrowth", routergrowth_verify_email),
                        ("fiber", fiber_verify_email),
                        ("contactout", contactout_verify_email),
                        ("enrichso", enrichso_verify_email),
                        ("findymail", findymail_verify_email),
                        ("hunter", hunter_verify_email)):
        if not (verdict.get("sendable") is None
                and verdict.get("status") in ("unknown", "unverified")):
            break
        if not provider_configured(name):
            continue
        fallback = await check(email)
        if fallback.get("sendable") is not None:
            fallback["checked_at"] = datetime.now(timezone.utc).isoformat()
            fallback["fell_back_from"] = verdict.get("reason") or verdict.get("status")
            verdict = fallback

    if verdict.get("sendable") is not None:
        await cache_store(key, {"_kind": "verify"}, [verdict])
    return verdict


async def verify_revealed_lead(lead: dict, provider: str = None) -> dict:
    """Attach a deliverability verdict to a revealed lead, whoever sourced it.

    Mutates and returns the lead. `email_verified` is the one field a caller has
    to read: True to send, False to hold, None when nobody could say.

    `provider` names the leg that revealed this lead, for the log. It is passed
    in rather than read off the lead because only ColdIQ's transform sets a
    provider key — the others left the line reading "verify None lead", which
    told you a verdict happened but not what it was about.
    """
    email = (lead or {}).get("business_email") or (lead or {}).get("email")
    verdict = await verify_email_address(email or "")

    lead["email_verification"] = verdict
    lead["email_verified"] = verdict.get("sendable")
    if email:
        source = provider or lead.get("provider") or "unknown provider"
        print(f"{verdict.get('checked_by') or 'no'} verify {source} lead: "
              f"{verdict.get('status')} (sendable={verdict.get('sendable')})")
    return lead


# Our industries are lowercase PDL/LinkedIn values; Bytemine wants LinkedIn's
# own Title Case spelling. Only the mappings the docs actually evidence are
# listed — an industry that is not here is refused rather than guessed at, so a
# wrong casing can never silently zero a search again.
_BM_INDUSTRY = {
    "information technology and services": "Information Technology and Services",
    "computer software": "Computer Software",
    "internet": "Internet",
    "financial services": "Financial Services",
    "banking": "Banking",
    "hospital & health care": "Hospital & Health Care",
    "health care": "Health Care",
    "biotechnology": "Biotechnology",
    "pharmaceuticals": "Pharmaceuticals",
    "manufacturing": "Manufacturing",
    "retail": "Retail",
    "construction": "Construction",
    "real estate": "Real Estate",
    "education management": "Education",
    "e-learning": "E-Learning",
    "marketing and advertising": "Marketing and Advertising",
    "management consulting": "Management Consulting",
    "insurance": "Insurance",
    "automotive": "Automotive",
    "telecommunications": "Telecommunications",
    "food & beverages": "Food & Beverages",
    "hospitality": "Hospitality",
    "legal services": "Legal Services",
    "logistics and supply chain": "Logistics and Supply Chain",
    "computer & network security": "Computer & Network Security",
    "computer games": "Computer Games",
    "media production": "Media Production",
    "oil & energy": "Oil & Energy",
    "staffing and recruiting": "Staffing and Recruiting",
    "non-profit organization management": "Non-Profit Organization Management",
    "government administration": "Government Administration",
}


def linkedin_industry(value: str) -> Optional[str]:
    """The LinkedIn spelling of an industry, or None when we cannot map it.

    The table above is LinkedIn's industry vocabulary, not something private to
    one provider: Bytemine names industries this way, and so does Crustdata's
    company_industries — the field transform_crustdata_profile reads straight
    back out as a display value. We hold industries lowercase PDL-style, so
    anything crossing into either provider has to be translated first.
    """
    key = str(value or "").strip().lower()
    if not key:
        return None
    if key in _BM_INDUSTRY:
        return _BM_INDUSTRY[key]
    # Already Title Case and one of theirs.
    if value in _BM_INDUSTRY.values():
        return value
    return None


def bytemine_industry(value: str) -> Optional[str]:
    """Bytemine's spelling of an industry, or None when we cannot map it."""
    return linkedin_industry(value)


def build_bytemine_filters(p: dict) -> dict:
    """Translate internal search params into a Bytemine /contacts/search body.

    Raises ProviderUnsupported for anything Bytemine's contact search cannot
    express — notably country-level location and free-text keywords, which it
    has no field for. Crustdata handles both, so those searches fall through.
    """
    body: dict = {}

    refuse_unexpressible(p, "technologies", "intent_topics",
                         "revenue_min", "revenue_max")

    if p.get("job_title"):
        body["jobTitles"] = [p["job_title"]]
    # Skipped when the job title already implies it — see
    # title_supersedes_seniority for why the redundant AND zeroed the search.
    if p.get("seniority") and not title_supersedes_seniority(
            p.get("job_title"), p["seniority"]):
        mapped = _BM_SENIORITY.get(str(p["seniority"]).strip().lower())
        if mapped:
            body["seniorityLevels"] = [mapped]
    if p.get("departments"):
        depts = p["departments"]
        body["departments"] = depts if isinstance(depts, list) else [depts]
    # Bytemine names industries the way LinkedIn does — "Information Technology
    # and Services", "Financial Services". We hold them lowercase PDL-style, and
    # sending those through unmapped matched nothing: every contact search in
    # production came back totalCount 0, for every ICP, since the provider was
    # added. A filter that silently zeroes the search is worse than one that
    # refuses, because the chain reads it as "this provider has no such people".
    if p.get("industry"):
        mapped = bytemine_industry(p["industry"])
        if not mapped:
            raise ProviderUnsupported("industry", p["industry"])
        body["industries"] = [mapped]
    if p.get("company"):
        body["companyNames"] = [p["company"]]

    # Domains from an explicit company_domain and from a keyword resolved
    # against the company graph (see bytemine_resolve_keywords) are the same
    # constraint to /contacts/search, so they share one field.
    urls = list(p.get("company_domains") or [])
    if p.get("company_domain"):
        urls.insert(0, p["company_domain"])
    if urls:
        body["urls"] = list(dict.fromkeys(urls))

    # /contacts/search has no headcount field that works, so a sized ICP is
    # refused rather than answered wrongly. The shape probe asked six ways,
    # each alongside jobTitles=["Founder"], which alone matches 1,297,933:
    #
    #   employeeSizes ["1-10"]                ->         0
    #   employeeSize  "1-10"                  ->         0
    #   employeeSizes ["1 - 10"]              ->         0
    #   employeeSizes ["1_10"]                ->         0
    #   employeesMin/employeesMax 1..10       -> 1,297,933
    #   employeeCountMin/employeeCountMax     -> 1,297,933
    #
    # The last two look like successes and are not: 1,297,933 is the count for
    # the job title with no size filter at all, so those keys are being ignored
    # rather than applied. Sending them would return founders at companies of
    # every size while reporting a sized search — the silent broadening this
    # file refuses everywhere else. The band form is recognised and matches
    # nothing, which is the silent zero that hid Bytemine's real defect for
    # weeks.
    #
    # Neither is usable, so neither is sent. Bytemine still answers every search
    # that does not carry a size.
    if p.get("company_size"):
        raise ProviderUnsupported("company_size", p["company_size"])

    # /contacts/search filters location by US state or city only — there is no
    # country field. Anything that is not one of those two is refused so the
    # chain reaches a provider that can express it.
    #
    # The old rule sent any token longer than two characters as a city, so
    # "Germany" became cities:["Germany"] and "Texas" a city too: a filter that
    # matches nothing, silently, while reporting a successful search.
    location = p.get("location") or p.get("company_location")
    if location:
        kind, value = classify_location(str(location))
        if kind == "state":
            body["states"] = [value]
        elif kind == "city":
            body["cities"] = [value]
        else:
            # A country, or a code that could be either. Neither is expressible.
            raise ProviderUnsupported("location", location)

    # /contacts/search has no free-text field. Keywords are meant to be resolved
    # to company domains first — bytemine_resolve_keywords does that and clears
    # the key. Reaching here with one still set means an unresolved term would
    # be silently dropped, so refuse rather than run a broader search.
    if p.get("keywords"):
        raise ProviderUnsupported("keywords", p["keywords"])

    # The user's sentence is not sent to Bytemine and not refused either. It is
    # not resolvable here — a segment term like "AI SaaS" can be matched against
    # company descriptions, but a whole request matches nothing that way and
    # would burn a company-search credit finding out — but it is also not an
    # extra criterion being dropped: the structured filters it was parsed into
    # are in this body already. Refusing made Bytemine sit out every search from
    # the UI, which always sends a query, so the chain quietly ran one provider
    # instead of three. It searches the filters and contributes what it finds.

    if not body:
        raise HTTPException(status_code=400, detail="At least one search parameter required")
    return body


async def bytemine_call(path: str, body: dict, timeout: float = 60.0) -> dict:
    """POST one Bytemine gateway request and return the decoded payload.

    Every endpoint goes through a single URL with the real path and method in
    the JSON body, so this is the only place that shape is constructed.
    """
    headers = {
        "x-amz-security-token": settings.bytemine_api_key or "",
        "Content-Type": "application/json",
    }
    envelope = {"path": path, "method": "POST", "body": body}
    print(f"Bytemine {path} body: {json.dumps(body)[:400]}")

    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(BYTEMINE_GATEWAY, headers=headers, json=envelope)
        print(f"Bytemine {path} status: {resp.status_code} {resp.text[:300]}")
        if resp.status_code == 402:
            raise HTTPException(
                status_code=402,
                detail="Bytemine credits exhausted — top up the Bytemine account to keep searching",
            )
        if resp.status_code == 429:
            raise HTTPException(
                status_code=429,
                detail="Bytemine rate limit reached — please try again in a moment",
            )
        if resp.status_code not in (200, 201):
            raise HTTPException(
                status_code=resp.status_code,
                detail=f"Bytemine {path} error: {resp.text[:300]}",
            )
        return resp.json()


# How many companies a keyword is allowed to resolve to. /b2b-search bills one
# credit per company returned, so this is a real cost per keyword search; it is
# also the ceiling on how many accounts the contact search can then draw from.
BYTEMINE_KEYWORD_COMPANIES = 50


def build_bytemine_company_body(params: dict) -> dict:
    """Build the /b2b-search body for a keyword-to-companies lookup.

    Separate from the call so the filters can be checked without spending a
    company-search credit to find out what was sent.
    """
    body: dict = {
        "keywords": (params.get("keywords") or "").strip(),
        "page": 1,
        "page_size": BYTEMINE_KEYWORD_COMPANIES,
        # A contact search filters by domain, so a company without one cannot
        # be used and would only consume credits.
        "has_website": True,
    }
    if params.get("industry"):
        body["industry"] = params["industry"]
    if params.get("company_size"):
        lo, hi = _size_bounds(params["company_size"])
        if lo is not None:
            body["min_employees"] = lo
        if hi is not None:
            body["max_employees"] = hi

    # /b2b-search does have a country field, so unlike /contacts/search it can
    # narrow the company list by one — but a code that names both a state and a
    # country is no more resolvable here, and picking wrong would seed the
    # contact search with companies on the wrong continent.
    #
    # A region reaches the else and is refused. It used to reach the city
    # branch, which is how city:"Europe" was sent on every European search —
    # total_companies 0 every time, reported as a successful search with no
    # matches rather than as a filter this endpoint cannot express.
    location = params.get("company_location") or params.get("location")
    if location:
        kind, value = classify_location(str(location))
        if kind == "state":
            body["state"] = value
        elif kind == "country":
            body["country"] = value
        elif kind == "city":
            body["city"] = value
        else:
            raise ProviderUnsupported("location", location)
    return body


async def bytemine_resolve_keywords(params: dict) -> dict:
    """Turn a free-text term into the company domains it describes.

    /contacts/search has no free-text field, which is why keywords used to be
    refused outright. /b2b-search does: `keywords` matches company descriptions,
    which is where a segment like "AI SaaS" is actually written down. Resolving
    the term to companies first and then filtering contacts to those domains
    keeps it a hard constraint instead of dropping it.

    Returns params unchanged when there is nothing to resolve. On a resolved
    keyword the key is replaced by `company_domains`; an empty list there means
    the term genuinely matched no company, which is a real no-results answer
    rather than a reason to search without it.
    """
    keywords = (params.get("keywords") or "").strip()
    if not keywords:
        return params

    body = build_bytemine_company_body(params)
    data = await bytemine_call("/b2b-search", body)
    companies = data.get("data") or data.get("results") or []
    domains = []
    for company in companies:
        host = domain_host(company.get("website") or company.get("domain") or "")
        if host and host not in domains:
            domains.append(host)

    print(f"Bytemine keyword {keywords!r} resolved to {len(domains)} company domains")
    resolved = {k: v for k, v in params.items() if k != "keywords"}
    resolved["company_domains"] = domains
    return resolved


async def bytemine_person_search(params: dict, limit: int, cursor: str = None,
                                 offset: int = 0) -> dict:
    """Search Bytemine prospects. Results come back masked; /enrich unlocks them.

    Bytemine pages by 0-indexed page number, so an offset is converted rather
    than ignored — returning page 1 for every page is what made every search
    look like it had the same handful of leads.
    """
    # Check the rest of the request is expressible before resolving keywords:
    # /b2b-search bills per company returned, and spending that on a search
    # about to be refused for an unrelated filter is money for nothing. A
    # keyword on its own is a complete search once resolved, so there is nothing
    # to pre-check and an empty body here would be the wrong error.
    others = {k: v for k, v in params.items() if k != "keywords"}
    if params.get("keywords") and any(
            others.get(k) for k in ("job_title", "seniority", "departments",
                                    "industry", "company", "company_domain",
                                    "company_size", "location", "company_location")):
        build_bytemine_filters(others)

    params = await bytemine_resolve_keywords(params)
    # The keyword described companies and none exist; a contact search without
    # it would answer a different question.
    if params.get("company_domains") == []:
        return {"profiles": [], "total": 0, "next_cursor": None, "credits_used": None}

    body = build_bytemine_filters(params)
    size = max(min(limit, 100), 1)
    body["pageSize"] = size
    body["page"] = max(offset, 0) // size
    if cursor:
        body["after"] = cursor

    data = await bytemine_call("/contacts/search", body)
    # /contacts/search answers {"contacts": [...], "totalCount": N, "page": ...}.
    # This read `data["data"]` and `data["pagination"]["total"]`, neither of
    # which this endpoint has ever returned — so `profiles` was [] and `total`
    # was 0 on every search since the provider was added, whatever the API
    # actually found. The probe settles it: jobTitles=["Founder"] returns
    # totalCount 1,297,933, and we reported nothing.
    #
    # Every previous theory about these zeros — the seniority double-filter, the
    # industry vocabulary, the missing country field — was about the request.
    # The request was fine. We were not reading the answer.
    profiles = (data.get("contacts") or data.get("results")
                or data.get("data") or [])
    pagination = data.get("pagination") or {}
    total = data.get("totalCount")
    if total is None:
        total = pagination.get("total")
    return {
        "profiles": profiles,
        "total": len(profiles) if total is None else total,
        "next_cursor": pagination.get("after") or data.get("after"),
        "credits_used": data.get("credits_used"),
    }


async def fetch_from_bytemine(params: dict) -> list:
    """People-search fetcher for /search — returns raw Bytemine profiles."""
    limit = max(min(params.get("limit", 10), 100), 1)
    data = await bytemine_person_search(params, limit)
    return data["profiles"]


def _bm_masked(value) -> bool:
    """True when a masked field indicates the real value exists behind it.

    Search returns "***" where a contact has an email or phone, so presence of
    the mask — not its content — is the availability signal.
    """
    return bool(value) and str(value).strip() not in {"", "null", "None"}


def transform_bytemine_profile(profile: dict, search_params: dict = None) -> dict:
    """Transform a Bytemine contact into the internal lead shape.

    Search returns email and phone masked as "***"; the real values come from
    /contacts/unlock keyed on `pid`, so they are None here and `pid` is carried
    through for the reveal.
    """
    search_params = search_params or {}
    first = profile.get("first_name")
    last = profile.get("last_name")
    full = " ".join(x for x in (first, last) if x) or profile.get("full_name")

    city, state = profile.get("city"), profile.get("state")
    location = ", ".join(x for x in (city, state) if x and not isinstance(x, int)) or None

    return {
        "contact_name": full,
        "first_name": first,
        "last_name": last,
        "job_title": profile.get("job_title"),
        "linkedin_url": profile.get("linkedin_url"),
        # The unlock identifier. /enrich needs it to reveal this exact record.
        "bytemine_pid": profile.get("pid"),
        "business_email": None,
        "email_status": "available" if _bm_masked(profile.get("email")) else None,
        "email_available": _bm_masked(profile.get("email")),
        "phone": None,
        "phone_type": None,
        "phone_available": _bm_masked(profile.get("phone")),
        "location": location,
        "company_name": profile.get("company_name"),
        "company_domain": profile.get("company_domain"),
        "industry": profile.get("company_industry") or search_params.get("industry"),
        "company_size": (profile.get("company_employee_range")
                         or search_params.get("company_size")),
        "company_headcount": None,
        "company_revenue": profile.get("company_revenue_range"),
        "company_funding": None,
        "technologies": search_params.get("technologies"),
        "department": profile.get("department"),
        "company_linkedin": None,
        "profile_picture": None,
        "raw_data": profile,
    }


def transform_bytemine_unlocked(record: dict) -> dict:
    """Transform an unlocked/enriched Bytemine contact into the internal shape.

    Unlock and enrich return the real email and phone, plus the same
    firmographics search returns under slightly different keys.
    """
    lead = transform_bytemine_profile(record)
    email = (record.get("work_email") or record.get("email")
             or record.get("personal_email"))
    # Bytemine names the line type in the key: mobile_phone vs direct_dial.
    phone, phone_type = pick_phone(record)
    lead.update({
        "contact_name": record.get("full_name") or lead["contact_name"],
        "business_email": email if email and "*" not in str(email) else None,
        "email_status": "verified" if email and "*" not in str(email) else "no_email",
        "email_available": bool(email and "*" not in str(email)),
        "phone": phone,
        "phone_type": phone_type,
        "phone_available": bool(phone),
        "linkedin_url": record.get("linkedin_profile") or lead["linkedin_url"],
        "company_linkedin": record.get("company_linkedin_profile"),
    })
    return lead


# Fields that mark a payload as a contact record rather than an envelope.
_BM_RECORD_FIELDS = ("first_name", "last_name", "full_name", "work_email",
                     "personal_email", "linkedin_profile", "job_title", "pid")


def bytemine_record(payload: dict, *containers: str) -> dict:
    """The contact inside whichever envelope this endpoint happens to use.

    The gateway does not answer the same shape everywhere. /contacts/search
    returns {"contacts": [...]} — reading data["data"] there meant Bytemine
    never returned a lead until #37. /contacts/enrich returns the record
    *flat*, with first_name at the top level, and the same data["data"] read is
    still in place here:

      Bytemine /contacts/enrich status: 200 {"first_name":null,"last_name":null,
      "full_name":null,"job_title":null,...}

    So the reveal has never produced a record either. Rather than guess the
    envelope again, the containers are tried in turn and a payload that is
    plainly a record is used as one.
    """
    for key in containers:
        value = payload.get(key)
        if value:
            if isinstance(value, list):
                return value[0] if value else {}
            if isinstance(value, dict):
                return value
    if any(field in payload for field in _BM_RECORD_FIELDS):
        return payload
    return {}


async def bytemine_unlock(pid: str) -> dict:
    """Reveal one contact by PID via /contacts/unlock. Costs 1 credit."""
    data = await bytemine_call("/contacts/unlock", {"pids": [str(pid)]})
    return bytemine_record(data, "data", "results", "contacts")


async def bytemine_enrich(identifiers: dict) -> dict:
    """Reveal a contact from an email, phone, LinkedIn URL or name + domain."""
    body = {k: v for k, v in identifiers.items() if v}
    if not body:
        return {}
    # At least one match filter must be true or the upstream rejects the call.
    body.setdefault("hasWorkEmail", True)
    body.setdefault("hasPhone", True)
    data = await bytemine_call("/contacts/enrich", body)
    return bytemine_record(data, "data", "results", "contacts")


# =============================================================================
# Crustdata provider  (fallback — people API can filter by company domain)
# =============================================================================

# Crustdata person-search field paths (v2025-11-01).
_CD_DOMAIN = "experience.employment_details.current.company_website_domain"
_CD_COMPANY = "experience.employment_details.current.company_name"
_CD_TITLE = "experience.employment_details.current.title"
_CD_INDUSTRY = "experience.employment_details.current.company_industries"
_CD_HEADCOUNT = "experience.employment_details.current.company_headcount_latest"
_CD_LOCATION = "basic_profile.location.full_location"
_CD_COUNTRY = "basic_profile.location.country"
_CD_SENIORITY = "experience.employment_details.current.seniority_level"
_CD_COMPANY_LOCATION = "experience.employment_details.current.company_hq_location"

_CD_COUNTRY_ALIASES = {
    "us": "United States", "u.s": "United States", "u.s.": "United States",
    "usa": "United States", "united states": "United States",
    "uk": "United Kingdom", "u.k": "United Kingdom", "u.k.": "United Kingdom",
    "united kingdom": "United Kingdom",
}

_CD_SENIORITY_MAP = {
    "entry": "Entry", "training": "Training", "intern": "Entry",
    "junior": "Entry", "senior": "Senior", "manager": "Manager",
    "head": "Manager", "director": "Director", "partner": "Partner",
    "vp": "VP", "c_suite": "CXO", "cxo": "CXO", "owner": "Owner",
    "founder": "Owner",
}


def _size_bounds(size: str):
    """Parse a headcount range label ('11-50', '10001+') into (min, max)."""
    s = (size or "").replace(",", "").strip()
    if s.endswith("+"):
        try:
            return int(s[:-1]), None
        except ValueError:
            return None, None
    if "-" in s:
        lo, _, hi = s.partition("-")
        try:
            return int(lo), int(hi)
        except ValueError:
            return None, None
    return None, None


def build_crustdata_filters(p: dict):
    """Translate internal search params into a Crustdata person/search filter.

    Returns a single condition, an {op:"and", conditions:[...]} group, or None
    if there's nothing to filter on. The key win over Wiza: a domain filters
    people by their company's exact website domain, not a fuzzy name match.
    """
    conds: list = []

    company = p.get("company")
    domain = p.get("company_domain")
    # A `company` value that is really a bare domain is treated as the domain.
    if company and not domain and looks_like_domain(company):
        domain, company = company, None
    if domain:
        conds.append({"field": _CD_DOMAIN, "type": "=", "value": domain_host(domain)})
    elif company:
        # Fuzzy, typo-tolerant match on the company name when we have no domain.
        conds.append({"field": _CD_COMPANY, "type": "(.)", "value": company})

    if p.get("job_title"):
        conds.append({"field": _CD_TITLE, "type": "(.)", "value": p["job_title"]})

    # See title_supersedes_seniority: Crustdata's `=` on seniority_level is an
    # exact match against its own taxonomy, so a title-implied seniority ANDs
    # away every person the title matched.
    if p.get("seniority") and not title_supersedes_seniority(
            p.get("job_title"), p["seniority"]):
        raw_seniority = p["seniority"].strip()
        seniority = _CD_SENIORITY_MAP.get(raw_seniority.lower(), raw_seniority)
        conds.append({"field": _CD_SENIORITY, "type": "=", "value": seniority})

    if p.get("location"):
        raw_location = p["location"].strip()
        country = _CD_COUNTRY_ALIASES.get(raw_location.lower())
        if country:
            conds.append({"field": _CD_COUNTRY, "type": "=", "value": country})
        else:
            conds.append({"field": _CD_LOCATION, "type": "(.)", "value": raw_location})

    if p.get("company_location"):
        conds.append({
            "field": _CD_COMPANY_LOCATION,
            "type": "(.)",
            "value": p["company_location"].strip(),
        })

    if p.get("industry"):
        # Crustdata cannot filter on industry, and refuses to say so.
        #
        # The shape probe asked it five ways, each ANDed with the same title
        # filter that returns 4,353,682 rows on its own:
        #
        #   company_industries                     (.)  "Computer Software"  -> 0
        #   company_industries                     (.)  "computer software"  -> 0
        #   company_industries                     =    "Computer Software"  -> 0
        #   company_professional_network_industry  (.)  "Computer Software"  -> 0
        #   company_professional_network_industry  =    "Computer Software"   -> 0
        #
        # Every one returns a 200 and zero rows. The field reads back fine in a
        # response — transform_crustdata_profile has always used it — but
        # returnable and filterable are not the same thing here, and an
        # unfilterable field silently annihilates the whole AND.
        #
        # So it is refused rather than sent. The chain then moves to a provider
        # that can express an industry instead of Crustdata reporting "no such
        # people" for an ICP it never actually searched. This is the same rule
        # build_bytemine_filters applies to a country it has no field for.
        raise ProviderUnsupported("industry", p["industry"])

    if p.get("company_size"):
        lo, hi = _size_bounds(p["company_size"])
        if lo is not None:
            conds.append({"field": _CD_HEADCOUNT, "type": "=>", "value": lo})
        if hi is not None:
            conds.append({"field": _CD_HEADCOUNT, "type": "=<", "value": hi})

    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"op": "and", "conditions": conds}


async def crustdata_person_search(
    params: dict,
    limit: int,
    cursor: str = None,
    exclude_profiles: list[str] = None,
) -> dict:
    """Call Crustdata POST /person/search with stable cursor pagination."""
    filters = build_crustdata_filters(params)
    # Both carry free text. `keywords` is a filter the user stated; the
    # semantic query is the sentence the structured filters were parsed out of.
    # Crustdata takes one search string, so they are joined — with `mode:
    # "exact"` below, the structured filters stay hard constraints either way
    # and this only decides ranking within them.
    semantic_query = " ".join(
        part for part in (
            (params.get("keywords") or "").strip(),
            (params.get("semantic_query") or "").strip(),
        ) if part
    ).strip()
    if not filters and not semantic_query:
        raise HTTPException(status_code=400, detail="At least one search parameter required")

    body = {
        "limit": max(min(limit, 100), 1),
        # social_handles carries the person's LinkedIn URL — the identifier the
        # enrich endpoint needs to reveal their work email/phone on demand.
        "fields": ["crustdata_person_id", "basic_profile", "experience", "contact", "social_handles"],
    }
    if not semantic_query:
        # A deterministic unique key prevents page drift while walking cursors.
        # Crustdata rejects the whole request with 400 "sorts are not supported
        # when using semantic search" if this is sent alongside a search query,
        # so a keyword search orders by relevance and paginates on the cursor
        # alone.
        body["sorts"] = [{"field": "crustdata_person_id", "order": "asc"}]
    if filters:
        body["filters"] = filters
    if semantic_query:
        body["search"] = {"query": semantic_query, "mode": "hybrid"}
        # Keep structured filters as hard constraints; keywords only rank within
        # the requested ICP rather than broadening it.
        if filters:
            body["mode"] = "exact"
    if cursor:
        body["cursor"] = cursor
    exclusions = list(dict.fromkeys(x for x in (exclude_profiles or []) if x))
    if exclusions:
        body["post_processing"] = {"exclude_profiles": exclusions}
    headers = {
        "Authorization": f"Bearer {settings.crustdata_api_key}",
        "x-api-version": CRUSTDATA_VERSION,
        "Content-Type": "application/json",
    }
    print(f"Crustdata person search body: {json.dumps(body)}")

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            f"{CRUSTDATA_BASE}/person/search", headers=headers, json=body,
        )
        print(f"Crustdata search status: {resp.status_code} {resp.text[:300]}")
        if resp.status_code == 429:
            raise HTTPException(status_code=429, detail="Crustdata rate limit reached — please try again in a moment")
        if resp.status_code not in (200, 201):
            raise HTTPException(status_code=resp.status_code, detail=f"Crustdata search error: {resp.text[:300]}")

        data = resp.json()
        profiles = data.get("profiles") or []
        total = data.get("total_count")
        return {
            "profiles": profiles,
            "total": len(profiles) if total is None else total,
            "next_cursor": data.get("next_cursor"),
        }


async def fetch_from_crustdata(params: dict) -> list:
    """People-search fetcher for /search — returns raw Crustdata profiles."""
    limit = max(min(params.get("limit", 10), 100), 1)
    data = await crustdata_person_search(params, limit)
    return data["profiles"]


def _cd_current(profile: dict) -> dict:
    """The person's primary current employment record (or {})."""
    cur = (((profile.get("experience") or {}).get("employment_details") or {}).get("current")) or []
    return cur[0] if cur else {}


def transform_crustdata_profile(profile: dict, search_params: dict = None) -> dict:
    """Transform a Crustdata person into the internal lead shape.

    Search returns email/phone *availability* flags (has_business_email, …); the
    actual values are pulled on demand by /enrich, so email/phone are None here.
    """
    search_params = search_params or {}
    bp = profile.get("basic_profile") or {}
    cur = _cd_current(profile)
    contact = profile.get("contact") or {}
    loc = bp.get("location") or {}

    name = bp.get("name")
    first, last = bp.get("first_name"), bp.get("last_name")
    if name and not (first or last):
        parts = name.split()
        if len(parts) >= 2:
            first, last = parts[0], " ".join(parts[1:])
        elif parts:
            first = parts[0]

    industries = cur.get("company_industries") or []
    website = cur.get("company_website") or ""
    domain = domain_host(website) if website else None
    linkedin_url = (((profile.get("social_handles") or {})
                     .get("professional_network_identifier") or {}).get("profile_url"))

    return {
        "contact_name": name,
        "first_name": first,
        "last_name": last,
        "job_title": cur.get("title") or bp.get("current_title"),
        # LinkedIn URL is the identifier /enrich uses to reveal email/phone.
        "linkedin_url": linkedin_url,
        "business_email": None,
        "email_status": "available" if contact.get("has_business_email") else None,
        "email_available": bool(contact.get("has_business_email")),
        "phone": None,
        "phone_type": None,
        "phone_available": bool(contact.get("has_phone_number")),
        "location": loc.get("raw"),
        "company_name": cur.get("name"),
        "company_domain": domain,
        "industry": (cur.get("company_professional_network_industry")
                     or (industries[0] if industries else None)
                     or search_params.get("industry")),
        "company_size": cur.get("company_headcount_range") or search_params.get("company_size"),
        "company_headcount": cur.get("company_headcount_latest"),
        "company_revenue": None,
        "company_funding": None,
        "technologies": search_params.get("technologies"),
        "department": (bp.get("normalized_title") or {}).get("department"),
        "company_linkedin": cur.get("company_professional_network_profile_url"),
        "profile_picture": bp.get("profile_picture_permalink"),
        "raw_data": profile,
    }


async def crustdata_person_enrich(linkedin_url: str) -> dict:
    """Reveal a person's work email + phone via Crustdata POST /person/enrich.

    Crustdata's enrich only accepts a LinkedIn profile URL as the identifier,
    and email/phone are additive fields that must be requested explicitly (they
    cost extra credits — the on-demand reveal, same idea as Wiza's reveal).
    Returns the matched person_data object, or {} if no match.
    """
    body = {
        "professional_network_profile_urls": [linkedin_url],
        "fields": ["basic_profile", "experience", "contact", "social_handles"],
    }
    headers = {
        "Authorization": f"Bearer {settings.crustdata_api_key}",
        "x-api-version": CRUSTDATA_VERSION,
        "Content-Type": "application/json",
    }
    print(f"Crustdata enrich request: {json.dumps(body)}")

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            f"{CRUSTDATA_BASE}/person/enrich", headers=headers, json=body,
        )
        print(f"Crustdata enrich status: {resp.status_code} {resp.text[:200]}")
        if resp.status_code == 429:
            raise HTTPException(status_code=429, detail="Crustdata rate limit — try again in a moment")
        if resp.status_code not in (200, 201):
            raise HTTPException(status_code=resp.status_code, detail=f"Crustdata enrich error: {resp.text[:300]}")

        data = resp.json()
        # Response shape: [{matched_on, matches: [{person_data, confidence_score}]}]
        if isinstance(data, list) and data:
            matches = data[0].get("matches") or []
            if matches:
                return matches[0].get("person_data") or {}
        return {}


def transform_crustdata_enrich(person_data: dict) -> dict:
    """Transform a Crustdata enrich person_data object into the internal lead."""
    lead = transform_crustdata_profile(person_data)
    contact = person_data.get("contact") or {}

    biz = contact.get("business_emails") or []
    primary = biz[0] if biz else None
    if not primary:
        personal = contact.get("personal_emails") or []
        primary = personal[0] if personal else None
    phone, phone_type = pick_phone(contact)

    lead["business_email"] = primary.get("email") if primary else None
    lead["email_status"] = primary.get("status") if primary else None
    lead["email_available"] = bool(biz)
    lead["phone"] = phone
    lead["phone_type"] = phone_type
    lead["phone_available"] = bool(phone)
    return lead


def aggregate_companies_crustdata(profiles: list) -> list:
    """Roll Crustdata people up into unique companies with sample contacts.

    Crustdata already returns full firmographics per person, so each company is
    populated directly from the profiles — no separate enrichment call needed.
    """
    companies: dict = {}
    for p in profiles:
        bp = p.get("basic_profile") or {}
        cur = _cd_current(p)
        name = cur.get("name")
        website = cur.get("company_website") or ""
        domain = domain_host(website) if website else None
        key = (domain or name or "").strip().lower()
        if not key:
            continue
        if key not in companies:
            industries = cur.get("company_industries") or []
            companies[key] = {
                "company_name": name,
                "company_domain": domain,
                "industry": cur.get("company_professional_network_industry")
                            or (industries[0] if industries else None),
                "company_size": cur.get("company_headcount_range"),
                "employee_count": cur.get("company_headcount_latest"),
                "location": cur.get("company_hq_location"),
                "country": cur.get("company_headquarters_country"),
                "company_type": cur.get("company_type"),
                "linkedin": cur.get("company_professional_network_profile_url"),
                "logo": cur.get("company_profile_picture_permalink"),
                "enriched": True,
                "matched_contacts": 0,
                "sample_contacts": [],
            }
        entry = companies[key]
        entry["matched_contacts"] += 1
        if len(entry["sample_contacts"]) < 5:
            entry["sample_contacts"].append({
                "contact_name": bp.get("name"),
                "job_title": cur.get("title") or bp.get("current_title"),
                "linkedin_url": None,
            })
    return sorted(companies.values(), key=lambda c: c["matched_contacts"], reverse=True)


# =============================================================================
# Cache helper (generic, cache-first for any endpoint)
# =============================================================================

# A person's own LinkedIn profile, as opposed to a company page or any other
# link a provider might put under a generic key.
_LINKEDIN_PROFILE_RE = re.compile(r"linkedin\.com/(?:in|pub)/", re.I)

# Keys whose *name* already asserts the value is this person's profile. Taken
# as given: the provider has said what it is.
_PERSON_URL_KEYS = ("linkedin_url", "linkedinUrl", "person_linkedin_url",
                    "contact_linkedin_url", "linkedin")


def _profile_url(profile: dict) -> Optional[str]:
    """The LinkedIn URL on a raw provider record, whichever shape it arrives in.

    This is the identity the seen ledger is built on, so a provider whose shape
    is missing here is *invisible to it* — its people are never recorded and
    never filtered, and they come back on every single search forever. That is
    not a degraded ledger; for that provider there is no ledger at all.

    Crustdata nests it. ColdIQ puts it flat. Wiza calls it `linkedin`. Fiber
    calls it `url` and also offers a slug. Production ran with Fiber and Wiza
    both unreadable: the ledger sat at 26 people while Fiber returned ten
    leads across two searches and recorded none of them, which is exactly the
    "leads I've seen several times already" report.
    """
    nested = (((profile.get("social_handles") or {})
               .get("professional_network_identifier") or {}).get("profile_url"))
    if nested:
        return nested

    for key in _PERSON_URL_KEYS:
        value = profile.get(key)
        if value:
            return value

    # Fiber names the person's profile `url`. That key is too generic to trust
    # on its own — on another provider's row it could be a company site, and
    # treating a company as a person would suppress everyone who works there —
    # so it counts only when it is plainly a LinkedIn profile.
    url = profile.get("url")
    if url and _LINKEDIN_PROFILE_RE.search(str(url)):
        return url

    slug = profile.get("primary_slug")
    if slug:
        return f"https://www.linkedin.com/in/{slug}"
    return None


def _profile_lead_key(profile: dict) -> Optional[str]:
    """The ledger key for one person: what gets written when they are shown.

    Hashed from the *normalised* profile, not the raw URL. Providers spell the
    same profile differently — http against https, with or without www or a
    trailing slash — and hashing the raw string made each spelling a different
    person, so the same lead arriving from a second provider read as new.
    linkedin_identity already settles that question everywhere else.
    """
    person_id = profile.get("crustdata_person_id")
    if person_id is not None:
        return f"id:{person_id}"
    profile_url = _profile_url(profile)
    if not profile_url:
        return None
    return f"url:{hashlib.sha256((linkedin_identity(profile_url) or profile_url).encode()).hexdigest()}"


def _profile_seen_keys(profile: dict) -> set[str]:
    """Every key this person could already be filed under.

    Normalising the key changes it, which would silently orphan every row
    written before — the ledger would read as empty and replay everyone once
    more. Matching accepts the old raw-URL spelling too, so existing rows keep
    working; only the new form is ever written, so the old one ages out of the
    ledger window on its own.
    """
    keys = set()
    key = _profile_lead_key(profile)
    if key:
        keys.add(key)
    profile_url = _profile_url(profile)
    if profile_url:
        keys.add(f"url:{hashlib.sha256(profile_url.encode()).hexdigest()}")
    return keys


def dedupe_crustdata_profiles(profiles: list[dict]) -> list[dict]:
    """Remove duplicate people within a provider page while preserving order."""
    output, seen = [], set()
    for profile in profiles:
        key = _profile_lead_key(profile)
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        output.append(profile)
    return output


# How far back a seen ledger is read. The exclusions go into provider request
# bodies — Crustdata takes them as post_processing.exclude_profiles — so an
# unbounded list would eventually be a megabyte of URLs on every search. Newest
# first, because a lead shown months ago resurfacing is a far smaller problem
# than one shown this morning.
SEEN_LEDGER_DEPTH = 500


async def campaign_seen(campaign_id: str,
                        limit: int = SEEN_LEDGER_DEPTH) -> tuple[set[str], list[str]]:
    """Return a scope's durable lead keys and usable provider exclusions."""
    try:
        async with async_session() as session:
            rows = (await session.execute(
                select(CampaignSeenLead)
                .where(CampaignSeenLead.campaign_id == campaign_id)
                .order_by(CampaignSeenLead.created_at.desc())
                .limit(limit)
            )).scalars().all()
            return {row.lead_key for row in rows}, [row.profile_url for row in rows if row.profile_url]
    except Exception as e:
        print(f"WARNING: campaign seen lookup failed ({e})")
        return set(), []


def drop_already_seen(rows: list, seen_keys: set, suppressed: list) -> list:
    """Remove people this searcher has already been shown, and count them.

    The count is what lets an empty page say *why* it is empty. "Nothing
    matched your filters" and "you have already been shown everyone this
    search can find" look identical to a user staring at a blank result, and
    they call for opposite responses: change the query, or accept the pool is
    spent. Without this the product could only offer the blank.
    """
    # A row with neither a stable id nor a profile URL keys to None. It has no
    # identity, so it cannot be someone already shown — and a single None in
    # the seen set would otherwise suppress every untrackable person at once.
    kept = [row for row in rows
            if not (keys := _profile_seen_keys(row)) or not (keys & seen_keys)]
    suppressed.append(len(rows) - len(kept))
    return kept


# =============================================================================
# Enforcing an ICP a provider could not filter on
# =============================================================================
#
# ProviderUnsupported was built to mean "I have no field for this, so I will
# sit this search out rather than answer a different question". That is the
# right instinct and it is also why production searches were being answered by
# one or two legs out of ten:
#
#   bytemine cannot express company_size='1-10' — it contributes nothing here
#   crustdata cannot express industry='computer software' — it contributes nothing
#   coldiq cannot express location='Lithuania' — it contributes nothing here
#   wiza cannot express keywords='...' — it contributes nothing here
#
# Four legs out on one search. The refusals are each correct — someone probed
# those endpoints and found the fields genuinely do not filter — but "cannot
# filter on it" and "cannot honour it" are not the same thing, and Crustdata's
# own note says so out loud: "the field reads back fine in a response ...
# returnable and filterable are not the same thing here".
#
# So: search with what the provider can filter, then check the filter it could
# not against the rows it sends back. A leg that could contribute nothing now
# contributes whatever genuinely matches.
#
# The rule is strict on purpose. A row is kept only when it can be *shown* to
# satisfy the filter; a row that cannot be checked is dropped, not waved
# through. Waving it through is the silent broadening this file refuses
# everywhere else, and it is strictly worse than the refusal it replaces —
# whereas being too strict only costs rows from a leg that was contributing
# zero of them a moment ago.

# Filters that can be checked against a transformed lead. Every transform emits
# industry and job_title; most emit a location or a country; several carry a
# headcount. `keywords`, `technologies`, `intent_topics` and the revenue bounds
# are absent from every lead shape, so a leg that cannot filter on one of those
# still has to sit the search out.
ICP_ENFORCEABLE = frozenset({"industry", "company_size", "location",
                             "company_location"})

# And which of those each provider's *rows* can actually evidence. Read off the
# transforms rather than assumed, because the difference matters: asking a leg
# to run without a filter it cannot then be checked on spends a search and
# discards every row, which is worse than the refusal it replaced. A leg with
# no entry here keeps refusing, exactly as before.
#
# Two absences worth naming:
#   bytemine — its location is built from city and state only, so a row cannot
#              prove which country it is in. A country refusal therefore stands.
#   most legs — company_size is simply not on their row shape.
#
# The request is never a substitute for the row: transform_bytemine_profile and
# transform_crustdata_profile fall back to search_params for industry and size,
# which is why the check binds the transform to {} (see transform_for).
_ICP_LOC = ("location", "company_location")
ICP_CHECKABLE = {
    # Its rows carry a real integer employeeCount, city/state/countryName, and
    # a SIC or NAICS industry description — so all three are measurable.
    "enrichso":   frozenset({"industry", "company_size", *_ICP_LOC}),
    # Its rows carry current_company, company_domain, location and
    # current_title, but no industry string and no headcount, so only location
    # can be measured against the ICP from a row. Industry and size are sent as
    # filters and taken on trust, which is what the refusal path is for.
    "routergrowth": frozenset({"location", "company_location"}),
    "bytemine":   frozenset({"industry", "company_size"}),
    "crustdata":  frozenset({"industry", "company_size", *_ICP_LOC}),
    "moltsets":   frozenset({"industry", *_ICP_LOC}),
    "getleads":   frozenset({"industry", *_ICP_LOC}),
    "fiber":      frozenset({"industry"}),
    "contactout": frozenset({"industry", *_ICP_LOC}),
    "treg":       frozenset({"industry", "company_size", *_ICP_LOC}),
    "coldiq":     frozenset({"industry", *_ICP_LOC}),
    "findymail":  frozenset({"industry", "company_size", *_ICP_LOC}),
    "wiza":       frozenset({"industry", "company_size", *_ICP_LOC}),
}


def icp_checkable(provider: str, fields) -> set:
    """The filters this provider's rows can be measured against."""
    allowed = ICP_CHECKABLE.get(provider, frozenset())
    return {f for f in fields if f in ICP_ENFORCEABLE and f in allowed}

# Coarse buckets for comparing one industry string against another, across
# taxonomies that disagree about names. Never sent to a provider — this is only
# ever asked "are these two talking about the same sector?".
#
# It has to span three vocabularies at once: ours (lowercase PDL), classic
# LinkedIn (what Bytemine and Crustdata return), and current LinkedIn (what
# Fiber, GetLeads and MoltSets return). "computer software", "Computer
# Software", "Software Development", "IT Services and IT Consulting" and
# "Information Technology" are five spellings of one answer, and a comparison
# that misses that drops every good row.
_ICP_INDUSTRY_SYNONYMS = {
    "software": ("computer software", "software development", "software",
                 "information technology", "information technology and services",
                 "it services and it consulting", "internet", "technology",
                 "computer networking", "computer & network security",
                 "computer and network security", "saas",
                 "technology, information and internet"),
    "finance": ("financial services", "finance and banking", "banking",
                "insurance", "accounting", "capital markets",
                "investment banking", "investment management",
                "venture capital & private equity", "fintech"),
    "health": ("hospital & health care", "hospitals and health care",
               "health and pharmaceuticals", "health care", "pharmaceuticals",
               "pharmaceutical manufacturing", "medical devices",
               "medical practice", "mental health care", "biotechnology",
               "biotechnology research", "wellness and fitness services",
               "health, wellness and fitness"),
    "marketing": ("marketing and advertising", "marketing & advertising",
                  "advertising services", "public relations and communications",
                  "market research"),
    "education": ("education management", "education",
                  "education administration programs", "higher education",
                  "e-learning", "e-learning providers",
                  "primary/secondary education"),
    "legal": ("legal services", "law practice", "law", "judiciary"),
    "consulting": ("management consulting", "business consulting and services",
                   "professional and business services", "outsourcing/offshoring"),
    "staffing": ("staffing and recruiting", "human resources"),
    "realestate": ("real estate", "commercial real estate"),
    "construction": ("construction", "building materials", "civil engineering",
                     "architecture & planning"),
    "retail": ("retail", "supermarkets", "consumer goods", "consumer services",
               "apparel & fashion", "luxury goods & jewelry"),
    "manufacturing": ("manufacturing", "machinery", "industrial automation",
                      "electrical/electronic manufacturing",
                      "mechanical or industrial engineering", "plastics",
                      "packaging and containers", "chemicals"),
    "automotive": ("automotive", "motor vehicle manufacturing"),
    "media": ("media production", "media and publishing", "publishing",
              "broadcast media", "online media", "newspapers",
              "entertainment", "creative arts and entertainment",
              "motion pictures and film", "music", "design", "graphic design"),
    "telecom": ("telecommunications", "wireless"),
    "logistics": ("logistics and supply chain", "transportation and logistics",
                  "transportation/trucking/railroad", "package/freight delivery",
                  "warehousing", "maritime", "airlines/aviation"),
    "energy": ("oil & energy", "energy", "oil and gas",
               "renewables & environment", "utilities", "mining & metals"),
    "government": ("government administration",
                   "government and public administration", "public policy",
                   "military", "law enforcement", "public safety"),
    "nonprofit": ("nonprofit organization management",
                  "non-profit organization management",
                  "non-profit organizations", "non-profit and social services",
                  "philanthropy", "civic & social organization"),
    "hospitality": ("hospitality", "tourism and hospitality", "restaurants",
                    "food & beverages", "food and beverage",
                    "food and beverage services", "food production",
                    "leisure, travel & tourism"),
    "agriculture": ("farming", "agriculture", "ranching", "dairy", "fishery"),
}

_ICP_INDUSTRY_BUCKET = {
    _spelling: _bucket
    for _bucket, _spellings in _ICP_INDUSTRY_SYNONYMS.items()
    for _spelling in _spellings
}


def industry_bucket(value) -> Optional[str]:
    """The sector two industry strings have to share to count as the same.

    None when the string is not one this file recognises — which makes the
    comparison "cannot tell" rather than "does not match", so an unrecognised
    industry never silently decides anything.
    """
    key = str(value or "").strip().lower()
    if not key:
        return None
    if key in _ICP_INDUSTRY_BUCKET:
        return _ICP_INDUSTRY_BUCKET[key]
    # A provider may hand back a longer label than the bucket names ("Software
    # Development, Cloud Computing"). Take the first spelling it contains.
    for spelling, bucket in _ICP_INDUSTRY_BUCKET.items():
        if spelling in key:
            return bucket
    return None


def lead_satisfies(lead: dict, field: str, value) -> Optional[bool]:
    """Does this lead demonstrably match one stated filter?

    True  — it matches, keep it.
    False — it contradicts the filter, drop it.
    None  — the lead does not say, so nothing can be concluded from it.

    Only the caller decides what None means. enforce_icp drops on it, because a
    lead that cannot be shown to match the ICP is not a lead the user asked
    for; but that is a policy about *this* use, not a fact about the row.
    """
    if not value:
        return True

    if field == "industry":
        wanted = industry_bucket(value)
        if wanted is None:
            # We cannot bucket what was asked for, so we cannot judge any row
            # against it. Saying None here means the leg is left refusing,
            # which is the honest outcome rather than a coin flip per row.
            return None
        got = industry_bucket(lead.get("industry"))
        return None if got is None else got == wanted

    if field == "company_size":
        lo, hi = _size_bounds(str(value))
        if lo is None and hi is None:
            return None
        headcount = lead.get("company_headcount")
        if headcount in (None, ""):
            headcount = None
        else:
            try:
                headcount = int(str(headcount).replace(",", "").strip())
            except (TypeError, ValueError):
                headcount = None
        if headcount is not None:
            if lo is not None and headcount < lo:
                return False
            if hi is not None and headcount > hi:
                return False
            return True
        # No headcount, but the band may have come back as a band.
        band = str(lead.get("company_size") or "").strip()
        if band:
            blo, bhi = _size_bounds(band)
            if blo is not None or bhi is not None:
                # Their band has to sit inside the one that was asked for;
                # overlapping is not matching.
                if lo is not None and (blo is None or blo < lo):
                    return False
                if hi is not None and (bhi is None or bhi > hi):
                    return False
                return True
        return None

    if field in ("location", "company_location"):
        kind, resolved = classify_location(str(value))
        if kind == "region":
            return None
        if kind == "country":
            expected = _GL_COUNTRY_NAME.get(resolved)
        elif kind == "state":
            expected = _US_STATE_CODE_TO_NAME.get(resolved, resolved)
        else:
            expected = str(value)
        if not expected:
            return None
        haystack = " ".join(
            str(lead.get(key) or "") for key in ("location", "country", "state", "city")
        ).lower()
        if not haystack.strip():
            return None
        if expected.lower() in haystack:
            return True
        # A country can also be named by its code, and a US state by a lead
        # whose country is the United States.
        if kind == "country" and resolved and re.search(
                rf"(?<![a-z]){re.escape(resolved.lower())}(?![a-z])", haystack):
            return True
        return False

    return None


def enforce_icp(rows: list, params: dict, fields, transform, dropped: list) -> list:
    """Keep only the rows that can be shown to match filters this leg skipped.

    `fields` are the filters the provider had no way to search on, so the rows
    it sent back were never narrowed by them. Each row is read through the
    provider's own transform — the one uniform shape in this file — and kept
    only on a positive match.
    """
    if not rows or not fields:
        return rows

    kept = []
    for row in rows:
        try:
            lead = transform(row)
        except Exception as exc:
            # A transform that cannot read its own row tells us nothing about
            # the ICP, and guessing is what this whole function exists to stop.
            print(f"ICP check: unreadable row ({type(exc).__name__}: {exc}) — dropped")
            continue
        verdicts = {field: lead_satisfies(lead, field, params.get(field))
                    for field in fields}
        if all(verdicts.get(field) is True for field in fields):
            kept.append(row)

    dropped.append(len(rows) - len(kept))
    return kept


def log_empty_leg(provider: str, rows_seen: int, scope) -> None:
    """Say which kind of empty a paging leg ended on.

    Two opposite facts arrive as the same empty page: this provider has nobody
    matching the ICP, and this provider has people but the searcher has been
    shown all of them. The paging legs printed the second for both, so a
    production log read "GetLeads has no one left ... that customer:… has not
    already been shown" on a search whose very next line was `Seen ledger: 0
    person(s)`. That is not a small wording problem: it points the reader at
    the ledger when the answer is the query, and it did so on three legs at
    once for a whole Lithuania run that was actually failing on location.
    """
    if rows_seen:
        print(f"{provider}: all {rows_seen} row(s) it returned had already been "
              f"shown to {scope or 'this searcher'} — the pool for this search "
              "is spent, not empty")
    else:
        print(f"{provider} returned no rows at all for this search — nobody "
              "matches the ICP here, which is the filters rather than the "
              "seen ledger")


def search_seen_scope(request: SearchRequest) -> Optional[str]:
    """The ledger this search reads and writes so nobody is shown twice.

    A campaign names its own. Everything else is scoped to the customer, which
    is the fix for the complaint that has outlived every other one: the
    already-seen list the frontend sends is built from leads the user *saved*,
    so anything shown and skipped was never excluded and came back on the next
    search. The server is the only party that knows what it actually returned.

    It has to be the *user*, though. A ledger keyed on anything coarser hides
    one person's leads from the next; keyed on anything that churns it silently
    empties, and an empty ledger makes a cached page of already-shown people
    look fresh. Both failures read to the user as "it keeps showing me leads I
    have already seen", which is why this insists on a per-user identity and
    takes no ledger at all over a wrong one — see PER_USER_ID_SOURCES.
    """
    if request.campaign_id:
        return request.campaign_id
    try:
        ctx = treg_request_context()
        customer = ctx.get("customer_id")
        source = ctx.get("customer_source")
    except Exception:
        customer, source = None, None
    if not customer or source not in PER_USER_ID_SOURCES:
        return None
    return f"customer:{customer}"


async def record_new_campaign_profiles(campaign_id: str, profiles: list[dict]) -> list[dict]:
    """Atomically claim unseen profiles and return only rows claimed by this call.

    PostgreSQL's ON CONFLICT guard makes concurrent requests for one campaign
    safe: only one request can claim a given person and surface it to the user.
    Profiles without a stable provider ID or profile URL are returned but cannot
    be tracked durably.
    """
    keyed = [(profile, _profile_lead_key(profile)) for profile in profiles]
    trackable = [(profile, key) for profile, key in keyed if key]
    untrackable = [profile for profile, key in keyed if not key]
    if not trackable:
        return untrackable

    values = [{
        "campaign_id": campaign_id,
        "lead_key": key,
        "crustdata_person_id": (str(profile.get("crustdata_person_id"))
                                 if profile.get("crustdata_person_id") is not None else None),
        "profile_url": _profile_url(profile),
        "created_at": datetime.utcnow(),
    } for profile, key in trackable]

    try:
        async with async_session() as session:
            stmt = (pg_insert(CampaignSeenLead)
                    .values(values)
                    .on_conflict_do_nothing(index_elements=["campaign_id", "lead_key"])
                    .returning(CampaignSeenLead.lead_key))
            inserted = set((await session.execute(stmt)).scalars().all())
            await session.commit()
        return [profile for profile, key in keyed if key is None or key in inserted]
    except Exception as e:
        # Availability wins if the seen-ledger DB is temporarily unavailable;
        # the provider-level exclusions still prevent most repeats.
        print(f"WARNING: campaign seen store failed ({e})")
        return profiles

# How long a revealed contact is remembered. Not the search TTL, which is an
# hour, because the two are not the same kind of thing: a page of search results
# should go stale so the next search finds new people, while a revealed email is
# a fact about a person and does not stop being true at 4pm.
#
# Sharing the search TTL meant production paid for the same reveals four times
# over one day — "Cache EXPIRED for hash: …" and then the identical Wiza and
# ContactOut calls for Ash Metry, Guy Arama, Isaac Harmon and the rest, at
# 01:50, 01:56, 16:35 and 17:06. The reveal ledger exists precisely to stop
# that, and an hour-long memory is not a ledger.
REVEAL_CACHE_TTL_SECONDS = 30 * 24 * 3600


async def cache_lookup(search_hash: str, ttl_seconds: int = None):
    """Return the CachedSearch row for a hash, or None. Never raises: a DB outage
    degrades to a live (uncached) fetch instead of failing the whole request.

    `ttl_seconds` overrides the search TTL for callers whose rows are not search
    results — the reveal ledger passes REVEAL_CACHE_TTL_SECONDS. It also bypasses
    SEARCH_CACHE_TTL_SECONDS=0, which is a switch for turning off *search*
    caching and must not quietly turn a paid reveal into a repeat purchase.
    """
    try:
        async with async_session() as session:
            stmt = select(CachedSearch).where(CachedSearch.search_hash == search_hash)
            cached = (await session.execute(stmt)).scalar_one_or_none()
            if not cached:
                return None
            ttl = (max(settings.search_cache_ttl_seconds, 0)
                   if ttl_seconds is None else max(ttl_seconds, 0))
            if ttl == 0:
                return None
            cached_at = cached.updated_at or cached.created_at
            if cached_at and datetime.utcnow() - cached_at > timedelta(seconds=ttl):
                print(f"Cache EXPIRED for hash: {search_hash}")
                return None
            return cached
    except Exception as e:
        print(f"WARNING: cache lookup failed ({e}) — proceeding without cache")
        return None


async def cache_store(search_hash: str, params: dict, raw: list) -> None:
    """Persist a search result; best-effort. Never raises — if the DB is down we
    simply don't cache, rather than failing a search that already succeeded."""
    try:
        async with async_session() as session:
            existing = (await session.execute(
                select(CachedSearch).where(CachedSearch.search_hash == search_hash)
            )).scalar_one_or_none()
            if existing:
                existing.search_params = json.dumps(params)
                existing.results = json.dumps(raw)
                existing.updated_at = datetime.utcnow()
            else:
                session.add(CachedSearch(
                    search_hash=search_hash,
                    search_params=json.dumps(params),
                    results=json.dumps(raw),
                ))
            await session.commit()
    except IntegrityError:
        # Two identical searches raced: both missed the cache, both walked the
        # chain, and the slower one lost the insert. The frontend fires every
        # search twice from different connections, so this is the normal case
        # rather than an exceptional one. The row the winner wrote is the same
        # answer, so this is nothing to warn about — and the warning was noisy
        # enough to look like a real failure in the logs.
        print(f"Cache row for {search_hash[:12]}… already written by a "
              "concurrent identical search")
    except Exception as e:
        print(f"WARNING: cache store failed ({e}) — result not cached")


async def cached_or_fetch(kind: str, params: dict, fetcher) -> tuple[list, bool]:
    """Cache-first wrapper. `fetcher` is an async callable returning a LIST of
    raw dicts (always a list so /debug and /cache/* stay consistent). Returns
    (raw_results, from_cache). The cache key is namespaced by `kind`.

    Caching is best-effort: if the database is unreachable the search still runs
    against Wiza and returns live results (just uncached).
    """
    hashable = {"_kind": kind, **params}
    search_hash = generate_search_hash(hashable)
    print(f"[{kind}] search hash: {search_hash}")

    cached = await cache_lookup(search_hash)
    if cached:
        print(f"[{kind}] cache HIT")
        return json.loads(cached.results), True

    print(f"[{kind}] cache MISS — calling Wiza")
    raw = await fetcher()
    if not isinstance(raw, list):
        raw = [raw] if raw else []

    await cache_store(search_hash, hashable, raw)
    return raw, False


# =============================================================================
# FastAPI App
# =============================================================================

app = FastAPI(
    title="Cache-First Lead Generation Proxy",
    description="Proxy that caches Wiza API results to reduce costs",
    version="6.0.0"
)

# Browser origins allowed to call this API.
#
# It was allow_origins=["*"] with allow_credentials=True, which is not the
# permissive-but-harmless setting it looks like. Starlette cannot send a
# literal "*" alongside credentials — the spec forbids it — so it echoes the
# requesting Origin back instead. The effect is not a wildcard: it is every
# origin individually allowed, *with* credentials, so any page on the web
# could make credentialed requests to this API and read the replies.
#
# Unset, this now keeps the wildcard but drops credentials, which is the form
# the spec actually permits and which no longer blesses arbitrary origins.
# Setting CORS_ALLOWED_ORIGINS to the frontend's origins narrows it to those
# and restores credentials for them.
#
# Worth being honest about the limit: CORS is enforced by browsers and by
# nothing else. It stops a hostile page from reading this API in someone's
# browser; it does not stop a direct request from curl or a script. The thing
# that stops that is require_api_access.
_cors_origins = [o.strip() for o in (settings.cors_allowed_origins or "").split(",")
                 if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins or ["*"],
    allow_credentials=bool(_cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def attach_treg_billing_context(request: Request, call_next):
    """Bind trusted tenant headers once; provider code never accepts model tags."""
    customer_id, customer_source = treg_customer_identity(request)
    token = _treg_request_context.set({
        "customer_id": customer_id,
        "customer_source": customer_source,
        "workspace_id": request.headers.get("X-Workspace-ID"),
        "idempotency_key": request.headers.get("Idempotency-Key"),
    })
    try:
        return await call_next(request)
    finally:
        _treg_request_context.reset(token)


@app.on_event("startup")
async def startup():
    chain = provider_chain()
    prov, degraded = provider_state()
    if degraded:
        preferred = (settings.search_provider or PROVIDER_ORDER[0]).strip().lower()
        print(f"WARNING: SEARCH_PROVIDER={preferred} but no API key is configured "
              f"for it, so it is not in the chain at all.")
        print("Set its key to put that leg back, or leave SEARCH_PROVIDER unset — "
              "it no longer decides the order.")
    if chain:
        print(f"Search chain ({len(chain)}): {', '.join(chain)}")
    else:
        print("WARNING: no provider has a key configured; searches will return "
              "nothing until one is set.")

    try:
        await init_db()
    except Exception as e:
        print(f"WARNING: Database initialization failed: {e}")
        print("App will continue — DB retried on first request.")


@app.get("/health")
async def health_check():
    """Liveness plus the provider chain actually in use.

    The chain is reported because a missing key silently changes which upstream
    serves every search, and each returns a different shape. Without this the
    change is invisible until someone reads the logs or notices the results.
    """
    prov, degraded = provider_state()
    chain = provider_chain()
    preferred = (settings.search_provider or PROVIDER_ORDER[0]).strip().lower()
    return {
        "status": "healthy",
        "search_provider": prov,
        "provider_chain": chain,
        "treg_configured": provider_configured("treg"),
        "degraded": degraded,
        "degraded_reason": (
            f"SEARCH_PROVIDER={preferred} but no API key is configured for it; "
            f"searches are served by {prov}"
        ) if degraded else None,
    }


# ---------------------------------------------------------------------------
# Vendor balances: how much is left on each account, where the vendor says.
#
# The latch above can only say an account already ran dry. An operator wants
# to top up before that, so each vendor that publishes a balance call is asked
# for it here. Every one of these is a free read on the vendor's side.
#
# Rules every reader keeps:
#   * The key travels in a header (Fiber's query string is the one exception,
#     in fiber_org_credits), and nothing here prints a URL, a header or a body,
#     so no key reaches the Railway logs. Only a status code is printed.
#   * Any failure (no key, unreachable, non-200, an unexpected shape) is None,
#     and the panel then shows no number rather than a zero it never read.
#   * Each call has a short timeout and they run together, because the admin
#     panel's own call to /providers/status gives up after 10 seconds.
# ---------------------------------------------------------------------------

BALANCE_TIMEOUT_SECONDS = 6.0
# Crustdata's credits call has been seen taking longer than six seconds. The
# admin panel gives up on /providers/status at ten, and the reads run
# together, so this is as long as any one of them can be given.
BALANCE_TIMEOUT_OVERRIDES = {"crustdata": 8.5}
# A vendor that fails to answer one read keeps showing its last good balance,
# marked with when it was read, for this long rather than going blank.
BALANCE_KEEP_LAST_GOOD_SECONDS = 24 * 3600
# Long enough that a page reload does not ask every vendor again, short enough
# that a top-up shows within the minute.
BALANCE_CACHE_SECONDS = 60
_balance_cache: dict = {}
# Why a vendor's last balance read gave no number, in a few words with no key
# or URL in them ("status 403", "reply had no balance (fields: a, b)"). The
# panel shows it, so a vendor that never reads is not a mystery that needs the
# Railway log to explain.
_balance_notes: dict = {}
# {vendor: (unix time, balance)} for the last read that gave a number.
_balance_last_good: dict = {}


def _balance_note(name: str, text: str) -> None:
    _balance_notes[name] = text[:160]


def _reply_fields(body) -> str:
    if isinstance(body, dict):
        return ", ".join(sorted(str(k) for k in body)[:8]) or "none"
    return type(body).__name__


def _balance_number(value) -> Optional[float]:
    """A count from a vendor body: ints stay ints, numeric strings count."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value) if float(value).is_integer() else float(value)
    if isinstance(value, str):
        try:
            n = float(value.strip().replace(",", ""))
        except ValueError:
            return None
        return int(n) if n.is_integer() else n
    return None


def _balance(remaining, limit=None, resets_on=None, breakdown=None, unit="credits") -> Optional[dict]:
    remaining = _balance_number(remaining)
    breakdown = {k: v for k, v in (breakdown or {}).items() if v is not None} or None
    if remaining is None and not breakdown:
        return None
    return {
        "remaining": remaining,
        "limit": _balance_number(limit) or None,
        "resets_on": resets_on if isinstance(resets_on, str) and resets_on else None,
        "unit": unit,
        "breakdown": breakdown,
    }


async def _balance_fetch(name: str, method: str, url: str, headers: dict,
                         json_body=None):
    """One balance call. Returns (status, parsed JSON or None, raw text).

    Status 0 means it never answered. Only the status or the error's type is
    printed, never the URL or a header.
    """
    try:
        timeout = BALANCE_TIMEOUT_OVERRIDES.get(name, BALANCE_TIMEOUT_SECONDS)
        async with httpx.AsyncClient(timeout=timeout) as client:
            if method == "POST":
                resp = await client.post(url, headers=headers, json=json_body)
            else:
                resp = await client.get(url, headers=headers)
    except httpx.HTTPError as exc:
        print(f"{name} balance unreachable: {type(exc).__name__}")
        _balance_note(name, f"did not answer ({type(exc).__name__})")
        return 0, None, ""
    if resp.status_code != 200:
        print(f"{name} balance status: {resp.status_code}")
        _balance_note(name, f"balance call answered {resp.status_code}")
    try:
        body = resp.json()
    except ValueError:
        body = None
    text = getattr(resp, "text", "")
    return resp.status_code, body, text if isinstance(text, str) else ""


async def _balance_request(name: str, method: str, url: str, headers: dict,
                           json_body=None) -> Optional[dict]:
    """One balance call. Returns the parsed JSON object, or None."""
    status, body, _ = await _balance_fetch(name, method, url, headers, json_body)
    if status != 200:
        return None
    if not isinstance(body, dict):
        _balance_note(name, "balance reply was not JSON")
        return None
    return body


# Names a vendor might give the number that is left, most specific first.
_BALANCE_KEYS = ("credit_balance", "balance", "credits", "available_credits",
                 "remaining_credits", "available", "remaining", "amount")


def _find_balance(obj, depth: int = 0):
    """The first number under a balance-like name, looking one level into
    `data`, `results`, `result`, `wallet` or `account`, and into a balance
    that is itself an object ({"balance": {"credits": 12}})."""
    if not isinstance(obj, dict) or depth > 3:
        return None
    for key in _BALANCE_KEYS:
        if key not in obj:
            continue
        value = obj[key]
        if isinstance(value, dict):
            inner = _find_balance(value, depth + 1)
            if inner is not None:
                return inner
            continue
        n = _balance_number(value)
        if n is not None:
            return n
    for wrapper in ("data", "results", "result", "wallet", "account"):
        inner = _find_balance(obj.get(wrapper), depth + 1)
        if inner is not None:
            return inner
    return None


async def fiber_balance() -> Optional[dict]:
    raw = await fiber_org_credits()
    if not raw:
        return None
    balance = _balance(raw.get("available"), raw.get("max"), raw.get("resets_on"))
    if balance:
        # Carried so /providers/status can keep Fiber's original `credits`
        # object without asking Fiber twice; removed before it is returned.
        balance["_fiber_credits"] = raw
    return balance


async def crustdata_balance() -> Optional[dict]:
    """GET /account/credits: free, 300/min, needs the x-api-version header."""
    if not settings.crustdata_api_key:
        return None
    body = await _balance_request("crustdata", "GET", f"{CRUSTDATA_BASE}/account/credits", {
        "Authorization": f"Bearer {settings.crustdata_api_key}",
        "x-api-version": CRUSTDATA_VERSION,
    })
    account = (body or {}).get("account")
    if not isinstance(account, dict):
        return None
    remaining = account.get("credits")
    # A key with its own monthly limit can 402 while the account still has
    # credit, so the lower of the two is what is really left for this service.
    budget = account.get("api_key_budget")
    key_left = _balance_number(budget.get("remaining_credits")) if isinstance(budget, dict) else None
    acct_left = _balance_number(remaining)
    if key_left is not None and (acct_left is None or key_left < acct_left):
        remaining = key_left
    return _balance(remaining, account.get("recurring_credits"),
                    account.get("recurring_credits_refresh_date"))


async def enrichso_balance() -> Optional[dict]:
    """GET /wallets/balance on the v3 API:
    {"success": true, "data": {"organizationId", "balance", "currency", "asOf"}}.

    The spec takes the key as x-api-key or as a Bearer token. The search sends
    x-api-key with JSON Accept and Content-Type headers, so this does the same,
    and asks once more with a Bearer token if the first is refused. The reply
    is read loosely, because the published shape is a schema, not a sample.
    """
    if not settings.enrichso_api_key:
        return None
    url = f"{ENRICHSO_BASE}/wallets/balance"
    common = {"Accept": "application/json", "Content-Type": "application/json"}
    status, body, _ = await _balance_fetch(
        "enrichso", "GET", url, {**common, "x-api-key": settings.enrichso_api_key})
    if status in (401, 403):
        status, body, _ = await _balance_fetch(
            "enrichso", "GET", url,
            {**common, "Authorization": f"Bearer {settings.enrichso_api_key}"})
    if status != 200:
        return None
    remaining = _find_balance(body)
    if remaining is None:
        _balance_note("enrichso", f"reply had no balance (fields: {_reply_fields(body)})")
        return None
    return _balance(remaining)


async def wiza_balance() -> Optional[dict]:
    """GET /meta/credits: {"credits": {"email_credits", "phone_credits", "export_credits", "api_credits"}}.

    The API spends API credits, so those are the headline; the rest are shown
    beside it because Wiza sells them separately.
    """
    if not settings.wiza_api_key:
        return None
    body = await _balance_request("wiza", "GET", f"{WIZA_BASE}/meta/credits",
                                  {"Authorization": f"Bearer {settings.wiza_api_key}"})
    credits = (body or {}).get("credits")
    if not isinstance(credits, dict):
        return None
    breakdown = {
        "email": _balance_number(credits.get("email_credits")),
        "phone": _balance_number(credits.get("phone_credits")),
        "export": _balance_number(credits.get("export_credits")),
        "api": _balance_number(credits.get("api_credits")),
    }
    headline = breakdown["api"] if breakdown["api"] is not None else breakdown["email"]
    return _balance(headline, breakdown=breakdown)


async def findymail_balance() -> Optional[dict]:
    """GET /api/credits.

    Findymail lists this call but its response is not published in a form we
    could read, so it is parsed loosely: a top-level or `data` number under a
    credit-like name, and any other numbers beside it as a breakdown. Nothing
    is reported unless one of those names is present.
    """
    if not settings.findymail_api_key:
        return None
    body = await _balance_request("findymail", "GET", f"{FINDYMAIL_BASE}/api/credits",
                                  {"Authorization": f"Bearer {settings.findymail_api_key}",
                                   "Accept": "application/json"})
    if not body:
        return None
    data = body.get("data") if isinstance(body.get("data"), dict) else body
    headline = None
    for key in ("credits", "remaining", "available", "balance", "finder_credits"):
        headline = _balance_number(data.get(key))
        if headline is not None:
            break
    breakdown = {k: _balance_number(v) for k, v in data.items()
                 if "credit" in k.lower() and _balance_number(v) is not None}
    if headline is None and not breakdown:
        return None
    return _balance(headline, breakdown=breakdown if len(breakdown) > 1 else None)


# MoltSets documents get_account only on its MCP endpoint, where the account
# comes back as a JSON string inside result.content[0].text. The REST tools
# endpoint the search uses wraps answers in {"status", "results"}.
MOLTSETS_MCP_URL = "https://app.moltsets.com/mcp/"


def _moltsets_account(payload) -> Optional[dict]:
    """The account object from any of MoltSets' wrappers, or None."""
    if not isinstance(payload, dict):
        return None
    if any(k in payload for k in ("token_balance", "credit_balance", "unlimited")):
        return payload
    for key in ("results", "data", "account"):
        found = _moltsets_account(payload.get(key))
        if found:
            return found
    result = payload.get("result")
    if isinstance(result, dict):
        found = _moltsets_account(result)
        if found:
            return found
        for part in result.get("content") or []:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                try:
                    found = _moltsets_account(json.loads(part["text"]))
                except ValueError:
                    continue
                if found:
                    return found
    return None


def _sse_json(text: str):
    """The last JSON object in a text/event-stream reply's data lines."""
    found = None
    for line in (text or "").splitlines():
        if line.startswith("data:"):
            try:
                found = json.loads(line[5:].strip())
            except ValueError:
                continue
    return found


async def coldiq_balance() -> Optional[dict]:
    """GET /v1/me/credits: {balance, usedThisMonth, unlimited, upgrade{state, low_at}}."""
    if not settings.coldiq_api_key:
        return None
    body = await _balance_request("coldiq", "GET", f"{COLDIQ_BASE}/v1/me/credits",
                                  {"Authorization": f"Bearer {settings.coldiq_api_key}",
                                   "Accept": "application/json"})
    if body is None:
        return None
    if body.get("unlimited") is True:
        return {"remaining": None, "limit": None, "resets_on": None, "unit": "credits",
                "breakdown": None, "unlimited": True}
    remaining = _balance_number(body.get("balance"))
    if remaining is None:
        _balance_note("coldiq", f"reply had no balance (fields: {_reply_fields(body)})")
        return None
    return _balance(remaining, breakdown={
        "used_this_month": _balance_number(body.get("usedThisMonth"))})


def _contactout_period() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


async def contactout_balance() -> Optional[dict]:
    """GET /v1/stats?period=YYYY-MM with the `token` header.

    Its prepaid and postpaid answers differ and neither is published in a form
    we could read, so `usage` (or the top level) is read loosely: `remaining`
    is the headline, `quota` the limit, and every other `*_remaining` beside
    it. Only with a direct key: without one ContactOut is paid through Monid.
    """
    if not settings.contactout_api_key:
        return None
    status, body, _ = await _balance_fetch(
        "contactout", "GET", f"{CONTACTOUT_BASE}/v1/stats?period={_contactout_period()}",
        {"token": settings.contactout_api_key, "Accept": "application/json"})
    if status != 200 or not isinstance(body, dict):
        return None
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else body
    remaining = _balance_number(usage.get("remaining"))
    breakdown = {k[: -len("_remaining")]: _balance_number(v) for k, v in usage.items()
                 if k.endswith("_remaining") and _balance_number(v) is not None}
    if remaining is None and not breakdown:
        _balance_note("contactout", f"reply had no remaining credits (fields: {_reply_fields(usage)})")
        return None
    return _balance(remaining, usage.get("quota"), breakdown=breakdown or None)


def _dollars(value, field: str = "") -> Optional[float]:
    """A money amount in dollars from a string or number; *_micro fields are
    micro-USD and *_cents fields cents."""
    n = _balance_number(value)
    if n is None:
        return None
    if field.endswith("_micro"):
        return round(n / 1_000_000, 2)
    if field.endswith("_cents"):
        return round(n / 100, 2)
    return round(float(n), 2)


def _find_money(obj, preferred=("available_micro", "balance_micro", "available", "balance",
                                "available_usd", "balance_usd", "amount"), depth: int = 0):
    """(dollars, field) for the first money-like field, looking into `data`,
    `wallet` and `balance` objects."""
    if not isinstance(obj, dict) or depth > 3:
        return None, None
    for key in preferred:
        if key in obj and not isinstance(obj[key], dict):
            amount = _dollars(obj[key], key)
            if amount is not None:
                return amount, key
    for wrapper in ("data", "wallet", "balance", "account"):
        found = _find_money(obj.get(wrapper), preferred, depth + 1)
        if found[0] is not None:
            return found
    return None, None


async def routergrowth_balance() -> Optional[dict]:
    """GET /v1/wallet: {"currency": "USD", "balance", "reserved", "available",
    "signup_credit": {"left", "expires_at"}}, dollar amounts as decimal strings."""
    if not settings.routergrowth_api_key:
        return None
    body = await _balance_request("routergrowth", "GET", f"{ROUTERGROWTH_BASE}/wallet",
                                  {"Authorization": f"Bearer {settings.routergrowth_api_key}",
                                   "Accept": "application/json",
                                   "X-RouterGrowth-Client": ROUTERGROWTH_CLIENT})
    if body is None:
        return None
    available = _dollars(body.get("available"))
    if available is None:
        available = _dollars(body.get("balance"))
    if available is None:
        _balance_note("routergrowth", f"reply had no balance (fields: {_reply_fields(body)})")
        return None
    signup = body.get("signup_credit") if isinstance(body.get("signup_credit"), dict) else {}
    return _balance(available, breakdown={
        "held_by_running_calls": _dollars(body.get("reserved")),
        "signup_credit": _dollars(signup.get("left")),
    }, unit="usd")


async def treg_balance() -> Optional[dict]:
    """GET /orgs/{org}/balance: integer micro-USD amounts (`*_micro`) with
    display-only USD twins, which are never computed against."""
    if not settings.treg_token:
        return None
    if not settings.treg_org_id:
        _balance_note("treg", "TREG_ORG_ID is not set on the lead service")
        return None
    url = f"{settings.treg_base_url.rstrip('/')}/orgs/{quote(settings.treg_org_id, safe='')}/balance"
    body = await _balance_request("treg", "GET", url, {"X-Treg-Token": settings.treg_token,
                                                       "Accept": "application/json"})
    if body is None:
        return None
    amount, _ = _find_money(body, ("available_micro", "balance_micro", "credit_micro",
                                   "remaining_micro"))
    if amount is None:
        _balance_note("treg", f"reply had no micro-USD balance (fields: {_reply_fields(body)})")
        return None
    held, _ = _find_money(body, ("held_micro", "holds_micro", "in_flight_micro", "reserved_micro"))
    return _balance(amount, breakdown={"held_by_running_calls": held}, unit="usd")


async def monid_balance() -> Optional[dict]:
    """GET /v1/wallet/balance. ContactOut, Apollo and Hunter are paid from
    this one wallet when there is no direct key, so it is what to top up."""
    if not monid_configured():
        return None
    status, body = await monid_call("GET", "/v1/wallet/balance")
    if status != 200 or not isinstance(body, dict):
        _balance_note("monid", f"balance call answered {status}" if status else "did not answer")
        return None
    amount, _ = _find_money(body, ("available_micro", "balance_micro", "available_cents",
                                   "balance_cents", "available", "balance", "balance_usd", "amount"))
    if amount is None:
        _balance_note("monid", f"reply had no balance (fields: {_reply_fields(body)})")
        return None
    return _balance(amount, unit="usd")


# Vendors with no balance call whose ordinary replies sometimes say what is
# left: {vendor: (unix time, remaining)}.
_balance_seen: dict = {}


def balance_seen_in_reply(name: str, payload) -> None:
    if not isinstance(payload, dict):
        return
    for holder in (payload, payload.get("meta"), payload.get("metadata")):
        if not isinstance(holder, dict):
            continue
        for key in ("creditsRemaining", "credits_remaining", "remaining_credits"):
            n = _balance_number(holder.get(key))
            if n is not None:
                _balance_seen[name] = (time.time(), n)
                return


async def getleads_balance() -> Optional[dict]:
    """GetLeads publishes no balance call. Some replies carry creditsRemaining,
    so the last one seen is shown, marked with when it was seen."""
    if not settings.getleads_api_key:
        return None
    seen = _balance_seen.get("getleads")
    if not seen:
        _balance_note("getleads", "GetLeads has no balance call; it shows after a search reports one")
        return None
    balance = _balance(seen[1])
    if balance:
        balance["read_at"] = datetime.fromtimestamp(seen[0], tz=timezone.utc).isoformat()
    return balance


async def moltsets_balance() -> Optional[dict]:
    """The get_account tool, which reports `credit_balance` and `unlimited`.

    Asked on the REST tools endpoint first, with the User-Agent MoltSets needs
    (without it they answer 403 before checking the key), then on the MCP
    endpoint where get_account is documented.
    """
    if not settings.moltsets_api_key:
        return None
    auth = {"Authorization": f"Bearer {settings.moltsets_api_key}",
            "User-Agent": MOLTSETS_USER_AGENT}
    status, body, _ = await _balance_fetch(
        "moltsets", "POST", f"{MOLTSETS_BASE}/get_account",
        {**auth, "Content-Type": "application/json", "Accept": "application/json"},
        json_body={})
    account = _moltsets_account(body) if status == 200 else None
    if account is None:
        rest_note = (f"reply had no balance (fields: {_reply_fields(body)})" if status == 200
                     else _balance_notes.get("moltsets", "no answer"))
        status, body, text = await _balance_fetch(
            "moltsets", "POST", MOLTSETS_MCP_URL,
            {**auth, "Content-Type": "application/json",
             "Accept": "application/json, text/event-stream"},
            json_body={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": "get_account", "arguments": {}}})
        if status == 200:
            account = _moltsets_account(body if body is not None else _sse_json(text))
        if account is None:
            mcp_note = (f"reply had no balance (fields: {_reply_fields(body)})" if status == 200
                        else _balance_notes.get("moltsets", "no answer"))
            _balance_note("moltsets", f"tools: {rest_note}; MCP: {mcp_note}")
            return None
    # REST answers token_balance (-1 when unlimited); the MCP tool's docs say
    # credit_balance. Phone, validation and scrape tokens are separate
    # subscriptions, shown beside the main balance when the account has them.
    main_balance = account.get("token_balance")
    if main_balance is None:
        main_balance = account.get("credit_balance")
    breakdown = {
        "phone": _balance_number(account.get("phone_token_balance")) if account.get("phone_token_allowance") else None,
        "validation": _balance_number(account.get("validation_token_balance")) if account.get("validation_token_allowance") else None,
        "scrape": _balance_number(account.get("scrape_token_balance")) if account.get("scrape_token_allowance") else None,
    }
    breakdown = {k: v for k, v in breakdown.items() if v is not None} or None
    if account.get("unlimited") is True or _balance_number(main_balance) == -1:
        return {"remaining": None, "limit": None, "resets_on": None, "unit": "tokens",
                "breakdown": breakdown, "unlimited": True}
    balance = _balance(main_balance, breakdown=breakdown, unit="tokens")
    if balance is None:
        _balance_note("moltsets", f"account had no token balance (fields: {_reply_fields(account)})")
    return balance


# Every vendor that publishes a balance call, plus GetLeads, read from what its
# replies report. Bytemine publishes none (its replies say only credits_used),
# and Hunter is paid through Monid, so the panel shows only whether they are
# answering.
BALANCE_READERS = {
    "fiber": fiber_balance,
    "crustdata": crustdata_balance,
    "enrichso": enrichso_balance,
    "wiza": wiza_balance,
    "findymail": findymail_balance,
    "moltsets": moltsets_balance,
    "coldiq": coldiq_balance,
    "contactout": contactout_balance,
    "routergrowth": routergrowth_balance,
    "treg": treg_balance,
    "monid": monid_balance,
    "getleads": getleads_balance,
}


async def vendor_balances() -> dict:
    """{vendor: balance} for every vendor with a key and a balance call."""
    now = time.monotonic()
    names = list(BALANCE_READERS)
    stale = [n for n in names if now - _balance_cache.get(n, (-1e9, None))[0] > BALANCE_CACHE_SECONDS]
    if stale:
        for name in stale:
            _balance_notes.pop(name, None)
        results = await asyncio.gather(*(BALANCE_READERS[n]() for n in stale), return_exceptions=True)
        for name, result in zip(stale, results):
            if isinstance(result, Exception):
                print(f"{name} balance failed: {type(result).__name__}")
                _balance_note(name, f"balance read failed ({type(result).__name__})")
                result = None
            if result:
                _balance_last_good[name] = (time.time(), result)
            else:
                # One missed read should not blank a vendor that read fine a
                # moment ago: keep its last good balance, marked with its age.
                kept = _balance_last_good.get(name)
                if kept and time.time() - kept[0] <= BALANCE_KEEP_LAST_GOOD_SECONDS:
                    result = dict(kept[1], read_at=datetime.fromtimestamp(kept[0], tz=timezone.utc).isoformat())
            _balance_cache[name] = (now, result)
    return {n: _balance_cache[n][1] for n in names if _balance_cache.get(n, (0, None))[1]}


@app.get("/providers/status")
async def providers_status(x_admin_key: Optional[str] = Header(default=None)):
    """Which providers are configured, and which are out of credit right now.

    The latches already existed and nothing could read them. A provider that
    runs out of balance is skipped silently: the search still answers, with
    fewer or no contacts, and downstream that reads as a weak ICP rather than
    an empty wallet. The only way to find out was to read the service log and
    notice a line saying it was skipping one.

    Operator-only, like every endpoint behind require_operator. It names which
    suppliers we buy from and which of their accounts are empty, which is not
    a customer's business.

    `out_of_credits` is the live latch. `retry_in_seconds` is what the backoff
    is currently waiting, so a long one means it has been empty a while rather
    than that it was just checked. `since` is wall-clock, so "empty since
    yesterday" survives the backoff doubling.
    """
    require_operator(x_admin_key)
    now_mono = time.monotonic()
    providers = []
    # Everything in the chain, plus any provider that has latched: monid and
    # hunter are reached through a gateway rather than appearing in the order,
    # and an operator still needs to see them run dry.
    names = list(dict.fromkeys(list(PROVIDER_ORDER) + sorted(_exhausted_until.keys())))
    for name in names:
        until = _exhausted_until.get(name, 0.0)
        out = now_mono < until
        providers.append({
            "provider": name,
            "configured": provider_configured(name),
            "out_of_credits": out,
            "retry_in_seconds": int(max(0.0, until - now_mono)) if out else 0,
            "consecutive_empty_checks": _exhausted_streak.get(name, 0),
            "since": (datetime.fromtimestamp(_exhausted_since[name], tz=timezone.utc).isoformat()
                      if out and name in _exhausted_since else None),
        })
    # How much is left, from every vendor that publishes a balance call. Fiber
    # keeps its original `credits` object for the panels already reading it;
    # every vendor with a reading also gets `balance` in one shape.
    balances = {name: dict(b) for name, b in (await vendor_balances()).items()}
    fiber_raw = balances["fiber"].pop("_fiber_credits", None) if "fiber" in balances else None
    for row in providers:
        if row["provider"] in balances:
            row["balance"] = balances[row["provider"]]
        elif row["provider"] == "contactout" and contactout_routed_via_monid():
            # No direct key: ContactOut is paid from the Monid wallet.
            row["balance_via"] = "monid"
        elif row["provider"] in BALANCE_READERS and _balance_notes.get(row["provider"]):
            # Why a vendor that publishes a balance call shows no number.
            row["balance_note"] = _balance_notes[row["provider"]]
        if row["provider"] == "fiber" and fiber_raw:
            row["credits"] = fiber_raw
    # A vendor with a balance call but outside the chain still belongs on the
    # operator's list of accounts to keep topped up.
    listed = {row["provider"] for row in providers}
    for name, balance in balances.items():
        if name not in listed:
            providers.append({"provider": name, "configured": True, "out_of_credits": False,
                              "retry_in_seconds": 0, "consecutive_empty_checks": 0,
                              "since": None, "balance": balance})

    empty = [p["provider"] for p in providers if p["out_of_credits"]]
    return {
        "providers": providers,
        "out_of_credits": empty,
        "any_out_of_credits": bool(empty),
        "chain": provider_chain(),
    }


class TregBudgetRequest(BaseModel):
    daily_cap_micro: Optional[int] = Field(default=None, ge=0)
    status: Optional[str] = None

    @field_validator("status")
    @classmethod
    def validate_status(cls, value):
        if value not in (None, "active", "blocked"):
            raise ValueError("status must be active or blocked")
        return value


def require_billing_admin(provided: Optional[str]) -> None:
    if not settings.billing_admin_key:
        raise HTTPException(status_code=503, detail="Billing administration is not configured")
    if not provided or not hmac.compare_digest(provided, settings.billing_admin_key):
        raise HTTPException(status_code=401, detail="Invalid billing admin key")


def _accepted_api_keys() -> list:
    """The client keys currently accepted, in configuration order."""
    raw = settings.api_access_keys or ""
    return [k.strip() for k in raw.split(",") if k.strip()]


def require_api_access(provided: Optional[str],
                       bearer: Optional[str] = None) -> None:
    """Gate a product endpoint on a client key, when one is configured.

    UNSET MEANS OPEN, which is the opposite of require_operator, and the
    difference is deliberate rather than an inconsistency.

    The operator endpoints had no legitimate caller — the frontend never
    touched them — so locking them by default broke nothing and closed a live
    leak of the contact database. These endpoints are the product: the
    frontend calls every one of them. Defaulting them closed would take the
    app down the moment this deployed, and an outage is not a security
    improvement.

    So enforcement turns on when API_ACCESS_KEYS is set, which lets the key be
    added to Railway and to the frontend together, with no window where the
    app is broken. Until then these stay as open as they are today — and what
    that costs is worth stating plainly: anyone who knows the URL can spend
    the account's provider credits through /search and /enrich.

    Several keys are accepted at once so one can be rotated out while the
    other is still live.
    """
    accepted = _accepted_api_keys()
    if not accepted:
        return

    candidates = []
    if provided:
        candidates.append(provided)
    if bearer and bearer.lower().startswith("bearer "):
        candidates.append(bearer[7:].strip())

    for candidate in candidates:
        for key in accepted:
            # compare_digest on every pair rather than returning on the first
            # match, so the time taken does not depend on which key matched.
            if hmac.compare_digest(candidate, key):
                return
    raise HTTPException(
        status_code=401,
        detail="Missing or invalid API key. Send it as X-API-Key.")


def require_operator(provided: Optional[str]) -> None:
    """Gate an operator-only endpoint on the admin key.

    Fails CLOSED. With no key configured these endpoints answer 503 rather
    than serving whoever asks, and that is the point: they were public, and an
    unset environment variable must not be the thing that keeps them public.

    They are operator tools — the frontend calls none of them — so locking
    them costs the product nothing. What leaving them open cost was concrete,
    and was measured against the live service rather than imagined:

      GET /debug returned 1,222 cached searches to an unauthenticated caller.
      Every cached lead in them carries full_name, work_email, personal_emails,
      mobile_phone, phone_numbers, birth_date, education and experience. That
      is the whole contact database, served to anyone who knows the URL.

      GET /monid/catalog returned the account's email address, username,
      workspace id, API-key fingerprint and key scopes.

      DELETE /cache, DELETE /cache/empty and DELETE /campaigns/{id}/seen let
      any caller destroy the cache and the repeat-lead ledgers.

      GET and POST /diagnostics/provider-filters run real provider searches,
      so an unauthenticated caller could spend the account's credits at will.
    """
    expected = settings.admin_api_key or settings.billing_admin_key
    if not expected:
        raise HTTPException(
            status_code=503,
            detail=("Operator endpoints are disabled. Set ADMIN_API_KEY (or "
                    "BILLING_ADMIN_KEY) and send it in the X-Admin-Key "
                    "header."))
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid admin key")


def require_treg_billing_config() -> None:
    if not settings.treg_token or not settings.treg_org_id:
        raise HTTPException(status_code=503, detail="Treg billing is not configured")


@app.get("/billing/treg/customers/{customer_id}/usage")
async def treg_customer_usage(
    customer_id: str,
    days: int = 30,
    x_billing_admin_key: Optional[str] = Header(default=None),
):
    """Read invoiceable customer usage from Treg's ledger, never its call log."""
    require_billing_admin(x_billing_admin_key)
    require_treg_billing_config()
    customer_id = _valid_treg_meta_value("customer_id", customer_id, required=True)
    days = max(min(days, 366), 1)
    url = (
        f"{settings.treg_base_url.rstrip('/')}/orgs/{quote(settings.treg_org_id, safe='')}"
        f"/usage/by-tag"
    )
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.get(
            url,
            headers={"X-Treg-Token": settings.treg_token},
            params={"key": "customer", "days": days},
        )
    if response.is_error:
        raise _safe_treg_error(response)
    data = response.json()
    attributed = int(data.get("attributed_micro") or 0)
    unattributed = int(data.get("unattributed_micro") or 0)
    total = int(data.get("total_micro") or 0)
    if attributed + unattributed != total:
        raise HTTPException(status_code=502, detail="Treg usage ledger did not reconcile")
    row = next(
        (item for item in data.get("rows", []) if item.get("value") == customer_id),
        {"value": customer_id, "charged_micro": 0, "charged_usd": 0.0, "calls": 0},
    )
    return {
        "customer": row,
        "days": days,
        "ledger_reconciled": True,
        "unattributed_micro": unattributed,
        "unattributed_warning": unattributed != 0,
    }


@app.put("/billing/treg/customers/{customer_id}/budget")
async def set_treg_customer_budget(
    customer_id: str,
    budget: TregBudgetRequest,
    x_billing_admin_key: Optional[str] = Header(default=None),
):
    """Set Treg's advisory daily customer cap or block a customer."""
    require_billing_admin(x_billing_admin_key)
    require_treg_billing_config()
    customer_id = _valid_treg_meta_value("customer_id", customer_id, required=True)
    payload = budget.model_dump(exclude_none=True)
    if not payload:
        raise HTTPException(status_code=422, detail="Provide daily_cap_micro or status")
    url = (
        f"{settings.treg_base_url.rstrip('/')}/orgs/{quote(settings.treg_org_id, safe='')}"
        f"/budgets/customer/{quote(customer_id, safe='')}"
    )
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.put(
            url,
            headers={"X-Treg-Token": settings.treg_token},
            json=payload,
        )
    if response.is_error:
        raise _safe_treg_error(response)
    return response.json()


# =============================================================================
# ICP Parser Endpoint
# =============================================================================

# =============================================================================
# Enrich Endpoint  (Wiza Individual Reveal)
# =============================================================================

# Values a provider or an upstream fallback writes to mean "we don't know",
# which must never be read back as a fact. Anchored and case-insensitive: a real
# company called "NA Consulting" or a person named "Nan" has to survive.
_PLACEHOLDER_RE = re.compile(
    r"(?:unknown|n/?a|not\s*available|not\s*provided|none|null|nil|undefined|"
    r"-{1,3}|\?+|tbd|test|no\s*company|company|placeholder)",
    re.IGNORECASE,
)


# =============================================================================
# Verification, without paying for a reveal
# =============================================================================
#
# The waterfall already ran on every revealed lead, but only there — a reveal
# costs a provider credit, so the only way to have an address checked was to
# buy a reveal for a person the caller already had. Search results came back
# unchecked, and the caller was left to verify them itself or send blind.
#
# Sending blind is what happened. OutReign's own verifier talks to ColdIQ
# directly, so when ColdIQ was paused the search path fell back to DNS, which
# can prove a *domain* accepts mail and can never prove a *mailbox* exists.
# Addresses that did not exist shipped, and the bounce rate they produced spent
# the sending domain's reputation.
#
# So the waterfall gets a door of its own. Fiber, ContactOut and Findymail were
# configured and working the whole time; nothing was asking them.


class VerifyRequest(BaseModel):
    """One address or many. `email` and `emails` are the same request.

    The batch ceiling is enforced in the handler rather than here, because it
    applies to the two fields together and a caller may use both.
    """
    email: Optional[str] = None
    emails: Optional[list[str]] = None


# One vendor round trip is seconds, so a batch runs them side by side. Eight is
# what the paid legs' rate limits tolerate: ContactOut and Fiber both 429 under
# heavier fan-out, and a 429 costs the whole address, not just the attempt.
VERIFY_CONCURRENCY = 8

# Past this a caller should page. The ceiling exists so one request cannot hold
# the pool open long enough to starve searches running beside it.
VERIFY_MAX_BATCH = 100

# Leaves the caller room to do something with the answer. Supabase edge
# functions die at 150s wall clock, and a verdict that arrives after the caller
# is gone was still billed.
VERIFY_DEADLINE_SECONDS = 90


@app.post("/verify")
async def verify_emails(
    request: VerifyRequest,
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    """Verify addresses through the same waterfall a reveal uses.

    Returns `{"results": {address: verdict}}` — keyed, not positional. ColdIQ's
    own bulk verb answers in an array aligned with the inputs, and every caller
    of it has to carry code for the case where the array comes back short and a
    verdict silently shifts onto the wrong address. A map cannot do that.

    `sendable` is the field to read: true to send, false to hold, null when
    nobody could say. An address nobody could answer for is reported as unknown
    rather than as clean — the caller decides what to do with an unproven
    mailbox, and it should get to decide knowing that is what it has.
    """
    require_api_access(x_api_key, authorization)
    addresses = list(request.emails or [])
    if request.email:
        addresses.append(request.email)

    # Dedupe before spending anything: the same address twice in one list is
    # one question, and the cache is keyed on the address anyway.
    queue = list(dict.fromkeys(
        a.strip().lower() for a in addresses if a and a.strip()
    ))
    if not queue:
        raise HTTPException(status_code=422,
                            detail="provide `email` or a non-empty `emails` list")
    if len(queue) > VERIFY_MAX_BATCH:
        raise HTTPException(
            status_code=422,
            detail=f"at most {VERIFY_MAX_BATCH} addresses per request")

    results: dict[str, dict] = {}
    deadline = asyncio.get_running_loop().time() + VERIFY_DEADLINE_SECONDS
    cursor = 0

    async def worker():
        nonlocal cursor
        while cursor < len(queue):
            email = queue[cursor]
            cursor += 1
            # Past the deadline, say so rather than starting a call whose answer
            # arrives after the caller has given up but is billed all the same.
            if asyncio.get_running_loop().time() > deadline:
                results[email] = {"status": "unknown", "sendable": None,
                                  "checked_by": None,
                                  "reason": "verification deadline reached"}
                continue
            try:
                results[email] = await verify_email_address(email)
            except Exception as exc:  # a vendor client should not fail the batch
                print(f"verify {email}: unexpected {type(exc).__name__}: {exc}")
                results[email] = {"status": "unknown", "sendable": None,
                                  "checked_by": None,
                                  "reason": "verification failed"}

    await asyncio.gather(*(worker()
                           for _ in range(min(VERIFY_CONCURRENCY, len(queue)))))

    checked = sum(1 for v in results.values() if v.get("sendable") is not None)
    print(f"verify batch: {checked} of {len(queue)} conclusive")
    return {"results": results}


class EnrichRequest(BaseModel):
    # Accept the common shorthands callers send alongside the canonical names so
    # a `{"profile_url": ...}` / `{"linkedin": ...}` / `{"domain": ...}` body
    # doesn't get its keys dropped and 400 as "provide ...".
    linkedin_url: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices(
            "linkedin_url", "profile_url", "linkedin", "linkedin_profile_url"))
    email: Optional[str] = None
    full_name: Optional[str] = Field(
        default=None, validation_alias=AliasChoices("full_name", "name"))
    company: Optional[str] = None
    company_domain: Optional[str] = Field(
        default=None, validation_alias=AliasChoices("company_domain", "domain"))
    # Bytemine's unlock identifier, carried on every lead its search returns.
    # Unlocking by PID reveals the exact record that was shown, so it cannot
    # resolve to a different person the way a name lookup can.
    bytemine_pid: Optional[str] = Field(
        default=None, validation_alias=AliasChoices("bytemine_pid", "pid"))
    # Opt-in, because a phone is the dearest thing this app can buy: through
    # RouterGrowth the cheapest finder is $0.21875 against $0.01869 for an
    # email, so a page of leads that silently asked for phones would cost
    # about twelve times one that did not. Providers that return a phone
    # alongside the email they were already being paid for still do.
    want_phone: bool = Field(
        default=False,
        validation_alias=AliasChoices("want_phone", "include_phone", "phone"))

    model_config = {"populate_by_name": True}

    # A placeholder is not an identifier, and here it is worse than nothing: it
    # becomes a search filter. Production sent Wiza
    # {"full_name": "Ott Salmar", "company": "Unknown"} — a real person, scoped
    # to a company literally named Unknown, so the reveal could only miss.
    #
    # The string is written upstream because leads.company_name is NOT NULL and
    # the agent needs *something* when a provider returns no company. That is
    # reasonable for a column; it is not an identifier, and this is the one door
    # every reveal goes through, so it is the right place to drop it.
    @field_validator("company", "company_domain", "full_name", "email",
                     "linkedin_url", mode="after")
    @classmethod
    def _drop_placeholders(cls, value):
        if not isinstance(value, str):
            return value
        cleaned = value.strip()
        if not cleaned or _PLACEHOLDER_RE.fullmatch(cleaned):
            return None
        return cleaned


# The reveal ledger. /enrich is the endpoint that spends money per call — a Wiza
# individual_reveal, a ColdIQ find, a Fiber contact-details lookup — and it had
# no protection against being asked the same question twice.
#
# One production hour, one person each:
#
#   Akshat Bhatt    17:12:06   17:25:15   17:34:14
#   Rakibul Rakib   17:31:47   17:33:54
#   Zack Ensign     17:31:48   17:33:55
#   Sewell Mills    17:04:28   17:34:28
#   Mahendra Sethi  17:32:18   17:33:55
#
# Three reveals for one lead, two for four more, all of them paid. The pairs sit
# about two minutes apart, so this is the client re-enriching rather than a
# double dispatch — which is why waiting on a lock is not enough on its own and
# the answer has to be remembered.
_enrich_locks: dict[str, dict] = {}


def enrich_identity_key(request: EnrichRequest) -> str:
    """One key for one person, however the caller named them."""
    identity = {
        "linkedin": linkedin_identity(request.linkedin_url or "") or None,
        "email": (request.email or "").strip().lower() or None,
        "name": (request.full_name or "").strip().lower() or None,
        "domain": domain_host(request.company_domain or "") or None,
        "company": (request.company or "").strip().lower() or None,
        "pid": request.bytemine_pid or None,
    }
    return generate_search_hash({"_kind": "enrich", **identity})


@app.post("/enrich")
async def enrich_lead(
    request: EnrichRequest,
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    """Reveal one lead once, and remember the answer.

    Concurrent duplicates share the first reveal; a repeat minutes later is
    served from the reveal ledger. Both are the same question, and every
    provider on this path bills per answer.
    """
    require_api_access(x_api_key, authorization)
    key = enrich_identity_key(request)

    stored = await cache_lookup(key, REVEAL_CACHE_TTL_SECONDS)
    if stored:
        try:
            remembered = json.loads(stored.results)
        except ValueError:
            remembered = None
        if isinstance(remembered, list) and remembered:
            print("Lead already revealed — returning that reveal rather than "
                  "paying for it again")
            return remembered[0]

    entry = _enrich_locks.setdefault(key, {"lock": asyncio.Lock(), "waiters": 0,
                                           "result": None})
    entry["waiters"] += 1
    try:
        async with entry["lock"]:
            if entry["result"] is not None:
                print("An identical reveal was already running — returning its "
                      "result rather than paying twice")
                return entry["result"]
            result = await reveal_lead(request)
            entry["result"] = result
            # Only a reveal that found something is worth remembering; a miss
            # should be retried, because the provider that missed may not be the
            # one asked next time.
            if (result or {}).get("lead", {}).get("business_email"):
                await cache_store(key, {"_kind": "enrich"}, [result])
            return result
    finally:
        entry["waiters"] -= 1
        if entry["waiters"] <= 0:
            _enrich_locks.pop(key, None)


async def reveal_lead(request: EnrichRequest):
    """
    Enrich a single lead, trying each configured provider in turn.

    Each provider reveals from the identifier its own search hands back, so the
    order follows what the lead is carrying rather than a fixed preference: a
    Bytemine PID unlocks the exact record that was shown, a LinkedIn URL goes to
    Crustdata, ColdIQ takes a LinkedIn URL or a name paired with a company, and
    anything left (email-only) falls through to the Wiza reveal, which accepts
    the widest set of identifiers.

    Whichever provider answers, the email it returns is verified through ColdIQ
    before this returns — see verify_revealed_lead. The verdict rides on the lead
    as `email_verification`; a bad address is flagged, never dropped.
    """
    chain = provider_chain()

    # Bytemine reveal: unlock by PID when the lead came from its search,
    # otherwise match on whatever identifier we do have.
    if "bytemine" in chain:
        record = {}
        try:
            if request.bytemine_pid:
                record = await bytemine_unlock(request.bytemine_pid)
            elif request.linkedin_url or request.email:
                record = await bytemine_enrich({
                    "linkedin": request.linkedin_url,
                    "email": request.email,
                    "firstName": (request.full_name or "").split(" ")[0] or None,
                    "lastName": " ".join((request.full_name or "").split(" ")[1:]) or None,
                    "companyDomain": request.company_domain,
                    "companyName": request.company,
                })
        except HTTPException as exc:
            # A reveal that fails at one provider should still be attempted at
            # the next — the lead is the same person either way.
            print(f"Bytemine reveal failed ({exc.status_code}); trying next provider")
            record = {}
        if record:
            lead = await verify_revealed_lead(transform_bytemine_unlocked(record), "bytemine")
            return {
                "success": True,
                "provider": "bytemine",
                "enrichment_status": "complete" if lead.get("business_email") else "no_email",
                "email_verification": lead["email_verification"],
                "lead": lead,
            }

    # Crustdata reveal path: fast, single call, keyed on the LinkedIn URL that
    # Crustdata-sourced leads carry.
    if "crustdata" in chain and request.linkedin_url:
        try:
            person = await crustdata_person_enrich(request.linkedin_url)
        except HTTPException as exc:
            print(f"Crustdata reveal failed ({exc.status_code}); falling through to Wiza")
            person = {}
        if person:
            lead = await verify_revealed_lead(transform_crustdata_enrich(person), "crustdata")
            return {
                "success": True,
                "provider": "crustdata",
                "enrichment_status": "complete" if lead.get("business_email") else "no_email",
                "email_verification": lead["email_verification"],
                "lead": lead,
            }
        # No Crustdata match — fall through with whatever identifiers we have.

    # Treg's routed enrichment fans out across its lead-gen catalog and returns
    # the provider it selected. It remains one leg in our outer waterfall.
    if "treg" in chain and (
        request.linkedin_url
        or request.email
        or (request.full_name and request.company_domain)
    ):
        payload = {
            "linkedin_url": request.linkedin_url,
            "email": request.email,
            "full_name": request.full_name,
            "domain": request.company_domain,
        }
        try:
            result = await treg_call(
                "treg.people.enrich",
                {k: v for k, v in payload.items() if v},
                "lead-enrich",
            )
            output = result.get("output") if isinstance(result, dict) else None
            person = output if isinstance(output, dict) else {}
        except HTTPException as exc:
            print(f"Treg reveal failed ({exc.status_code}); trying next provider")
            if not any(provider in chain for provider in ("coldiq", "wiza")):
                raise
            person = {}
        if person and any(person.values()):
            lead = transform_treg_person(person)
            lead = await verify_revealed_lead(lead, "treg")
            return {
                "success": True,
                "provider": "treg",
                "treg_served_by": (result.get("_treg") or {}).get("served_by"),
                "enrichment_status": "complete" if lead.get("business_email") else "no_email",
                "email_verification": lead["email_verification"],
                "lead": lead,
            }

    # ColdIQ reveal: its own managed waterfall behind one call, keyed on the
    # LinkedIn URL or the name + company its search hands back. Reached whether
    # or not the lead came from ColdIQ — a reveal is about the person, not about
    # which index found them.
    # RouterGrowth sits ahead of every leg that bills whether or not it finds
    # the person: contact.find is charged only on a match, so trying it on a
    # lead that will miss costs nothing. It sits *behind* the Bytemine PID
    # unlock and the Crustdata LinkedIn lookup on purpose — those resolve the
    # exact record that was shown, where a name-and-domain lookup could in
    # principle land on a different person of the same name at the same
    # company. Precision first, then price.
    if "routergrowth" in chain and request.full_name and request.company_domain:
        contact = await routergrowth_reveal(request)
        if contact.get("email"):
            lead = await verify_revealed_lead({
                "contact_name": request.full_name,
                "business_email": contact["email"],
                "company_name": contact.get("company_name") or request.company,
                "company_domain": request.company_domain,
                "phone": contact.get("phone"),
                "phone_type": classify_phone_type(contact.get("phone_type")),
                "linkedin_url": request.linkedin_url,
                # Their own word on whether the person still works there.
                # Carried rather than acted on: this file flags a lead, it
                # does not drop one.
                "employment_verified": contact.get("employment_verified"),
                "provider": "routergrowth",
            }, "routergrowth")
            return {
                "success": True,
                "provider": "routergrowth",
                "enrichment_status": "complete",
                "email_verification": lead["email_verification"],
                "lead": lead,
            }

    if "coldiq" in chain and (
        request.linkedin_url
        or request.email
        or (request.full_name and (request.company or request.company_domain))
    ):
        try:
            lead = await coldiq_reveal(request)
        except HTTPException as exc:
            print(f"ColdIQ reveal failed ({exc.status_code}); falling through to Wiza")
            lead = {}
        # An emailless ColdIQ hit is not worth ending the chain on while Wiza is
        # still there to try — the point of a reveal is the address.
        if lead and (lead.get("business_email")
                     or (lead.get("contact_name") and "wiza" not in chain)):
            lead = await verify_revealed_lead(lead, "coldiq")
            return {
                "success": True,
                "provider": "coldiq",
                "enrichment_status": "complete" if lead.get("business_email") else "no_email",
                "email_verification": lead["email_verification"],
                "lead": lead,
            }

    # MoltSets first among the direct reveals: one token, nothing on a miss,
    # and the address comes back already graded A-F for send safety. It takes
    # either a LinkedIn URL or a name plus a domain, so it covers both shapes
    # a reveal arrives in.
    #
    # Phones are not asked for here. Their mobile lookup spends a *phone
    # token* — 10 to 250 a month depending on plan, against effectively
    # unlimited email tokens — so routine reveals would drain the month's
    # allowance in a day. The legs below still return phone numbers, and a
    # reveal that found only an email falls through to them.
    moltsets_domain = request.company_domain or (
        request.company if request.company and looks_like_domain(request.company)
        else None)
    if "moltsets" in chain and (
        request.linkedin_url or (request.full_name and moltsets_domain)
    ):
        contact = await moltsets_reveal(
            linkedin_url=request.linkedin_url,
            name=request.full_name,
            domain=moltsets_domain)
        if contact.get("email"):
            lead = await verify_revealed_lead({
                "contact_name": contact.get("name") or request.full_name,
                "business_email": contact["email"],
                "job_title": contact.get("job_title"),
                "company_name": contact.get("company_name") or request.company,
                "company_domain": (contact.get("company_domain")
                                   or request.company_domain),
                "linkedin_url": contact.get("linkedin_url") or request.linkedin_url,
                "provider": "moltsets",
            }, "moltsets")
            return {
                "success": True,
                "provider": "moltsets",
                "enrichment_status": "complete",
                "email_verification": lead["email_verification"],
                "lead": lead,
            }

    # Fiber reveals from a LinkedIn URL and grades the address while it is at
    # it: an email that comes back `valid` has already passed deliverability
    # verification upstream, which is the check ColdIQ cannot currently run.
    # Work emails only — this is B2B outbound, and a personal address costs more
    # and is worth less.
    # Phones are asked for even though they cost more than an email alone. This
    # leg returns early on a hit, so a reveal without them would quietly drop
    # the phone number Wiza would have supplied for the same lead — a cheaper
    # call that makes the product worse is not cheaper.
    if "fiber" in chain and request.linkedin_url:
        contact = await fiber_reveal(request.linkedin_url, want_phone=True)
        if contact.get("email"):
            lead = await verify_revealed_lead({
                "contact_name": contact.get("name") or request.full_name,
                "business_email": contact["email"],
                "company_name": request.company,
                "company_domain": request.company_domain,
                "phone": contact.get("phone"),
                "phone_type": classify_phone_type(contact.get("phone_type")),
                "linkedin_url": request.linkedin_url,
                "provider": "fiber",
            }, "fiber")
            return {
                "success": True,
                "provider": "fiber",
                "enrichment_status": "complete",
                "email_verification": lead["email_verification"],
                "lead": lead,
            }

    # ContactOut reveals from a LinkedIn URL and, when work emails are asked
    # for by name, runs its own real-time verification first — so the address
    # arrives already graded, the way Fiber's does. Phones come from the same
    # call: this leg returns early on a hit, and a cheaper reveal that silently
    # drops the phone number the next leg would have found is not cheaper.
    #
    # Two endpoints, cheapest first. A LinkedIn URL goes to their contact-info
    # call, which costs an email credit. Everything else — a name and a
    # company, which is how most reveals in this product actually arrive —
    # goes to their people-enrich call, which costs a search credit on top.
    # Gating the whole leg on a URL, as this did, meant the name-and-company
    # reveals never reached ContactOut at all.
    if "contactout" in chain and (
        request.linkedin_url
        or request.email
        or (request.full_name and (request.company or request.company_domain))
    ):
        if request.linkedin_url:
            contact = await contactout_reveal(request.linkedin_url, want_phone=True)
        else:
            contact = await contactout_enrich(request)
        if contact.get("email"):
            lead = await verify_revealed_lead({
                "contact_name": contact.get("name") or request.full_name,
                "business_email": contact["email"],
                "company_name": request.company,
                "company_domain": request.company_domain,
                "phone": contact.get("phone"),
                "phone_type": classify_phone_type(contact.get("phone_type")),
                "linkedin_url": request.linkedin_url,
                "provider": "contactout",
            }, "contactout")
            return {
                "success": True,
                "provider": "contactout",
                "enrichment_status": "complete",
                "email_verification": lead["email_verification"],
                "lead": lead,
            }

    # Findymail last before Wiza, and worth reaching even when everything above
    # failed: it is charged only on a found email, so a miss here costs nothing.
    # It is also the natural partner to a ColdIQ lead, which can arrive as
    # nothing but a LinkedIn URL — that URL is exactly what
    # /api/search/business-profile takes.
    findymail_domain = findymail_domain_for(request.company_domain, request.company)
    if "findymail" in chain and (
        request.linkedin_url or (request.full_name and findymail_domain)
    ):
        contact = await findymail_find_email(
            linkedin_url=request.linkedin_url,
            name=request.full_name,
            domain=findymail_domain)
        if contact.get("email"):
            lead = await verify_revealed_lead({
                "contact_name": contact.get("name") or request.full_name,
                "business_email": contact.get("email"),
                "company_domain": domain_host(contact.get("domain") or "") or None,
                "company_name": request.company,
                "linkedin_url": request.linkedin_url,
                "provider": "findymail",
            }, "findymail")
            return {
                "success": True,
                "provider": "findymail",
                "enrichment_status": "complete",
                "email_verification": lead["email_verification"],
                "lead": lead,
            }

    if "wiza" not in chain:
        raise HTTPException(status_code=404, detail="No configured provider could enrich this lead")

    headers = {
        "Authorization": f"Bearer {settings.wiza_api_key}",
        "Content-Type": "application/json",
    }

    # Build the individual_reveal payload — Wiza accepts any one identifier.
    # Wiza's field for the LinkedIn URL is `profile_url` (not `linkedin_url`);
    # sending the wrong key left the reveal with no identifier and Wiza 400'd.
    if request.linkedin_url:
        reveal_data = {"profile_url": request.linkedin_url}
    elif request.email:
        reveal_data = {"email": request.email}
    elif request.full_name and (request.company or request.company_domain):
        reveal_data = {"full_name": request.full_name}
        if request.company:
            reveal_data["company"] = request.company
        if request.company_domain:
            reveal_data["domain"] = request.company_domain
    else:
        raise HTTPException(
            status_code=400,
            detail="Provide linkedin_url, email, or full_name + company/domain"
        )

    body = {
        "individual_reveal": reveal_data,
        "enrichment_level": "partial",
    }

    # A reveal this request already paid for and could not wait out. Wiza
    # charges on *start*, so the 504 below used to throw away a purchase: the
    # user retried, a second reveal was bought for the same person, and
    # production shows the same names revealed again and again. Resuming costs
    # nothing and is usually already finished by now.
    pending_key = enrich_identity_key(request)
    resumed = _wiza_pending_reveals.get(pending_key)

    print(f"Wiza individual reveal request: {json.dumps(body)}"
          if not resumed else
          f"Wiza reveal {resumed} was already bought for this lead — resuming it "
          "rather than paying for another")

    async with httpx.AsyncClient(timeout=60.0) as client:
        if resumed:
            reveal_id = resumed
        else:
            # Start the reveal
            start_resp = await client.post(
                f"{WIZA_BASE}/individual_reveals",
                headers=headers,
                json=body,
            )
            print(f"Wiza reveal start status: {start_resp.status_code} {start_resp.text[:200]}")

            if start_resp.status_code == 429:
                raise HTTPException(status_code=429, detail="Wiza rate limit — try again in a moment")
            if start_resp.status_code not in (200, 201):
                raise HTTPException(
                    status_code=start_resp.status_code,
                    detail=f"Wiza enrich error: {start_resp.text}",
                )

            reveal_id = start_resp.json().get("data", {}).get("id")
            if not reveal_id:
                raise HTTPException(status_code=500, detail="Wiza returned no reveal ID")
            # Remembered before polling, not after. If this request runs out of
            # budget the reveal is already bought and still finishing, and the
            # next attempt has to resume it rather than buy another.
            _wiza_pending_reveals[pending_key] = reveal_id
            while len(_wiza_pending_reveals) > WIZA_PENDING_REVEAL_CAP:
                _wiza_pending_reveals.pop(next(iter(_wiza_pending_reveals)))

        # Poll to a wall-clock deadline, not a poll count.
        #
        # Twenty polls at three seconds is a minute of sleeping before the
        # request time is counted, and it runs on top of every leg that came
        # before it. Production reached "Wiza reveal poll #20: status=resolving"
        # and the platform gateway killed the request — the caller got an opaque
        # 504 with no body, after Wiza had already been charged for the reveal.
        #
        # A deadline cannot overrun the way a poll count can when each poll is
        # slow, and this one leaves the rest of the enrich room inside a
        # sixty-second gateway.
        attempt = 0
        deadline = time.monotonic() + WIZA_REVEAL_BUDGET_SECONDS
        while time.monotonic() < deadline:
            attempt += 1
            await asyncio.sleep(3.0)
            poll_resp = await client.get(
                f"{WIZA_BASE}/individual_reveals/{reveal_id}",
                headers=headers,
            )
            if poll_resp.status_code not in (200, 201):
                break
            data = poll_resp.json().get("data", {})
            print(f"Wiza reveal poll #{attempt}: status={data.get('status')}")
            if data.get("is_complete") or data.get("status") in ("finished", "failed"):
                contact = {k: v for k, v in data.items()
                           if k not in ("id", "status", "is_complete", "enrichment_level",
                                        "email_credits", "phone_credits", "export_credits", "api_credits")}
                # Finished, so it is no longer owed to anyone.
                _wiza_pending_reveals.pop(pending_key, None)
                lead = await verify_revealed_lead(transform_reveal_contact(contact), "wiza")
                return {
                    "success": True,
                    "provider": "wiza",
                    "enrichment_status": "complete" if data.get("status") != "failed" else "failed",
                    "email_verification": lead["email_verification"],
                    "lead": lead,
                }

        # The reveal is bought and will finish. It stays in
        # _wiza_pending_reveals, so asking for this lead again resumes this
        # reveal instead of buying a second one — which is what production was
        # doing every time a user retried.
        raise HTTPException(
            status_code=504,
            detail=f"Wiza reveal {reveal_id} did not finish within "
                   f"{int(WIZA_REVEAL_BUDGET_SECONDS)}s — it is still resolving "
                   "and asking again will pick it up rather than re-charge")


async def _llm_parse_icp(text: str) -> dict:
    """Parse an ICP via the Anthropic API. Raises on any API/parse error so the
    caller can fall back to the rule-based parser. Requires anthropic_api_key.
    """
    client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)

    prompt = f"""You are an ICP (Ideal Customer Profile) parser for a B2B lead generation platform powered by Wiza.

Parse the following description into structured search filters. Return ONLY valid JSON (omit fields not mentioned):

{{
  "job_title": "string — e.g. CTO, VP of Sales",
  "departments": ["array — e.g. Engineering, Sales, Marketing, Finance, Product, HR, Legal, Operations"],
  "seniority": "one of: entry, junior, senior, manager, director, vp, c_suite, owner, founder",
  "location": "city, state, or country — e.g. New York, California, United States",
  "company_location": "company HQ location",
  "company": "specific company name if mentioned",
  "company_domain": "company domain e.g. acme.com",
  "company_size": "one of: 1-10, 11-50, 51-200, 201-500, 501-1000, 1001-5000, 5001-10000, 10001+",
  "industry": "lowercase industry from Wiza's vocabulary e.g. computer software, financial services, hospital & health care",
  "technologies": ["tech stack strings e.g. Salesforce, HubSpot, AWS"],
  "keywords": "additional search terms",
  "intent_topics": ["buyer intent — only from: Funding, IPO, Mergers, Investment"],
  "revenue_min": integer in USD,
  "revenue_max": integer in USD,
  "job_change_days": integer e.g. 90 if recently changed jobs is mentioned
}}

ICP Description: {request.text}

Return only the JSON object, no explanation, no markdown fences."""

    message = await client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = "".join(
        block.text for block in message.content
        if getattr(block, "type", None) == "text"
    ).strip()
    return extract_json_object(raw)


@app.post("/parse-icp")
async def parse_icp(
    request: ICPParseRequest,
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    """Parse a plain-English ICP description into structured Wiza search filters.

    Rule-based by default — deterministic, instant, and free (no API credits).
    When USE_LLM_PARSER is enabled and an Anthropic key is set, the LLM also runs
    and fills any fields the rules didn't capture; if it errors (e.g. no credits)
    the rule-based result is used unchanged.
    """
    require_api_access(x_api_key, authorization)
    filters = heuristic_parse_icp(request.text)

    if settings.use_llm_parser and settings.anthropic_api_key:
        try:
            llm = await _llm_parse_icp(request.text)
            for k, v in llm.items():
                if v not in (None, "", []) and k not in filters:
                    filters[k] = v
        except Exception as e:
            print(f"ICP parser: LLM booster skipped, using rule-based result ({e})")

    # Drop a bare keyword fallback if the rules (or LLM) found real filters —
    # but never drop a term the taxonomy cannot express. For "AI SaaS" the
    # keyword *is* the query, and discarding it here left industry=computer
    # software as the entire search.
    if (len(filters) > 1 and filters.get("keywords") == request.text
            and not semantic_terms_in(request.text)):
        filters.pop("keywords", None)

    return {"success": True, "filters": filters}


# =============================================================================
# Search Endpoint
# =============================================================================

STRUCTURED_FIELDS = {
    "job_title", "departments", "seniority", "location", "company_location",
    "company", "company_domain", "company_size", "industry", "technologies",
    "keywords", "intent_topics", "revenue_min", "revenue_max", "job_change_days",
}

SEARCH_CONTROL_FIELDS = {
    "cursor", "campaign_id", "exclude_profiles", "refresh", "allow_broad_search",
}


async def resolve_search_params(request: SearchRequest) -> dict:
    """Turn a SearchRequest into concrete Wiza params.

    If only a natural-language `query` was provided, parse it into structured
    filters via the ICP parser (falling back to a keyword search). Shared by
    /search, /prospects/preview and /company/search.
    """
    params = {
        k: v for k, v in request.model_dump().items()
        if k not in SEARCH_CONTROL_FIELDS and v is not None and v != "" and v != []
    }
    print(f"=== SEARCH REQUEST ===\nFiltered params: {params}")

    raw_query = params.pop("query", None)

    # The frontend search box sends its text as `keywords`, not `query`. When
    # `keywords` is the only input, treat it as a natural-language query so domain
    # detection and ICP parsing run — otherwise a bare domain like "workflows.io"
    # stays a job_title keyword match and never reaches the company path.
    if not raw_query and params.get("keywords") and not any(
        params.get(fld) for fld in STRUCTURED_FIELDS if fld != "keywords"
    ):
        raw_query = params.pop("keywords")

    # The sentence is retained, always.
    #
    # It used to be popped and then only used when no structured field was set —
    # which is never, because the frontend parses the query into filters before
    # sending and ships both. So the words the user actually typed were dropped
    # on the floor, and every search with the same coarse filters became the
    # same search: identical params, identical cache key, identical rows for the
    # cache's whole hour. Three different sentences about three different
    # segments returned the same people because by this point they were the same
    # request.
    #
    # It stays as `semantic_query`, separate from `keywords`: keywords are a
    # filter the user stated, this is the original phrasing the structured
    # filters were derived from. Crustdata searches it; providers that cannot
    # step aside — see build_bytemine_filters.
    if raw_query and any(params.get(f) for f in STRUCTURED_FIELDS):
        # Only when the sentence describes the buyer. Crustdata ranks on this
        # semantically, so a sales pitch pulls back people whose profiles look
        # like the pitch — which is the seller, not the buyer.
        #
        # Production: "I am selling a website to car showrooms ... modern, fast
        # and responsive ... SEO ..." returned a "Website Designer", a "Showit
        # Website Designer for female entrepreneurs", and an SEO consultant
        # headlined "Ranking is vanity. Sales is sanity." Ten of them — and the
        # already-seen list filled up with ukwebsitedesign, silverwebsites and
        # chrismcelroyseo. The search worked exactly as asked and returned the
        # user's own competitors.
        #
        # Nothing is lost by dropping it: the structured filters the sentence
        # was parsed into are in this request already, and the segment terms
        # below are recovered from the same sentence.
        described = icp_sentence(raw_query)
        if described:
            params["semantic_query"] = described
            print(f"Retaining semantic query alongside structured filters: {described!r}")
        else:
            print("Sentence reads as a sales pitch rather than a description of "
                  "the buyer — not ranking on it")

        # Retaining the sentence only helps the one provider that reads it.
        # Crustdata searches semantic_query; every other leg sees the structured
        # filters and nothing else. So "Founders at B2B AI SaaS companies" went
        # out as job_title=Founder + industry=computer software, and when
        # Crustdata returned nothing — which is most searches — what the user
        # actually saw was any founder at any small software company anywhere.
        # The AI part of their ICP was never applied to a single lead they were
        # shown.
        #
        # The frontend does its own parsing and sends no keywords, so the
        # backend parser below (which keeps these terms — see the comment in
        # parse_icp) never runs. Recover them here.
        #
        # They are NOT promoted to `keywords`. That field means "a criterion the
        # user stated", and a provider with no free-text field refuses the whole
        # search rather than drop one — build_wiza_filters does exactly that. A
        # term lifted out of the sentence has not been stated separately; it has
        # the same provenance as semantic_query and gets the same treatment, so
        # it narrows the providers that can express it and sidelines nobody.
        if not params.get("keywords"):
            terms = semantic_terms_in(raw_query)
            if terms:
                params["semantic_keywords"] = " ".join(terms)
                print("Recovered segment terms the structured filters dropped: "
                      f"{params['semantic_keywords']!r}")

    # An industry nobody has a field for is a search term, not a filter.
    #
    # The frontend's parser invents segment names — "Beauty & Wellness", "Salon
    # & Spa", "Events" — that are in no provider's taxonomy. Each leg then
    # correctly refuses a filter it cannot express, and because they all refuse
    # the same one the user gets an empty page for every salon search: eight
    # providers, all of them right, nothing found.
    #
    # Refusing is the correct answer to "express this or step aside" and the
    # wrong answer to this. The term is not dropped — that would silently
    # broaden the ICP, which is what the refusal exists to prevent — it moves to
    # the free-text side, where GetLeads matches it against company descriptions
    # and Fiber against headlines and summaries. "Salon" is a good filter there;
    # it is only a bad enum value.
    if params.get("industry") and not industry_is_expressible(params["industry"]):
        demoted = str(params.pop("industry")).strip()
        existing = params.get("semantic_keywords")
        params["semantic_keywords"] = (
            f"{existing} {demoted}".strip() if existing else demoted)
        print(f"No provider has an industry field for {demoted!r} — searching it "
              f"as free text instead of refusing every leg")

    if raw_query and not any(params.get(f) for f in STRUCTURED_FIELDS):
        parsed_filters: dict = {}
        # The rule-based parser is free and deterministic — always run it. The
        # LLM booster inside parse_icp only fires when enabled + an Anthropic key
        # is set, so this is safe without one (and is the whole point of #5).
        try:
            print(f"Auto-parsing query: {raw_query}")
            icp_result = await parse_icp(ICPParseRequest(text=raw_query))
            parsed_filters = icp_result.get("filters", {})
            print(f"ICP parser returned: {parsed_filters}")
        except Exception as e:
            print(f"WARNING: ICP parser failed ({e}) — falling back to keyword search")

        for k, v in parsed_filters.items():
            if v is not None and v != "" and v != []:
                params[k] = v

        if not any(params.get(f) for f in STRUCTURED_FIELDS):
            # Parser gave us nothing (often because it's offline). A bare domain
            # in the query is unambiguous — route it to company_domain (which
            # build_wiza_filters turns into a job_company match) rather than
            # dumping the whole query into keywords -> job_title, which rarely
            # matches anything.
            domain = find_domain_in_text(raw_query)
            if domain:
                print(f"ICP parse yielded no filters — routing domain '{domain}' to company_domain")
                params["company_domain"] = domain
            else:
                print("ICP parse yielded no filters — using raw query as keyword search")
                params["keywords"] = raw_query

        print(f"Final params: {params}")

    return params


def enforce_crustdata_search_scope(params: dict, allow_broad_search: bool) -> None:
    """Reject the unsafe endpoint of the old progressive fallback.

    The caller may still intentionally perform a title-only search, but it must
    say so. This converts silent ICP broadening into a visible 422 response.
    """
    narrowing_fields = {
        "company", "company_domain", "location", "company_location",
        "company_size", "industry", "seniority", "keywords", "departments",
        "technologies", "intent_topics", "revenue_min", "revenue_max",
        "job_change_days",
        # The user's sentence narrows a title-only search through Crustdata's
        # semantic ranking, so it counts as a narrowing filter here.
        "semantic_query",
    }
    if params.get("job_title") and not any(params.get(k) for k in narrowing_fields):
        if not allow_broad_search:
            raise HTTPException(
                status_code=422,
                detail=("Refusing a title-only Crustdata search because it can silently broaden "
                        "the requested ICP. Retain at least one narrowing filter or set "
                        "allow_broad_search=true for a deliberate title-only search."),
            )

    unsupported = [
        field for field in (
            "departments", "technologies", "intent_topics", "revenue_min",
            "revenue_max", "job_change_days", "signals",
        )
        if params.get(field)
    ]
    if unsupported:
        # ProviderUnsupported, not HTTPException. Refusing to drop a filter is
        # right; reporting it as a broken leg is not. The chain reads an
        # exception here as "crustdata:error" and, when every other leg has also
        # stepped aside, re-raises the first failure — so a search for a
        # technology Wiza can express could surface as a Crustdata error. This
        # is the same "step aside" the rest of the file uses.
        raise ProviderUnsupported(
            ", ".join(unsupported),
            "Crustdata has no field for these",
        )


# Identical searches arriving together used to walk the chain twice.
#
# The frontend dispatches every search from two connections a few hundred
# milliseconds apart. Both miss the cache, because neither has finished writing
# it yet, so both walk the whole chain: two Wiza prospect lists created for one
# search (ids 5333148 and 5333149 in the same second), two GetLeads pages, two
# of everything that bills per record. The cache was never the wrong idea, it
# just cannot help a request that has not finished yet.
#
# So the second one waits. When it gets through, the first has written the
# cache and it returns from there — no provider is called twice for one search.
# A refresh or a campaign search deliberately bypasses the cache, so those still
# do their own work, which is what they were asked for.
_search_locks: dict[str, list] = {}


@app.post("/search", response_model=SearchResponse)
async def search_leads(
    request: SearchRequest,
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    """Answer duplicate in-flight searches once, and share the answer.

    The waiter is handed the first request's response rather than running its
    own. Waiting alone is not enough any more: the first request writes every
    person it returned into the seen ledger, so a waiter that then walked the
    chain would correctly conclude it had shown all of them already and go
    looking for different people — turning one search into two pages and two
    bills. Two dispatches of the same search are one search.

    The entry lives only while a request is in flight or waiting on it, so this
    is a duplicate window, not a second cache.
    """
    require_api_access(x_api_key, authorization)
    key = hashlib.sha256(
        json.dumps(request.model_dump(), sort_keys=True, default=str).encode()
    ).hexdigest()
    entry = _search_locks.setdefault(key, {"lock": asyncio.Lock(), "waiters": 0,
                                           "result": None})
    entry["waiters"] += 1
    try:
        async with entry["lock"]:
            if entry["result"] is not None:
                print("An identical search was already running — returning its "
                      "result rather than paying every provider twice")
                return entry["result"]
            entry["result"] = await walk_search(request)
            return entry["result"]
    finally:
        entry["waiters"] -= 1
        if entry["waiters"] <= 0:
            _search_locks.pop(key, None)


async def walk_search(request: SearchRequest):
    """
    Cache-first lead search powered by Wiza.

    Flow:
    1. Check DB cache — return immediately if found
    2. Cache miss → Wiza 3-step: create list → poll → fetch contacts
    3. Cache and return results
    """
    # The clock starts before any provider is called, because the budget is the
    # user's wait rather than any one leg's.
    _search_deadline.set(time.monotonic() + SEARCH_BUDGET_SECONDS)

    params = await resolve_search_params(request)
    chain = provider_chain()
    if not chain:
        raise HTTPException(status_code=503, detail="No lead data provider is configured")
    prov, degraded = provider_state()
    if request.cursor and prov not in ("crustdata", "bytemine"):
        raise HTTPException(
            status_code=422,
            detail="Cursor pagination is only available with Crustdata or Bytemine")

    # Namespace the cache by the whole chain: the same params can be served by
    # a different provider once a key is added or a balance runs out, and the
    # shapes differ. The stored payload records which provider produced it so a
    # cache hit is transformed the way it was written.
    # The degraded path returns preview-shaped profiles, not the enriched
    # contacts the full Wiza workflow yields, so it needs its own namespace.
    cache_params = {**params, "_provider": "wiza-preview" if degraded else "+".join(chain)}
    # Page is part of the identity of a result set. Leaving it out is what let
    # page 2 be answered from page 1's cached rows.
    if request.start_offset:
        cache_params["_offset"] = request.start_offset
    if request.cursor:
        cache_params["_cursor"] = request.cursor
    if request.exclude_profiles:
        cache_params["_exclude_profiles"] = sorted(set(request.exclude_profiles))
    search_hash = generate_search_hash(cache_params)
    print(f"Search hash: {search_hash} (chain={'+'.join(chain)})")

    def transform_for(name: str, bound: dict = None):
        """The transform that reads one provider's row shape.

        Bound to `params` so a merged result can transform each row with its own
        provider's reader — the rows are not interchangeable.

        `bound` overrides those params, and passing {} is how the ICP check gets
        a view of the row *alone*. It has to: transform_bytemine_profile and
        transform_crustdata_profile both fall back to
        `search_params.get("industry")` and `search_params.get("company_size")`
        when the row is silent, which is right for display — a lead from a
        search for software companies is a software company — and exactly wrong
        for checking, because the lead would echo the filter back and every row
        would pass a test it was never actually measured against.
        """
        bound = params if bound is None else bound
        if name == "bytemine":
            return lambda profile: transform_bytemine_profile(profile, bound)
        if name == "coldiq":
            return lambda profile: transform_coldiq_profile(profile, bound)
        if name == "findymail":
            return lambda row: transform_findymail_row(row, bound)
        if name == "fiber":
            return lambda row: transform_fiber_profile(row, bound)
        if name == "contactout":
            return lambda row: transform_contactout_profile(row, bound)
        if name == "moltsets":
            return lambda row: transform_moltsets_profile(row, bound)
        if name == "enrichso":
            return lambda row: transform_enrichso_lead(row, bound)
        if name == "routergrowth":
            return lambda row: transform_routergrowth_person(row, bound)
        if name == "getleads":
            return lambda record: transform_getleads_contact(record)
        if name == "treg":
            return lambda record: transform_treg_person(record, bound)
        if name == "crustdata":
            return lambda profile: transform_crustdata_profile(profile, bound)
        if degraded:
            return lambda profile: transform_preview_profile(profile)
        return lambda profile: transform_wiza_contact(profile, params)

    transform = transform_for(prov)

    # Read once and use everywhere: the keys filter every leg's rows locally,
    # and the URLs are handed to the providers that can exclude server-side.
    # This used to be loaded only for Crustdata campaign searches, so the other
    # legs filtered against an empty set.
    seen_scope = search_seen_scope(request)
    campaign_keys: set[str] = set()
    campaign_exclusions: list[str] = []
    if seen_scope:
        campaign_keys, campaign_exclusions = await campaign_seen(seen_scope)
        print(f"Seen ledger: {len(campaign_keys)} person(s) already shown to this searcher")
    else:
        # Worth a line every time. The ledger silently having no scope is what
        # made repeat leads look unfixable from the logs for weeks.
        try:
            source = treg_request_context().get("customer_source")
        except Exception:
            source = None
        print(f"No seen ledger for this search (identity source: {source or 'none'}) — "
              "the caller is not sending X-Customer-ID, so repeat leads cannot be filtered")

    exclusions = list(dict.fromkeys(
        (request.exclude_profiles or []) + campaign_exclusions
    ))

    # How many people every leg dropped because this searcher had already been
    # shown them. A list rather than an int so the legs can append without
    # rebinding a name they do not own.
    suppressed: list[int] = []

    # How many rows were dropped because a leg could not search on part of the
    # ICP and the row turned out not to match it. Counted separately from
    # `suppressed` because they answer different questions: one says the pool is
    # spent, the other says this provider was a poor fit for the filters.
    off_icp: list[int] = []

    # Campaign membership changes after every response, so campaign searches
    # must never reuse a shared cached page. Explicit refresh also bypasses it.
    use_cache = not request.refresh and not request.campaign_id

    # Cache is best-effort: a DB outage must not blank out every search.
    cached = await cache_lookup(search_hash) if use_cache else None
    if cached:
        print(f"Cache HIT for hash: {search_hash}")
        cached_payload = json.loads(cached.results)
        served_by = prov
        next_cursor = None
        if isinstance(cached_payload, dict) and cached_payload.get("buckets") is not None:
            # Merged shape: rebuild through each provider's own transform.
            data, leads, total, _ = merge_provider_results(
                cached_payload["buckets"], transform_for)
            total = cached_payload.get("total", total)
            next_cursor = cached_payload.get("next_cursor")
            served_by = cached_payload.get("provider") or prov
        elif isinstance(cached_payload, dict):
            # Written before the merge: one provider's rows, one transform.
            data = cached_payload.get("profiles") or []
            total = cached_payload.get("total", len(data))
            next_cursor = cached_payload.get("next_cursor")
            served_by = cached_payload.get("provider") or prov
            leads = [transform_for(served_by)(r) for r in data]
        else:
            # Written before cursor metadata was persisted.
            data = cached_payload
            total = len(data)
            leads = [transform_for(prov)(r) for r in data]

        # A cached page is by definition the same people. That is the right
        # answer to the same search run twice in a moment, and the wrong one to
        # a user asking again tomorrow for somebody new — which is the shape the
        # repeat-lead complaints have always had.
        #
        # So the ledger decides: if the page holds nobody already shown, it
        # stands. If it holds anyone, this is a re-search rather than a repeat
        # request, and the chain runs for real instead of replaying it.
        # Two independent ways to know this page is a repeat rather than a
        # first ask. The ledger is exact but needs a per-user identity and a
        # readable database; `built_for` needs neither, and catches the case
        # where the ledger came back empty because it could not be scoped —
        # which is precisely when a page of already-shown people was being
        # replayed as if it were new.
        stale = [r for r in data if _profile_seen_keys(r) & campaign_keys]
        built_for = (cached_payload.get("built_for")
                     if isinstance(cached_payload, dict) else None)
        same_asker = bool(seen_scope) and built_for == seen_scope
        if stale or same_asker:
            reason = (f"holds {len(stale)} person(s) already shown" if stale
                      else "was built for this same searcher")
            print(f"Cache HIT {reason} — walking the chain for new people instead")
        else:
            return SearchResponse(
                success=True, source="cache", from_cache=True,
                count=len(leads), total=total, leads=leads, data=data,
                next_cursor=next_cursor, campaign_id=request.campaign_id,
                provider=served_by,
            )

    print(f"Cache MISS — walking chain {'+'.join(chain)}")

    # Each provider resumes from its own position — see decode_cursors.
    cursor_by_provider = decode_cursors(request.cursor, chain)

    # run_provider rebinds `params` to a per-leg copy carrying that leg's share
    # of the page, so it needs a stable name for the search's own params.
    outer_params = params

    async def run_provider(name: str, want: int = None, skip_fields=frozenset()):
        """One provider's search. Returns (raw_results, total, next_cursor).

        `want` is how many rows this leg is being asked for, which is the page
        size for the first leg and the shortfall for the ones after it. Later
        legs top up a partial page rather than re-requesting the whole thing:
        several of these bill per record returned, so asking for six when two
        are missing is four rows of waste on every partially-filled search.

        `skip_fields` are filters this provider has no field for. They are left
        out of the request so the leg can run at all, and then checked against
        the rows it returns — see enforce_icp. Every leg applies that check in
        the same place, immediately before the seen-ledger filter, so a row
        dropped for the ICP is never recorded as shown.
        """
        provider_cursor = cursor_by_provider.get(name)
        params = dict(outer_params)
        if want is not None:
            params["limit"] = max(want, 1)
        for field in skip_fields:
            params.pop(field, None)

        def keep_on_icp(rows: list) -> list:
            """The ICP filters this leg could not search on, checked locally.

            The transform is bound to {} rather than to the search: see
            transform_for. A row-only view is the whole point — a lead that
            echoes the filter back cannot be measured against it.
            """
            return enforce_icp(rows, outer_params, skip_fields,
                               transform_for(name, {}), off_icp)

        if name == "enrichso":
            # Numbered paging, so this leg can walk past the people this
            # searcher has already been shown rather than handing back the same
            # first page and letting the ledger empty it.
            #
            # Bounded at ENRICHSO_MAX_PAGES. The first 75 rows of a free search
            # cost nothing, so paging inside that allowance is free; past it a
            # row is a credit, which is what the bound is for.
            wanted = params.get("limit", 10)
            page = 1
            if request.start_offset:
                page = (request.start_offset // max(min(
                    wanted, ENRICHSO_MAX_PAGE), 1)) + 1

            seen = {i for i in (linkedin_identity(u) for u in (exclusions or [])) if i}
            found: list = []
            total = 0
            rows_seen = 0

            for _ in range(ENRICHSO_MAX_PAGES):
                page_started = time.monotonic()
                data = await enrichso_person_search(
                    params, max(wanted - len(found), 1), page=page)
                page_seconds = time.monotonic() - page_started
                rows = keep_on_icp(data["profiles"])
                rows_seen += len(rows)
                total = data["total"]

                fresh = rows
                if seen:
                    fresh = [r for r in fresh
                             if linkedin_identity(_profile_url(r)) not in seen]
                if campaign_keys:
                    fresh = drop_already_seen(fresh, campaign_keys, suppressed)
                found.extend(fresh)

                if len(found) >= wanted or not rows or not data.get("has_more"):
                    break

                # The budget is checked between legs and this loop sits inside
                # one — the GetLeads lesson, which cost a whole search.
                left = search_seconds_left()
                if left is not None and left < page_seconds + CHAIN_RESERVE_SECONDS:
                    print(f"Enrich.so: {int(left)}s of the search budget left and "
                          f"a page costs about {int(page_seconds)}s — stopping "
                          "here so the rest of the chain still runs")
                    break
                page += 1
                print(f"Enrich.so: {len(rows) - len(fresh)} of {len(rows)} row(s) "
                      f"already seen, {len(found)}/{wanted} collected — "
                      f"paging to {page}")

            exhausted = not found
            found = found[:wanted]
            if seen_scope:
                found = await record_new_campaign_profiles(seen_scope, found)
            if exhausted:
                log_empty_leg("Enrich.so", rows_seen, seen_scope)

            return found, total, None

        if name == "routergrowth":
            # No offset and no page parameter on this route at all, so a repeat
            # search returns the same top rows and the ledger empties them.
            # Over-fetching is the only lever against that, and a cheap one
            # here: the call costs $0.002 either way and each extra row is
            # $0.000374, so the floor in build_routergrowth_people_input buys
            # the ledger something to work with for about a cent.
            wanted = max(params.get("limit", 10), 1)
            result = await routergrowth_person_search(params, wanted)
            found = keep_on_icp(result["profiles"])
            if exclusions:
                seen = {i for i in (linkedin_identity(u) for u in exclusions) if i}
                found = [r for r in found
                         if linkedin_identity(_profile_url(r)) not in seen]
            if campaign_keys:
                found = drop_already_seen(found, campaign_keys, suppressed)
            if seen_scope:
                found = await record_new_campaign_profiles(seen_scope, found)
            if not found:
                log_empty_leg("RouterGrowth", len(result["profiles"]), seen_scope)
            # Sliced to what was asked for, not to what was fetched: the extra
            # rows were bought to feed the ledger, not to widen the page.
            return found[:wanted], result["total"], None

        if name == "bytemine":
            result = await bytemine_person_search(
                params, max(min(params.get("limit", 10), 100), 1),
                cursor=provider_cursor, offset=request.start_offset)
            # This leg used to return its rows untouched: no already-seen
            # filter and no record of who it had shown. It is first in the
            # chain, so on every search it can express it was the one leg with
            # no repeat protection at all — and the one leg whose people were
            # never written to the ledger, so the legs behind it could not
            # filter them either.
            found = keep_on_icp(result["profiles"])
            if exclusions:
                seen = {i for i in (linkedin_identity(u) for u in exclusions) if i}
                found = [r for r in found
                         if linkedin_identity(_profile_url(r)) not in seen]
            if campaign_keys:
                found = drop_already_seen(found, campaign_keys, suppressed)
            if seen_scope:
                found = await record_new_campaign_profiles(seen_scope, found)
            return found, result["total"], result.get("next_cursor")

        if name == "crustdata":
            # The title-only guard belongs to Crustdata's filter model, so it is
            # applied when Crustdata runs rather than up front — a chain that
            # never reaches Crustdata should not be refused by its rules.
            enforce_crustdata_search_scope(params, request.allow_broad_search)
            page_size = max(min(params.get("limit", 10), 100), 1)
            # Crustdata pages by cursor, not offset. When the caller asks for a
            # numbered page without one, over-fetch and slice rather than hand
            # back the first page again. Its ceiling is 100 rows per call, so
            # past that the only honest answer is to ask for the cursor.
            skip = 0 if provider_cursor else request.start_offset
            if skip:
                if skip + page_size > 100:
                    raise HTTPException(
                        status_code=422,
                        detail=("Crustdata pages beyond this point need the "
                                "`next_cursor` from the previous response rather "
                                "than a page number."),
                    )
                fetch_size = skip + page_size
            else:
                fetch_size = page_size
            result = await crustdata_person_search(
                params,
                fetch_size,
                cursor=provider_cursor,
                exclude_profiles=exclusions,
            )
            found = keep_on_icp(dedupe_crustdata_profiles(result["profiles"]))
            if skip:
                found = found[skip:]
            # Provider exclusions require profile URLs; this catches previously
            # seen stable IDs even when a profile has no URL.
            if campaign_keys:
                found = drop_already_seen(found, campaign_keys, suppressed)
            if seen_scope:
                found = await record_new_campaign_profiles(seen_scope, found)
            return found, result["total"], result.get("next_cursor")

        if name == "moltsets":
            # Billed per call, not per row, so this loop is the one place in
            # the chain where paging for someone new is close to free: a page
            # of 25 costs what a page of 1 does, and a page that matches
            # nobody costs nothing at all. Still bounded — rows returned come
            # out of a rolling Fair Use record window, and each page is a
            # round trip the legs behind this one have to wait for.
            wanted = params.get("limit", 10)
            offset = request.start_offset
            seen = {i for i in (linkedin_identity(u) for u in (exclusions or [])) if i}
            found: list = []
            total = 0
            rows_seen = 0

            for _ in range(MOLTSETS_MAX_PAGES):
                page_started = time.monotonic()
                data = await moltsets_person_search(
                    params, max(wanted - len(found), 1), offset=offset)
                page_seconds = time.monotonic() - page_started
                rows = keep_on_icp(data["profiles"])
                rows_seen += len(rows)
                total = data["total"]

                fresh = rows
                if seen:
                    fresh = [r for r in fresh
                             if linkedin_identity(_profile_url(r)) not in seen]
                if campaign_keys:
                    fresh = drop_already_seen(fresh, campaign_keys, suppressed)
                found.extend(fresh)

                offset += len(rows)
                if len(found) >= wanted or not rows or offset >= total:
                    break

                # The budget is checked between legs and this loop sits inside
                # one — the GetLeads lesson, which cost a whole search.
                left = search_seconds_left()
                if left is not None and left < page_seconds + CHAIN_RESERVE_SECONDS:
                    print(f"MoltSets: {int(left)}s of the search budget left and "
                          f"a page costs about {int(page_seconds)}s — stopping "
                          "here so the rest of the chain still runs")
                    break
                print(f"MoltSets: {len(rows) - len(fresh)} of {len(rows)} row(s) "
                      f"already seen, {len(found)}/{wanted} collected — "
                      f"paging to offset {offset}")

            exhausted = not found
            found = found[:wanted]
            if seen_scope:
                found = await record_new_campaign_profiles(seen_scope, found)
            if exhausted:
                log_empty_leg("MoltSets", rows_seen, seen_scope)

            return found, total, None

        if name == "getleads":
            # The one leg with a real offset, so it is the one leg that can go
            # and find people it has not shown before.
            #
            # It used to fetch offset=start_offset once and filter the result.
            # start_offset is zero on every fresh search — the frontend sends
            # page 1 each time — so the same first N rows came back for the same
            # ICP, the already-seen list removed the ones the user had already
            # been shown, and what was left was whatever remained of a fixed
            # page. Search the same ICP a few times and that page is entirely
            # seen: the provider is still answering, still billing, and the user
            # gets nothing new. That is the "same leads over and over" this has
            # been doing.
            #
            # So: page forward until the requested number of *unseen* people is
            # found. Bounded, because this provider bills per record returned
            # and each page is a round trip — a fully-seen page depth is a real
            # "nothing new here" answer, not a reason to walk the whole index.
            wanted = params.get("limit", 10)
            offset = request.start_offset
            seen = {i for i in (linkedin_identity(u) for u in (exclusions or [])) if i}
            found: list = []
            total = 0

            rows_seen = 0

            for _ in range(GETLEADS_MAX_PAGES):
                page_started = time.monotonic()
                data = await getleads_person_search(params, wanted, offset=offset)
                page_seconds = time.monotonic() - page_started
                page = keep_on_icp(data["profiles"])
                rows_seen += len(page)
                total = data["total"]

                fresh = page
                if seen:
                    fresh = [c for c in fresh
                             if linkedin_identity(_profile_url(c)) not in seen]
                if campaign_keys:
                    fresh = drop_already_seen(fresh, campaign_keys, suppressed)
                found.extend(fresh)

                next_offset = data.get("next_offset")
                if len(found) >= wanted or not page or next_offset is None:
                    break

                # The search budget is checked between legs, and this loop sits
                # *inside* one. GetLeads slowed to 40 seconds a page and took
                # three of them, so a single leg spent 101 seconds and the
                # budget only noticed afterwards — by which time Fiber, which
                # had people and answers in under two seconds, was never asked
                # and the caller had already given up on the whole request.
                #
                # The next page costs about what the last one did, so take it
                # only if the chain behind this leg still has time afterwards.
                left = search_seconds_left()
                if left is not None and left < page_seconds + CHAIN_RESERVE_SECONDS:
                    print(f"GetLeads: {int(left)}s of the search budget left and "
                          f"a page costs about {int(page_seconds)}s — stopping "
                          "here so the rest of the chain still runs")
                    break
                # Say what was actually filtered, not how big the page was.
                # This line used to print len(page) and call it "already seen",
                # so a page where one row of six was a repeat read the same as a
                # page where all six were — and a search with an empty ledger
                # still reported six people already shown, which is nonsense
                # that cost real time to see past.
                print(f"GetLeads: {len(page) - len(fresh)} of {len(page)} row(s) "
                      f"at offset {offset} already seen, {len(found)}/{wanted} "
                      f"collected — paging to {next_offset}")
                offset = next_offset

            exhausted = not found
            found = found[:wanted]
            if seen_scope:
                found = await record_new_campaign_profiles(seen_scope, found)
            if exhausted:
                log_empty_leg("GetLeads", rows_seen, seen_scope)

            return found, total, None

        if name == "fiber":
            # A real cursor, so a numbered page resumes rather than being
            # over-fetched and sliced — and this leg bills per profile
            # returned, so an over-fetch here is money.
            #
            # A cursor only exists once the caller has paged, so on a first page
            # the already-seen filter is all that separates a repeat search from
            # the same rows again. That is the GetLeads defect in a different
            # shape; the difference is that a Fiber cursor, once we have one,
            # resumes exactly where the last page stopped.
            data = await fiber_person_search(
                params, params.get("limit", 10), cursor=provider_cursor)
            found = keep_on_icp(data["profiles"])

            if exclusions:
                seen = {i for i in (linkedin_identity(u) for u in exclusions) if i}
                found = [r for r in found
                         if linkedin_identity(_profile_url(r)) not in seen]
            if campaign_keys:
                found = drop_already_seen(found, campaign_keys, suppressed)
            if seen_scope:
                found = await record_new_campaign_profiles(seen_scope, found)

            return found, data["total"], data.get("next_cursor")

        if name == "contactout":
            # Numbered paging, so this leg can do what only GetLeads could:
            # keep walking until it finds people this searcher has not been
            # shown, instead of handing back the same first page and letting
            # the ledger empty it.
            #
            # Bounded at CONTACTOUT_MAX_PAGES, and each page asks for exactly
            # the shortfall — they charge a search credit per profile returned,
            # so the cost of looking is real and a fully-seen depth is an
            # honest "nothing new here" rather than a reason to keep paying.
            wanted = params.get("limit", 10)
            page = 1
            if provider_cursor:
                try:
                    page = max(int(provider_cursor), 1)
                except (TypeError, ValueError):
                    print(f"ContactOut: unreadable cursor {provider_cursor!r} "
                          "— starting from the first page")
            elif request.start_offset:
                # No cursor yet, but the caller asked for a numbered page. Their
                # pages are page_size wide, so the offset resolves to one.
                page = (request.start_offset // max(min(
                    wanted, CONTACTOUT_MAX_PAGE), 1)) + 1

            seen = {i for i in (linkedin_identity(u) for u in (exclusions or [])) if i}
            found: list = []
            total = 0
            next_page = None
            rows_seen = 0

            for _ in range(CONTACTOUT_MAX_PAGES):
                page_started = time.monotonic()
                data = await contactout_person_search(
                    params, max(wanted - len(found), 1), page=page)
                page_seconds = time.monotonic() - page_started
                rows = keep_on_icp(data["profiles"])
                rows_seen += len(rows)
                total = data["total"]
                next_page = data.get("next_page")

                fresh = rows
                if seen:
                    fresh = [r for r in fresh
                             if linkedin_identity(_profile_url(r)) not in seen]
                if campaign_keys:
                    fresh = drop_already_seen(fresh, campaign_keys, suppressed)
                found.extend(fresh)

                if len(found) >= wanted or not rows or next_page is None:
                    break

                # Same reasoning as the GetLeads loop: the budget is checked
                # between legs and this loop sits inside one, so a slow page
                # here is time the legs behind it never get back.
                left = search_seconds_left()
                if left is not None and left < page_seconds + CHAIN_RESERVE_SECONDS:
                    print(f"ContactOut: {int(left)}s of the search budget left "
                          f"and a page costs about {int(page_seconds)}s — "
                          "stopping here so the rest of the chain still runs")
                    break
                print(f"ContactOut: {len(rows) - len(fresh)} of {len(rows)} row(s) "
                      f"on page {page} already seen, {len(found)}/{wanted} "
                      f"collected — paging to {next_page}")
                page = next_page

            exhausted = not found
            found = found[:wanted]
            if seen_scope:
                found = await record_new_campaign_profiles(seen_scope, found)
            if exhausted:
                log_empty_leg("ContactOut", rows_seen, seen_scope)

            # The next page number is this leg's cursor, so the following
            # request resumes where this one stopped rather than paying for the
            # same rows again.
            return found, total, (str(next_page) if next_page else None)

        if name == "treg":
            # Treg's routed endpoint chooses among its lead-gen providers. It
            # has no stable cross-provider cursor, so numbered pages over-fetch
            # and slice just like other non-cursor legs.
            skip = request.start_offset
            data = await treg_person_search(
                params, max(min(params.get("limit", 10) + skip, 100), 1),
                cursor=provider_cursor)
            found = keep_on_icp(data["profiles"])
            if exclusions:
                seen = {i for i in (linkedin_identity(u) for u in exclusions) if i}
                found = [p for p in found
                         if linkedin_identity(_profile_url(p)) not in seen]
            # This leg read the caller's exclusion list and stopped there: no
            # ledger filter, and no record of who it had shown. Production ran
            # the same company search three times over two hours and got the
            # same seven people every time, with the ledger frozen at 44.
            if campaign_keys:
                found = drop_already_seen(found, campaign_keys, suppressed)
            if seen_scope:
                found = await record_new_campaign_profiles(seen_scope, found)
            return (found[skip:] if skip else found), data["total"], data.get("next_cursor")

        if name == "findymail":
            # Intellimatch has no cursor and no offset, so a numbered page is
            # over-fetched and sliced. require_email is already on, so rows that
            # arrive have an address — the filtering below only removes people
            # already shown.
            skip = request.start_offset
            data = await findymail_person_search(
                params, max(min(params.get("limit", 10) + skip, 500), 1))
            found = keep_on_icp(data["profiles"])
            if exclusions:
                seen = {i for i in (linkedin_identity(u) for u in exclusions) if i}
                found = [r for r in found
                         if linkedin_identity(_profile_url(r)) not in seen]
            if campaign_keys:
                found = drop_already_seen(found, campaign_keys, suppressed)
            if seen_scope:
                found = await record_new_campaign_profiles(seen_scope, found)
            return (found[skip:] if skip else found), data["total"], None

        if name == "coldiq":
            # ColdIQ's people search has no cursor, no offset and no exclusion
            # field, so every "show me someone new" has to happen on this side.
            # Without it the leg returned the same top results on every search
            # — the same person appeared in five consecutive searches — and
            # once the other three providers came back empty, that was the
            # entire page the user saw, every time.
            #
            # Over-fetch to survive that filtering, but only to a multiple of
            # the page — not by the length of the seen list. Asking for one row
            # per previously-seen person meant a page of 6 requesting 56, and
            # this provider bills per record returned: the log showed a single
            # search costing 10 credits against a balance of 0.32.
            #
            # The trade is honest either way. A page that comes back fully
            # filtered is "nothing new here", which is true, and GetLeads —
            # which has a real offset and does not need this at all — is the
            # leg that should be finding new people now.
            skip = request.start_offset
            wanted = params.get("limit", 10) + skip
            data = await coldiq_person_search(
                params, max(min(wanted * COLDIQ_OVERFETCH, 100), 1))
            before = len(data["profiles"])
            found = keep_on_icp(data["profiles"])

            if exclusions:
                seen = {i for i in (linkedin_identity(u) for u in exclusions) if i}
                found = [p for p in found
                         if linkedin_identity(_profile_url(p)) not in seen]
            if campaign_keys:
                found = drop_already_seen(found, campaign_keys, suppressed)
            if seen_scope:
                found = await record_new_campaign_profiles(seen_scope, found)

            if before and not found:
                print(f"ColdIQ: all {before} record(s) already seen — "
                      "no new people at this page depth")

            return (found[skip:] if skip else found), data["total"], None

        # Wiza, on both its paths. Neither filtered the ledger nor wrote to
        # it, so every person Wiza found stayed permanently new — and once the
        # account was topped up and Wiza became the leg actually returning
        # people, that was the whole page repeating.
        async def wiza_page(found: list) -> list:
            found = keep_on_icp(found)
            if exclusions:
                seen = {i for i in (linkedin_identity(u) for u in exclusions) if i}
                found = [p for p in found
                         if linkedin_identity(_profile_url(p)) not in seen]
            if campaign_keys:
                found = drop_already_seen(found, campaign_keys, suppressed)
            if seen_scope:
                found = await record_new_campaign_profiles(seen_scope, found)
            return found

        if degraded:
            # Credit-free preview search — see provider_state(). Wiza caps this
            # endpoint at 30 profiles per call.
            skip = request.start_offset
            data = await wiza_prospect_search(
                params, max(min(params.get("limit", 10) + skip, 30), 1))
            found = await wiza_page(data.get("profiles") or [])
            return (found[skip:] if skip else found), data.get("total", len(found)), None

        skip = request.start_offset
        found = await wiza_page(await fetch_from_wiza(
            {**params, "limit": params.get("limit", 10) + skip} if skip else params))
        total = len(found)
        return (found[skip:] if skip else found), total, None

    attempts: list = []
    buckets: list = []
    refused: dict[str, str] = {}
    failures: dict[str, object] = {}
    ran = False

    # Waterfall: call one provider at a time, in configured order, and stop as
    # soon as the page is full. Move to the next leg when the current one cannot
    # express the ICP, errors, returns nothing — or returns less than was asked
    # for.
    #
    # That last case used to end the chain too: `if found: break` stopped on the
    # first leg with *any* row, so one lead from Bytemine ended a search for six
    # and the remaining five providers were never asked. The point of a chain is
    # that nobody depends on a single provider, and a page of one lead is that
    # dependency at its worst — the user sees a nearly empty result while four
    # tools that could have filled it sat idle.
    #
    # It stays a waterfall: nothing is called speculatively, each leg is asked
    # only for the shortfall, and the walk ends the moment the page is full.
    # merge_provider_results already round-robins the buckets and drops
    # cross-provider duplicates, so a topped-up page is one page, not two
    # stacked.
    wanted = max(int(params.get("limit") or 10), 1)
    collected = 0

    # Every configured leg gets a share of the page, rather than the first one
    # that can fill it taking the lot.
    #
    # It used to ask each leg for the whole shortfall and stop the moment the
    # page was full, which in production meant exactly one provider ran: with
    # SEARCH_PROVIDER=bytemine and a limit of 10, Bytemine returned ten rows
    # and the other ten legs were never called. Every search was one index's
    # answer, and the chain existed on paper only.
    #
    # The share is recomputed at each leg from what is still missing and how
    # many legs are left, so it self-corrects: a leg that returns nothing hands
    # its share to the ones behind it, and a leg that fills its share leaves
    # the rest of the chain something to do. If every leg delivers, the page
    # completes exactly as the last one is asked.
    #
    # This is close to cost-neutral where it matters. The legs billed per row
    # returned — ContactOut, GetLeads, Fiber, Findymail — charge for the same
    # number of rows whether they come from one provider or six; what spreads
    # them adds is each leg's per-call base, which is cents at most. What it
    # buys is a page drawn from several indexes instead of whichever one
    # happens to be first.
    def share_for(position: int, collected: int) -> int:
        """This leg's slice of what the page is still missing."""
        shortfall = wanted - collected
        legs_left = max(len(chain) - position, 1)
        return max(1, -(-shortfall // legs_left))

    for position, name in enumerate(chain):
        # A leg that has not started yet is the cheapest thing to give up. The
        # gateway will abandon the whole request shortly after this, taking the
        # legs that already answered with it, so a short page returned now is
        # strictly better than a 504 in a moment.
        left = search_seconds_left()
        if left is not None and left <= 0 and ran:
            skipped = ", ".join(chain[position:])
            print(f"Search budget of {int(SEARCH_BUDGET_SECONDS)}s spent — "
                  f"returning {collected} lead(s) rather than a gateway timeout "
                  f"(not asked: {skipped})")
            break

        # Filters this leg turned out to have no field for. It is asked again
        # without them and the rows it returns are checked against them here —
        # see enforce_icp. Bounded by the number of enforceable filters, so the
        # loop cannot spin.
        skip_fields: set[str] = set()
        try:
            for _ in range(len(ICP_ENFORCEABLE) + 1):
                try:
                    outcome = await run_provider(name,
                                                 share_for(position, collected),
                                                 frozenset(skip_fields))
                    break
                except ProviderUnsupported as unsupported:
                    # `field` can name several at once, comma-joined.
                    named = {f.strip() for f in str(unsupported.field).split(",")
                             if f.strip()}
                    local = {f for f in icp_checkable(name, named)
                             if outer_params.get(f)}
                    if not local or local <= skip_fields:
                        raise
                    skip_fields |= local
                    print(f"{name} cannot filter on "
                          f"{', '.join(sorted(local))} — searching without it "
                          "and checking the rows it returns instead")
            else:
                raise ProviderUnsupported(", ".join(sorted(skip_fields)),
                                          "still unexpressible")
        except ProviderUnsupported as outcome:
            # Nothing left to try: the filter cannot be searched on *and*
            # cannot be checked against a returned lead, so this leg really
            # would be answering a different question.
            print(f"{name} cannot express {outcome} — it contributes nothing here")
            refused[name] = outcome.field
            attempts.append({"provider": name, "outcome": "unsupported_filter",
                             "detail": outcome.field})
            continue
        except HTTPException as outcome:
            print(f"{name} failed ({outcome.status_code})")
            failures[name] = outcome
            attempts.append({"provider": name, "outcome": "error",
                             "detail": outcome.status_code})
            continue
        except Exception as outcome:
            print(f"{name} raised {type(outcome).__name__}: {outcome}")
            failures[name] = outcome
            attempts.append({"provider": name, "outcome": "error", "detail": "exception"})
            continue

        found, provider_total, provider_cursor = outcome
        ran = True
        attempts.append({"provider": name,
                         "outcome": "results" if found else "no_results",
                         "count": len(found)})
        if found or provider_cursor:
            buckets.append({"provider": name, "profiles": found,
                            "total": provider_total, "next_cursor": provider_cursor})
        collected += len(found)
        # Only a page that is already full ends the walk, and a leg can only
        # overfill it by returning more than its share. Reaching the target is
        # not itself a reason to stop asking: that was the old behaviour, and
        # it is why the chain never ran past its first leg.
        if collected >= wanted:
            if position + 1 < len(chain):
                print(f"{name} completed the page at {collected}/{wanted} — "
                      f"{len(chain) - position - 1} leg(s) not needed")
            break
        if found and position + 1 < len(chain):
            print(f"{name} contributed {len(found)} ({collected}/{wanted}) — "
                  f"next leg is asked for "
                  f"{share_for(position + 1, collected)}")
        elif found:
            # The last leg. "Continuing the chain" here was a line the logs told
            # you on every partial Wiza page, with nothing left to continue to.
            print(f"{name} contributed {len(found)} ({collected}/{wanted}) — "
                  "end of the chain")

    # Nothing ran at all. Distinguish the two ways that happens: every provider
    # refused the filter, or every provider errored. An empty success would
    # report "no such people" for both, which is true of neither.
    if not ran:
        if refused and not failures:
            fields = sorted({field for field in refused.values()})
            raise HTTPException(
                status_code=422,
                detail=(
                    f"No configured provider can search by {', '.join(fields)}. "
                    f"Tried {', '.join(f'{p} ({f})' for p, f in refused.items())}. "
                    "Your search credit was not used — remove that filter or add a "
                    "provider that supports it."
                ),
            )
        if failures:
            # Surface a real upstream error rather than inventing an empty page.
            first = next(iter(failures.values()))
            if isinstance(first, HTTPException):
                raise first
            raise HTTPException(status_code=502, detail="Every lead provider failed for this search")

    raw_results, leads, total, cursor_map = merge_provider_results(buckets, transform_for)
    next_cursor = encode_cursors(cursor_map)
    contributors = [b["provider"] for b in buckets if b["profiles"]]
    served_by = "+".join(contributors) if contributors else (chain[0] if chain else "none")

    summary = ", ".join(
        f"{a['provider']}:{a.get('count', a['outcome'])}" for a in attempts
    )
    print(f"{served_by}{' (degraded preview)' if degraded and served_by == 'wiza' else ''} "
          f"returned {len(leads)} leads ({summary})")

    # Stored per provider, because a merged page can only be rebuilt by reading
    # each provider's rows with its own transform.
    #
    # `built_for` is who was shown these people. It is what lets the same party
    # asking again be told apart from somebody else asking the same question,
    # without depending on the seen ledger being readable — the ledger is the
    # precise instrument and this is the one that still works when there is no
    # ledger to read. Absent on rows written before this existed, which reads as
    # "unknown" and serves the page, exactly as it did then.
    cache_payload = {"buckets": buckets, "total": total,
                     "next_cursor": next_cursor, "provider": served_by,
                     "built_for": seen_scope}
    if not request.campaign_id:
        await cache_store(search_hash, cache_params, cache_payload)

    # Rows a leg returned that turned out not to match a filter it could not
    # search on. Worth its own line: these were paid for on the legs billed per
    # row, and a leg that keeps dropping most of its page is one whose
    # capability entry, or whose place in the chain, is wrong.
    off = sum(off_icp)
    if off:
        print(f"{off} row(s) came back outside the requested ICP from legs that "
              "could not filter on part of it, and were dropped rather than "
              "shown — see ICP_CHECKABLE")

    hidden = sum(suppressed)
    if hidden and not leads:
        print(f"Every one of the {hidden} person(s) the providers returned had "
              "already been shown to this searcher — the pool for this search "
              "is spent, not empty")
    elif hidden:
        print(f"{hidden} person(s) already shown were held back; "
              f"{len(leads)} new one(s) returned")

    return SearchResponse(
        success=True, source="api", from_cache=False,
        count=len(leads), total=total, leads=leads, data=raw_results,
        next_cursor=next_cursor, campaign_id=request.campaign_id,
        provider=served_by, provider_attempts=attempts or None,
        suppressed_as_seen=hidden,
    )


# =============================================================================
# Prospect Preview Endpoint  (fast, synchronous, no email credits)
# =============================================================================

@app.post("/prospects/preview")
async def prospects_preview(
    request: SearchRequest,
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    """
    Fast contact preview via Wiza /prospects/search.

    Returns the total number of matching prospects plus a sample of preview
    profiles — instantly and without spending email/enrichment credits. Use
    this to size an audience before committing to a full /search enrichment.
    """
    require_api_access(x_api_key, authorization)
    params = await resolve_search_params(request)
    prov = active_provider()
    size = max(min(request.limit or 10, 30), 0)

    async def fetcher():
        if prov == "crustdata":
            data = await crustdata_person_search(params, size)
        else:
            try:
                data = await wiza_prospect_search(params, size)
            except ProviderUnsupported as unsupported:
                # There is no chain to fall through to here, so say plainly that
                # this provider cannot size that audience rather than returning
                # a count for a broader search than the one that was asked for.
                raise HTTPException(
                    status_code=422,
                    detail=(f"{prov} cannot preview a search filtered by "
                            f"{unsupported.field}. Run the full search instead, "
                            "which can use a provider that supports it."),
                ) from unsupported
        # Store total alongside profiles so it survives caching
        return [{"_total": data.get("total", 0)}] + (data.get("profiles") or [])

    raw, from_cache = await cached_or_fetch(
        "preview", {**params, "_provider": prov, "_size": size}, fetcher)

    total = raw[0].get("_total", 0) if raw and "_total" in raw[0] else 0
    profiles = [r for r in raw if "_total" not in r]
    preview_transform = transform_crustdata_profile if prov == "crustdata" else transform_preview_profile
    leads = [preview_transform(p) for p in profiles]

    return {
        "success": True,
        "source": "cache" if from_cache else "api",
        "from_cache": from_cache,
        "total": total,
        "count": len(leads),
        "leads": leads,
        "data": profiles,
    }


# =============================================================================
# Company Search Endpoint  (unique companies from prospect search)
# =============================================================================

@app.post("/company/search")
async def company_search(
    request: SearchRequest,
    enrich: bool = True,
    enrich_limit: int = 25,
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    """
    Search for companies (not just people) via Wiza /prospects/search.

    Runs a prospect search using the firmographic/company filters, then rolls
    the matching profiles up into unique companies — each with a few sample
    contacts. Cache-first.

    By default each unique company is auto-enriched with full firmographics
    (industry, size, revenue, funding, socials) via Wiza company enrichment.
    That costs 2 API credits per company, capped at `enrich_limit` companies
    (top matches first). Pass `?enrich=false` to skip enrichment (0 credits).
    """
    require_api_access(x_api_key, authorization)
    params = await resolve_search_params(request)
    prov = active_provider()
    # Pull the max preview window so we can dedupe as many companies as possible
    size = 30
    enrich_limit = max(min(enrich_limit, 30), 0)

    # Why this is a chain now, where it used to be one provider:
    #
    # It had Wiza behind it and nothing else, and Wiza stopped returning
    # profiles. Every company query in production then answered
    # `success: true, count: 0` — "stripe" by name and stripe.com by domain
    # both came back empty, which reads as "no such company" rather than as an
    # outage, and the frontend's company suggestions simply went blank.
    #
    # The legs, cheapest first:
    #
    #   crustdata   firmographics inline on its people search; no extra call
    #   wiza        credit-free preview, rolled up into companies
    #   apollo      a real company index via the Monid gateway, $0.026 per
    #               CALL — so the whole page of suggestions costs one charge
    #
    # A leg that cannot express a filter steps aside and the next one is tried,
    # because another leg may express it: Apollo searches companies by keyword,
    # which the Wiza path refuses outright. Only when no leg can express it is
    # the request refused, and the refusal then names the legs that actually
    # declined rather than whichever provider happens to lead people search.
    trace: list = []

    async def fetcher():
        refused: dict = {}
        ran = 0

        async def leg(name: str, call):
            """Run one leg. Returns its companies, or None when it stepped aside."""
            nonlocal ran
            try:
                rows = await call()
            except ProviderUnsupported as unsupported:
                refused[name] = str(unsupported.field)
                trace.append({"provider": name, "status": "cannot express",
                              "field": str(unsupported.field)})
                return None
            except HTTPException as exc:
                # One leg's outage is not the endpoint's answer.
                print(f"Company search: {name} failed ({exc.detail})")
                trace.append({"provider": name, "status": "error",
                              "detail": str(exc.detail)[:200]})
                return None
            ran += 1
            trace.append({"provider": name, "status": "ok",
                          "companies": len(rows)})
            return rows

        companies = None

        if provider_configured("crustdata"):
            # Crustdata returns firmographics inline, so companies are fully
            # populated from the people search — no per-company enrich needed.
            async def crust():
                data = await crustdata_person_search(params, size)
                return aggregate_companies_crustdata(data.get("profiles") or [])
            companies = await leg("crustdata", crust)
            if companies:
                return companies

        if provider_configured("wiza"):
            async def wiza():
                data = await wiza_prospect_search(params, size)
                return aggregate_companies(data.get("profiles") or [])
            rolled = await leg("wiza", wiza)
            if rolled:
                companies = rolled
            elif rolled is not None and companies is None:
                companies = rolled

        if not companies and monid_configured():
            found = await leg(
                "apollo",
                lambda: monid_apollo_company_search(params, enrich_limit or 10))
            if found:
                # A company index, so there is nothing to enrich per company
                # and nothing to roll up — these rows are already companies.
                return found
            if found is not None and companies is None:
                companies = found

        if companies is None:
            # Nothing ran: every leg either refused the filters or is not
            # configured. Answering 200 with an empty list here is what made
            # the outage invisible, so say which it was instead.
            if refused:
                raise HTTPException(
                    status_code=422,
                    detail=("No configured provider can search companies by "
                            + ", ".join(sorted(set(refused.values())))
                            + f" (tried: {', '.join(sorted(refused))}). "
                            "Remove that filter or configure a provider that "
                            "supports it."),
                )
            raise HTTPException(
                status_code=503,
                detail=("No company-search provider is available. Configure "
                        "CRUSTDATA_API_KEY, WIZA_API_KEY or MONID_API_KEY."),
            )

        if not companies:
            print(f"Company search: {ran} leg(s) ran and none had a match")
            return companies
        if not enrich:
            return companies

        # Auto-enrich firmographics for the top companies (2 credits each).
        # Gated on Wiza being configured: without the gate a dead Wiza meant
        # one doomed round trip per company, every time, to populate nothing.
        if not provider_configured("wiza"):
            return companies

        for company in companies[:enrich_limit]:
            ident = {}
            if company.get("company_domain"):
                ident["company_domain"] = company["company_domain"]
            elif company.get("company_name"):
                ident["company_name"] = company["company_name"]
            if not ident:
                continue

            try:
                raw = await wiza_company_enrich(ident)
            except HTTPException as exc:
                # Don't fail the whole search on one enrichment error.
                # On a rate limit, stop enriching further and return what we have.
                print(f"Company enrich failed for {ident}: {exc.detail}")
                if exc.status_code == 429:
                    break
                continue

            if raw:
                firmo = transform_wiza_company(raw)
                for k, v in firmo.items():
                    if k == "raw_data" or v is None:
                        continue
                    company[k] = v
                company["enriched"] = True

        return companies

    cache_params = {**params, "_provider": prov, "_enrich": enrich, "_enrich_limit": enrich_limit}
    companies, from_cache = await cached_or_fetch("company_search", cache_params, fetcher)

    return {
        "success": True,
        "source": "cache" if from_cache else "api",
        "from_cache": from_cache,
        "count": len(companies),
        "total": len(companies),
        "companies": companies,
        "data": companies,
        # Which legs ran and what each said. An empty list is a legitimate
        # answer — no company matched — and this is what tells it apart from
        # a provider that was never callable, which is the confusion that let
        # the Wiza outage look like "no such company" for as long as it did.
        # Absent on a cache hit, because no leg ran to be traced.
        "providers_tried": None if from_cache else trace,
    }


# =============================================================================
# Company Enrichment Endpoint  (domain / name / LinkedIn -> firmographics)
# =============================================================================

class CompanyEnrichRequest(BaseModel):
    # Accept both the canonical field names and the common shorthands callers
    # send (`domain`, `company`, `name`). Without these aliases a `{"domain": ...}`
    # or `{"company": ...}` body has its unknown keys dropped, leaving an empty
    # payload that 400s with "Provide one of ...".
    company_domain: Optional[str] = Field(
        default=None, validation_alias=AliasChoices("company_domain", "domain"))
    company_name: Optional[str] = Field(
        default=None, validation_alias=AliasChoices("company_name", "company", "name"))
    company_linkedin_id: Optional[str] = None
    company_linkedin_slug: Optional[str] = None

    model_config = {"populate_by_name": True}


@app.post("/company/enrich")
async def company_enrich(
    request: CompanyEnrichRequest,
    jobs: bool = False,
    technologies: bool = False,
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    """
    Enrich / look up a single company by domain, name, or LinkedIn.

    This is the "domain search" — pass a company_domain (e.g. "stripe.com")
    and get back firmographics: industry, size, revenue, funding, location and
    social profiles.

    Two providers, cheapest first. RouterGrowth answers for $0.007088 and is
    charged only when the company is found; Wiza costs 2 credits and is what
    this endpoint used to have on its own — which mattered when Wiza stopped
    answering and took /company/search down with it. RouterGrowth needs a
    domain, so a lookup by name or LinkedIn alone still goes to Wiza.

    `?jobs=true` and `?technologies=true` add signals this app has never been
    able to answer: what a company is hiring for, and what it runs. Both are
    opt-in because both are per-company lookups that cost money, and neither
    can narrow a search — see routergrowth_company_signals.
    """
    require_api_access(x_api_key, authorization)
    payload = {k: v for k, v in request.model_dump().items() if v}
    if not payload:
        raise HTTPException(
            status_code=400,
            detail="Provide one of: company_domain, company_name, company_linkedin_id, company_linkedin_slug",
        )

    trace: list = []

    async def fetcher():
        host = domain_host(request.company_domain or "") or request.company_domain
        if routergrowth_configured() and host:
            found = await routergrowth_company_enrich(
                domain=host, linkedin_url=request.company_linkedin_slug)
            if found:
                trace.append({"provider": "routergrowth", "status": "ok"})
                return [{"_provider": "routergrowth", "_raw": found}]
            trace.append({"provider": "routergrowth", "status": "no match"})

        if provider_configured("wiza"):
            company = await wiza_company_enrich(payload)
            if company:
                trace.append({"provider": "wiza", "status": "ok"})
                return [{"_provider": "wiza", "_raw": company}]
            trace.append({"provider": "wiza", "status": "no match"})
        return []

    raw, from_cache = await cached_or_fetch("company_enrich_v2", payload, fetcher)

    if not raw:
        raise HTTPException(status_code=404, detail="No company data found")

    entry = raw[0]
    # Older cached rows predate the envelope and hold a bare Wiza payload.
    # Reading them as one would hand back a company with every field empty.
    if not isinstance(entry, dict) or "_provider" not in entry:
        entry = {"_provider": "wiza", "_raw": entry}

    served = entry.get("_provider")
    body = entry.get("_raw") or {}
    company = (transform_routergrowth_company(body) if served == "routergrowth"
               else transform_wiza_company(body))

    signals = {}
    if jobs or technologies:
        host = company.get("company_domain") or domain_host(
            request.company_domain or "") or request.company_domain
        signals = await routergrowth_company_signals(
            host or "", jobs=jobs, technologies=technologies)
        company.update(signals)

    return {
        "success": True,
        "source": "cache" if from_cache else "api",
        "from_cache": from_cache,
        "provider": served,
        "providers_tried": None if from_cache else trace,
        "company": company,
        "data": body,
    }


# =============================================================================
# Cache Management Endpoints
# =============================================================================

def _cached_items(payload) -> list:
    """Read both legacy list rows and cursor-aware search cache payloads."""
    if isinstance(payload, dict) and isinstance(payload.get("profiles"), list):
        return payload["profiles"]
    return payload if isinstance(payload, list) else []


def _is_crustdata_profile(value: dict) -> bool:
    return bool(value.get("crustdata_person_id") is not None or value.get("basic_profile"))


@app.delete("/campaigns/{campaign_id}/seen")
async def clear_campaign_seen(
    campaign_id: str,
    x_admin_key: Optional[str] = Header(default=None),
):
    """Reset a campaign's dedupe ledger so its leads may be surfaced again."""
    require_operator(x_admin_key)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", campaign_id):
        raise HTTPException(status_code=422, detail="Invalid campaign_id")
    async with async_session() as session:
        result = await session.execute(
            CampaignSeenLead.__table__.delete().where(CampaignSeenLead.campaign_id == campaign_id)
        )
        await session.commit()
    return {"campaign_id": campaign_id, "deleted": result.rowcount or 0}

@app.delete("/cache")
async def clear_cache(x_admin_key: Optional[str] = Header(default=None)):
    require_operator(x_admin_key)
    async with async_session() as session:
        await session.execute(CachedSearch.__table__.delete())
        await session.commit()
    return {"message": "Cache cleared"}


@app.delete("/cache/empty")
async def clear_empty_cache(x_admin_key: Optional[str] = Header(default=None)):
    require_operator(x_admin_key)
    async with async_session() as session:
        all_cached = (await session.execute(select(CachedSearch))).scalars().all()
        deleted = sum(1 for c in all_cached if len(_cached_items(json.loads(c.results))) == 0)
        for c in all_cached:
            if len(_cached_items(json.loads(c.results))) == 0:
                await session.delete(c)
        await session.commit()
    return {"message": f"Cleared {deleted} empty cached searches"}


@app.get("/cache/stats")
async def cache_stats(x_admin_key: Optional[str] = Header(default=None)):
    require_operator(x_admin_key)
    async with async_session() as session:
        from sqlalchemy import func, desc
        count = (await session.execute(select(func.count()).select_from(CachedSearch))).scalar()
        recent = (await session.execute(
            select(CachedSearch).order_by(desc(CachedSearch.created_at)).limit(10)
        )).scalars().all()
        return {
            "cached_searches": count,
            "ttl_seconds": settings.search_cache_ttl_seconds,
            "recent_searches": [
                {
                    "search_hash": s.search_hash,
                    "params": json.loads(s.search_params),
                    "result_count": len(_cached_items(json.loads(s.results))),
                    "created_at": s.created_at.isoformat() if s.created_at else None,
                }
                for s in recent
            ],
        }


@app.get("/cache/all")
async def get_all_cached_leads(x_admin_key: Optional[str] = Header(default=None)):
    """Retrieve all cached leads (fallback when Wiza credits are exhausted)."""
    require_operator(x_admin_key)
    async with async_session() as session:
        all_cached = (await session.execute(
            select(CachedSearch).order_by(CachedSearch.created_at.desc())
        )).scalars().all()

        all_leads, seen = [], set()
        for cached in all_cached:
            search_params = json.loads(cached.search_params)
            # Skip company/preview caches — this fallback returns enriched people only
            if search_params.get("_kind"):
                continue
            data = _cached_items(json.loads(cached.results))
            for contact in data:
                key = (_profile_lead_key(contact) if _is_crustdata_profile(contact)
                       else f"{contact.get('full_name', '')}-{contact.get('name', '')}")
                if key not in seen:
                    seen.add(key)
                    transform = (transform_crustdata_profile if _is_crustdata_profile(contact)
                                 else transform_wiza_contact)
                    all_leads.append(transform(contact, search_params))

        return {
            "success": True, "from_cache": True,
            "leads": all_leads, "count": len(all_leads), "total": len(all_leads),
            "message": "All cached leads retrieved",
        }


@app.get("/cache/search/{search_hash}")
async def get_cached_search(
    search_hash: str,
    x_admin_key: Optional[str] = Header(default=None),
):
    require_operator(x_admin_key)
    async with async_session() as session:
        cached = (await session.execute(
            select(CachedSearch).where(CachedSearch.search_hash == search_hash)
        )).scalar_one_or_none()
        if not cached:
            raise HTTPException(status_code=404, detail="Cached search not found")

        payload = json.loads(cached.results)
        data = _cached_items(payload)
        search_params = json.loads(cached.search_params)
        transform = (transform_crustdata_profile
                     if data and _is_crustdata_profile(data[0]) else transform_wiza_contact)
        leads = [transform(r, search_params) for r in data]
        return {
            "success": True, "from_cache": True,
            "search_params": search_params,
            "leads": leads, "data": data,
            "count": len(leads), "total": len(leads),
            "next_cursor": payload.get("next_cursor") if isinstance(payload, dict) else None,
            "created_at": cached.created_at.isoformat() if cached.created_at else None,
        }


@app.get("/debug")
async def debug_info(x_admin_key: Optional[str] = Header(default=None)):
    require_operator(x_admin_key)
    async with async_session() as session:
        all_cached = (await session.execute(select(CachedSearch))).scalars().all()
        return {
            "total_cached_searches": len(all_cached),
            "searches": [
                {
                    "hash": c.search_hash,
                    "params": json.loads(c.search_params),
                    "result_count": len(_cached_items(json.loads(c.results))),
                    "sample_lead": (_cached_items(json.loads(c.results))[0]
                                    if _cached_items(json.loads(c.results)) else None),
                    "created_at": c.created_at.isoformat() if c.created_at else None,
                }
                for c in all_cached
            ],
        }


# =============================================================================
# Provider filter diagnostics
# =============================================================================
#
# Bytemine and Crustdata return totalCount 0 for ICPs that GetLeads answers with
# a full page — the same job title, the same industry, the same headcount band.
# Three fixes have been aimed at that from a reading of the request bodies and
# none of them moved it, because a body that looks correct and a body that
# matches their index are not the same thing and no amount of re-reading tells
# them apart.
#
# So: stop guessing and ask. This adds one filter at a time and reports the
# count after each, which turns "the search returns nothing" into "the search
# returns nothing once <field> is added" — a fact rather than a hypothesis.
#
# It is safe to run. Every probe asks for a single row, and a probe that matches
# nothing returns nothing, which is the case being investigated and the case
# these providers do not bill for. A full sweep of a four-filter ICP across
# three providers costs at most twelve records.

DIAGNOSTIC_FILTER_ORDER = (
    "job_title", "seniority", "industry", "company_size",
    "location", "company_location", "departments", "keywords",
)

DIAGNOSTIC_PROVIDERS = ("bytemine", "crustdata", "getleads")


async def probe_provider_filters(name: str, params: dict) -> dict:
    """Run one provider's search for a single row and report what came back."""
    try:
        if name == "bytemine":
            result = await bytemine_person_search(params, 1)
        elif name == "crustdata":
            result = await crustdata_person_search(params, 1)
        elif name == "getleads":
            result = await getleads_person_search(params, 1)
        else:
            return {"outcome": "not_probed"}
    except ProviderUnsupported as refusal:
        return {"outcome": "unsupported_filter", "field": refusal.field}
    except HTTPException as failure:
        return {"outcome": "error", "status": failure.status_code,
                "detail": str(failure.detail)[:300]}
    except Exception as failure:  # noqa: BLE001 — a probe reports, never raises
        return {"outcome": "error", "detail": f"{type(failure).__name__}: {failure}"[:300]}

    return {"outcome": "ok", "total": result.get("total"),
            "returned": len(result.get("profiles") or [])}


def _monid_endpoint_variants(endpoint: str) -> list:
    """Spellings of one endpoint id worth asking the gateway about.

    Every id in _MONID_TOOLS is now confirmed live, so this is a safety net
    rather than a search: it exists because the catalog is someone else's and
    can be re-keyed without warning, and because a correction typed into
    MONID_ENDPOINT_OVERRIDES may arrive in whichever spelling its author had
    to hand. `inspect` is free, so probing a few forms costs nothing and
    answers with the gateway's own word instead of a guess.

    The spellings, in the order asked:

      /v1/people/search/work-email   the live key: the wire path with its slash
      v1/people/search/work-email    the compiled lock file's stripped form
      /v1/people/search              without the email-type suffix, in case
      v1/people/search               that split stops being a catalog key
    """
    found: list = []

    def add(value: str) -> None:
        slashed = _monid_endpoint(value)
        if not slashed or slashed == "/":
            return
        for form in (slashed, slashed.lstrip("/")):
            if form not in found:
                found.append(form)

    add(endpoint)
    for suffix in ("/work-email", "/personal-email"):
        if _monid_endpoint(endpoint).endswith(suffix):
            add(_monid_endpoint(endpoint)[: -len(suffix)])
    return found


def _monid_said(payload) -> Optional[str]:
    """The gateway's own error wording, flattened to one line.

    Their envelope is `{error: {code, message}}` on some paths and a bare
    `{message: ...}` on others, so both are read. Anything else is truncated
    rather than dropped: an unrecognised shape is still evidence, and this is
    the one place that gets to see it.
    """
    if not isinstance(payload, dict):
        return None if payload is None else str(payload)[:200]
    error = payload.get("error")
    if isinstance(error, dict):
        said = f"{error.get('code') or ''} {error.get('message') or ''}".strip()
        if said:
            return said[:300]
    if isinstance(error, str) and error:
        return error[:300]
    message = payload.get("message")
    if message:
        return str(message)[:300]
    return json.dumps(payload)[:300]


@app.get("/monid/catalog")
async def monid_catalog(
    query: str = None,
    limit: int = 10,
    x_admin_key: Optional[str] = Header(default=None),
):
    """What the Monid gateway actually holds, read off the gateway itself.

    This exists because the tool table in this file could not be verified
    against the live catalog: api.monid.ai is unreachable from the environment
    the integration was written in, so every (provider, endpoint) pair in
    _MONID_TOOLS is read from their published CLI and connector repo rather
    than confirmed. Their live catalog is known to be larger than the public
    one and not identically keyed, so an id here can name the right vendor and
    the wrong key.

    Hit this once after deploying. For each registered tool it reports whether
    the gateway recognises the id, and `discover` ranks the live catalog for a
    job in its own spelling. Anything that comes back unknown is corrected with
    MONID_ENDPOINT_OVERRIDES — no deploy, no code change.

    `inspect` and `discover` are both free, per their own pricing, so this
    costs nothing to run.
    """
    require_operator(x_admin_key)
    if not monid_configured():
        return {"configured": False,
                "detail": "MONID_API_KEY is not set, so the gateway cannot be "
                          "called. Set it in Railway."}

    who_status, who = await monid_call("GET", "/v1/auth/whoami")
    bal_status, balance = await monid_call("GET", "/v1/wallet/balance")

    tools = {}
    for name in sorted(_MONID_TOOLS):
        pair = monid_tool(name)
        if not pair:
            tools[name] = {"registered": None, "known": False}
            continue
        provider, endpoint = pair
        entry = {
            "registered": f"{provider}:{endpoint}",
            "known": False,
            "held_off": not monid_tool_available(name),
        }
        tried = {}
        for candidate in _monid_endpoint_variants(endpoint):
            status, found = await monid_call(
                "POST", "/v1/inspect",
                body={"provider": provider, "endpoint": candidate})
            tried[candidate] = status
            if status == 200 and isinstance(found, dict):
                entry["known"] = True
                entry["live_spelling"] = f"{provider}:{candidate}"
                entry["price"] = found.get("price")
                entry["summary"] = (found.get("summary")
                                    or found.get("description"))
                # The first spelling the gateway accepts is the answer; the
                # rest would only cost more round trips to confirm it.
                break
            # The gateway's own words. Without them a 404 is ambiguous in the
            # one way that matters: an id this catalog does not carry, versus a
            # verb this credential may not call. Those need opposite fixes, and
            # guessing between them is what this endpoint exists to avoid.
            entry["gateway_said"] = _monid_said(found)
        entry["status"] = tried.get(endpoint)
        entry["tried"] = tried
        if entry.get("live_spelling") and entry["live_spelling"] != entry["registered"]:
            entry["fix"] = {name: entry["live_spelling"]}
        tools[name] = entry

    discovered = None
    discover_error = None
    if query:
        status, ranked = await monid_call("POST", "/v1/discover",
                                          body={"query": query,
                                                "limit": max(1, min(limit, 25))})
        if status == 200 and isinstance(ranked, dict):
            discovered = [
                {"provider": r.get("provider"),
                 "endpoint": r.get("endpoint"),
                 "score": r.get("score"),
                 "price": r.get("price"),
                 "description": (r.get("description") or "")[:200]}
                for r in (ranked.get("results") or [])
                if isinstance(r, dict)
            ]
            # An empty ranking is itself an answer, and a different one from a
            # refused call: say which happened rather than returning null for
            # both.
            if not discovered:
                discover_error = {"status": status,
                                  "gateway_said": "ranked nothing for this query",
                                  "keys": sorted(ranked.keys())}
        else:
            discover_error = {"status": status,
                              "gateway_said": _monid_said(ranked)}

    unknown = sorted(n for n, t in tools.items() if not t.get("known"))

    # Everything the probe found that disagrees with the built-in table,
    # assembled into the exact value MONID_ENDPOINT_OVERRIDES wants. The point
    # is that nobody has to hand-write JSON from a report: copy this one string
    # into Railway and the table is corrected.
    corrections = {}
    for name, entry in tools.items():
        fix = entry.get("fix")
        if fix:
            corrections.update(fix)
    suggested = json.dumps(corrections, separators=(",", ":")) if corrections else None
    return {
        "configured": True,
        "whoami": who if who_status == 200 else {"status": who_status},
        "balance": balance if bal_status == 200 else {"status": bal_status},
        "tools": tools,
        "unknown_tools": unknown,
        "suggested_endpoint_overrides": suggested,
        "discover_error": discover_error,
        "next_step": (
            f"Set MONID_ENDPOINT_OVERRIDES to {suggested} in Railway — the "
            "probe found a spelling the gateway accepts for "
            f"{len(corrections)} tool(s)."
            if suggested else
            "Every registered tool is live; nothing to correct."
            if not unknown else
            "No probed spelling was accepted for the tools in unknown_tools. "
            "Read `tried` and `gateway_said` on each: if every spelling gets "
            "the same refusal, this is a credential scope rather than a wrong "
            "id — check the key's scopes under whoami against what /v1/inspect "
            "needs. Pass ?query=... to have the gateway rank its own catalog."
        ),
        "contactout_routed_via_monid": contactout_routed_via_monid(),
        # Routing is off whenever a direct key is present, and from the outside
        # that looks identical to routing being broken. An expired key still
        # reads as "set", so this says which of the two it is.
        "contactout_routing": (
            "routed through Monid"
            if contactout_routed_via_monid() else
            "NOT routed: CONTACTOUT_API_KEY is still set, and a direct key "
            "always wins. Clear that variable in Railway to route ContactOut "
            "through the gateway."
            if settings.contactout_api_key else
            "NOT routed: MONID_API_KEY is not set."
        ),
    }


@app.get("/diagnostics/provider-filters")
async def diagnose_provider_filters_from_url(
    x_admin_key: Optional[str] = Header(default=None),
    query: str = None,
    job_title: str = None,
    industry: str = None,
    company_size: str = None,
    location: str = None,
    seniority: str = None,
    keywords: str = None,
):
    """The same probe, reachable from a browser address bar.

    The POST below is the real shape, but a diagnostic nobody can run does not
    diagnose anything: this is meant to be pasted into a URL bar by whoever is
    watching the logs, without a terminal or an HTTP client in the way.
    """
    require_operator(x_admin_key)
    # Already authorised above; the delegate re-checks the same key.
    return await diagnose_provider_filters(SearchRequest(
        query=query, job_title=job_title, industry=industry,
        company_size=company_size, location=location, seniority=seniority,
        keywords=keywords), x_admin_key)


@app.post("/diagnostics/provider-filters")
async def diagnose_provider_filters(
    request: SearchRequest,
    x_admin_key: Optional[str] = Header(default=None),
):
    """Find which filter empties a provider's search.

    Send the ICP that returns nothing. Each provider is searched with the first
    filter alone, then the first two, and so on; the step where the count drops
    to zero names the filter their index disagrees with us about.

    A provider whose count is zero on its very first filter has a problem with
    the whole integration rather than one field, which is just as useful to
    know and is not something the request body can tell us.
    """
    require_operator(x_admin_key)
    params = await resolve_search_params(request)
    present = [f for f in DIAGNOSTIC_FILTER_ORDER if params.get(f)]
    if not present:
        raise HTTPException(
            status_code=400,
            detail="Send the search that returns nothing — there are no filters here to isolate.")

    report: dict = {}
    for name in DIAGNOSTIC_PROVIDERS:
        if not provider_configured(name):
            report[name] = {"steps": [], "verdict": "not configured"}
            continue

        steps: list = []
        verdict = None
        applied: dict = {}
        for field in present:
            applied[field] = params[field]
            outcome = await probe_provider_filters(name, dict(applied))
            steps.append({"added": field, "value": applied[field], **outcome})
            print(f"probe {name}: +{field} -> {outcome}")

            if outcome["outcome"] == "ok" and not outcome.get("total"):
                verdict = (f"empty once {field}={applied[field]!r} is applied"
                           if len(applied) > 1 else
                           f"empty on {field}={applied[field]!r} alone — this is the "
                           "whole integration, not one filter")
                break
            if outcome["outcome"] != "ok":
                verdict = f"stopped at {field}: {outcome['outcome']}"
                break

        report[name] = {"steps": steps, "verdict": verdict or "no filter emptied it"}

    return {"params": {f: params[f] for f in present}, "providers": report}


# =============================================================================
# Provider request-shape probes
# =============================================================================
#
# The filter probe above narrowed the two zeros to different problems, and
# neither is a filter value:
#
#   bytemine  — empty on job_title alone. Nothing is wrong with the ICP; the
#               request itself is not reaching the index.
#   crustdata — 4,353,682 for the title, 0 the moment industry is added. The
#               "(.)" operator and the experience.employment_details.current.
#               prefix are therefore both fine, since the title filter uses
#               both. Only the industry field or its value is wrong.
#
# So this probe varies the *request shape* rather than the ICP, and reports the
# count each shape returns. The decisive one for Bytemine is the empty body: a
# filterless search that returns rows means the index is reachable and our
# filter keys are wrong, and one that returns nothing means the envelope, the
# path or the credentials are.
#
# Every probe asks for a single row.

BYTEMINE_SHAPE_PROBES = (
    # The decisive one: no filters at all. Answered 168,465,180 in production,
    # which is how we learned the request arrives and the response parsing was
    # the bug (see bytemine_person_search).
    ("no filters", {}),
    ("jobTitles (current)", {"jobTitles": ["Founder"]}),
    ("job_titles, the spelling GetLeads uses", {"job_titles": ["Founder"]}),
    ("titles", {"titles": ["Founder"]}),
    ("jobTitle, singular", {"jobTitle": "Founder"}),
    ("page 1 rather than 0", {"jobTitles": ["Founder"], "page": 1}),

    # employeeSizes is the next zero. With the response parsing fixed,
    # {"jobTitles": ["Owner"], "employeeSizes": ["1-10"]} still returns
    # totalCount 0 while the title alone returns 1,297,933 — so the band string
    # is the thing this endpoint does not recognise. These are the shapes worth
    # trying before guessing at a fix.
    ("employeeSizes 1-10 (current)",
     {"jobTitles": ["Founder"], "employeeSizes": ["1-10"]}),
    ("employeeSize, singular",
     {"jobTitles": ["Founder"], "employeeSize": "1-10"}),
    ("employeeSizes 1-10 spaced",
     {"jobTitles": ["Founder"], "employeeSizes": ["1 - 10"]}),
    ("employeeSizes 1_10",
     {"jobTitles": ["Founder"], "employeeSizes": ["1_10"]}),
    ("numeric min/max, the shape GetLeads takes",
     {"jobTitles": ["Founder"], "employeesMin": 1, "employeesMax": 10}),
    ("employeeCount min/max",
     {"jobTitles": ["Founder"], "employeeCountMin": 1, "employeeCountMax": 10}),
)

# Each is ANDed with the title filter that already works, so the only thing
# changing between rows is how the industry is expressed.
_CD_INDUSTRY_ALT = "experience.employment_details.current.company_professional_network_industry"

CRUSTDATA_INDUSTRY_PROBES = (
    ("company_industries (.) Title Case (current)", _CD_INDUSTRY, "(.)", "Computer Software"),
    ("company_industries (.) lowercase", _CD_INDUSTRY, "(.)", "computer software"),
    ("company_industries =", _CD_INDUSTRY, "=", "Computer Software"),
    ("company_professional_network_industry (.)", _CD_INDUSTRY_ALT, "(.)", "Computer Software"),
    ("company_professional_network_industry =", _CD_INDUSTRY_ALT, "=", "Computer Software"),
)


async def probe_bytemine_shape(body: dict) -> dict:
    """One Bytemine contact search with a hand-built body."""
    try:
        data = await bytemine_call("/contacts/search", {"pageSize": 1, "page": 0, **body})
    except HTTPException as failure:
        return {"outcome": "error", "status": failure.status_code,
                "detail": str(failure.detail)[:200]}
    except Exception as failure:  # noqa: BLE001 — a probe reports, never raises
        return {"outcome": "error", "detail": f"{type(failure).__name__}: {failure}"[:200]}
    return {"outcome": "ok", "total": data.get("totalCount"),
            "returned": len(data.get("contacts") or [])}


async def probe_crustdata_shape(filters: dict) -> dict:
    """One Crustdata person search with a hand-built filter tree."""
    body = {
        "limit": 1,
        "fields": ["crustdata_person_id", "basic_profile", "experience"],
        "filters": filters,
        "sorts": [{"field": "crustdata_person_id", "order": "asc"}],
    }
    headers = {
        "Authorization": f"Bearer {settings.crustdata_api_key}",
        "x-api-version": CRUSTDATA_VERSION,
        "Content-Type": "application/json",
    }
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(f"{CRUSTDATA_BASE}/person/search",
                                     headers=headers, json=body)
    except httpx.HTTPError as failure:
        return {"outcome": "error", "detail": f"unreachable: {failure}"[:200]}

    if resp.status_code != 200:
        return {"outcome": "error", "status": resp.status_code,
                "detail": resp.text[:200]}
    data = resp.json()
    return {"outcome": "ok", "total": data.get("total_count"),
            "returned": len(data.get("profiles") or [])}


@app.get("/diagnostics/provider-shapes")
async def diagnose_provider_shapes(
    job_title: str = "Founder",
    x_admin_key: Optional[str] = Header(default=None),
):
    """Vary the request shape, not the ICP, and report what each one finds.

    Reachable from a browser for the same reason the filter probe is: the
    person who needs the answer is the one reading the logs.
    """
    require_operator(x_admin_key)
    report: dict = {}

    if provider_configured("bytemine"):
        rows = []
        for label, body in BYTEMINE_SHAPE_PROBES:
            shaped = dict(body)
            for key in ("jobTitles", "job_titles", "titles"):
                if key in shaped:
                    shaped[key] = [job_title]
            if "jobTitle" in shaped:
                shaped["jobTitle"] = job_title
            outcome = await probe_bytemine_shape(shaped)
            print(f"shape bytemine [{label}] -> {outcome}")
            rows.append({"shape": label, "body": shaped, **outcome})

        empty = next((r for r in rows if r["shape"] == "no filters"), {})
        if empty.get("outcome") == "ok" and empty.get("total"):
            verdict = ("the index is reachable and a filterless search finds "
                       "people — so the filter keys are what it is not reading")
        elif empty.get("outcome") == "ok":
            verdict = ("even a filterless search finds nothing — this is the "
                       "envelope, the path or the credentials, not the filters")
        else:
            verdict = f"could not complete the filterless probe: {empty.get('detail')}"

        sizes = [r["shape"] for r in rows
                 if "employee" in r["shape"].lower()
                 and r.get("outcome") == "ok" and r.get("total")]
        verdict += ("; headcount expressible as: " + ", ".join(sizes) if sizes
                    else "; no headcount shape returns anything")
        report["bytemine"] = {"probes": rows, "verdict": verdict}

    if provider_configured("crustdata"):
        rows = []
        title = {"field": _CD_TITLE, "type": "(.)", "value": job_title}
        for label, field, op, value in CRUSTDATA_INDUSTRY_PROBES:
            filters = {"op": "and", "conditions": [
                title, {"field": field, "type": op, "value": value}]}
            outcome = await probe_crustdata_shape(filters)
            print(f"shape crustdata [{label}] -> {outcome}")
            rows.append({"shape": label, "field": field, "operator": op,
                         "value": value, **outcome})

        works = [r["shape"] for r in rows
                 if r.get("outcome") == "ok" and r.get("total")]
        report["crustdata"] = {
            "probes": rows,
            "verdict": (f"these express the industry: {', '.join(works)}" if works
                        else "no spelling of the industry filter returns anything"),
        }

    return {"job_title": job_title, "providers": report}


# =============================================================================
# Run with: uvicorn main:app --reload
# =============================================================================
