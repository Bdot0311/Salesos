"""The operator endpoint that says which providers are out of credit.

The latches existed long before anything could read them. A provider that runs
out of balance is skipped in silence: the search still answers, with fewer or
no contacts, and downstream that reads as a weak ICP rather than an empty
wallet. The only way to find out was to read the service log.
"""
import asyncio
import os
import time
import unittest
from unittest.mock import patch

# The same defaults test_search_features.py sets, and for the same reason:
# settings are read when main is imported, and unittest discovery imports this
# module first. Without these, main initialises with no Wiza or Crustdata key
# and that file's provider-state and health tests see a degraded chain they did
# not ask for -- five failures in a suite that passes when either file runs
# alone.
os.environ.setdefault("DATABASE_URL", "postgresql://user:pass@localhost/test")
os.environ.setdefault("WIZA_API_KEY", "test-wiza")
os.environ.setdefault("CRUSTDATA_API_KEY", "test-crustdata")

import main
from fastapi import HTTPException


class ProviderStatusTests(unittest.TestCase):
    def setUp(self):
        main._balance_cache.clear()
        main._balance_last_good.clear()
        # No test here may reach a real vendor: every balance reader but
        # Fiber's (whose fiber_org_credits the tests patch) answers nothing.
        async def _no_balance():
            return None
        readers = {name: _no_balance for name in main.BALANCE_READERS}
        readers["fiber"] = main.fiber_balance
        self._readers = patch.object(main, "BALANCE_READERS", readers)
        self._readers.start()
        self.addCleanup(self._readers.stop)
        main._exhausted_until.clear()
        main._exhausted_streak.clear()
        main._exhausted_since.clear()
        self._admin = main.settings.admin_api_key
        self._billing = main.settings.billing_admin_key
        main.settings.admin_api_key = "operator-key"

    def tearDown(self):
        main._exhausted_until.clear()
        main._exhausted_streak.clear()
        main._exhausted_since.clear()
        main.settings.admin_api_key = self._admin
        main.settings.billing_admin_key = self._billing

    def status(self, key="operator-key"):
        return asyncio.run(main.providers_status(x_admin_key=key))

    def test_requires_the_operator_key(self):
        # It names which suppliers we buy from and which accounts are empty.
        with self.assertRaises(HTTPException) as caught:
            self.status(key="wrong")
        self.assertEqual(caught.exception.status_code, 401)

    def test_fails_closed_when_no_key_is_configured(self):
        # An unset environment variable must not be the thing that keeps an
        # operator endpoint public.
        main.settings.admin_api_key = ""
        main.settings.billing_admin_key = ""
        with self.assertRaises(HTTPException) as caught:
            self.status(key=None)
        self.assertEqual(caught.exception.status_code, 503)

    def test_quiet_when_nothing_is_latched(self):
        out = self.status()
        self.assertFalse(out["any_out_of_credits"])
        self.assertEqual(out["out_of_credits"], [])
        # Every provider in the chain is still listed, so "configured but
        # never called" is distinguishable from "not configured".
        named = {p["provider"] for p in out["providers"]}
        for name in main.PROVIDER_ORDER:
            self.assertIn(name, named)

    def test_reports_a_latched_provider(self):
        main.provider_note_exhausted("fiber", True, "Fiber")
        out = self.status()
        self.assertTrue(out["any_out_of_credits"])
        self.assertEqual(out["out_of_credits"], ["fiber"])
        row = next(p for p in out["providers"] if p["provider"] == "fiber")
        self.assertTrue(row["out_of_credits"])
        self.assertGreater(row["retry_in_seconds"], 0)
        self.assertEqual(row["consecutive_empty_checks"], 1)
        # Wall clock, so "empty since yesterday" survives the backoff doubling.
        self.assertIsNotNone(row["since"])

    def test_since_does_not_move_as_the_backoff_doubles(self):
        main.provider_note_exhausted("coldiq", True, "ColdIQ")
        first = self.status()
        since = next(p for p in first["providers"] if p["provider"] == "coldiq")["since"]
        wait_one = next(p for p in first["providers"] if p["provider"] == "coldiq")["retry_in_seconds"]
        main.provider_note_exhausted("coldiq", True, "ColdIQ")
        second = self.status()
        row = next(p for p in second["providers"] if p["provider"] == "coldiq")
        self.assertEqual(row["since"], since, "down-since must not reset on each empty check")
        self.assertGreater(row["retry_in_seconds"], wait_one, "the backoff should double")
        self.assertEqual(row["consecutive_empty_checks"], 2)

    def test_a_good_answer_clears_it(self):
        # A top-up is noticed without a deploy: the next non-402 resets it.
        main.provider_note_exhausted("getleads", True, "GetLeads")
        main._exhausted_until["getleads"] = time.monotonic() - 1  # latch expired
        main.provider_note_exhausted("getleads", False, "GetLeads")
        out = self.status()
        row = next(p for p in out["providers"] if p["provider"] == "getleads")
        self.assertFalse(row["out_of_credits"])
        self.assertEqual(row["consecutive_empty_checks"], 0)
        self.assertIsNone(row["since"])

    def test_includes_a_latched_provider_outside_the_chain(self):
        # monid and hunter are reached through a gateway rather than appearing
        # in PROVIDER_ORDER, and an operator still needs to see them run dry.
        self.assertNotIn("monid", main.PROVIDER_ORDER)
        main.provider_note_exhausted("monid", True, "Monid")
        out = self.status()
        self.assertIn("monid", out["out_of_credits"])


if __name__ == "__main__":
    unittest.main()


class FiberCreditsTests(unittest.TestCase):
    """What Fiber says is left, which the latch alone cannot report.

    provider_note_exhausted can say a 402 happened. It cannot say how much is
    left or when the period resets, so "empty" and "40 credits left and the
    next page costs 2" look the same from the panel.
    """

    def setUp(self):
        main._balance_cache.clear()
        main._balance_last_good.clear()
        # No test here may reach a real vendor: every balance reader but
        # Fiber's (whose fiber_org_credits the tests patch) answers nothing.
        async def _no_balance():
            return None
        readers = {name: _no_balance for name in main.BALANCE_READERS}
        readers["fiber"] = main.fiber_balance
        self._readers = patch.object(main, "BALANCE_READERS", readers)
        self._readers.start()
        self.addCleanup(self._readers.stop)
        main._exhausted_until.clear()
        main._exhausted_streak.clear()
        main._exhausted_since.clear()
        self._key = main.settings.fiber_api_key
        self._admin = main.settings.admin_api_key
        main.settings.admin_api_key = "operator-key"

    def tearDown(self):
        main.settings.fiber_api_key = self._key
        main.settings.admin_api_key = self._admin
        main._exhausted_until.clear()
        main._exhausted_streak.clear()
        main._exhausted_since.clear()

    def test_returns_none_without_a_key(self):
        main.settings.fiber_api_key = ""
        self.assertIsNone(asyncio.run(main.fiber_org_credits()))

    def test_reads_the_first_organization_row(self):
        main.settings.fiber_api_key = "k"
        body = {"output": [{"organizationId": "o1", "max": 5000, "used": 4980,
                            "available": 20, "usagePeriodResetsOn": "2026-12-31"}]}

        class Resp:
            status_code = 200
            def json(self): return body

        class Client:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            async def get(self, url, params=None):
                # The key may only go in the query string here, and nothing
                # may log this URL: fiber_call prints its path and body on
                # every request, and doing that here writes the key into the
                # Railway logs.
                assert params and params.get("apiKey") == "k", "key must be a query param"
                assert "get-org-credits" in url
                return Resp()

        with patch.object(main.httpx, "AsyncClient", lambda *a, **k: Client()):
            got = asyncio.run(main.fiber_org_credits())
        self.assertEqual(got, {"available": 20, "max": 5000, "used": 4980, "resets_on": "2026-12-31"})

    def test_survives_a_bad_shape_without_raising(self):
        main.settings.fiber_api_key = "k"
        for body in ({}, {"output": []}, {"output": "nope"}, {"output": [None]}):
            class Resp:
                status_code = 200
                def json(self, _b=body): return _b

            class Client:
                async def __aenter__(self): return self
                async def __aexit__(self, *a): return False
                async def get(self, url, params=None): return Resp()

            with patch.object(main.httpx, "AsyncClient", lambda *a, **k: Client()):
                self.assertIsNone(asyncio.run(main.fiber_org_credits()), body)

    def test_a_non_200_is_not_a_crash(self):
        main.settings.fiber_api_key = "k"

        class Resp:
            status_code = 500
            def json(self): raise AssertionError("must not parse a non-200")

        class Client:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            async def get(self, url, params=None): return Resp()

        with patch.object(main.httpx, "AsyncClient", lambda *a, **k: Client()):
            self.assertIsNone(asyncio.run(main.fiber_org_credits()))

    def test_the_panel_carries_the_balance(self):
        main.settings.fiber_api_key = "k"

        async def fake_credits():
            return {"available": 20, "max": 5000, "used": 4980, "resets_on": "2026-12-31"}

        with patch.object(main, "fiber_org_credits", fake_credits):
            out = asyncio.run(main.providers_status(x_admin_key="operator-key"))
        fiber = next(p for p in out["providers"] if p["provider"] == "fiber")
        self.assertEqual(fiber["credits"]["available"], 20)
        # Low but not latched: the distinction the panel exists to show.
        self.assertFalse(fiber["out_of_credits"])

    def test_no_balance_key_when_fiber_cannot_be_asked(self):
        async def none_credits():
            return None

        with patch.object(main, "fiber_org_credits", none_credits):
            out = asyncio.run(main.providers_status(x_admin_key="operator-key"))
        fiber = next(p for p in out["providers"] if p["provider"] == "fiber")
        self.assertNotIn("credits", fiber)
