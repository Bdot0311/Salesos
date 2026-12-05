"""How much is left on each data vendor's account, for the operator panel.

The out-of-credit latch only says an account already ran dry. Brandon asked
for a card that shows every vendor's balance so he can top up before that, so
each vendor that publishes a balance call is read here.
"""
import asyncio
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("DATABASE_URL", "postgresql://user:pass@localhost/test")
os.environ.setdefault("WIZA_API_KEY", "test-wiza")
os.environ.setdefault("CRUSTDATA_API_KEY", "test-crustdata")

import main


class FakeResp:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


def fake_client(status, body, calls):
    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, headers=None, params=None):
            calls.append(("GET", url, headers or {}, params))
            return FakeResp(status, body)

        async def post(self, url, headers=None, json=None):
            calls.append(("POST", url, headers or {}, json))
            return FakeResp(status, body)

    return lambda *a, **k: Client()


KEYS = {
    "crustdata_api_key": "secret-crust",
    "enrichso_api_key": "sk_secret-enrich",
    "wiza_api_key": "secret-wiza",
    "findymail_api_key": "secret-findy",
    "moltsets_api_key": "secret-molt",
    "fiber_api_key": "secret-fiber",
}


class VendorBalanceTests(unittest.TestCase):
    def setUp(self):
        main._balance_cache.clear()
        main._balance_last_good.clear()
        self._saved = {k: getattr(main.settings, k) for k in KEYS}
        for k, v in KEYS.items():
            setattr(main.settings, k, v)
        self._admin = main.settings.admin_api_key
        main.settings.admin_api_key = "operator-key"

    def tearDown(self):
        main._balance_cache.clear()
        main._balance_last_good.clear()
        for k, v in self._saved.items():
            setattr(main.settings, k, v)
        main.settings.admin_api_key = self._admin

    def read(self, reader, status, body):
        calls = []
        with patch.object(main.httpx, "AsyncClient", fake_client(status, body, calls)):
            got = asyncio.run(reader())
        return got, calls

    def assert_key_not_in_url(self, calls, key):
        for _, url, _, _ in calls:
            self.assertNotIn(key, url, "a key in the URL ends up in logs")

    def test_crustdata_reads_credits_and_the_recurring_grant(self):
        got, calls = self.read(main.crustdata_balance, 200, {"account": {
            "credits": 3915.5, "recurring_credits": 10000,
            "recurring_credits_frequency": "monthly",
            "recurring_credits_refresh_date": "2026-12-06T00:00:00+00:00"}})
        self.assertEqual(got["remaining"], 3915.5)
        self.assertEqual(got["limit"], 10000)
        self.assertEqual(got["resets_on"], "2026-12-06T00:00:00+00:00")
        method, url, headers, _ = calls[0]
        self.assertEqual((method, url), ("GET", "https://api.crustdata.com/account/credits"))
        self.assertEqual(headers["x-api-version"], main.CRUSTDATA_VERSION)
        self.assert_key_not_in_url(calls, "secret-crust")

    def test_crustdata_reports_the_key_budget_when_it_is_lower(self):
        got, _ = self.read(main.crustdata_balance, 200, {"account": {
            "credits": 5000, "recurring_credits": 0,
            "api_key_budget": {"remaining_credits": 12}}})
        self.assertEqual(got["remaining"], 12)
        self.assertIsNone(got["limit"])

    def test_enrichso_reads_the_wallet(self):
        got, calls = self.read(main.enrichso_balance, 200, {"success": True, "data": {"balance": 840}})
        self.assertEqual(got["remaining"], 840)
        self.assertTrue(calls[0][1].endswith("/api/v3/wallets/balance"))
        self.assertEqual(calls[0][2]["x-api-key"], "sk_secret-enrich")
        self.assert_key_not_in_url(calls, "secret-enrich")

    def test_wiza_headlines_api_credits_and_keeps_the_rest(self):
        got, calls = self.read(main.wiza_balance, 200, {"credits": {
            "email_credits": 125, "phone_credits": "50", "export_credits": 20, "api_credits": 1000}})
        self.assertEqual(got["remaining"], 1000)
        self.assertEqual(got["breakdown"], {"email": 125, "phone": 50, "export": 20, "api": 1000})
        self.assertEqual(calls[0][1], "https://wiza.co/api/meta/credits")
        self.assert_key_not_in_url(calls, "secret-wiza")

    def test_findymail_reads_a_credit_number_loosely(self):
        got, calls = self.read(main.findymail_balance, 200, {"credits": 2400, "verifier_credits": 900})
        self.assertEqual(got["remaining"], 2400)
        self.assertEqual(got["breakdown"], {"credits": 2400, "verifier_credits": 900})
        self.assertTrue(calls[0][1].endswith("/api/credits"))

    def test_findymail_reports_nothing_for_an_unknown_shape(self):
        got, _ = self.read(main.findymail_balance, 200, {"plan": "pro", "seats": 3})
        self.assertIsNone(got)

    def test_moltsets_reads_credit_balance(self):
        got, calls = self.read(main.moltsets_balance, 200, {"credit_balance": 250, "unlimited": False})
        self.assertEqual(got["remaining"], 250)
        self.assertEqual(calls[0][0], "POST")
        self.assertTrue(calls[0][1].endswith("/get_account"))

    def test_moltsets_unlimited_is_not_a_zero(self):
        got, _ = self.read(main.moltsets_balance, 200, {"credit_balance": 0, "unlimited": True})
        self.assertTrue(got["unlimited"])
        self.assertIsNone(got["remaining"])

    def test_every_reader_is_none_on_a_refusal_or_bad_body(self):
        for reader in (main.crustdata_balance, main.enrichso_balance, main.wiza_balance,
                       main.findymail_balance, main.moltsets_balance):
            for status, body in ((401, {"error": "nope"}), (500, ValueError("x")),
                                 (200, ValueError("not json")), (200, ["a"]), (200, {})):
                got, _ = self.read(reader, status, body)
                self.assertIsNone(got, (reader.__name__, status, body))

    def test_no_key_means_no_call(self):
        for k in KEYS:
            setattr(main.settings, k, "")
        for reader in (main.crustdata_balance, main.enrichso_balance, main.wiza_balance,
                       main.findymail_balance, main.moltsets_balance):
            got, calls = self.read(reader, 200, {})
            self.assertIsNone(got)
            self.assertEqual(calls, [], reader.__name__)

    def test_an_unreachable_vendor_is_none_not_a_crash(self):
        class Boom:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def get(self, *a, **k):
                raise main.httpx.ConnectTimeout("slow")

        with patch.object(main.httpx, "AsyncClient", lambda *a, **k: Boom()):
            self.assertIsNone(asyncio.run(main.wiza_balance()))

    def test_status_carries_every_balance_and_keeps_fibers_credits(self):
        async def fiber():
            return {"available": 20, "max": 5000, "used": 4980, "resets_on": "2026-12-31"}

        async def wiza():
            return main._balance(1000, breakdown={"api": 1000})

        async def nothing():
            return None

        readers = dict(main.BALANCE_READERS, fiber=main.fiber_balance, wiza=wiza,
                       crustdata=nothing, enrichso=nothing, findymail=nothing, moltsets=nothing)
        with patch.object(main, "fiber_org_credits", fiber), patch.object(main, "BALANCE_READERS", readers):
            out = asyncio.run(main.providers_status(x_admin_key="operator-key"))
        rows = {p["provider"]: p for p in out["providers"]}
        self.assertEqual(rows["fiber"]["balance"]["remaining"], 20)
        self.assertEqual(rows["fiber"]["balance"]["limit"], 5000)
        self.assertNotIn("_fiber_credits", rows["fiber"]["balance"])
        self.assertEqual(rows["fiber"]["credits"]["available"], 20)
        self.assertEqual(rows["wiza"]["balance"]["remaining"], 1000)
        self.assertNotIn("balance", rows["crustdata"])

    def test_balances_are_cached_for_a_minute(self):
        count = {"n": 0}

        async def wiza():
            count["n"] += 1
            return main._balance(5)

        async def nothing():
            return None

        readers = {name: nothing for name in main.BALANCE_READERS}
        readers["wiza"] = wiza
        with patch.object(main, "BALANCE_READERS", readers):
            asyncio.run(main.vendor_balances())
            asyncio.run(main.vendor_balances())
        self.assertEqual(count["n"], 1)

    def test_nothing_logs_a_url_or_header(self):
        # Every reader prints at most a vendor name and a status or error type.
        import inspect
        src = inspect.getsource(main._balance_request)
        self.assertNotIn("{url", src)
        self.assertNotIn("{headers", src)
        self.assertNotIn("{exc}", src)


if __name__ == "__main__":
    unittest.main()


class FakeTextResp(FakeResp):
    def __init__(self, status, body, text=""):
        super().__init__(status, body)
        self.text = text


def sequence_client(replies, calls):
    """Each request gets the next (status, body[, text]) in turn."""
    queue = list(replies)

    def answer():
        status, body, *rest = queue.pop(0)
        return FakeTextResp(status, body, rest[0] if rest else "")

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, headers=None, params=None):
            calls.append(("GET", url, headers or {}, params))
            return answer()

        async def post(self, url, headers=None, json=None):
            calls.append(("POST", url, headers or {}, json))
            return answer()

    return lambda *a, **k: Client()


class EnrichAndMoltsetsBalanceTests(unittest.TestCase):
    """Both read nothing live: Enrich.so's reply is only published as a
    schema, and MoltSets documents get_account on its MCP endpoint, not the
    REST tools endpoint the search uses. Each now reads the shapes either can
    send, and says why when it still finds no number."""

    def setUp(self):
        main._balance_cache.clear()
        main._balance_notes.clear()
        main._balance_last_good.clear()
        self._saved = {k: getattr(main.settings, k) for k in KEYS}
        for k, v in KEYS.items():
            setattr(main.settings, k, v)
        self._admin = main.settings.admin_api_key
        main.settings.admin_api_key = "operator-key"

    def tearDown(self):
        main._balance_cache.clear()
        main._balance_notes.clear()
        main._balance_last_good.clear()
        for k, v in self._saved.items():
            setattr(main.settings, k, v)
        main.settings.admin_api_key = self._admin

    def run_seq(self, reader, replies):
        calls = []
        with patch.object(main.httpx, "AsyncClient", sequence_client(replies, calls)):
            got = asyncio.run(reader())
        return got, calls

    def test_enrichso_reads_the_balance_in_any_of_its_likely_shapes(self):
        for body, want in (({"data": {"balance": {"credits": 12}}}, 12),
                           ({"balance": 5}, 5),
                           ({"success": True, "data": {"credits": "1,200"}}, 1200),
                           ({"data": {"wallet": {"available": 7.5}}}, 7.5)):
            got, _ = self.run_seq(main.enrichso_balance, [(200, body)])
            self.assertEqual(got["remaining"], want, body)

    def test_enrichso_sends_json_headers_and_retries_with_a_bearer_token(self):
        got, calls = self.run_seq(main.enrichso_balance,
                                  [(401, {"success": False}), (200, {"data": {"balance": 840}})])
        self.assertEqual(got["remaining"], 840)
        self.assertEqual(calls[0][2]["x-api-key"], "sk_secret-enrich")
        self.assertEqual(calls[0][2]["Accept"], "application/json")
        self.assertEqual(calls[1][2]["Authorization"], "Bearer sk_secret-enrich")
        self.assertNotIn("x-api-key", calls[1][2])

    def test_enrichso_says_why_it_read_nothing(self):
        got, _ = self.run_seq(main.enrichso_balance, [(200, {"success": True, "data": {"plan": "pro"}})])
        self.assertIsNone(got)
        self.assertIn("fields: data, success", main._balance_notes["enrichso"])
        got, _ = self.run_seq(main.enrichso_balance, [(403, {}), (403, {})])
        self.assertIsNone(got)
        self.assertIn("403", main._balance_notes["enrichso"])

    def test_moltsets_rest_reply_wrapped_in_results(self):
        got, calls = self.run_seq(main.moltsets_balance,
                                  [(200, {"status": "ok", "results": {"credit_balance": 250, "unlimited": False}})])
        self.assertEqual(got["remaining"], 250)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][2]["User-Agent"], main.MOLTSETS_USER_AGENT)

    def test_moltsets_falls_back_to_the_documented_mcp_call(self):
        account = '{"id":"x","plan":"free","credit_balance":180,"unlimited":false}'
        mcp = {"jsonrpc": "2.0", "id": 1,
               "result": {"content": [{"type": "text", "text": account}], "isError": False}}
        got, calls = self.run_seq(main.moltsets_balance, [(404, {"error": "unknown tool"}), (200, mcp)])
        self.assertEqual(got["remaining"], 180)
        self.assertEqual(calls[1][1], main.MOLTSETS_MCP_URL)
        self.assertEqual(calls[1][3]["params"]["name"], "get_account")
        self.assertEqual(calls[1][2]["User-Agent"], main.MOLTSETS_USER_AGENT)

    def test_moltsets_reads_an_event_stream_reply(self):
        account = '{"credit_balance":42,"unlimited":false}'
        import json as _json
        frame = _json.dumps({"jsonrpc": "2.0", "id": 1,
                             "result": {"content": [{"type": "text", "text": account}]}})
        got, _ = self.run_seq(main.moltsets_balance,
                              [(403, {}), (200, ValueError("sse"), f"event: message\ndata: {frame}\n\n")])
        self.assertEqual(got["remaining"], 42)

    def test_moltsets_note_names_both_attempts_without_the_key(self):
        got, _ = self.run_seq(main.moltsets_balance, [(403, {}), (401, {})])
        self.assertIsNone(got)
        note = main._balance_notes["moltsets"]
        self.assertIn("403", note)
        self.assertIn("401", note)
        self.assertNotIn("secret-molt", note)

    def test_status_shows_why_a_vendor_has_no_balance(self):
        async def failing():
            main._balance_note("enrichso", "balance call answered 403")
            return None

        async def nothing():
            return None

        readers = {name: nothing for name in main.BALANCE_READERS}
        readers["enrichso"] = failing
        with patch.object(main, "BALANCE_READERS", readers):
            out = asyncio.run(main.providers_status(x_admin_key="operator-key"))
        rows = {p["provider"]: p for p in out["providers"]}
        self.assertEqual(rows["enrichso"]["balance_note"], "balance call answered 403")
        self.assertNotIn("balance", rows["enrichso"])


class LiveBalanceReplyTests(EnrichAndMoltsetsBalanceTests):
    """What the live card showed after the first fix: Enrich.so answered 404
    (the path is /wallets/balance, plural), MoltSets' REST reply carries
    token_balance rather than credit_balance, and Crustdata timed out at six
    seconds though it had read fine minutes before."""

    def test_enrichso_asks_the_documented_wallets_path(self):
        body = {"success": True, "data": {"organizationId": "org", "balance": 25000,
                                          "currency": "credits", "asOf": "2025-06-03T14:22:10.000Z"}}
        got, calls = self.run_seq(main.enrichso_balance, [(200, body)])
        self.assertEqual(got["remaining"], 25000)
        self.assertEqual(calls[0][1], "https://dev.enrich.so/api/v3/wallets/balance")

    def test_moltsets_reads_token_balance_from_the_rest_reply(self):
        body = {"status": "ok", "metadata": {}, "results": {
            "plan": "free", "token_balance": 640, "unlimited": False,
            "phone_token_balance": 20, "phone_token_allowance": 50,
            "validation_token_balance": 0, "validation_token_allowance": 0,
            "scrape_token_balance": 0, "scrape_token_allowance": 0}}
        got, calls = self.run_seq(main.moltsets_balance, [(200, body)])
        self.assertEqual(got["remaining"], 640)
        self.assertEqual(got["unit"], "tokens")
        self.assertEqual(got["breakdown"], {"phone": 20})
        self.assertEqual(len(calls), 1)

    def test_moltsets_minus_one_is_unlimited_not_a_balance(self):
        got, _ = self.run_seq(main.moltsets_balance,
                              [(200, {"status": "ok", "results": {"token_balance": -1, "unlimited": False}})])
        self.assertTrue(got["unlimited"])
        self.assertIsNone(got["remaining"])

    def test_moltsets_names_the_fields_when_it_finds_no_balance(self):
        got, _ = self.run_seq(main.moltsets_balance,
                              [(200, {"status": "ok", "results": {"plan": "pro", "unlimited": False}})])
        self.assertIsNone(got)
        self.assertIn("fields: plan, unlimited", main._balance_notes["moltsets"])

    def test_crustdata_gets_a_longer_timeout(self):
        seen = {}

        class Client:
            def __init__(self, *a, **k):
                seen.update(k)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def get(self, url, headers=None, params=None):
                return FakeTextResp(200, {"account": {"credits": 968}})

        with patch.object(main.httpx, "AsyncClient", Client):
            got = asyncio.run(main.crustdata_balance())
        self.assertEqual(got["remaining"], 968)
        self.assertGreater(seen["timeout"], main.BALANCE_TIMEOUT_SECONDS)
        self.assertLess(seen["timeout"], 10)

    def test_a_missed_read_keeps_the_last_good_balance_with_its_age(self):
        answers = [main._balance(968), None]

        async def crust():
            return answers.pop(0)

        async def nothing():
            return None

        readers = {name: nothing for name in main.BALANCE_READERS}
        readers["crustdata"] = crust
        with patch.object(main, "BALANCE_READERS", readers):
            first = asyncio.run(main.vendor_balances())
            main._balance_cache.clear()
            second = asyncio.run(main.vendor_balances())
        self.assertEqual(first["crustdata"]["remaining"], 968)
        self.assertNotIn("read_at", first["crustdata"])
        self.assertEqual(second["crustdata"]["remaining"], 968)
        self.assertIn("read_at", second["crustdata"])


class MoreVendorBalanceTests(unittest.TestCase):
    """Brandon asked about the vendors still showing no balance. ColdIQ,
    ContactOut, RouterGrowth, Treg and Monid publish a balance call; GetLeads
    publishes none but some replies carry creditsRemaining."""

    SETTINGS = {
        "coldiq_api_key": "secret-coldiq",
        "contactout_api_key": "secret-contactout",
        "routergrowth_api_key": "secret-rg",
        "treg_token": "secret-treg",
        "treg_org_id": "outreign",
        "getleads_api_key": "secret-getleads",
    }

    def setUp(self):
        main._balance_cache.clear()
        main._balance_notes.clear()
        main._balance_last_good.clear()
        main._balance_seen.clear()
        self._saved = {k: getattr(main.settings, k) for k in self.SETTINGS}
        for k, v in self.SETTINGS.items():
            setattr(main.settings, k, v)
        self._admin = main.settings.admin_api_key
        main.settings.admin_api_key = "operator-key"

    def tearDown(self):
        main._balance_cache.clear()
        main._balance_notes.clear()
        main._balance_last_good.clear()
        main._balance_seen.clear()
        for k, v in self._saved.items():
            setattr(main.settings, k, v)
        main.settings.admin_api_key = self._admin

    def run_seq(self, reader, replies):
        calls = []
        with patch.object(main.httpx, "AsyncClient", sequence_client(replies, calls)):
            got = asyncio.run(reader())
        return got, calls

    def assert_no_secret_in_url(self, calls):
        for _, url, _, _ in calls:
            self.assertNotIn("secret", url)

    def test_coldiq_reads_me_credits(self):
        got, calls = self.run_seq(main.coldiq_balance, [(200, {
            "balance": 1240.5, "usedThisMonth": 310, "usd_per_credit": 0.01,
            "credit_rate_plan": "starter", "billing_scope": "personal"})])
        self.assertEqual(got["remaining"], 1240.5)
        self.assertEqual(got["breakdown"], {"used_this_month": 310})
        self.assertEqual(calls[0][1], "https://api.coldiq.com/v1/me/credits")
        self.assertEqual(calls[0][2]["Authorization"], "Bearer secret-coldiq")
        self.assert_no_secret_in_url(calls)

    def test_coldiq_unlimited(self):
        got, _ = self.run_seq(main.coldiq_balance, [(200, {"balance": 0, "usedThisMonth": 5, "unlimited": True})])
        self.assertTrue(got["unlimited"])

    def test_contactout_reads_usage_stats_loosely(self):
        got, calls = self.run_seq(main.contactout_balance, [(200, {
            "status_code": 200, "usage": {"count": 100, "quota": 1000, "remaining": 900,
                                           "phone_count": 5, "phone_remaining": 45}})])
        self.assertEqual(got["remaining"], 900)
        self.assertEqual(got["limit"], 1000)
        self.assertEqual(got["breakdown"], {"phone": 45})
        self.assertTrue(calls[0][1].startswith("https://api.contactout.com/v1/stats?period="))
        self.assertEqual(calls[0][2]["token"], "secret-contactout")
        self.assert_no_secret_in_url(calls)

    def test_contactout_without_a_direct_key_is_paid_through_monid(self):
        main.settings.contactout_api_key = None
        got, calls = self.run_seq(main.contactout_balance, [])
        self.assertIsNone(got)
        self.assertEqual(calls, [])

    def test_routergrowth_reads_the_available_dollars(self):
        got, calls = self.run_seq(main.routergrowth_balance, [(200, {
            "currency": "USD", "balance": "24.35", "reserved": "0.1", "available": "24.25",
            "signup_credit": {"left": "0.72", "expires_at": "2026-11-04T09:30:01+00:00"}})])
        self.assertEqual(got["remaining"], 24.25)
        self.assertEqual(got["unit"], "usd")
        self.assertEqual(got["breakdown"], {"held_by_running_calls": 0.1, "signup_credit": 0.72})
        self.assertEqual(calls[0][1], "https://api.routergrowth.com/v1/wallet")

    def test_treg_reads_micro_usd(self):
        got, calls = self.run_seq(main.treg_balance, [(200, {
            "balance_micro": 12_500_000, "balance_usd": "12.50", "held_micro": 250_000})])
        self.assertEqual(got["remaining"], 12.5)
        self.assertEqual(got["unit"], "usd")
        self.assertEqual(got["breakdown"], {"held_by_running_calls": 0.25})
        self.assertEqual(calls[0][1], "https://treg.to/orgs/outreign/balance")
        self.assertEqual(calls[0][2]["X-Treg-Token"], "secret-treg")

    def test_treg_never_reads_the_display_usd_field(self):
        got, _ = self.run_seq(main.treg_balance, [(200, {"balance_usd": "12.50"})])
        self.assertIsNone(got)
        self.assertIn("micro-USD", main._balance_notes["treg"])

    def test_treg_without_an_org_says_so(self):
        main.settings.treg_org_id = None
        got, calls = self.run_seq(main.treg_balance, [])
        self.assertIsNone(got)
        self.assertEqual(calls, [])
        self.assertIn("TREG_ORG_ID", main._balance_notes["treg"])

    def test_monid_wallet(self):
        async def fake_monid(method, path, body=None):
            self.assertEqual((method, path), ("GET", "/v1/wallet/balance"))
            return 200, {"balance_cents": 1999}

        with patch.object(main, "monid_configured", lambda: True), \
                patch.object(main, "monid_call", fake_monid):
            got = asyncio.run(main.monid_balance())
        self.assertEqual(got["remaining"], 19.99)
        self.assertEqual(got["unit"], "usd")

    def test_getleads_shows_the_last_balance_a_reply_reported(self):
        got = asyncio.run(main.getleads_balance())
        self.assertIsNone(got)
        self.assertIn("no balance call", main._balance_notes["getleads"])
        main.balance_seen_in_reply("getleads", {"companies": [], "creditsRemaining": 4210})
        got = asyncio.run(main.getleads_balance())
        self.assertEqual(got["remaining"], 4210)
        self.assertIn("read_at", got)

    def test_status_says_contactout_is_paid_through_monid(self):
        main.settings.contactout_api_key = None

        async def nothing():
            return None

        readers = {name: nothing for name in main.BALANCE_READERS}
        with patch.object(main, "BALANCE_READERS", readers), \
                patch.object(main, "monid_configured", lambda: True):
            out = asyncio.run(main.providers_status(x_admin_key="operator-key"))
        rows = {p["provider"]: p for p in out["providers"]}
        self.assertEqual(rows["contactout"]["balance_via"], "monid")
