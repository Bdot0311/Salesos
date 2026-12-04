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
        self._saved = {k: getattr(main.settings, k) for k in KEYS}
        for k, v in KEYS.items():
            setattr(main.settings, k, v)
        self._admin = main.settings.admin_api_key
        main.settings.admin_api_key = "operator-key"

    def tearDown(self):
        main._balance_cache.clear()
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
        self.assertTrue(calls[0][1].endswith("/api/v3/wallet/balance"))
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
        self._saved = {k: getattr(main.settings, k) for k in KEYS}
        for k, v in KEYS.items():
            setattr(main.settings, k, v)
        self._admin = main.settings.admin_api_key
        main.settings.admin_api_key = "operator-key"

    def tearDown(self):
        main._balance_cache.clear()
        main._balance_notes.clear()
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
