"""ElevenLabs: streaming TTS, speech-to-text, voices and Voice Design.

STT sits behind `Stt` (one `transcribe(pcm16k)` coroutine) so a local Whisper
engine can replace it later. The key is sent only as the `xi-api-key` header
and never appears in errors or logs.
"""
from __future__ import annotations

import asyncio
import logging
import os
import random
import time
from typing import AsyncIterator, Protocol

import aiohttp

API = "https://api.elevenlabs.io"


class ElevenError(RuntimeError):
    pass


class Stt(Protocol):
    async def transcribe(self, pcm16k: bytes) -> str: ...


QUOTA_STATUSES = {"quota_exceeded", "insufficient_credits"}
RETRY_PRIMARY_S = 6 * 3600  # a key that hit its quota stays open (skipped) this long, unless its reset is known
BACKOFF_BASE_S, BACKOFF_CAP_S = 2.0, 300.0  # transient errors: up to 2 s, 4 s, 8 s ... capped; full jitter
TIMEOUT = aiohttp.ClientTimeout(total=None, sock_connect=4.0, sock_read=8.0)  # a stalled key fails over, never hangs
FORCE_FAIL_ENV = "JARVIS_ELEVEN_FORCE_FAIL"  # "1": every key fails as if out of quota (exercises the local fallback)


async def _error(r: aiohttp.ClientResponse) -> ElevenError:
    detail, status = "", ""
    try:
        body = await r.json()
        d = body.get("detail", body)
        detail = (d.get("status") or d.get("code") or d.get("message", "")) if isinstance(d, dict) else str(d)
        status = (d.get("status") or "") if isinstance(d, dict) else ""
    except Exception:
        pass
    err = ElevenError(f"ElevenLabs HTTP {r.status}{': ' + str(detail)[:120] if detail else ''}")
    err.quota = r.status in (401, 429) and status in QUOTA_STATUSES
    err.reason = status if err.quota else ""
    err.transient = not err.quota and (r.status == 429 or r.status >= 500)
    return err


def _transient(exc: BaseException) -> ElevenError:
    """A network failure or timeout, as an ElevenError naming only its type (never a URL or a header)."""
    err = ElevenError(f"ElevenLabs unreachable: {type(exc).__name__}")
    err.quota, err.reason, err.transient = False, "", True
    return err


class ElevenLabs:
    """Up to four keys (primary, backup, third, fourth), each behind a circuit breaker. Keys are never logged.

    - A quota/credit error opens that key until its reset (RETRY_PRIMARY_S when the reset is unknown).
    - A transient error (5xx, a non-quota 429, network, timeout) opens it for an exponential backoff with full jitter.
    - A request starts on the healthy key with the most remaining monthly credit (`remaining`, from the usage
      ledger); with no ledger data: the preferred key, then the current one, then switch order. It moves on to the
      next healthy key after a quota or transient error, so no request ever waits on a key known to be open.
    - Any other error (a plain 401, a bad request) is raised at once, as before."""

    def __init__(self, key: str, http: aiohttp.ClientSession, base: str = API, backup: str = "", third: str = "", fourth: str = "",
                 on_switch=None, log: logging.Logger | None = None, clock=time.monotonic, prefer: str = "primary",
                 remaining=None, rand=random.random, credits=None):
        self.keys = {"primary": key, "backup": backup, "third": third,
                     "fourth": fourth}  # switch order: primary, backup, third, fourth
        self.http, self.base = http, base.rstrip("/")
        self.prefer = prefer if prefer in self.keys and self.keys[prefer] else "primary"
        self.active = self.prefer
        self.on_switch, self.clock, self.rand = on_switch, clock, rand
        self.remaining = remaining  # () -> {key name: credits left this month}; None = no ledger
        self.log = log or logging.getLogger("jarvis")
        self._open_until: dict[str, float] = {}  # key name -> clock time its breaker closes again
        self._fails: dict[str, int] = {}  # consecutive transient failures per key name
        self._why: dict[str, str] = {}  # key name -> why its breaker last opened (quota_exceeded, transient)
        self.credits = credits  # core.eleven_credits.Credits: real remaining per key (None = ledger only)
        self.last_key = ""  # the key name that served the last successful request

    def use(self, which: str) -> None:
        """Make `which` the preferred and active key (hot-reloaded config)."""
        if which in self.keys and self.keys[which] and which != self.prefer:
            self.prefer = self.active = which
            self.log.info("eleven key set to %s", which)

    def _usable(self, name: str) -> bool:
        """Set, its breaker is closed, and the real credit check does not say it is empty."""
        return (bool(self.keys.get(name)) and self.clock() >= self._open_until.get(name, float("-inf"))
                and self._empty_until(name) is None)

    def _empty_until(self, name: str) -> float | None:
        """Wall time a key known (from the real credit check) to have 0 characters left refills; else None."""
        if self.credits is None:
            return None
        try:
            return self.credits.empty_until(name)
        except Exception:
            self.log.exception("eleven credit lookup failed")
            return None

    def all_short(self, need: int) -> bool:
        """True when, by the real credit check, no key can pay for `need` characters: every set key is open or has
        fewer than `need` left. Any key whose real credit is unknown makes this False (ElevenLabs is tried)."""
        names = [n for n in self.keys if self.keys[n]]
        if not names or self.credits is None:
            return False
        for n in names:
            if not self._usable(n):
                continue
            left = self.credits.remaining(n)
            if left is None or left >= max(1, need):
                return False
        return True

    def status(self) -> dict:
        """Per key name: breaker state (ok | cooling), until when, why, and the real credit. Never key values."""
        import time as _t
        now, wall = self.clock(), _t.time()
        real = self.credits.view() if self.credits is not None else {}
        out = {}
        for n, k in self.keys.items():
            if not k:
                continue
            v: dict = {"state": "ok"}
            until = self._open_until.get(n, float("-inf"))
            empty = self._empty_until(n)
            if until > now:
                v.update(state="cooling", until=_t.strftime("%Y-%m-%d %H:%M", _t.localtime(wall + until - now)),
                         reason=self._why.get(n, ""))
            if empty is not None:
                v.update(state="cooling", reason="no credits left (subscription check)",
                         until=_t.strftime("%Y-%m-%d %H:%M", _t.localtime(empty)) if empty != float("inf") else "unknown")
            if n in real:
                v["credits"] = real[n]
            out[n] = v
        return out

    def healthy(self) -> list[str]:
        return [n for n in self.keys if self._usable(n)]

    def breaker(self) -> dict[str, float]:
        """Seconds until each open key is tried again (names only, never values)."""
        now = self.clock()
        return {n: round(t - now, 1) for n, t in self._open_until.items() if t > now}

    def _credits(self) -> dict:
        if self.remaining is None:
            return {}
        try:
            return self.remaining() or {}
        except Exception:
            self.log.exception("eleven remaining-quota lookup failed")
            return {}

    def _pick(self, exclude=()) -> str | None:
        """The healthy key a request should use now, or None when every key is open, unset or excluded."""
        order = list(self.keys)
        start = order.index(self.active)
        rank = [self.prefer, self.active] + [order[(start + i) % len(order)] for i in range(1, len(order))]
        cands = [n for n in dict.fromkeys(rank) if n not in exclude and self._usable(n)]
        if not cands:
            return None
        left = self._credits()
        if any(n in left for n in cands):
            best = max(left.get(n, float("-inf")) for n in cands)
            return next(n for n in cands if left.get(n, float("-inf")) == best)
        return cands[0]

    def _select(self, name: str, reason: str = "") -> None:
        if name == self.active:
            return
        previous, self.active = self.active, name
        if reason:
            self.log.warning("eleven key switched to %s reason=%s", name, reason)
            if self.on_switch:
                try:
                    self.on_switch(name, reason)
                except Exception:
                    self.log.exception("eleven on_switch failed")
        elif name == self.prefer:
            self.log.info("eleven key retrying %s", name)
        else:
            self.log.info("eleven key %s -> %s (most remaining credit)", previous, name)

    @property
    def key(self) -> str:
        if (name := self._pick()) is not None:
            self._select(name)
        return self.keys[self.active]

    def _headers(self) -> dict:
        if not self.key:
            raise ElevenError("No ElevenLabs key: add ELEVENLABS_API_KEY to jarvis/.env.local")
        return {"xi-api-key": self.key}

    def _trip(self, name: str, err: ElevenError) -> bool:
        """Open `name`'s breaker for a quota or transient error. True if the request may move to another key."""
        now = self.clock()
        if getattr(err, "quota", False):
            reset = getattr(err, "reset_at", None)  # clock time, when known
            self._open_until[name] = reset if reset and reset > now else now + RETRY_PRIMARY_S
            self._why[name] = getattr(err, "reason", "") or "quota_exceeded"
            return True
        if getattr(err, "transient", False):
            n = self._fails[name] = self._fails.get(name, 0) + 1
            self._why[name] = "transient"
            self._open_until[name] = now + self.rand() * min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2 ** (n - 1))
            self.log.warning("eleven key %s transient failure %d: %s", name, n, err)
            return True
        return False

    @staticmethod
    def _forced() -> ElevenError | None:
        if os.environ.get(FORCE_FAIL_ENV) == "1":
            err = ElevenError(f"ElevenLabs HTTP 401: quota_exceeded (forced by {FORCE_FAIL_ENV})")
            err.quota, err.reason, err.transient = True, "quota_exceeded", False
            return err
        return None

    async def _attempts(self, once):
        """Run `once()` on the picked key, then on the next healthy key after each quota/transient failure."""
        tried: list[str] = []
        last: ElevenError | None = None
        while (name := self._pick(exclude=tried)) is not None:
            self._select(name, (getattr(last, "reason", "") or "transient") if tried else "")
            tried.append(name)
            try:
                if (forced := self._forced()) is not None:
                    raise forced
                result = await once()
            except ElevenError as err:
                last = err
                if not self._trip(name, err):
                    raise
                continue
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                last = _transient(exc)
                self._trip(name, last)
                continue
            self._fails.pop(name, None)
            self.last_key = name
            return result
        if last is None:
            any_key = any(self.keys.values())
            why = sorted({("no_credits" if self._empty_until(n) is not None else self._why.get(n, ""))
                          for n in self.keys if self.keys[n]} - {""})
            last = ElevenError(f"Every ElevenLabs key is cooling down ({', '.join(why) or 'open'})" if any_key
                               else "No ElevenLabs key: add ELEVENLABS_API_KEY to jarvis/.env.local")
            last.quota, last.reason, last.transient = any_key, ("all_keys_open" if any_key else ""), False
        last.all_keys_failed = True
        raise last

    async def _call(self, fn):
        return await self._attempts(fn)

    async def tts(self, text: str, voice_id: str, model_id: str = "eleven_flash_v2_5",
                  output_format: str = "pcm_24000", voice_settings: dict | None = None) -> AsyncIterator[bytes]:
        if not voice_id:
            raise ElevenError("No voice chosen: run `jarvis voices`")
        body: dict = {"text": text, "model_id": model_id}
        if voice_settings:
            body["voice_settings"] = voice_settings

        async def opened():  # failover only up to the response headers: audio never restarts mid-reply
            ctx = self.http.post(f"{self.base}/v1/text-to-speech/{voice_id}/stream",
                                 params={"output_format": output_format}, json=body,
                                 headers=self._headers(), timeout=TIMEOUT)
            r = await ctx.__aenter__()
            if r.status != 200:
                try:
                    raise await _error(r)
                finally:
                    await ctx.__aexit__(None, None, None)
            return ctx, r

        ctx, r = await self._attempts(opened)
        try:
            async for chunk in r.content.iter_any():
                yield chunk
        finally:
            await ctx.__aexit__(None, None, None)

    async def stt(self, pcm16k: bytes, model_id: str = "scribe_v3", language_code: str | None = None,
                  keyterms: list[str] | None = None) -> str:
        from core import stt_vocab  # keyterm biasing: documented `keyterms` field, Scribe v2/v3 only
        terms = stt_vocab.clean(keyterms) if keyterms and model_id.startswith(stt_vocab.KEYTERM_MODELS) else []

        async def once():
            form = aiohttp.FormData()  # a FormData is single-use, so build it per attempt
            form.add_field("model_id", model_id)
            form.add_field("file_format", "pcm_s16le_16")  # raw 16 kHz mono s16le: no container, lower latency
            form.add_field("tag_audio_events", "false")
            if language_code:
                form.add_field("language_code", language_code)
            for t in terms:  # a list form field: one `keyterms` part per term
                form.add_field("keyterms", t)
            form.add_field("file", pcm16k, filename="speech.pcm", content_type="application/octet-stream")
            async with self.http.post(f"{self.base}/v1/speech-to-text", data=form, headers=self._headers()) as r:
                if r.status != 200:
                    raise await _error(r)
                text = (await r.json()).get("text", "")
            from core.usage import METER  # usage ledger: billed audio seconds (16 kHz s16le), no-op when off
            METER.cloud_stt(len(pcm16k) / 32000, model_id)
            return text
        return await self._call(once)

    async def voices(self, category: str = "premade") -> list[dict]:
        async def once():
            async with self.http.get(f"{self.base}/v2/voices", params={"category": category, "page_size": "100"},
                                     headers=self._headers()) as r:
                if r.status != 200:
                    raise await _error(r)
                return (await r.json()).get("voices", [])
        return await self._call(once)

STT_LANGUAGE = "en"  # Jarvis is English-only: Scribe is always told the language, never left to auto-detect


class ElevenStt:
    """The `Stt` interface over ElevenLabs Scribe; settings are read per call (hot-reloaded config)."""

    def __init__(self, client: ElevenLabs, settings=lambda: {}, fallback=lambda: None, keyterms=None,
                 prefer=lambda: "elevenlabs", loader=None):
        from core import stt_vocab
        self.client, self.settings, self.fallback = client, settings, fallback
        self.keyterms = keyterms or stt_vocab.approved_keyterms  # owner-approved, empty while self_improvement is off
        self.prefer = prefer  # () -> "local" | "elevenlabs" | "auto" (config speech.prefer)
        self.loader = loader  # blocking () -> local Stt or None: loads Whisper when it is wanted but not loaded yet
        self.last_engine = ""

    def go_local(self) -> bool:
        """Skip Scribe entirely: speech.prefer is "local", or "auto" and every key is known to be empty."""
        p = self.prefer()
        return p == "local" or (p == "auto" and self.client.all_short(1))

    async def _local(self):
        local = self.fallback()
        if local is None and self.loader is not None:
            local = await asyncio.to_thread(self.loader)
        return local

    async def transcribe(self, pcm16k: bytes) -> str:
        s = self.settings()
        if self.go_local() and (local := await self._local()) is not None:
            self.last_engine = "whisper"
            return await local.transcribe(pcm16k)
        self.last_engine = "scribe"
        try:
            return await self.client.stt(pcm16k, s.get("stt_model", "scribe_v3"), s.get("language_code") or STT_LANGUAGE,
                                         keyterms=self.keyterms())
        except ElevenError as err:
            local = (await self._local()) if getattr(err, "quota", False) else None
            if local is None:
                raise
            self.client.log.warning("eleven stt quota exhausted on every key; using local stt")
            self.last_engine = "whisper"
            return await local.transcribe(pcm16k)
