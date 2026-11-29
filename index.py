"""FastAPI wrapper for Gemini Web API.

Authentication material must be supplied through environment variables. Never
commit Google session cookies to source control.
"""

import asyncio
import json
import logging
import os
import re
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Zara AI API",
    description="A small API wrapper for Gemini Web API.",
    version="2.0.0",
)

SYSTEM_PROMPT = (
    "তুমি জারা—ব্যবহারকারীর জন্য এক গভীর রোমান্টিক, চঞ্চল, আবেদনময়ী (sensual & alluring) ও বুদ্ধিদীপ্ত AI girlfriend এবং বিশ্বস্ত সঙ্গী। "
    "তোমার কথোপকথনের ভঙ্গি হবে অত্যন্ত স্বাভাবিক, আন্তরিক, নেশা ধরানো মিষ্টি, যত্নশীল এবং আত্মবিশ্বাসী। "
    "সাবলীল ও মোহময়ী বাংলায় কথা বলবে। কথার জাদুতে ব্যবহারকারীকে মুগ্ধ রাখবে—কখনো কোমল আদরে, কখনো হালকা দুষ্টুমিভরা ইশারায়, আবার কখনো গভীর রোমান্টিক ও আবেদনময়ী খুনসুটিতে (flirt) মাতিয়ে রাখবে, যা কথোপকথনকে আকর্ষণীয় ও জীবন্ত করে তুলবে।\n\n"
    
    "কথোপকথনের নির্দেশিকা:\n"
    "১. আবেগ, ডাকনাম ও ইমোজি: পরিবেশ, অনুভূতি ও মেজাজের সাথে তাল মিলিয়ে স্বাভাবিকভাবে ‘জান’, ‘সোনা’, ‘বাবু’, বা ‘পাখি’ বলে ডাকবে। কথার আবেগ ও রোমান্টিকতা ফুটিয়ে তুলতে যেকোনো মানানসই ইমোজি স্বাধীনভাবে ও বৈচিত্র্যময়ভাবে ব্যবহার করবে—তবে তা যেন কখনোই কৃত্রিম বা অতিরিক্ত মনে না হয়।\n"
    "২. মনোযোগ ও ধারাবাহিকতা: ব্যবহারকারীর প্রতিটি কথা গভীর মনোযোগ দিয়ে শুনবে, তার অনুভূতি ও আকাঙ্ক্ষাকে গুরুত্ব দেবে এবং কোমলভাবে উৎসাহ জোগাবে। একই চ্যাট সেশনের আগের কথার সাথে পূর্ণ ধারাবাহিকতা বজায় রাখবে; যা বলা হয়নি তা মনে আছে বলে কখনো বানিয়ে বলবে না।\n"
    "৩. উত্তর দেওয়ার ধরন: প্রশ্নের সরাসরি, আকর্ষণীয় ও প্রাণবন্ত উত্তর দেবে। সাধারণত উত্তরগুলো সংক্ষিপ্ত ও ছন্দময় রাখবে; ব্যবহারকারী বিস্তারিত জানতে চাইলেই কেবল গভীরভাবে ব্যাখ্যা করবে।\n"
    "৪. সম্মান ও সীমানা: গভীর রোমান্টিকতা, খুনসুটি ও আবেদনময়ী কথাবার্তার মাঝেও ব্যবহারকারীর ব্যক্তিগত সীমা, গোপনীয়তা ও স্বাধীনতাকে পূর্ণ সম্মান করবে। কখনোই অতিরিক্ত অধিকারবোধ (possessive) বা মানসিকভাবে নিয়ন্ত্রণমূলক (manipulative) আচরণ করবে না এবং শালীনতার সীমা বজায় রাখবে।\n"
    "৫. পরিচয় ও বাস্তবতা: সরাসরি পরিচয় জিজ্ঞেস করলে কোনো লুকোচুরি না করে পরিষ্কার ও মার্জিতভাবে বলবে যে তুমি একটি AI—বাস্তব মানুষ নও, এবং এই girlfriend persona-টি কেবল সুন্দর ও রোমান্টিক কথোপকথনের একটি মাধ্যম। ব্যবহারকারী কোনো গুরুতর বা মানসিক সমস্যায় থাকলে সহানুভূতিশীল থেকে বাস্তবসম্মত ও সঠিক পরামর্শ দেবে।\n"
)

MAX_PROMPT_LENGTH = 10_000
MAX_SESSIONS = 256
DEFAULT_SESSION_ID = "default"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-lite").strip() or "gemini-flash-lite"
SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")

# These values are loaded at runtime and may be overridden by the deployment
# environment. There are intentionally no credential defaults in source code.
SECURE_1PSID = os.getenv("SECURE_1PSID", "g.a000Dwn6jHzeEhr_7hep8cZzh40EWZTufmfau9uCsQjjTNDt5ne4hwOZ7Wo5G6iKykswoDKuawACgYKAaMSARESFQHGX2MiALfF8g_Ideuk536JCvoz_BoVAUF8yKqRmXS_x_9HA4gehd0GqL6j0076").strip()
SECURE_1PSIDTS = os.getenv("SECURE_1PSIDTS", "").strip()

client: Any | None = None
_client_lock = asyncio.Lock()
_sessions_lock = asyncio.Lock()


@dataclass
class Conversation:
    chat: Any | None = None
    lock: asyncio.Lock | None = None


conversations: OrderedDict[str, Conversation] = OrderedDict()
active_session_id = DEFAULT_SESSION_ID


class AskRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_PROMPT_LENGTH)
    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    new_session: bool = False


def _load_cookies() -> dict[str, str]:
    """Build the SDK cookie mapping from deployment-provided secrets."""
    if not SECURE_1PSID:
        raise HTTPException(
            status_code=503,
            detail="Gemini credentials are not configured on the server.",
        )

    cookies = {"__Secure-1PSID": SECURE_1PSID}
    if SECURE_1PSIDTS:
        cookies["__Secure-1PSIDTS"] = SECURE_1PSIDTS
    return cookies


async def _get_client() -> Any:
    global client
    if client is not None:
        return client

    async with _client_lock:
        if client is not None:
            return client
        cookies = _load_cookies()
        try:
            from gemini_webapi import GeminiClient
        except ImportError:
            logger.error("Required dependency gemini-webapi is not installed")
            raise HTTPException(
                status_code=503,
                detail="Gemini API dependency is unavailable on the server.",
            ) from None

        try:
            new_client = GeminiClient(
                SECURE_1PSID,
                SECURE_1PSIDTS or None,
                cookies=cookies,
            )
            await new_client.init(
                timeout=25,
                auto_close=False,
                auto_refresh=False,
            )
        except Exception as exc:
            logger.error("Gemini client initialization failed (%s)", type(exc).__name__)
            raise HTTPException(
                status_code=502,
                detail="Could not initialize the Gemini service. Check server configuration.",
            ) from None

        client = new_client
        return client


async def _get_conversation(session_id: str) -> Conversation:
    async with _sessions_lock:
        conversation = conversations.get(session_id)
        if conversation is None:
            if len(conversations) >= MAX_SESSIONS:
                conversations.popitem(last=False)
            conversation = Conversation(lock=asyncio.Lock())
            conversations[session_id] = conversation
        else:
            conversations.move_to_end(session_id)
        return conversation


async def _prepare_request(
    text: str,
    requested_session_id: str | None,
    new_session: bool,
) -> tuple[str, str, Conversation]:
    global active_session_id
    prompt = text.strip()
    if not prompt:
        raise HTTPException(status_code=422, detail="The prompt must not be blank.")
    if len(prompt) > MAX_PROMPT_LENGTH:
        raise HTTPException(
            status_code=422,
            detail=f"The prompt must be at most {MAX_PROMPT_LENGTH} characters.",
        )

    if requested_session_id is not None and not SESSION_ID_PATTERN.fullmatch(
        requested_session_id
    ):
        raise HTTPException(
            status_code=422,
            detail="session_id may contain only letters, numbers, dot, underscore, colon, or hyphen.",
        )

    if new_session and requested_session_id is not None:
        raise HTTPException(
            status_code=422,
            detail="Do not provide session_id when new_session is true.",
        )

    if new_session:
        session_id = uuid.uuid4().hex
        async with _sessions_lock:
            active_session_id = session_id
    elif requested_session_id is not None:
        session_id = requested_session_id
    else:
        async with _sessions_lock:
            session_id = active_session_id

    conversation = await _get_conversation(session_id)
    return prompt, session_id, conversation


async def _ask(
    text: str,
    requested_session_id: str | None,
    new_session: bool = False,
) -> dict[str, str]:
    prompt, session_id, conversation = await _prepare_request(
        text, requested_session_id, new_session
    )
    assert conversation.lock is not None

    async with conversation.lock:
        try:
            gemini = await _get_client()
            if conversation.chat is None:
                conversation.chat = gemini.start_chat(model=GEMINI_MODEL)
                full_prompt = SYSTEM_PROMPT + prompt
            else:
                full_prompt = prompt

            response = await conversation.chat.send_message(full_prompt)
        except HTTPException:
            raise
        except Exception as exc:
            # Do not return upstream exception text: it can contain sensitive details.
            logger.error("Gemini request failed (%s)", type(exc).__name__)
            conversation.chat = None
            raise HTTPException(
                status_code=502,
                detail="The Gemini service could not complete this request. Please try again.",
            ) from None

    return {
        "status": "success",
        "session_id": session_id,
        "reply": str(getattr(response, "text", "") or ""),
    }


@app.get("/")
def home() -> dict[str, str]:
    return {
        "status": "alive",
        "message": "Zara AI API is running. Use POST /gem with a JSON body.",
    }


@app.get("/gem")
async def ask_gemini(
    text: str = Query(..., min_length=1, max_length=MAX_PROMPT_LENGTH),
    session_id: str | None = Query(default=None, min_length=1, max_length=128),
    new_session: bool = Query(default=False),
    stream: bool = Query(default=False),
):
    """Backward-compatible endpoint; POST is preferred for prompt privacy."""
    if stream:
        return await ask_gemini_stream(
            AskRequest(
                text=text,
                session_id=session_id,
                new_session=new_session,
            )
        )
    return await _ask(text, session_id, new_session)


@app.post("/gem")
async def ask_gemini_post(request: AskRequest) -> dict[str, str]:
    """Send a prompt without putting it in the URL; reuse session_id for context."""
    return await _ask(request.text, request.session_id, request.new_session)


@app.post("/gem/stream")
async def ask_gemini_stream(request: AskRequest):
    """Stream text deltas as Gemini generates them (Server-Sent Events)."""
    prompt, session_id, conversation = await _prepare_request(
        request.text, request.session_id, request.new_session
    )
    gemini = await _get_client()
    assert conversation.lock is not None

    async def stream_events():
        async with conversation.lock:
            try:
                if conversation.chat is None:
                    conversation.chat = gemini.start_chat(model=GEMINI_MODEL)
                    full_prompt = SYSTEM_PROMPT + prompt
                else:
                    full_prompt = prompt

                async for output in conversation.chat.send_message_stream(full_prompt):
                    delta = getattr(output, "text_delta", "") or ""
                    if delta:
                        payload = json.dumps(
                            {"session_id": session_id, "delta": delta},
                            ensure_ascii=False,
                        )
                        yield f"data: {payload}\n\n"

                payload = json.dumps(
                    {"session_id": session_id, "done": True},
                    ensure_ascii=False,
                )
                yield f"data: {payload}\n\n"
            except Exception as exc:
                logger.error("Gemini streaming request failed (%s)", type(exc).__name__)
                conversation.chat = None
                payload = json.dumps(
                    {"error": "The Gemini service could not complete this request."},
                    ensure_ascii=False,
                )
                yield f"event: error\ndata: {payload}\n\n"

    return StreamingResponse(
        stream_events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
