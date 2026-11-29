"""FastAPI wrapper with Zara GF persona backed by custom GPT endpoint."""

import asyncio
import json
import logging
import os
import re
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Zara AI API",
    description="Zara GF Persona API powered by custom GPT endpoint.",
    version="3.0.0",
)

UPSTREAM_API_URL = os.getenv(
    "UPSTREAM_API_URL",
    "https://ai-api-by-riduu69x.vercel.app/api/ai/gpt",
).strip()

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
MAX_HISTORY_TURNS = 10
SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")

_sessions_lock = asyncio.Lock()


@dataclass
class Conversation:
    history: list[tuple[str, str]] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


conversations: OrderedDict[str, Conversation] = OrderedDict()


class AskRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_PROMPT_LENGTH)
    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    new_session: bool = False


def _extract_reply(data: object) -> str:
    """Extract reply text cleanly from upstream JSON or plain text response."""
    if isinstance(data, dict):
        for key in ("reply", "response", "answer", "result", "message", "text", "content"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                text = val.strip()
                break
        else:
            text = json.dumps(data, ensure_ascii=False)
    else:
        text = str(data or "").strip()

    # Remove common upstream prefix if present
    text = re.sub(r"^(AI|GPT|Assistant|Bot)\s*:\s*", "", text, flags=re.IGNORECASE).strip()
    return text


def _build_contextual_prompt(conversation: Conversation, user_prompt: str) -> str:
    """Combine Zara system instructions, recent session history, and current message."""
    parts = [SYSTEM_PROMPT, "\n--- কথোপকথনের ইতিহাস ---"]
    for old_user, old_zara in conversation.history[-MAX_HISTORY_TURNS:]:
        parts.append(f"User: {old_user}")
        parts.append(f"Zara: {old_zara}")
    parts.append(f"User: {user_prompt}")
    parts.append("Zara:")
    return "\n".join(parts)


async def _get_conversation(session_id: str) -> Conversation:
    async with _sessions_lock:
        conversation = conversations.get(session_id)
        if conversation is None:
            if len(conversations) >= MAX_SESSIONS:
                conversations.popitem(last=False)
            conversation = Conversation()
            conversations[session_id] = conversation
        else:
            conversations.move_to_end(session_id)
        return conversation


async def _prepare_request(
    text: str,
    requested_session_id: str | None,
    new_session: bool,
) -> tuple[str, str, Conversation]:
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

    session_id = (
        uuid.uuid4().hex
        if (new_session or requested_session_id is None)
        else requested_session_id
    )
    conversation = await _get_conversation(session_id)
    return prompt, session_id, conversation


async def _call_upstream(full_prompt: str) -> str:
    try:
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            resp = await client.get(UPSTREAM_API_URL, params={"q": full_prompt})
            resp.raise_for_status()
            try:
                payload = resp.json()
            except ValueError:
                payload = resp.text
            reply = _extract_reply(payload)
            if not reply:
                raise ValueError("Empty response from upstream API")
            return reply
    except httpx.HTTPStatusError as exc:
        logger.error("Upstream API returned status %s", exc.response.status_code)
        raise HTTPException(
            status_code=502,
            detail="Upstream AI service returned an error.",
        ) from None
    except Exception as exc:
        logger.error("Upstream AI request failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=502,
            detail="Could not reach the AI service. Please try again.",
        ) from None


async def _ask(
    text: str,
    requested_session_id: str | None,
    new_session: bool = False,
) -> dict[str, str]:
    prompt, session_id, conversation = await _prepare_request(
        text, requested_session_id, new_session
    )

    async with conversation.lock:
        full_prompt = _build_contextual_prompt(conversation, prompt)
        reply = await _call_upstream(full_prompt)
        conversation.history.append((prompt, reply))
        if len(conversation.history) > MAX_HISTORY_TURNS:
            conversation.history = conversation.history[-MAX_HISTORY_TURNS:]

    return {
        "status": "success",
        "session_id": session_id,
        "reply": reply,
    }


@app.get("/")
def home() -> dict[str, str]:
    return {
        "status": "alive",
        "message": "Zara AI API is running. Use GET /gem?text=... or POST /gem.",
    }


@app.get("/gem")
async def ask_gemini(
    req: Request,
    text: str = Query(..., min_length=1, max_length=MAX_PROMPT_LENGTH),
    session_id: str | None = Query(default=None, min_length=1, max_length=128),
    new_session: bool = Query(default=False),
    stream: bool = Query(default=False),
):
    """Backward-compatible endpoint; POST is preferred for prompt privacy."""
    payload = AskRequest(
        text=text,
        session_id=session_id,
        new_session=new_session,
    )
    if stream:
        return await ask_gemini_stream(req, payload)
    return await _ask(payload.text, payload.session_id, payload.new_session)


@app.post("/gem")
async def ask_gemini_post(request: AskRequest) -> dict[str, str]:
    """Send a prompt without putting it in the URL; reuse session_id for context."""
    return await _ask(request.text, request.session_id, request.new_session)


@app.post("/gem/stream")
async def ask_gemini_stream(req: Request, request: AskRequest):
    """Stream text deltas as Server-Sent Events."""
    prompt, session_id, conversation = await _prepare_request(
        request.text, request.session_id, request.new_session
    )
    await conversation.lock.acquire()

    async def stream_events():
        try:
            full_prompt = _build_contextual_prompt(conversation, prompt)
            reply = await _call_upstream(full_prompt)
            conversation.history.append((prompt, reply))
            if len(conversation.history) > MAX_HISTORY_TURNS:
                conversation.history = conversation.history[-MAX_HISTORY_TURNS:]

            for word in reply.split(" "):
                if await req.is_disconnected():
                    break
                event_payload = json.dumps(
                    {"session_id": session_id, "delta": word + " "},
                    ensure_ascii=False,
                )
                yield f"data: {event_payload}\n\n"
                await asyncio.sleep(0.02)

            done_payload = json.dumps(
                {"session_id": session_id, "done": True},
                ensure_ascii=False,
            )
            yield f"data: {done_payload}\n\n"
        except HTTPException as exc:
            error_payload = json.dumps({"error": exc.detail}, ensure_ascii=False)
            yield f"event: error\ndata: {error_payload}\n\n"
        except Exception as exc:
            logger.error("Streaming request failed (%s)", type(exc).__name__)
            error_payload = json.dumps(
                {"error": "The AI service could not complete this request."},
                ensure_ascii=False,
            )
            yield f"event: error\ndata: {error_payload}\n\n"
        finally:
            conversation.lock.release()

    return StreamingResponse(
        stream_events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
