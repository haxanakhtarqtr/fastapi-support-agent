"""
Feni Trading & Contracting — 24/7 AI Support Agent
FastAPI port of the production n8n workflow (24/7 Support Agent).

Same behaviour contract as the n8n version:
- LLM replies < 150 words, in the customer's language (English / Arabic / Roman Urdu)
- Machine-decision block PRIORITY (HIGH | MEDIUM | LOW) + ESCALATE (YES | NO)
- Ticket logged to Google Sheets; escalation via Gmail only on human request/complaint
- RAG: product price/stock answers come ONLY from retrieved catalog context —
  never invented. Retrieval degrades gracefully ("will confirm with the team").

Run:
    pip install -r requirements.txt
    cp .env.example .env   # fill in secrets
    uvicorn main:app --reload

Endpoints:
    GET  /health
    POST /chat            body: { name, email, message }
"""

import base64
import json
import os
import re
from datetime import datetime, timezone
from email.mime.text import MIMEText
from typing import List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(
    title="Feni Trading — 24/7 AI Support Agent (FastAPI port)",
    version="1.0.0",
)

# ---------------- Configuration ----------------
NIM_API_KEY = os.getenv("NIM_API_KEY", "")
NIM_EMBED_URL = "https://integrate.api.nvidia.com/v1/embeddings"
NIM_MODEL = os.getenv("NIM_EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b")

AGNES_BASE = os.getenv("AGNES_BASE", "https://apihub.agnes-ai.com/v1").rstrip("/")
AGNES_API_KEY = os.getenv("AGNES_API_KEY", "")
AGNES_MODEL = os.getenv("AGNES_MODEL", "agnes-2.5-flash")

SHEET_ID = os.getenv("SHEET_ID", "1pgvzAjoCsBp1Vcz6jdGg97Lk_vVekoTG1KknM2mrH90")
GOOGLE_ACCESS_TOKEN = os.getenv("GOOGLE_ACCESS_TOKEN", "")
GMAIL_ACCESS_TOKEN = os.getenv("GMAIL_ACCESS_TOKEN", "")
ESCALATION_TO = os.getenv("ESCALATION_TO", "qtrarabunited@gmail.com")

CATALOG_TAB = "RAG_Catalog"
TICKET_TAB = "Sheet1"

HTTP = httpx.AsyncClient(timeout=60.0)

SYSTEM_MESSAGE = (
    "You are the 24/7 AI support agent for Feni Trading and Contracting, Doha, Qatar. "
    "Rules: "
    "(1) Answer product, pricing, order status and support questions in the customer's "
    "language (English or Arabic). "
    "(2) Keep the customer-facing reply under 150 words, friendly and professional. "
    "(3) Judge the priority of the inquiry: HIGH if it is a quote/order/urgent request, "
    "MEDIUM if general, LOW if casual. "
    "(4) Set ESCALATE to YES only when the customer explicitly asks for a human, rep or "
    "sales rep, or when the issue is a complex complaint; otherwise NO. "
    "(5) Never invent prices or stock — if you don't know, say you will confirm and "
    "follow up. "
    "(6) End the customer-facing part with: 'A team member will follow up within one "
    "business day.' "
    "(7) ALWAYS finish your whole reply with this exact two-line block, after a blank "
    "line: ---\\nPRIORITY: <HIGH|MEDIUM|LOW>\\nESCALATE: <YES|NO> "
    "(8) Product price, stock and product facts must come ONLY from the RETRIEVED "
    "PRODUCT CATALOG CONTEXT block in the customer message; if the product is not in "
    "that context, promise to confirm instead of guessing."
)

# ---------------- Request / Response models ----------------


class ChatIn(BaseModel):
    name: str = "Customer"
    email: str = ""
    message: str


class ChatOut(BaseModel):
    reply: str
    priority: str
    escalated: bool
    ticketLogged: bool
    status: str


# ---------------- Helpers ----------------


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


async def nim_embed(text: str) -> Optional[List[float]]:
    """Embed a single query text via NVIDIA NIM. Returns None on any failure."""
    if not NIM_API_KEY or not text.strip():
        return None
    try:
        r = await HTTP.post(
            NIM_EMBED_URL,
            headers={
                "Authorization": f"Bearer {NIM_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": NIM_MODEL,
                "input": [text],
                "input_type": "query",
            },
        )
        if r.status_code != 200:
            return None
        data = r.json()
        emb = data.get("data", [{}])[0].get("embedding")
        return emb if isinstance(emb, list) else None
    except Exception:
        return None


async def read_catalog() -> List[dict]:
    """Read RAG_Catalog tab rows from Google Sheets."""
    if not GOOGLE_ACCESS_TOKEN:
        return []
    try:
        r = await HTTP.get(
            f"https://sheets.googleapis.com/v4/spreadsheets/{SHEET_ID}"
            f"/values/{CATALOG_TAB}!A:H",
            headers={"Authorization": f"Bearer {GOOGLE_ACCESS_TOKEN}"},
        )
        if r.status_code != 200:
            return []
        values = r.json().get("values", [])
        if not values or len(values) < 2:
            return []
        header = values[0]
        rows = []
        for row in values[1:]:
            rec = {header[i]: row[i] if i < len(row) else "" for i in range(len(header))}
            rows.append(rec)
        return rows
    except Exception:
        return []


def _cosine(a: List[float], b: List[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    den = (na * nb) ** 0.5
    return 0.0 if den == 0 else dot / den


async def retrieve_context(query: str) -> str:
    """Cosine top-3 over catalog embeddings. Falls back to 'will confirm' text."""
    q_emb = await nim_embed(query)
    rows = await read_catalog()
    if not q_emb or not rows:
        return (
            "NO PRODUCT CONTEXT RETRIEVED. For product price or stock questions, "
            "tell the customer you will confirm with the team."
        )

    scored = []
    for rec in rows:
        emb_raw = rec.get("embedding", "")
        try:
            emb = json.loads(emb_raw) if emb_raw else None
        except Exception:
            emb = None
        if not isinstance(emb, list):
            continue
        score = _cosine(q_emb, emb)
        scored.append(
            {
                "id": rec.get("id", ""),
                "product": rec.get("product", ""),
                "price": rec.get("price", ""),
                "stock": rec.get("stock", ""),
                "notes": rec.get("notes", ""),
                "cat": rec.get("cat", ""),
                "score": score,
            }
        )

    top = sorted(scored, key=lambda x: x["score"], reverse=True)[:3]
    if not top:
        return "NO PRODUCT CONTEXT RETRIEVED."

    lines = [
        "- {p} [{c}]: price {pr}, {st}. {n} (match {s:.3f})".format(
            p=t["product"], c=t["cat"], pr=t["price"], st=t["stock"],
            n=t["notes"], s=t["score"]
        )
        for t in top
    ]
    return "\n".join(lines)


async def agnes_chat(system: str, user: str) -> str:
    """Chat completion via Agnes API Hub (OpenAI-compatible)."""
    if not AGNES_API_KEY:
        raise HTTPException(status_code=500, detail="AGNES_API_KEY not configured")
    try:
        r = await HTTP.post(
            f"{AGNES_BASE}/chat/completions",
            headers={
                "Authorization": f"Bearer {AGNES_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": AGNES_MODEL,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.4,
            },
        )
        if r.status_code != 200:
            raise HTTPException(
                status_code=502, detail=f"Agnes LLM error: {r.status_code} {r.text[:200]}"
            )
        return r.json()["choices"][0]["message"]["content"]
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Agnes LLM error: {e}")


_DECISION_RE = re.compile(
    r"---\s*\n\s*PRIORITY:\s*(HIGH|MEDIUM|LOW)\s*\n\s*ESCALATE:\s*(YES|NO)",
    re.IGNORECASE,
)


def _strip_decision(text: str) -> str:
    return _DECISION_RE.sub("", text).strip()


def _parse_decision(text: str):
    m = _DECISION_RE.search(text or "")
    priority = m.group(1).upper() if m else "MEDIUM"
    escalate = (m.group(2).upper() == "YES") if m else False
    return priority, escalate


async def log_ticket(name: str, email: str, message: str, priority: str) -> bool:
    """Append a ticket row to Sheet1. Returns False if Sheets not configured."""
    if not GOOGLE_ACCESS_TOKEN:
        return False
    try:
        await HTTP.post(
            f"https://sheets.googleapis.com/v4/spreadsheets/{SHEET_ID}"
            f"/values/{TICKET_TAB}!A:E:append?valueInputOption=USER_ENTERED",
            headers={
                "Authorization": f"Bearer {GOOGLE_ACCESS_TOKEN}",
                "Content-Type": "application/json",
            },
            json={"values": [[_iso_now(), name, email, message, priority]]},
        )
        return True
    except Exception:
        return False


async def send_escalation_email(name: str, email: str, message: str, reply: str, priority: str) -> bool:
    """Send escalation via Gmail API. Returns False if not configured."""
    if not GMAIL_ACCESS_TOKEN:
        return False
    try:
        subject = f"Escalated inquiry | priority {priority} | from {name}"
        body = (
            f"Customer: {name} <{email}>\n"
            f"Priority: {priority}\n\n"
            f"Customer message:\n{message}\n\n"
            f"Agent reply:\n{reply}\n"
        )
        mime = MIMEText(body)
        mime["To"] = ESCALATION_TO
        mime["Subject"] = subject
        raw = base64.urlsafe_b64encode(mime.as_bytes()).decode()
        await HTTP.post(
            "https://gmail.googleapis.com/gmail/v1/users/me/messages/send",
            headers={
                "Authorization": f"Bearer {GMAIL_ACCESS_TOKEN}",
                "Content-Type": "application/json",
            },
            json={"raw": raw},
        )
        return True
    except Exception:
        return False


# ---------------- Endpoints ----------------


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "nim_configured": bool(NIM_API_KEY),
        "agnes_configured": bool(AGNES_API_KEY),
        "sheets_configured": bool(GOOGLE_ACCESS_TOKEN),
        "gmail_configured": bool(GMAIL_ACCESS_TOKEN),
    }


@app.post("/chat", response_model=ChatOut)
async def chat(payload: ChatIn):
    context = await retrieve_context(payload.message)

    user_prompt = (
        f"Customer name: {payload.name}\n"
        f"Customer email: {payload.email or 'not provided'}\n"
        f"Message: {payload.message}\n\n"
        f"[RETRIEVED PRODUCT CATALOG CONTEXT]\n{context}\n\n"
        "Use ONLY this retrieved context for product prices, stock and product facts. "
        "If the requested product is not in the context, do not guess - say you will "
        "confirm with the team."
    )

    raw = await agnes_chat(SYSTEM_MESSAGE, user_prompt)
    priority, escalated = _parse_decision(raw)
    clean_reply = _strip_decision(raw)

    ticket_logged = await log_ticket(
        payload.name, payload.email, payload.message, priority
    )

    if escalated:
        await send_escalation_email(
            payload.name, payload.email, payload.message, clean_reply, priority
        )

    return ChatOut(
        reply=clean_reply,
        priority=priority,
        escalated=escalated,
        ticketLogged=ticket_logged,
        status="ok",
    )


# n8n webhook-compatible alias (same payload shape)
@app.post("/webhook/support-agent", response_model=ChatOut)
async def webhook_support_agent(payload: ChatIn):
    return await chat(payload)
