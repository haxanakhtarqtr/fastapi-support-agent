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

import asyncio
import base64
import json
import os
import re
import smtplib
from datetime import datetime, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import List, Optional, Dict, Tuple
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(
    title="Feni Trading — 24/7 AI Support Agent (FastAPI port)",
    version="1.0.0",
)


@app.on_event("startup")
async def _startup():
    """Pre-embed catalog on startup."""
    await pre_embed_catalog()
    print(f"Startup: {len(_catalog)} catalog items, {len(_catalog_embs)} embeddings loaded")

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

RESEND_API_KEY = os.getenv("RESEND_API_KEY", "")
RESEND_FROM = os.getenv("RESEND_FROM", "Feni Trading & Contracting <support@hasanakhtar.co.uk>")

SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASS = os.getenv("SMTP_PASS", "")
SMTP_FROM = os.getenv("SMTP_FROM", "")

CATALOG_TAB = "RAG_Catalog"
TICKET_TAB = "Sheet1"

HTTP = httpx.AsyncClient(timeout=60.0)

# Catalog embeddings cache: list of (record, embedding_vector)
_catalog: List[dict] = []
_catalog_embs: List[Optional[List[float]]] = []


def _load_catalog() -> List[dict]:
    """Load product catalog from local catalog.json."""
    path = Path(__file__).parent / "catalog.json"
    if not path.exists():
        return []
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return []


def _catalog_embed_text(rec: dict) -> str:
    """Build the embedding text for a catalog record."""
    return (
        f"{rec.get('product','')} | {rec.get('cat','')} | "
        f"{rec.get('notes','')} | price {rec.get('price','')} | {rec.get('stock','')}"
    )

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
    "(7) If the customer asks you to send a quotation or email (e.g. 'email me the "
    "quote', 'send it to my email'), set EMAIL: YES in the block below. Put the "
    "customer's specified address in EMAIL_TO (or their own email if they did not "
    "specify one; use 'none' if no address is known). In QUOTE, list the catalog "
    "item IDs (e.g. FENI-001,FENI-009) of the products the customer asked about, "
    "taking IDs ONLY from the retrieved context; use 'none' if no matching items. "
    "In the customer-facing reply, say the quotation is being emailed. "
    "(8) NEVER promise to email something yourself unless you set EMAIL: YES in the "
    "block. "
    "(9) ALWAYS finish your whole reply with this exact block, after a blank line: "
    "---\\nPRIORITY: <HIGH|MEDIUM|LOW>\\nESCALATE: <YES|NO>\\nEMAIL: <YES|NO>\\n"
    "EMAIL_TO: <address|none>\\nQUOTE: <FENI-001,...|none> "
    "(10) Product price, stock and product facts must come ONLY from the RETRIEVED "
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
    emailSent: bool = False
    emailTo: str = ""
    emailError: str = ""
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
    """Load catalog from local catalog.json (always available)."""
    global _catalog
    if not _catalog:
        _catalog = _load_catalog()
    return _catalog


async def pre_embed_catalog():
    """Embed all catalog items at startup — called by FastAPI lifespan event."""
    global _catalog_embs
    items = await read_catalog()
    if not items or not NIM_API_KEY:
        _catalog_embs = []
        return
    texts = [_catalog_embed_text(r) for r in items]
    try:
        r = await HTTP.post(
            NIM_EMBED_URL,
            headers={
                "Authorization": f"Bearer {NIM_API_KEY}",
                "Content-Type": "application/json",
            },
            json={"model": NIM_MODEL, "input": texts, "input_type": "passage"},
        )
        if r.status_code == 200:
            data = r.json()
            _catalog_embs = [d["embedding"] for d in data.get("data", [])]
        else:
            _catalog_embs = []
    except Exception:
        _catalog_embs = []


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
    """Cosine top-3 over catalog embeddings (cached at startup)."""
    global _catalog_embs
    if not _catalog_embs:
        # Fallback: try to embed on demand if cache is empty
        await pre_embed_catalog()
    q_emb = await nim_embed(query)
    items = await read_catalog()
    if not q_emb or not items or not _catalog_embs:
        return (
            "NO PRODUCT CONTEXT RETRIEVED. For product price or stock questions, "
            "tell the customer you will confirm with the team."
        )

    scored = []
    for rec, emb in zip(items, _catalog_embs):
        if not emb:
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
    r"---\s*\n"
    r"\s*PRIORITY:\s*(HIGH|MEDIUM|LOW)\s*\n"
    r"\s*ESCALATE:\s*(YES|NO)\s*\n"
    r"(?:\s*EMAIL:\s*(YES|NO)\s*\n"
    r"\s*EMAIL_TO:\s*([^\n]+)\s*\n"
    r"\s*QUOTE:\s*([^\n]+))",
    re.IGNORECASE | re.MULTILINE,
)


def _strip_decision(text: str) -> str:
    text = text or ""
    m = list(re.finditer(r"---\s*\n\s*PRIORITY:\s*(HIGH|MEDIUM|LOW)", text, re.IGNORECASE))
    if not m:
        return _DECISION_RE.sub("", text).strip()
    return text[: m[-1].start()].rstrip()


def _parse_decision(text: str):
    """Robust parse: find the LAST machine block (PRIORITY line) and parse from there."""
    text = text or ""
    matches = list(re.finditer(r"PRIORITY:\s*(HIGH|MEDIUM|LOW)", text, re.IGNORECASE))
    if not matches:
        return "MEDIUM", False, False, "", []
    tail = text[matches[-1].start():]
    priority = matches[-1].group(1).upper()

    def _get(pat: str) -> Optional[str]:
        m = re.search(pat, tail, re.IGNORECASE)
        return m.group(1).strip() if m else None

    escalate = (_get(r"ESCALATE:\s*(YES|NO)") or "NO").upper() == "YES"
    email_flag = (_get(r"EMAIL:\s*(YES|NO)") or "NO").upper() == "YES"
    email_to = _get(r"EMAIL_TO:\s*([^\n]+)") or ""
    if email_to.lower() in ("none", "one", "-"):
        email_to = ""
    quote_raw = _get(r"QUOTE:\s*([^\n]+)") or ""
    quote_ids = [
        q.upper()
        for q in re.split(r"[,\s]+", quote_raw)
        if q and q.lower() not in ("none", "one", "-")
    ]
    return priority, escalate, email_flag, email_to, quote_ids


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


def _stock_badge(stock: str) -> tuple[str, str]:
    """Return (bg-color class, text-color class) for stock status."""
    s = (stock or "").lower()
    if "limited" in s or "low" in s:
        return ("bg-amber-50 border border-amber-300 text-amber-700", "bg-amber-500")
    # default: in-stock / available
    return ("bg-emerald-50 border border-emerald-300 text-emerald-700", "bg-emerald-500")


def _quote_table_row(item: dict, index: int) -> str:
    stock_cls, dot_cls = _stock_badge(item.get("stock", ""))
    return (
        "<tr class='hover:bg-slate-50 transition-colors'>"
        f"<td class='px-5 py-4 text-slate-400 font-mono text-xs'>{index:02d}</td>"
        "<td>"
        f"<span class='font-semibold text-[#1e293b]'>{_esc(item.get('product', ''))}</span>"
        f"<p class='text-slate-400 text-xs mt-0.5'>{_esc(item.get('notes', ''))}</p>"
        "</td>"
        f"<td><span class='text-slate-500'>{_esc(item.get('cat', ''))}</span></td>"
        f"<td class='px-5 py-4 text-right'><span class='text-lg font-bold text-[#1e293b]'>{_esc(item.get('price', ''))}</span></td>"
        f"<td class='px-5 py-4 text-center'><span class='inline-flex items-center gap-1.5 {stock_cls} text-xs font-semibold px-2.5 py-1 rounded-full'><span class='w-1.5 h-1.5 {dot_cls} rounded-full'></span>{_esc(item.get('stock', 'N/A'))}</span></td>"
        "</tr>"
    )


def _quote_mobile_card(item: dict, index: int) -> str:
    stock_cls, dot_cls = _stock_badge(item.get("stock", ""))
    return (
        "<div class='bg-slate-50 rounded-xl p-4 border border-slate-200'>"
        "<div class='flex items-start justify-between gap-3'>"
        "<div class='flex-1 min-w-0'>"
        f"<div class='flex items-center gap-2 mb-1'><span class='text-slate-400 font-mono text-xs'>#{index:02d}</span><span class='bg-slate-200 text-slate-600 text-xs font-medium px-2 py-0.5 rounded'>{_esc(item.get('cat', 'Item'))}</span></div>"
        f"<h3 class='font-bold text-[#1e293b] text-base'>{_esc(item.get('product', ''))}</h3>"
        f"<p class='text-slate-400 text-xs mt-1'>{_esc(item.get('notes', ''))}</p>"
        "</div>"
        f"<div class='text-right shrink-0'><p class='text-xl font-bold text-[#1e293b]'>{_esc(item.get('price', ''))}</p><p class='text-slate-400 text-xs'>per unit</p></div>"
        "</div>"
        f"<div class='mt-3'><span class='inline-flex items-center gap-1.5 {stock_cls} text-xs font-semibold px-2.5 py-1 rounded-full'><span class='w-1.5 h-1.5 {dot_cls} rounded-full'></span>{_esc(item.get('stock', 'N/A'))}</span></div>"
        "</div>"
    )


def _esc(s: str) -> str:
    """Minimal HTML entity escaper for email-safe output."""
    return (
        s.replace("&", "&amp;")
         .replace("<", "&lt;")
         .replace(">", "&gt;")
         .replace('"', "&quot;")
    )


def _quote_html(items: List[dict], customer_name: str, fallback_note: str) -> str:
    """Build a professional responsive HTML quotation using Tailwind classes."""
    ref = datetime.now(timezone.utc).strftime("%y%m%d-%H%M")[:10].upper()
    date_str = datetime.now(timezone.utc).strftime("%d %b %Y")
    client = _esc(customer_name)

    table_rows = "\n".join(_quote_table_row(r, i + 1) for i, r in enumerate(items)) if items else ""
    mobile_cards = "\n".join(_quote_mobile_card(r, i + 1) for i, r in enumerate(items)) if items else ""

    body_section = (
        "<!-- Table heading -->\n"
        "<div class='mt-8'><div class='flex items-center gap-2 mb-4'><span class='w-1 h-5 bg-amber-500 rounded-full'></span>"
        "<h2 class='text-lg font-bold text-[#1e293b]'>Quoted Items</h2></div></div>\n"
        "<div class='hidden md:block rounded-xl border border-slate-200 overflow-hidden'>"
        "<table class='w-full text-sm'><thead>"
        "<tr class='bg-[#1e293b] text-white'>"
        "<th class='text-left px-5 py-3.5 font-semibold w-16'>#</th>"
        "<th class='text-left px-5 py-3.5 font-semibold'>Product</th>"
        "<th class='text-left px-5 py-3.5 font-semibold'>Category</th>"
        "<th class='text-right px-5 py-3.5 font-semibold'>Unit Price</th>"
        "<th class='text-center px-5 py-3.5 font-semibold'>Stock</th>"
        "</tr></thead><tbody class='divide-y divide-slate-100'>\n"
        f"{table_rows or f'<tr><td colspan=\"5\" class=\"px-5 py-6 text-center text-slate-500\">{_esc(fallback_note)}</td></tr>'}\n"
        "</tbody></table></div>\n"
        f"<div class='md:hidden space-y-4'>\n{mobile_cards}\n</div>"
    )

    notes_items = (
        "<li class='flex items-start gap-2'><span class='text-amber-500 mt-1.5 shrink-0'>●</span>"
        "Prices are exclusive of delivery charges where applicable.</li>"
        "<li class='flex items-start gap-2'><span class='text-amber-500 mt-1.5 shrink-0'>●</span>"
        "Delivery availability and lead times subject to confirmation at time of order.</li>"
        "<li class='flex items-start gap-2'><span class='text-amber-500 mt-1.5 shrink-0'>●</span>"
        f"This quotation is valid for <strong class='text-[#1e293b]'>7 days</strong> from the date of issue.</li>"
    )

    return (
        "<!DOCTYPE html>\n<html lang='en'><head>"
        "<meta charset='UTF-8'/><meta name='viewport' content='width=device-width,initial-scale=1'/>"
        "<title>Feni Trading Quotation</title>"
        "<script src='https://cdn.tailwindcss.com'></script>"
        "<link rel='preconnect' href='https://fonts.googleapis.com'/>"
        "<link rel='preconnect' href='https://fonts.gstatic.com' crossorigin/>"
        "<link href='https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap' rel='stylesheet'/>"
        "<style>body{font-family:'Inter',sans-serif}</style>"
        "</head><body class='bg-gray-50 min-h-screen flex items-center justify-center p-4'>\n"
        "<div class='w-full max-w-2xl bg-white shadow-xl rounded-2xl overflow-hidden border border-slate-200'>\n"
        "<div class='bg-[#1e293b] px-6 py-8 text-white'>"
        "<div class='flex items-start justify-between gap-4'>"
        "<div><h1 class='text-2xl font-bold tracking-tight'>FENI TRADING &amp; CONTRACTING</h1>"
        f"<p class='text-slate-400 text-sm mt-1'>Construction Materials &amp; Supplies — Doha, Qatar</p></div>"
        "<div class='text-right shrink-0 hidden sm:block'>"
        "<div class='inline-flex items-center gap-2 bg-emerald-500/20 border border-emerald-400/30 text-emerald-300 text-xs font-semibold px-3 py-1.5 rounded-full'>"
        "<span class='w-2 h-2 bg-emerald-400 rounded-full animate-pulse'></span>OFFICIAL QUOTATION</div></div>"
        "</div>"
        "<div class='mt-6 pt-5 border-t border-slate-700/50 flex flex-wrap gap-x-8 gap-y-3 text-sm'>"
        f"<div><span class='text-slate-400 block text-xs uppercase tracking-wider mb-1'>Quotation For</span>"
        f"<span class='font-semibold text-white'>{client}</span></div>"
        f"<div><span class='text-slate-400 block text-xs uppercase tracking-wider mb-1'>Date Issued</span>"
        f"<span class='font-semibold text-white'>{date_str}</span></div>"
        f"<div><span class='text-slate-400 block text-xs uppercase tracking-wider mb-1'>Reference</span>"
        f"<span class='font-semibold text-white'>FTC-{ref}</span></div>"
        "</div></div>\n"
        "<div class='sm:hidden px-6 pt-4 flex justify-end'>"
        "<span class='inline-flex items-center gap-2 bg-emerald-500/15 border border-emerald-400/30 text-emerald-600 text-xs font-semibold px-3 py-1.5 rounded-full'>"
        "<span class='w-2 h-2 bg-emerald-400 rounded-full animate-pulse'></span>OFFICIAL QUOTATION</span></div>\n"
        "<div class='px-6 py-8'>"
        f"<p class='text-slate-600 text-base leading-relaxed'>Thank you for your inquiry. Below is our official quotation prepared from the latest available pricing and stock information.</p>\n"
        f"{body_section}\n"
        "<div class='mt-6 bg-[#1e293b] rounded-xl px-5 py-4 flex flex-wrap items-center justify-between gap-3'>"
        f"<div class='text-slate-300 text-sm'>Quotation reference: <span class='text-white font-mono font-semibold'>FTC-{ref}</span></div>"
        "<div class='text-amber-400 text-sm font-semibold flex items-center gap-2'>"
        "<svg class='w-4 h-4' fill='none' stroke='currentColor' viewBox='0 0 24 24'><path stroke-linecap='round' stroke-linejoin='round' stroke-width='2' d='M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z'/></svg>Valid for 7 days</div>"
        "</div>\n"
        "<div class='mt-6'><h3 class='text-sm font-semibold text-[#1e293b] mb-3 flex items-center gap-2'><span class='w-1 h-4 bg-amber-500 rounded-full'></span>Important Notes</h3>"
        "<ul class='space-y-2 text-sm text-slate-600'>\n"
        f"{notes_items}\n</ul></div></div>\n"
        "<div class='border-t border-slate-200 px-6 py-5 bg-slate-50 flex flex-wrap items-center justify-between gap-3'>"
        f"<div class='text-slate-500 text-sm'><span class='font-semibold text-[#1e293b]'>Feni Trading &amp; Contracting</span><span class='mx-2 text-slate-300'>|</span>Doha, Qatar</div>"
        f"<div class='text-slate-400 text-xs'>Quotation generated on {date_str} · Ref FTC-{ref}</div></div>\n"
        "</div></body></html>"
    )


def _send_via_smtp(to_addr: str, subject: str, html: str) -> None:
    """Send HTML email through SMTP (Gmail relay). Raises on failure."""
    msg = MIMEMultipart("alternative")
    msg["From"] = SMTP_FROM or f"Feni Trading & Contracting <{SMTP_USER}>"
    msg["To"] = to_addr
    msg["Subject"] = subject
    msg.attach(MIMEText(html, "html"))
    with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=30) as server:
        server.starttls()
        server.login(SMTP_USER, SMTP_PASS)
        server.sendmail(SMTP_USER, [to_addr], msg.as_string())


def _send_via_resend(to_addr: str, subject: str, html: str) -> None:
    """Send HTML email through Resend API. Raises on failure."""
    import httpx as _h
    r = _h.post(
        "https://api.resend.com/emails",
        headers={
            "Authorization": f"Bearer {RESEND_API_KEY}",
            "Content-Type": "application/json",
        },
        json={"from": RESEND_FROM, "to": [to_addr], "subject": subject, "html": html},
        timeout=30.0,
    )
    if r.status_code not in (200, 201, 202):
        raise RuntimeError(f"Resend {r.status_code}: {r.text[:300]}")


async def send_quote_email(to_addr: str, customer_name: str, quote_ids: List[str], fallback_note: str):
    """Send an HTML quotation to the customer. SMTP first (if configured), then Resend.
    Returns (ok: bool, error: str)."""
    if not to_addr:
        return False, "no recipient"
    catalog = await read_catalog()
    by_id = {r.get("id", "").upper(): r for r in catalog}
    items = [by_id[q] for q in quote_ids if q.upper() in by_id]
    html = _quote_html(items, customer_name, fallback_note)
    subject = f"Your Feni Trading quotation, {customer_name}"
    senders = []
    if SMTP_USER:
        senders.append(("SMTP", _send_via_smtp))
    if RESEND_API_KEY:
        senders.append(("Resend", _send_via_resend))
    if not senders:
        return False, "no sender configured"
    errors = []
    for label, fn in senders:
        try:
            await asyncio.to_thread(fn, to_addr, subject, html)
            print(f"Quote email ({label}) sent to {to_addr} ({len(items)} items)")
            return True, ""
        except Exception as e:
            err = f"{label}: {type(e).__name__}: {e}"
            errors.append(err)
            print(f"Quote email ({label}) failed: {e}")
    return False, " | ".join(errors)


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

CHAT_UI = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Feni 24/7 AI Support Agent</title>
<style>
:root{--bg:#0b1220;--card:#111a2e;--ink:#e6edf7;--mut:#8b98ad;--acc:#4f8cff;--ok:#22c55e}
*{box-sizing:border-box}
body{margin:0;font:15px/1.5 system-ui,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink);display:flex;justify-content:center;min-height:100vh}
.app{width:100%;max-width:640px;padding:20px 14px 40px}
h1{font-size:18px;margin:0 0 2px}
.sub{color:var(--mut);font-size:13px;margin:0 0 14px}
.badges{display:flex;gap:8px;margin-bottom:14px}
.badge{font-size:12px;padding:3px 10px;border-radius:99px;background:var(--card);border:1px solid #22304d;color:var(--mut)}
.badge.on{color:var(--ok);border-color:var(--ok)}
#log{background:var(--card);border:1px solid #1d2a44;border-radius:14px;padding:16px;height:420px;overflow-y:auto;display:flex;flex-direction:column;gap:10px}
.msg{max-width:82%;padding:10px 14px;border-radius:12px;white-space:pre-wrap}
.msg.c{align-self:flex-end;background:var(--acc);color:#fff}
.msg.a{align-self:flex-start;background:#1b2740}
.meta{font-size:11px;color:var(--mut);align-self:flex-start;margin-top:-6px}
.row{display:flex;gap:8px;margin-top:12px}
input{flex:1;background:var(--card);border:1px solid #22304d;color:var(--ink);padding:11px 14px;border-radius:10px;font:inherit}
button{background:var(--acc);color:#fff;border:0;padding:11px 18px;border-radius:10px;font:inherit;cursor:pointer}
button:disabled{opacity:.5}
.note{font-size:11px;color:var(--mut);margin-top:10px}
</style>
</head>
<body>
<div class="app">
<h1>Feni Trading &amp; Contracting — 24/7 AI Support Agent</h1>
<p class="sub">FastAPI service &middot; RAG product answers &middot; English / Arabic / Roman Urdu</p>
<div class="badges" id="badges"></div>
<div id="log"><div class="msg a">Assalamu alaikum / Hello! Ask me about products, prices or stock.</div></div>
<div class="row">
<input id="m" placeholder="e.g. What is the price of Feni Grey Cement 50kg?"/>
<button id="go" onclick="send()">Send</button>
</div>
<p class="note">Replies under 150 words &middot; prices only from the product catalog &middot; HIGH-priority issues are escalated</p>
</div>
<script>
async function health(){
  try{
    const h=await(await fetch('/health')).json();
    const items=[
      ['NIM embeddings',h.nim_configured&&h.catalog_embeddings_loaded>0],
      ['Agnes LLM',h.agnes_configured],
      ['Catalog',h.catalog_items+' items'],
    ];
    document.getElementById('badges').innerHTML=items.map(([t,v])=>
      `<span class="badge ${v?'on':''}">${t}</span>`).join('');
  }catch(e){}
}
health();
function add(cls,txt){
  const d=document.createElement('div');d.className='msg '+cls;d.textContent=txt;
  document.getElementById('log').appendChild(d);
  document.getElementById('log').scrollTop=1e9;
}
async function send(){
  const m=document.getElementById('m');if(!m.value.trim())return;
  const msg=m.value;m.value='';
  add('c',msg);
  const go=document.getElementById('go');go.disabled=true;go.textContent='…';
  try{
    const r=await(await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({name:'Web demo',email:'web@demo',message:msg})})).json();
    add('a',r.reply);
    const meta=document.createElement('div');meta.className='meta';
    const emailBit=r.emailSent?('email → '+r.emailTo+' ✓'):'email not requested';
    meta.textContent=`PRIORITY ${r.priority} · ESCALATE ${r.escalated?'YES':'NO'} · ticket ${r.ticketLogged?'logged':'skipped'} · ${emailBit}`;
    document.getElementById('log').appendChild(meta);
  }catch(e){add('a','⚠️ Request failed: '+e)}
  go.disabled=false;go.textContent='Send';
}
document.getElementById('m').addEventListener('keydown',e=>{if(e.key==='Enter')send()});
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def chat_ui():
    return CHAT_UI


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "nim_configured": bool(NIM_API_KEY),
        "agnes_configured": bool(AGNES_API_KEY),
        "catalog_items": len(_catalog),
        "catalog_embeddings_loaded": len(_catalog_embs),
        "sheets_configured": bool(GOOGLE_ACCESS_TOKEN),
        "gmail_configured": bool(GMAIL_ACCESS_TOKEN),
        "resend_configured": bool(RESEND_API_KEY),
        "smtp_configured": bool(SMTP_USER),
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
    priority, escalated, email_flag, email_to, quote_ids = _parse_decision(raw)
    clean_reply = _strip_decision(raw)

    ticket_logged = await log_ticket(
        payload.name, payload.email, payload.message, priority
    )

    if escalated:
        await send_escalation_email(
            payload.name, payload.email, payload.message, clean_reply, priority
        )

    email_sent = False
    email_error = ""
    if email_flag:
        target = email_to or payload.email or ""
        if target:
            email_sent, email_error = await send_quote_email(
                target, payload.name, quote_ids,
                "Thank you for your request. Our team will confirm the details "
                "and quantities for the products you asked about, and will "
                "send the full quotation within one business day.",
            )
        else:
            email_error = "no email address available"
        if email_sent:
            clean_reply += f"\n\nYour quotation has been emailed to {target}."
        else:
            clean_reply += (
                "\n\nI've noted your email request — our team will send the "
                "quotation within one business day."
            )

    return ChatOut(
        reply=clean_reply,
        priority=priority,
        escalated=escalated,
        ticketLogged=ticket_logged,
        emailSent=email_sent,
        emailTo=(email_to or payload.email) if email_flag else "",
        emailError=email_error,
        status="ok",
    )


# n8n webhook-compatible alias (same payload shape)
@app.post("/webhook/support-agent", response_model=ChatOut)
async def webhook_support_agent(payload: ChatIn):
    return await chat(payload)
