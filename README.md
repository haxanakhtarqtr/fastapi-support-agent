# Feni Trading — 24/7 AI Support Agent (FastAPI)

Production port of the n8n "24/7 Support Agent" workflow, now a single Python service.

## What it does
- Accepts customer messages (name, email, message) via `POST /chat`
- Embeds the message with NVIDIA NIM (nemotron-3.5-embed-1b, 2048-dim)
- Reads product catalog from Google Sheets (`RAG_Catalog` tab, 2048-dim embeddings)
- Runs cosine similarity, retrieves top-3 matches, injects context into the LLM prompt
- LLM (Agnes API Hub) generates a <150-word reply in the customer's language
- Appends ticket row to Google Sheets; sends Gmail escalation only when ESCALATE=YES
- Graceful degradation: if NIM or Sheets is unreachable, reply still works — "will confirm with the team"

## Quick start (local)

```bash
pip install -r requirements.txt
cp .env.example .env
# Fill in .env with your own keys
uvicorn main:app --reload
```

Then test:
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"name":"Test","email":"test@example.com","message":"What is the price of Feni Grey Cement 50kg?"}'
```

Expected (with RAG configured):
```json
{
  "reply": "...The Feni Grey Cement 50kg bag is priced at **QAR 38**...",
  "priority": "HIGH",
  "escalated": false,
  "ticketLogged": true,
  "status": "ok"
}
```

## Deploy to Render.com

1. Push this folder to a new GitHub repo
2. In Render dashboard → **New → Blueprint** → select the repo
3. Fill in the `envVars` in `render.yaml` with your real API keys
4. Click **Deploy** — done

> Note: `.env.example` in this repo has placeholders. Never commit real keys.
