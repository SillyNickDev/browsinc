---
title: BrowSync Donation Ingest
emoji: 🎭
colorFrom: purple
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# BrowSync Donation Ingest

Receives consented eyebrow-tracking session recordings from BrowSync clients and
commits them to the training dataset.

## Why this exists

The Hugging Face write token lives here as a Space secret and is never sent to
clients. Shipping a write token inside the desktop app would let anyone extract
it and overwrite or delete the dataset.

## Deploying

1. **Create the Space** — New Space → SDK **Docker** → hardware `cpu-basic` (free).

2. **Upload** `app.py`, `requirements.txt`, `Dockerfile`, and this `README.md`
   (the YAML block at the top is the Space card and is required).

3. **Create a write token** — <https://huggingface.co/settings/tokens> → *New
   token* → **Write**, scoped to the dataset repo if possible.

4. **Add Space secrets** (Settings → *Variables and secrets*):

   | Name | Kind | Value |
   |---|---|---|
   | `HF_TOKEN` | **Secret** | the write token from step 3 |
   | `DATASET_REPO` | Variable | `NickDoberman/BrowSyncDonationSet` |
   | `DAILY_QUOTA` | Variable | `50` (optional) |
   | `MAX_MB` | Variable | `25` (optional) |

   `HF_TOKEN` must be a **Secret**, not a Variable — Variables are visible to
   anyone who can view the Space.

5. **Verify**: `curl https://<user>-<space>.hf.space/health` should report
   `"token_configured": true`.

6. **Point clients at it** — in the BrowSync repo's `config.json`:

   ```json
   "donation": { "ingest_url": "https://<user>-<space>.hf.space" }
   ```

## Testing locally

```bash
cd ingest_space
pip install -r requirements.txt
# No token: /donate returns 503 and stores nothing. Everything else is exercised.
uvicorn app:app --port 7860
curl localhost:7860/health
```

## API

### `POST /donate`

- Body: gzip-compressed JSONL, one `BrowFrame` per line
- Header `X-BrowSync-Meta`: JSON with `consent_version`, `frame_count`,
  `session_id`, `browsync_version`
- Returns `200` on acceptance, `4xx` on rejection

Every frame is validated before anything is committed: exact vector lengths
(52 inputs / 8 targets), all values finite, and each value within its declared
range. A single bad frame rejects the whole session — partial acceptance would
put silently corrupt data into the dataset, which is far more expensive to find
later than a rejected upload is now.

Rate limited to 6 requests/minute and `DAILY_QUOTA` accepted sessions per IP.
Stored filenames are server-assigned so a client cannot overwrite existing data.

### `GET /health`

Liveness, accepted consent versions, and current limits.

## What is stored

Per frame: 52 numeric tracking features, 8 eyebrow values, a timestamp and a
random session ID. **No audio, no video, no usernames, no identifiers.** See the
consent disclosure in `inference/consent.py` in the main repo — it and the
accepted `consent_version` list here must be kept in step.
