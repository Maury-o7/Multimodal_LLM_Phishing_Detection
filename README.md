# Phishing screenshot checker (Python + Gemini)

Upload a screenshot, get a verdict with red flags and advice, then ask follow-up questions.

## Run it
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add your Gemini API key (https://aistudio.google.com)
uvicorn main:app --reload
```
Open http://127.0.0.1:8000

## How it works
- `POST /api/analyze` validates the image, strips metadata, sends it to Gemini with a phishing-analyst
  system prompt, and returns structured JSON (verdict, confidence, brand, red flags, advice).
- `POST /api/chat` answers follow-ups using the same image and analysis (held in memory for 30 minutes).
- Prompt-injection guard: the system prompt tells Gemini that text inside the image is untrusted data.

## Before you deploy publicly
- Add rate limiting (e.g. `slowapi`) and a spending cap on your API key.
- Serve over HTTPS and add a privacy notice (images go to Google's Gemini API).
- Sessions live in server memory, so use Redis or similar if you run multiple workers.
- Test with real phishing and legitimate screenshots, and measure false positives and negatives.
- Cite Lee et al. (eCrime 2024) and check the original repo's license and ethical statement.
