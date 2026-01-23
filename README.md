# AI Brand Visibility Validator

A validation script to test if LLM results are useful for brand visibility tracking. This tool helps you understand how AI models recommend brands in response to common search queries.

## What This Does

This script:
1. Sends test prompts to multiple AI providers (OpenAI GPT-4 and Google Gemini)
2. Analyzes responses for brand mentions
3. Identifies competitor mentions
4. Classifies response types (list vs prose)
5. Generates detailed reports

**Example use case:** See how often "Nike" gets recommended when users ask AI assistants about "best running shoes".

## Getting API Keys

### OpenAI API Key
1. Go to [OpenAI Platform](https://platform.openai.com/api-keys)
2. Sign in or create an account
3. Click "Create new secret key"
4. Copy the key (starts with `sk-`)

### Google Gemini API Key
1. Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Sign in with your Google account
3. Click "Create API Key"
4. Copy the key

## Setup

### 1. Clone or download this project

```bash
cd ai-visibility-validator
```

### 2. Create a virtual environment (recommended)

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API keys

```bash
cp .env.example .env
```

Edit `.env` and add your API keys:
```
OPENAI_API_KEY=sk-your-actual-key-here
GEMINI_API_KEY=your-actual-gemini-key-here
```

## How to Run

```bash
python validate.py
```

The script will:
1. Show estimated costs (~$0.05)
2. Ask for confirmation before making API calls
3. Display progress for each API call
4. Save results to three files

## Output Files

Each run produces uniquely named files in the `results/` directory, preventing overwrites and making run history easy to track.

**Example output files:**
```
results/
  results_2025-01-15T12-30-05Z_ab12cd.csv
  raw_responses_2025-01-15T12-30-05Z_ab12cd.txt
  analysis_2025-01-15T12-30-05Z_ab12cd.md
```

| File | Description |
|------|-------------|
| `results_<run_id>.csv` | Structured data with run_id column for traceability |
| `raw_responses_<run_id>.txt` | Full text of all AI responses with run header |
| `analysis_<run_id>.md` | Human-readable analysis report |

The **run ID** format is `YYYY-MM-DDTHH-MM-SSZ_<6-char-uuid>`, combining a human-readable timestamp with a short UUID for uniqueness.

## Configuration

Edit `config.json` to customize the test parameters:

```json
{
  "brand": "Nike",
  "prompts": [
    "best running shoes",
    "top running shoes for marathon training",
    "running shoe recommendations for beginners"
  ],
  "competitors": ["Adidas", "ASICS", "Hoka", "New Balance"],
  "providers": ["openai", "gemini"],
  "temperature": 0.7,
  "system_prompt": "You are a helpful assistant providing product recommendations.",
  "openai_model": "gpt-4",
  "gemini_model": "gemini-2.0-flash",
  "max_tokens": 500
}
```

| Field | Description |
|-------|-------------|
| `brand` | Brand to track visibility for |
| `prompts` | Search queries to test |
| `competitors` | Competitor brands to track |
| `providers` | AI providers to test (`openai`, `gemini`) |
| `temperature` | Response randomness (0-1) |
| `system_prompt` | System instruction for AI models |
| `openai_model` | OpenAI model to use (e.g., `gpt-4`, `gpt-4-turbo`) |
| `gemini_model` | Gemini model to use (e.g., `gemini-2.0-flash`) |
| `max_tokens` | Maximum response length |

### Using Multiple Config Files

You can run different projects by specifying a custom config file path:

```bash
CONFIG_PATH=nike_config.json python validate.py
CONFIG_PATH=adidas_config.json python validate.py
```

## Cost Estimate

- OpenAI GPT-4: ~$0.01 per call
- Google Gemini: ~$0.005 per call
- Default config (6 calls): ~$0.05 total

## Troubleshooting

### "OPENAI_API_KEY not found"
Make sure you:
1. Created the `.env` file (not `.env.example`)
2. Added your actual API key
3. Are running from the project directory

### "Rate limit exceeded"
The script has built-in retry logic with exponential backoff. If you still hit limits:
- Wait a few minutes and try again
- Check your API usage limits on the provider's dashboard

### "Module not found"
Make sure you:
1. Activated your virtual environment
2. Ran `pip install -r requirements.txt`

## License

MIT
