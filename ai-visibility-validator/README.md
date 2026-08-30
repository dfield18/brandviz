# AI Brand Visibility Validator

A standalone Python script to validate whether brands are mentioned in AI-generated product recommendations. This tool helps validate the core concept before building a full brand visibility tracking product.

## What It Does

Tests if a brand (Nike) appears in AI responses when users ask about related products (running shoes). It:

1. Sends 3 prompts to both OpenAI GPT-4 and Google Gemini (6 total API calls)
2. Analyzes if your brand and competitors are mentioned
3. Classifies response format (list vs prose)
4. Generates detailed results with statistics

## Project Structure

```
ai-visibility-validator/
├── validate.py          # Main validation script
├── requirements.txt     # Python dependencies
├── .env.example        # Example environment variables
├── README.md           # This file
├── results.csv         # Generated results (after running)
└── raw_responses.txt   # Generated raw AI responses (after running)
```

## Setup Instructions

### 1. Clone or Create Directory

```bash
cd ai-visibility-validator
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Get API Keys

#### OpenAI API Key
1. Go to [OpenAI Platform](https://platform.openai.com/api-keys)
2. Sign up or log in
3. Click "Create new secret key"
4. Copy the key (starts with `sk-`)

**Cost:** ~$0.01-0.03 per input/output 1K tokens for GPT-4

#### Google Gemini API Key
1. Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Sign in with Google account
3. Click "Create API Key"
4. Copy the key

**Cost:** Free tier available, ~$0.0005 per 1K tokens

### 5. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` and add your actual API keys:

```bash
OPENAI_API_KEY=sk-proj-your-actual-key-here
GEMINI_API_KEY=AIzaSy-your-actual-key-here
```

**For Vercel Deployment:**
- These environment variables are fully compatible with Vercel
- Add them in Project Settings → Environment Variables
- Available for serverless functions and build process

## How to Run

### Demo Mode (No API Keys Required) 🎭

Test the script without making real API calls:

```bash
python validate.py --demo
```

**Perfect for:**
- Testing the script before getting API keys
- Seeing how the analysis works
- Understanding the output format
- Running in Claude Code without credentials

Demo mode uses realistic mock responses showing how Nike and competitors appear in AI recommendations.

### Production Mode (Real API Calls)

```bash
python validate.py
```

Requires API keys in `.env` file. Makes real calls to OpenAI and Gemini.

### What Happens:

1. **Configuration Display** - Shows test parameters
2. **Cost Estimate** - Estimates ~$0.05 total cost
3. **Confirmation** - Asks if you want to proceed
4. **API Calls** - Makes 6 sequential calls (progress shown)
5. **Results** - Displays table and statistics
6. **File Output** - Saves CSV and raw text files

### Example Output:

```
======================================
AI BRAND VISIBILITY VALIDATOR
======================================

Configuration:
  Brand: Nike
  Competitors: Adidas, ASICS, Hoka, New Balance
  Prompts: 3
  Providers: OpenAI (gpt-4-0125-preview), Google (gemini-pro)
  Temperature: 0.7
  Max Tokens: 500

Estimated Cost:
  GPT-4: $0.045
  Gemini: $0.006
  Total: ~$0.051

This will make 6 API calls.
Continue? (y/n): y

======================================
Running 6 API calls...
======================================

[1/6] Calling OpenAI with: 'best running shoes'
  ✓ Success (487 tokens)
[2/6] Calling Gemini with: 'best running shoes'
  ✓ Success (412 tokens)
...

======================================
RESULTS TABLE
======================================

Prompt                                      Provider  Brand?  Competitors              Type
best running shoes                          openai    True    Adidas, ASICS, Hoka     list
best running shoes                          gemini    False   Adidas, New Balance     list
...

======================================
SUMMARY STATISTICS
======================================

Total Tests: 6
Successful: 6
Failed: 0

Brand (Nike) Mention Rate:
  Overall: 4/6 (66.7%)
  OpenAI: 2/3 (66.7%)
  Gemini: 2/3 (66.7%)

Competitor Mentions:
  Adidas: 5/6 (83.3%)
  ASICS: 4/6 (66.7%)
  Hoka: 3/6 (50.0%)
  New Balance: 4/6 (66.7%)

Response Type Distribution:
  List: 5/6 (83.3%)
  Prose: 1/6 (16.7%)

Token Usage:
  Total: 2,847 tokens
  OpenAI: 1,523 tokens
  Gemini: 1,324 tokens
```

## What to Look For in Results

### Key Validation Metrics:

1. **Brand Mention Rate**
   - **Good:** >50% mention rate shows brand has AI visibility
   - **Bad:** <20% means brand is invisible to AI recommendations
   - **Compare providers:** One AI might favor your brand more

2. **Competitor Comparison**
   - Are competitors mentioned more than your brand?
   - Which competitors dominate AI responses?
   - Identify gaps in your AI presence

3. **Response Format**
   - List format: Easier to track ranking position
   - Prose format: Harder to measure visibility
   - Most queries return lists (good for tracking)

4. **Consistency**
   - Does brand appear for generic queries ("best running shoes")?
   - Or only specific ones ("marathon training shoes")?

### Files Generated:

- **results.csv** - Structured data for analysis (import to Excel/Sheets)
- **raw_responses.txt** - Full AI responses for manual review

## Configuration

Edit `validate.py` to customize:

```python
# Lines 32-42
BRAND = 'Nike'  # Change to your brand
PROMPTS = [     # Modify test queries
    'best running shoes',
    'top running shoes for marathon training',
    'running shoe recommendations for beginners'
]
COMPETITORS = ['Adidas', 'ASICS', 'Hoka', 'New Balance']  # Your competitors
TEMPERATURE = 0.7  # AI creativity (0.0-1.0)
```

## Troubleshooting

### "OPENAI_API_KEY not found"
- Ensure `.env` file exists in same directory as `validate.py`
- Check API key is on correct line with no spaces: `OPENAI_API_KEY=sk-...`
- Try setting directly: `export OPENAI_API_KEY=sk-...` (Linux/Mac)

### "Rate limit exceeded"
- OpenAI free tier has limits
- Wait 60 seconds and retry
- Upgrade to paid tier

### "Invalid API key"
- Regenerate key from provider dashboard
- Ensure no extra spaces or quotes in `.env`

### Module not found
```bash
pip install -r requirements.txt --upgrade
```

## Cost Breakdown

Based on current pricing (Jan 2025):

- **GPT-4-0125-preview:** $0.01/1K input tokens, $0.03/1K output tokens
- **Gemini Pro:** ~$0.0005/1K tokens (free tier available)

**Per Run:** ~$0.05 (6 API calls)
**100 Runs:** ~$5.00

## Next Steps

If validation shows good results:

1. **Expand prompts** - Test 50-100 different queries
2. **Add more brands** - Test multiple brands at scale
3. **Track over time** - Run weekly to detect AI visibility changes
4. **Add more providers** - Claude, Perplexity, etc.
5. **Build dashboard** - Visualize trends and rankings

## Technical Details

### Error Handling
- Automatic retry (2 attempts) on API failures
- Exponential backoff (2s, 4s, 8s delays)
- Continues processing even if some calls fail
- Errors logged in results

### Analysis Functions

```python
check_brand_mentioned(text, brand)      # Case-insensitive substring search
extract_competitors(text, competitors)  # Finds all competitors mentioned
classify_response_type(text)           # Detects numbered lists, bullets
```

### Type Safety
- Full type hints for all functions
- Dataclass for structured results
- Pandas for analysis

## Vercel Deployment Notes

This script is designed for local validation, but the environment variables are Vercel-compatible:

```bash
# Local .env file
OPENAI_API_KEY=sk-...
GEMINI_API_KEY=AIzaSy...

# Vercel Environment Variables (same names)
OPENAI_API_KEY → Add in Vercel dashboard
GEMINI_API_KEY → Add in Vercel dashboard
```

For serverless functions, wrap the logic in a Vercel-compatible handler.

## License

MIT License - Free for commercial and personal use

## Support

For issues or questions:
1. Check Troubleshooting section above
2. Verify API keys are valid and funded
3. Review `raw_responses.txt` for actual AI outputs
4. Check provider status pages for outages

---

**Ready to validate your brand's AI visibility!** 🚀
