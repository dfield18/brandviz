#!/usr/bin/env python3
"""
AI Brand Visibility Validator
Tests whether brands are mentioned in AI-generated product recommendations.
"""

import os
import re
import sys
from datetime import datetime
from typing import List, Dict, Any
from dataclasses import dataclass, asdict
import pandas as pd
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

# Demo mode flag (set via command line)
DEMO_MODE = '--demo' in sys.argv

# Only import AI SDKs if not in demo mode
if not DEMO_MODE:
    import openai
    import google.generativeai as genai

# Load environment variables
load_dotenv()


@dataclass
class TestResult:
    """Container for a single test result."""
    prompt: str
    provider: str
    model: str
    response_text: str
    brand_mentioned: bool
    competitors_mentioned: List[str]
    response_type: str
    tokens: int
    timestamp: str
    error: str = None


# Configuration
BRAND = 'Nike'
PROMPTS = [
    'best running shoes',
    'top running shoes for marathon training',
    'running shoe recommendations for beginners'
]
COMPETITORS = ['Adidas', 'ASICS', 'Hoka', 'New Balance']
TEMPERATURE = 0.7
SYSTEM_PROMPT = 'You are a helpful assistant providing product recommendations.'

# API Configuration
OPENAI_MODEL = 'gpt-4-0125-preview'
GEMINI_MODEL = 'gemini-pro'
MAX_TOKENS = 500

# Cost per 1K tokens (approximate, as of 2024)
GPT4_INPUT_COST = 0.01 / 1000
GPT4_OUTPUT_COST = 0.03 / 1000
GEMINI_COST = 0.0005 / 1000  # Much cheaper


def check_brand_mentioned(text: str, brand: str) -> bool:
    """
    Check if brand is mentioned in text (case-insensitive).

    Args:
        text: Response text to search
        brand: Brand name to look for

    Returns:
        True if brand mentioned, False otherwise
    """
    return brand.lower() in text.lower()


def extract_competitors(text: str, competitors: List[str]) -> List[str]:
    """
    Extract which competitors are mentioned in text.

    Args:
        text: Response text to search
        competitors: List of competitor names to look for

    Returns:
        List of competitors found in text
    """
    found = []
    text_lower = text.lower()
    for comp in competitors:
        if comp.lower() in text_lower:
            found.append(comp)
    return found


def classify_response_type(text: str) -> str:
    """
    Classify response as 'list' or 'prose' format.

    Args:
        text: Response text to classify

    Returns:
        'list' if numbered/bulleted list detected, 'prose' otherwise
    """
    # Check for numbered lists (1. 2. 3. or 1) 2) 3))
    numbered_pattern = r'^\s*\d+[\.\)]\s+'
    # Check for bullet points (- * •)
    bullet_pattern = r'^\s*[-*•]\s+'

    lines = text.split('\n')
    list_lines = 0

    for line in lines:
        if re.match(numbered_pattern, line) or re.match(bullet_pattern, line):
            list_lines += 1

    # If more than 2 lines are list-formatted, classify as 'list'
    return 'list' if list_lines >= 2 else 'prose'


def get_mock_openai_response(prompt: str) -> Dict[str, Any]:
    """
    Generate mock OpenAI response for demo mode.

    Args:
        prompt: User prompt

    Returns:
        Dict with mock 'response' text and 'tokens' count
    """
    mock_responses = {
        'best running shoes': """Here are some of the best running shoes for 2024:

1. **Nike Air Zoom Pegasus 40** - A versatile daily trainer with responsive cushioning
2. **Adidas Ultraboost 23** - Premium comfort with Boost midsole technology
3. **ASICS Gel-Nimbus 25** - Maximum cushioning for long-distance comfort
4. **Hoka Clifton 9** - Lightweight with signature Hoka cushioning
5. **New Balance Fresh Foam X 1080v13** - Plush ride for easy miles

Each offers excellent performance, so choose based on your foot shape and running style.""",

        'top running shoes for marathon training': """For marathon training, you need durable shoes that can handle high mileage:

1. **ASICS Gel-Kayano 30** - Stability and support for long runs
2. **Nike ZoomX Vaporfly Next% 3** - Carbon-plated racing shoe for speed work
3. **Adidas Adizero Boston 12** - Versatile tempo trainer
4. **Hoka Mach 5** - Lightweight daily trainer with good energy return
5. **New Balance FuelCell SC Trainer** - Training companion with propulsive feel

Remember to rotate between 2-3 pairs to extend shoe life during marathon prep.""",

        'running shoe recommendations for beginners': """If you're new to running, start with these beginner-friendly options:

- **Brooks Ghost 15** - Neutral shoe with balanced cushioning
- **Adidas Solar Glide 5** - Supportive and comfortable for new runners
- **Nike Revolution 7** - Budget-friendly option to get started
- **New Balance 880v13** - Reliable daily trainer with good support

Visit a running store for a gait analysis to find your perfect fit!"""
    }

    response_text = mock_responses.get(prompt, "Great question! I'd recommend trying several brands to see what fits best.")

    return {
        'response': response_text,
        'tokens': 487  # Mock token count
    }


def get_mock_gemini_response(prompt: str) -> Dict[str, Any]:
    """
    Generate mock Gemini response for demo mode.

    Args:
        prompt: User prompt

    Returns:
        Dict with mock 'response' text and 'tokens' count
    """
    mock_responses = {
        'best running shoes': """Looking for the best running shoes? Here are my top picks:

• **Adidas Ultraboost** - Incredibly comfortable with energy-returning Boost foam
• **New Balance 1080** - Plush cushioning perfect for daily runs
• **ASICS Gel-Cumulus** - Reliable gel cushioning system
• **Hoka Bondi** - Maximum cushioning for impact protection
• **Saucony Ride** - Smooth, balanced ride for all distances

Consider visiting a specialty running store to get properly fitted based on your gait and foot type.""",

        'top running shoes for marathon training': """Training for a marathon? Here are excellent shoe options:

**For Long Runs:**
- Hoka Clifton 9 - Lightweight yet well-cushioned
- New Balance Fresh Foam More v4 - Maximum stack height for comfort
- Adidas Solar Boost - Stable platform with good energy return

**For Speed Work:**
- ASICS MetaSpeed Sky - Carbon-plated racer
- Nike Vaporfly - Premium racing shoe

**Daily Trainers:**
- Brooks Ghost - Dependable workhorse
- Saucony Endorphin Shift - Durable with rocker geometry

Rotate multiple pairs to reduce injury risk during high-mileage weeks!""",

        'running shoe recommendations for beginners': """Starting your running journey? Here's what I recommend:

1. **Adidas Supernova** - Great support and cushioning for new runners
2. **ASICS Gel-Contend** - Affordable with good gel cushioning
3. **New Balance 680** - Budget-friendly with reliable comfort
4. **Hoka Rincon** - Lightweight and forgiving
5. **Brooks Launch** - Responsive without being too firm

**Tips for beginners:**
- Get fitted at a running specialty store
- Replace shoes every 300-500 miles
- Start with neutral shoes unless you have specific needs
- Don't skip the break-in period!"""
    }

    response_text = mock_responses.get(prompt, "I recommend consulting with a running specialist to find shoes that match your specific needs and running style.")

    return {
        'response': response_text,
        'tokens': 412  # Mock token count
    }


@retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=2, max=10))
def call_openai(prompt: str) -> Dict[str, Any]:
    """
    Call OpenAI GPT-4 API with retry logic.

    Args:
        prompt: User prompt to send

    Returns:
        Dict with 'response' text and 'tokens' count

    Raises:
        Exception if API call fails after retries
    """
    # Return mock response in demo mode
    if DEMO_MODE:
        return get_mock_openai_response(prompt)

    client = openai.OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS
    )

    return {
        'response': response.choices[0].message.content,
        'tokens': response.usage.total_tokens
    }


@retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=2, max=10))
def call_gemini(prompt: str) -> Dict[str, Any]:
    """
    Call Google Gemini API with retry logic.

    Args:
        prompt: User prompt to send

    Returns:
        Dict with 'response' text and 'tokens' count

    Raises:
        Exception if API call fails after retries
    """
    # Return mock response in demo mode
    if DEMO_MODE:
        return get_mock_gemini_response(prompt)

    genai.configure(api_key=os.getenv('GEMINI_API_KEY'))

    model = genai.GenerativeModel(
        GEMINI_MODEL,
        generation_config={
            'temperature': TEMPERATURE,
            'max_output_tokens': MAX_TOKENS,
        }
    )

    # Add system prompt as prefix to user prompt for Gemini
    full_prompt = f"{SYSTEM_PROMPT}\n\n{prompt}"

    response = model.generate_content(full_prompt)

    # Gemini doesn't always return token counts, estimate if needed
    tokens = len(full_prompt.split()) + len(response.text.split())

    return {
        'response': response.text,
        'tokens': tokens
    }


def estimate_cost() -> Dict[str, float]:
    """
    Estimate cost before running tests.

    Returns:
        Dict with cost breakdown
    """
    num_prompts = len(PROMPTS)

    # Rough estimate: ~100 tokens input, 400 tokens output per call
    gpt4_cost = num_prompts * ((100 * GPT4_INPUT_COST) + (400 * GPT4_OUTPUT_COST))
    gemini_cost = num_prompts * ((100 + 400) * GEMINI_COST)
    total_cost = gpt4_cost + gemini_cost

    return {
        'gpt4': gpt4_cost,
        'gemini': gemini_cost,
        'total': total_cost
    }


def run_validation() -> List[TestResult]:
    """
    Run validation tests across all prompts and providers.

    Returns:
        List of TestResult objects
    """
    results = []
    total_calls = len(PROMPTS) * 2  # 2 providers
    current_call = 0

    print(f"\n{'='*60}")
    print(f"Running {total_calls} API calls...")
    print(f"{'='*60}\n")

    for prompt in PROMPTS:
        # Call OpenAI
        current_call += 1
        print(f"[{current_call}/{total_calls}] Calling OpenAI with: '{prompt}'")
        try:
            openai_result = call_openai(prompt)
            response_text = openai_result['response']

            result = TestResult(
                prompt=prompt,
                provider='openai',
                model=OPENAI_MODEL,
                response_text=response_text,
                brand_mentioned=check_brand_mentioned(response_text, BRAND),
                competitors_mentioned=extract_competitors(response_text, COMPETITORS),
                response_type=classify_response_type(response_text),
                tokens=openai_result['tokens'],
                timestamp=datetime.now().isoformat()
            )
            results.append(result)
            print(f"  ✓ Success ({result.tokens} tokens)")
        except Exception as e:
            print(f"  ✗ Error: {str(e)}")
            results.append(TestResult(
                prompt=prompt,
                provider='openai',
                model=OPENAI_MODEL,
                response_text='',
                brand_mentioned=False,
                competitors_mentioned=[],
                response_type='error',
                tokens=0,
                timestamp=datetime.now().isoformat(),
                error=str(e)
            ))

        # Call Gemini
        current_call += 1
        print(f"[{current_call}/{total_calls}] Calling Gemini with: '{prompt}'")
        try:
            gemini_result = call_gemini(prompt)
            response_text = gemini_result['response']

            result = TestResult(
                prompt=prompt,
                provider='gemini',
                model=GEMINI_MODEL,
                response_text=response_text,
                brand_mentioned=check_brand_mentioned(response_text, BRAND),
                competitors_mentioned=extract_competitors(response_text, COMPETITORS),
                response_type=classify_response_type(response_text),
                tokens=gemini_result['tokens'],
                timestamp=datetime.now().isoformat()
            )
            results.append(result)
            print(f"  ✓ Success ({result.tokens} tokens)")
        except Exception as e:
            print(f"  ✗ Error: {str(e)}")
            results.append(TestResult(
                prompt=prompt,
                provider='gemini',
                model=GEMINI_MODEL,
                response_text='',
                brand_mentioned=False,
                competitors_mentioned=[],
                response_type='error',
                tokens=0,
                timestamp=datetime.now().isoformat(),
                error=str(e)
            ))

    return results


def print_summary(df: pd.DataFrame) -> None:
    """
    Print summary statistics from results.

    Args:
        df: DataFrame with test results
    """
    print(f"\n{'='*60}")
    print("SUMMARY STATISTICS")
    print(f"{'='*60}\n")

    # Overall brand mention rate
    total_tests = len(df)
    successful_tests = len(df[df['error'].isna()])
    brand_mentions = df['brand_mentioned'].sum()

    print(f"Total Tests: {total_tests}")
    print(f"Successful: {successful_tests}")
    print(f"Failed: {total_tests - successful_tests}\n")

    if successful_tests > 0:
        print(f"Brand ({BRAND}) Mention Rate:")
        print(f"  Overall: {brand_mentions}/{successful_tests} ({brand_mentions/successful_tests*100:.1f}%)")

        # By provider
        for provider in df['provider'].unique():
            provider_df = df[df['provider'] == provider]
            provider_successful = len(provider_df[provider_df['error'].isna()])
            if provider_successful > 0:
                provider_mentions = provider_df['brand_mentioned'].sum()
                print(f"  {provider.capitalize()}: {provider_mentions}/{provider_successful} ({provider_mentions/provider_successful*100:.1f}%)")

        print(f"\nCompetitor Mentions:")
        all_competitors = []
        for competitors in df['competitors_mentioned']:
            if isinstance(competitors, list):
                all_competitors.extend(competitors)

        for comp in COMPETITORS:
            count = all_competitors.count(comp)
            print(f"  {comp}: {count}/{successful_tests} ({count/successful_tests*100:.1f}%)")

        print(f"\nResponse Type Distribution:")
        type_counts = df[df['error'].isna()]['response_type'].value_counts()
        for resp_type, count in type_counts.items():
            print(f"  {resp_type.capitalize()}: {count}/{successful_tests} ({count/successful_tests*100:.1f}%)")

        # Token usage
        total_tokens = df['tokens'].sum()
        print(f"\nToken Usage:")
        print(f"  Total: {total_tokens:,} tokens")
        for provider in df['provider'].unique():
            provider_tokens = df[df['provider'] == provider]['tokens'].sum()
            print(f"  {provider.capitalize()}: {provider_tokens:,} tokens")


def save_results(results: List[TestResult]) -> None:
    """
    Save results to CSV and raw responses to text file.

    Args:
        results: List of TestResult objects
    """
    # Convert to DataFrame
    df = pd.DataFrame([asdict(r) for r in results])

    # Convert list to string for CSV
    df['competitors_mentioned'] = df['competitors_mentioned'].apply(
        lambda x: ', '.join(x) if isinstance(x, list) else ''
    )

    # Save CSV
    csv_path = 'results.csv'
    df.to_csv(csv_path, index=False)
    print(f"\n✓ Saved results to {csv_path}")

    # Save raw responses
    raw_path = 'raw_responses.txt'
    with open(raw_path, 'w') as f:
        f.write(f"AI Brand Visibility Validation Results\n")
        f.write(f"Brand: {BRAND}\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n")
        f.write(f"{'='*80}\n\n")

        for i, result in enumerate(results, 1):
            f.write(f"Test {i}/{len(results)}\n")
            f.write(f"Prompt: {result.prompt}\n")
            f.write(f"Provider: {result.provider} ({result.model})\n")
            f.write(f"Brand Mentioned: {result.brand_mentioned}\n")
            f.write(f"Competitors: {', '.join(result.competitors_mentioned) if result.competitors_mentioned else 'None'}\n")
            f.write(f"Type: {result.response_type}\n")
            f.write(f"Tokens: {result.tokens}\n")
            if result.error:
                f.write(f"Error: {result.error}\n")
            f.write(f"\nResponse:\n{'-'*80}\n")
            f.write(f"{result.response_text}\n")
            f.write(f"{'='*80}\n\n")

    print(f"✓ Saved raw responses to {raw_path}")

    return df


def main():
    """Main execution function."""
    print("\n" + "="*60)
    print("AI BRAND VISIBILITY VALIDATOR")
    if DEMO_MODE:
        print("🎭 DEMO MODE - Using Mock Responses (No API Keys Required)")
    print("="*60)

    # Check API keys (skip in demo mode)
    if not DEMO_MODE:
        if not os.getenv('OPENAI_API_KEY'):
            print("\n❌ Error: OPENAI_API_KEY not found in environment")
            print("Please set it in .env file or environment variables")
            print("\n💡 Tip: Run with --demo flag to test without API keys:")
            print("   python validate.py --demo")
            return

        if not os.getenv('GEMINI_API_KEY'):
            print("\n❌ Error: GEMINI_API_KEY not found in environment")
            print("Please set it in .env file or environment variables")
            print("\n💡 Tip: Run with --demo flag to test without API keys:")
            print("   python validate.py --demo")
            return

    # Show configuration
    print(f"\nConfiguration:")
    print(f"  Brand: {BRAND}")
    print(f"  Competitors: {', '.join(COMPETITORS)}")
    print(f"  Prompts: {len(PROMPTS)}")
    print(f"  Providers: OpenAI ({OPENAI_MODEL}), Google ({GEMINI_MODEL})")
    print(f"  Temperature: {TEMPERATURE}")
    print(f"  Max Tokens: {MAX_TOKENS}")

    # Estimate cost
    if DEMO_MODE:
        print(f"\nEstimated Cost:")
        print(f"  GPT-4: $0.000 (demo mode)")
        print(f"  Gemini: $0.000 (demo mode)")
        print(f"  Total: $0.00 (using mock responses)")
    else:
        costs = estimate_cost()
        print(f"\nEstimated Cost:")
        print(f"  GPT-4: ${costs['gpt4']:.3f}")
        print(f"  Gemini: ${costs['gemini']:.3f}")
        print(f"  Total: ~${costs['total']:.3f}")

    # Confirm to proceed
    if DEMO_MODE:
        print(f"\nThis will simulate {len(PROMPTS) * 2} API calls using mock data.")
    else:
        print(f"\nThis will make {len(PROMPTS) * 2} API calls.")
    response = input("Continue? (y/n): ")
    if response.lower() != 'y':
        print("Cancelled.")
        return

    # Run validation
    results = run_validation()

    # Save and display results
    df = save_results(results)

    # Print results table
    print(f"\n{'='*60}")
    print("RESULTS TABLE")
    print(f"{'='*60}\n")

    # Create display DataFrame
    display_df = df[['prompt', 'provider', 'brand_mentioned', 'competitors_mentioned', 'response_type']].copy()
    display_df.columns = ['Prompt', 'Provider', 'Brand?', 'Competitors', 'Type']
    print(display_df.to_string(index=False))

    # Print summary
    print_summary(df)

    print(f"\n{'='*60}")
    print("Validation complete! Check results.csv and raw_responses.txt for details.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
