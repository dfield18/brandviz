#!/usr/bin/env python3
"""
AI Brand Visibility Validator

A validation script to test if LLM results are useful for brand visibility tracking.
Tests brand mentions across multiple AI providers and prompts.
"""

import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import openai
from openai import OpenAI
from google import genai


# =============================================================================
# CONFIGURATION
# =============================================================================

def load_config() -> dict:
    """Load configuration from JSON file.

    The config file path can be overridden via CONFIG_PATH environment variable.
    """
    config_path = os.getenv("CONFIG_PATH", "config.json")
    config_file = Path(config_path)

    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")

    with config_file.open("r") as f:
        config = json.load(f)

    # Validate required fields
    required_fields = [
        "brand", "prompts", "competitors", "providers", "temperature",
        "system_prompt", "openai_model", "gemini_model", "max_tokens"
    ]
    missing = [f for f in required_fields if f not in config]
    if missing:
        raise ValueError(f"Missing required config fields: {missing}")

    return config


CONFIG = load_config()

BRAND = CONFIG["brand"]
PROMPTS = CONFIG["prompts"]
COMPETITORS = CONFIG["competitors"]
PROVIDERS = CONFIG["providers"]
TEMPERATURE = CONFIG["temperature"]
SYSTEM_PROMPT = CONFIG["system_prompt"]
OPENAI_MODEL = CONFIG["openai_model"]
GEMINI_MODEL = CONFIG["gemini_model"]
MAX_TOKENS = CONFIG["max_tokens"]

# Cost estimates (can be overridden in config)
OPENAI_COST_PER_CALL = CONFIG.get("openai_cost_per_call", 0.01)
GEMINI_COST_PER_CALL = CONFIG.get("gemini_cost_per_call", 0.005)


# =============================================================================
# API CLIENTS
# =============================================================================

def init_openai_client() -> OpenAI:
    """Initialize the OpenAI client with API key from environment."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY not found in environment.\n"
            "Please set it in your .env file or export it:\n"
            "  export OPENAI_API_KEY='sk-your-key-here'"
        )
    return OpenAI(api_key=api_key)


def init_gemini() -> genai.Client:
    """Initialize the Gemini client with API key from environment."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found in environment.\n"
            "Please set it in your .env file or export it:\n"
            "  export GEMINI_API_KEY='your-key-here'"
        )
    return genai.Client(api_key=api_key)


# =============================================================================
# API CALL FUNCTIONS WITH RETRY LOGIC
# =============================================================================

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((openai.APIError, openai.RateLimitError)),
    reraise=True,
)
def call_openai(client: OpenAI, prompt: str) -> str:
    """
    Call OpenAI with the given prompt.

    Args:
        client: Initialized OpenAI client
        prompt: The prompt to send

    Returns:
        The model's response text

    Raises:
        openai.APIError: If the API call fails after retries
    """
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
    )
    return response.choices[0].message.content or ""


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
def call_gemini(client: genai.Client, prompt: str) -> str:
    """
    Call Google Gemini with the given prompt.

    Args:
        client: Initialized Gemini client
        prompt: The prompt to send

    Returns:
        The model's response text

    Raises:
        Exception: If the API call fails after retries
    """
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=f"{SYSTEM_PROMPT}\n\n{prompt}",
        config={
            "temperature": TEMPERATURE,
            "max_output_tokens": MAX_TOKENS,
        },
    )
    return response.text or ""


# =============================================================================
# ANALYSIS FUNCTIONS
# =============================================================================

def check_brand_mention(text: str, brand: str) -> bool:
    """
    Check if the brand is mentioned in the text (case-insensitive).

    Args:
        text: The response text to analyze
        brand: The brand name to search for

    Returns:
        True if brand is mentioned, False otherwise
    """
    pattern = re.compile(re.escape(brand), re.IGNORECASE)
    return bool(pattern.search(text))


def find_competitor_mentions(text: str, competitors: list[str]) -> list[str]:
    """
    Find which competitors are mentioned in the text.

    Args:
        text: The response text to analyze
        competitors: List of competitor names to search for

    Returns:
        List of competitor names that were mentioned
    """
    mentioned = []
    for competitor in competitors:
        pattern = re.compile(re.escape(competitor), re.IGNORECASE)
        if pattern.search(text):
            mentioned.append(competitor)
    return mentioned


def classify_response_type(text: str) -> str:
    """
    Classify whether the response is a list or prose.

    Args:
        text: The response text to analyze

    Returns:
        'list' if response appears to be a list, 'prose' otherwise
    """
    lines = text.strip().split("\n")

    # Check for numbered lists (1. 2. 3.) or bullet points (- * •)
    list_patterns = [
        r"^\s*\d+[\.\)]\s",  # Numbered: 1. or 1)
        r"^\s*[-*•]\s",      # Bullets: - * •
        r"^\s*[a-zA-Z][\.\)]\s",  # Lettered: a. or a)
    ]

    list_line_count = 0
    for line in lines:
        for pattern in list_patterns:
            if re.match(pattern, line):
                list_line_count += 1
                break

    # If more than 2 lines look like list items, classify as list
    if list_line_count >= 2:
        return "list"
    return "prose"


def count_brand_mentions(text: str, brand: str) -> int:
    """
    Count the number of times the brand is mentioned.

    Args:
        text: The response text to analyze
        brand: The brand name to count

    Returns:
        Number of mentions
    """
    pattern = re.compile(re.escape(brand), re.IGNORECASE)
    return len(pattern.findall(text))


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def estimate_cost() -> float:
    """Calculate estimated cost for all API calls."""
    openai_calls = len(PROMPTS) if "openai" in PROVIDERS else 0
    gemini_calls = len(PROMPTS) if "gemini" in PROVIDERS else 0

    total = (openai_calls * OPENAI_COST_PER_CALL) + (gemini_calls * GEMINI_COST_PER_CALL)
    return total


def run_validation() -> None:
    """
    Main function to run the brand visibility validation.

    This function:
    1. Shows estimated costs
    2. Initializes API clients
    3. Runs all prompts against all providers
    4. Analyzes results
    5. Saves output files
    """
    print("=" * 60)
    print("AI Brand Visibility Validator")
    print("=" * 60)
    print()

    # Show configuration
    print(f"Brand: {BRAND}")
    print(f"Prompts: {len(PROMPTS)}")
    print(f"Providers: {', '.join(PROVIDERS)}")
    print(f"Total API calls: {len(PROMPTS) * len(PROVIDERS)}")
    print()

    # Show cost estimate
    estimated_cost = estimate_cost()
    print(f"Estimated cost: ~${estimated_cost:.2f}")
    print()

    # Confirm before proceeding
    response = input("Proceed with API calls? (y/n): ").strip().lower()
    if response != "y":
        print("Aborted.")
        return

    # Generate unique run ID
    run_id = f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H-%M-%SZ')}_{uuid.uuid4().hex[:6]}"
    print(f"\nRun ID: {run_id}")

    print()
    print("Loading environment variables...")
    load_dotenv()

    # Initialize clients
    openai_client: Optional[OpenAI] = None
    gemini_client: Optional[genai.Client] = None

    if "openai" in PROVIDERS:
        print("Initializing OpenAI client...")
        try:
            openai_client = init_openai_client()
            print("  OpenAI client ready.")
        except ValueError as e:
            print(f"  ERROR: {e}")
            return

    if "gemini" in PROVIDERS:
        print("Initializing Gemini client...")
        try:
            gemini_client = init_gemini()
            print("  Gemini client ready.")
        except ValueError as e:
            print(f"  ERROR: {e}")
            return

    print()
    print("-" * 60)
    print("Running API calls...")
    print("-" * 60)

    results = []
    raw_responses = []

    for prompt in PROMPTS:
        for provider in PROVIDERS:
            print(f"\n[{provider.upper()}] Prompt: \"{prompt[:40]}...\"")

            try:
                start_time = time.time()

                if provider == "openai" and openai_client:
                    response_text = call_openai(openai_client, prompt)
                elif provider == "gemini" and gemini_client:
                    response_text = call_gemini(gemini_client, prompt)
                else:
                    print(f"  Skipping unknown provider: {provider}")
                    continue

                elapsed = time.time() - start_time
                print(f"  Response received ({elapsed:.2f}s)")

                # Analyze response
                brand_mentioned = check_brand_mention(response_text, BRAND)
                brand_count = count_brand_mentions(response_text, BRAND)
                competitors_mentioned = find_competitor_mentions(response_text, COMPETITORS)
                response_type = classify_response_type(response_text)

                print(f"  Brand mentioned: {brand_mentioned} ({brand_count}x)")
                print(f"  Competitors: {competitors_mentioned if competitors_mentioned else 'None'}")
                print(f"  Response type: {response_type}")

                # Store results
                results.append({
                    "run_id": run_id,
                    "timestamp": datetime.now().isoformat(),
                    "provider": provider,
                    "prompt": prompt,
                    "brand": BRAND,
                    "brand_mentioned": brand_mentioned,
                    "brand_mention_count": brand_count,
                    "competitors_mentioned": ", ".join(competitors_mentioned),
                    "competitor_count": len(competitors_mentioned),
                    "response_type": response_type,
                    "response_length": len(response_text),
                    "latency_seconds": round(elapsed, 2),
                })

                # Store raw response
                raw_responses.append(
                    f"{'='*60}\n"
                    f"Provider: {provider}\n"
                    f"Prompt: {prompt}\n"
                    f"{'='*60}\n"
                    f"{response_text}\n\n"
                )

            except Exception as e:
                print(f"  ERROR: {e}")
                results.append({
                    "run_id": run_id,
                    "timestamp": datetime.now().isoformat(),
                    "provider": provider,
                    "prompt": prompt,
                    "brand": BRAND,
                    "brand_mentioned": None,
                    "brand_mention_count": None,
                    "competitors_mentioned": None,
                    "competitor_count": None,
                    "response_type": None,
                    "response_length": None,
                    "latency_seconds": None,
                    "error": str(e),
                })

    print()
    print("-" * 60)
    print("Saving results...")
    print("-" * 60)

    # Create output directory
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    # Define output file paths with run_id
    csv_path = output_dir / f"results_{run_id}.csv"
    raw_path = output_dir / f"raw_responses_{run_id}.txt"
    analysis_path = output_dir / f"analysis_{run_id}.md"

    # Create DataFrame and save CSV
    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path}")

    # Save raw responses with run_id header
    with open(raw_path, "w") as f:
        f.write(f"Run ID: {run_id}\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n")
        f.write("=" * 60 + "\n\n")
        f.writelines(raw_responses)
    print(f"  Saved: {raw_path}")

    # Generate analysis markdown
    analysis = generate_analysis(df, run_id)
    with open(analysis_path, "w") as f:
        f.write(analysis)
    print(f"  Saved: {analysis_path}")

    print()
    print("=" * 60)
    print("Validation complete!")
    print("=" * 60)

    # Print summary
    successful = df[df["brand_mentioned"].notna()]
    print(f"\nRun ID: {run_id}")
    if len(successful) > 0:
        brand_mention_rate = successful["brand_mentioned"].mean() * 100
        avg_competitors = successful["competitor_count"].mean()
        print(f"\nSummary:")
        print(f"  Successful calls: {len(successful)}/{len(df)}")
        print(f"  Brand mention rate: {brand_mention_rate:.1f}%")
        print(f"  Avg competitors per response: {avg_competitors:.1f}")

    print(f"\nOutput files:")
    print(f"  {csv_path}")
    print(f"  {raw_path}")
    print(f"  {analysis_path}")


def generate_analysis(df: pd.DataFrame, run_id: str) -> str:
    """
    Generate a markdown analysis report from the results.

    Args:
        df: DataFrame containing the validation results
        run_id: Unique identifier for this run

    Returns:
        Markdown formatted analysis report
    """
    successful = df[df["brand_mentioned"].notna()]

    analysis = f"""# Brand Visibility Validation Analysis

**Run ID:** `{run_id}`
**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Configuration

- **Brand:** {BRAND}
- **Competitors:** {", ".join(COMPETITORS)}
- **Providers:** {", ".join(PROVIDERS)}
- **Temperature:** {TEMPERATURE}

## Prompts Tested

"""
    for i, prompt in enumerate(PROMPTS, 1):
        analysis += f"{i}. {prompt}\n"

    analysis += f"""
## Results Summary

- **Total API calls:** {len(df)}
- **Successful calls:** {len(successful)}
- **Failed calls:** {len(df) - len(successful)}

"""

    if len(successful) > 0:
        brand_mention_rate = successful["brand_mentioned"].mean() * 100
        avg_brand_count = successful["brand_mention_count"].mean()
        avg_competitors = successful["competitor_count"].mean()
        avg_latency = successful["latency_seconds"].mean()

        analysis += f"""### Brand Visibility

- **Brand mention rate:** {brand_mention_rate:.1f}%
- **Average mentions per response:** {avg_brand_count:.1f}

### Competitor Analysis

- **Average competitors mentioned:** {avg_competitors:.1f}

### Response Characteristics

- **Average response length:** {successful["response_length"].mean():.0f} characters
- **Average latency:** {avg_latency:.2f} seconds

## Results by Provider

"""
        for provider in PROVIDERS:
            provider_data = successful[successful["provider"] == provider]
            if len(provider_data) > 0:
                p_brand_rate = provider_data["brand_mentioned"].mean() * 100
                p_avg_competitors = provider_data["competitor_count"].mean()
                analysis += f"""### {provider.upper()}

- Brand mention rate: {p_brand_rate:.1f}%
- Avg competitors mentioned: {p_avg_competitors:.1f}
- Avg response length: {provider_data["response_length"].mean():.0f} chars

"""

        analysis += """## Detailed Results

| Provider | Prompt | Brand Mentioned | Competitors |
|----------|--------|-----------------|-------------|
"""
        for _, row in successful.iterrows():
            prompt_short = row["prompt"][:30] + "..." if len(row["prompt"]) > 30 else row["prompt"]
            analysis += f"| {row['provider']} | {prompt_short} | {row['brand_mentioned']} ({row['brand_mention_count']}x) | {row['competitors_mentioned'] or 'None'} |\n"

    analysis += """
## Conclusions

Review the results above to determine:

1. **Is the brand being recommended?** Check the brand mention rate.
2. **How does the brand compare to competitors?** Check competitor mentions.
3. **Are responses consistent across providers?** Compare OpenAI vs Gemini results.
4. **What type of responses are generated?** List vs prose affects visibility differently.

## Next Steps

- Expand prompt testing to cover more search scenarios
- Test with additional providers (Claude, etc.)
- Track changes over time with regular runs
- Consider prompt variations to understand ranking factors
"""

    return analysis


if __name__ == "__main__":
    run_validation()
