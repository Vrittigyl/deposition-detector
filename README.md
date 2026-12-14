# Deposition Contradiction Detector

A legal analysis tool that compares two witness depositions to identify, classify, and score potential impeachment opportunities.

The system separates **LLM-based extraction from deterministic legal evaluation**. The LLM extracts structured claim pairs from transcripts without assigning scores. A Python rules engine evaluates inconsistencies using established evidentiary rules.

## Evidentiary Framework

`backend/rules.py` evaluates claims in precedence order: `FALSE_POSITIVE` → `DIRECT` → `INFERENTIAL`.

| Classification | Detection Logic | Legal Basis |
|---|---|---|
| **DIRECT** | Opposing stances or polarity flips on the same factual proposition. | [FRE 613(b)](https://www.law.cornell.edu/rules/fre/rule_613): Prior inconsistent statements |
| **INFERENTIAL** | Material time shifts or a retreat from certainty to hedging. | [Wigmore on Evidence, § 1040](https://books.google.com/books?q=Wigmore+Evidence+Trials+Common+Law+Section+1040) |
| **FALSE_POSITIVE** | Compatible additions, consistent statements, or minor time differences within tolerance. | [FRE 403](https://www.law.cornell.edu/rules/fre/rule_403): Exclusion of evidence |

This helps filter minor or memory-tolerant variations before assigning scores.

## Architecture

### 1. Perception Layer (`backend/extractor.py`)
- Uses Groq (`openai/gpt-oss-120b`) with fallback to `qwen/qwen3.8-27b`.
- Extracts verbatim witness quotes and structured claim pairs.
- Normalizes clock times into minutes from midnight.
- Detects epistemic hedging and identifies semantic relationships.
- Includes an offline mock mode.

### 2. Deterministic Rules Engine (`backend/rules.py`)
- Classifies inconsistencies as `DIRECT`, `INFERENTIAL`, or `FALSE_POSITIVE`.
- Generates confidence scores (5–98) using rule weights, Jaccard keyword overlap, time differences, and hedging penalties.
- Recalculates scores without additional LLM calls.

### 3. API & Frontend (`backend/main.py`, `static/index.html`)
- FastAPI backend with `/api/analyze` and `/api/recalculate` endpoints.
- Single-page interface for reviewing detected contradictions.
- Memory Tolerance Slider (0–60 minutes) dynamically recalculates classifications and scores without additional LLM calls.

## Tech Stack

- **Python** 
- **Groq API** 
- **FastAPI** 
- **Uvicorn** 

## Project Structure

```text
deposition-detector/
├── backend/
│   ├── __init__.py
│   ├── extractor.py    # LLM extraction and mock fallback
│   ├── main.py         # FastAPI endpoints
│   └── rules.py        # Deterministic legal rules engine
├── static/
│   └── index.html      # Frontend interface
├── .env                # Local API keys (git-ignored)
├── .gitignore
├── requirements.txt
└── run.py              # Application launcher
```

## How to Run Locally

**Prerequisites:** Python 3.10+ and pip.

### 1. Clone the repository

```bash
git clone <repository-url>
cd deposition-detector
```

### 3. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Get an API key from [Groq Console](https://console.groq.com/keys).

The application also supports an offline mock mode for the included Marcus Webb sample transcripts when no API key is configured.

### 4. Start the application

```bash
python run.py
```

### 5. Open the application

Visit the local URL printed in the terminal. If running with the default FastAPI/Uvicorn configuration, this is typically:

```text
http://127.0.0.1:8000
```

Upload the two deposition transcripts, run the analysis, and review the detected inconsistencies. Adjust the Memory Tolerance Slider to recalculate results.
