# Medical RAG System

A specialized Retrieval-Augmented Generation (RAG) system for medical information that integrates multiple medical data sources, provides personalized answers based on user expertise profiles, and includes social media medical claim verification capabilities.

## Features

- **Profile-based personalization** with three user types (general_user, health_professional, academic_researcher)
- **Medical API integrations** (5 active sources: PubMed, ArXiv, ClinicalTrials.gov, MedlinePlus, Wikipedia)
- **Social media claim verification** - Analyze YouTube videos for medical claims and fact-check them
- **Smart workflow routing** - Separate processing paths for regular queries vs. social media content
- **Open source LLM support** via Ollama (Gemma, Llama, etc.)
- **FastAPI server** with OpenAI-compatible endpoints
- **Configurable reranking** - External YAML configuration for scoring weights per user profile
- **Automatic citation generation** with proper attribution
- **Batch processing** support for multiple queries

## Project Structure

```
src/
├── api_integrations/         # Medical API integrations (5 active sources)
│   ├── pubmed.py             # PubMed research papers
│   ├── arxiv.py              # ArXiv preprints
│   ├── clinical_trials.py    # ClinicalTrials.gov
│   ├── medlineplus.py        # Patient education (Web Service API)
│   └── wikipedia.py          # Wikipedia medical articles
│
├── social_media/             # Social media claim verification
│   ├── __init__.py           # Module exports
│   ├── url_detector.py       # URL detection and classification
│   ├── transcriber.py        # Audio transcription (Whisper)
│   ├── claim_extractor.py    # Medical claim extraction
│   ├── media_processor.py    # Main processing coordinator
│   └── downloaders/          # Platform-specific downloaders
│       └── youtube.py        # YouTube audio downloader
│
├── user_profiles/            # User profile management
│   └── profile_manager.py    # Profile-based personalization
│
├── retrieval/                # Document processing
│   └── reranking.py          # Profile-based source reranking
│
├── config/                   # Configuration management
│   ├── config_loader.py      # Configuration loader
│   └── rag_config.yaml       # Scoring weights and profiles
│
├── graph/                    # Enhanced LangGraph workflow
│   ├── nodes.py              # Smart routing and processing nodes
│   └── builder.py            # Graph construction with conditional routing
│
├── output/                   # Response generation
│   ├── answer_generator.py   # LLM-based answer generation
│   └── references_generator.py # Citation formatting
│
├── prompts/                  # LLM prompt templates
│   └── templates.py          # Profile-specific prompts
│
├── app.py                    # FastAPI server
└── agent.py                  # Main agent orchestration & CLI interface

scripts/
└── setup.sh                 # Environment setup script

requirements.txt              # Pinned dependencies
.env                         # Configuration
```

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/pedromcf20/med_assistant.git
   cd med_assistant
   ```

2. **Set up environment:**
   ```bash
   # Run the setup script (installs Ollama, models, dependencies)
   ./scripts/setup.sh
   
   # Or manually:
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Install Ollama and models:**
   ```bash
   # Install Ollama (if not using setup script)
   curl -fsSL https://ollama.com/install.sh | sh
   
   # Pull required models
   ollama pull alibayram/medgemma:latest
   ollama pull nomic-embed-text
   ```

4. **Install social media dependencies (optional):**
   ```bash
   # For YouTube claim verification
   pip install openai-whisper yt-dlp
   ```

5. **Configure environment:**
   The `.env` file is already configured for local Ollama usage. Optionally add API keys for additional sources.

## Usage

### CLI Interface

**Check system status:**
```bash
python src/agent.py --status
```

**Run a single query:**
```bash
python src/agent.py --query "What are the latest treatments for diabetes?" --profile health_professional
```

**Verify social media content:**
```bash
python src/agent.py --query "Check this health claim: https://www.youtube.com/watch?v=example" --profile general_user
```

**Interactive mode:**
```bash
python src/agent.py --interactive
```

**Batch processing:**
```bash
python src/agent.py --batch queries.txt --output results.txt
```

### API Server

**Start the FastAPI server:**
```bash
python src/app.py --host 0.0.0.0 --port 8050
```

**OpenAI-compatible endpoint:**
```bash
curl -X POST "http://localhost:8050/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "What is diabetes?"}],
    "profile": "general_user"
  }'
```

### User Profiles

- **`general_user`**: Simplified, accessible medical information (MedlinePlus, Wikipedia)
- **`health_professional`**: Clinical guidelines and evidence-based content (PubMed, ClinicalTrials, MedlinePlus, Wikipedia)
- **`academic_researcher`**: Formal citations and research methodology (PubMed, ArXiv, ClinicalTrials)

## Social Media Claim Verification

The system can analyze YouTube videos for medical claims and fact-check them against reliable medical sources:

**Supported Platforms:**
- ✅ **YouTube** (videos, shorts, all URL formats)
- ⏳ **Instagram** (planned)
- ⏳ **TikTok** (planned)

**Processing Pipeline:**
1. **URL Detection** - Automatically detects social media URLs in user messages
2. **Audio Download** - Extracts audio using yt-dlp
3. **Transcription** - Speech-to-text using OpenAI Whisper
4. **Claim Extraction** - Identifies medical claims using LLM-based extraction
5. **Fact Verification** - Cross-references claims with medical APIs
6. **Assessment** - Provides evidence-based verification (✅ Supported, ❌ Not supported, ⚠️ Partial, ℹ️ Mixed)

**Example Usage:**
```bash
# Verify a health-related YouTube video
python src/agent.py --query "What do you think of this video: https://www.youtube.com/watch?v=example"
```

**Features:**
- ⚙️ **Feature flag** - Can be disabled with `enable_social_media=False`
- 🔄 **Automatic fallback** - Falls back to regular query processing on errors
- 📊 **Claim-by-claim analysis** - Detailed verification for each medical claim
- 🎯 **Profile-aware responses** - Tailored output based on user expertise
- 🔒 **Safe by design** - No modification of existing functionality

## Testing

Run system tests:
```bash
# Check all API integrations status
python src/agent.py --status

# Test with different user profiles
python src/agent.py --query "What is hypertension?" --profile general_user
python src/agent.py --query "Latest diabetes research" --profile academic_researcher

# Run system tests
pytest tests/
```

## Troubleshooting

**Common Issues:**

1. **Ollama not running:**
   ```bash
   # Start Ollama service
   ollama serve
   ```

2. **Model not found:**
   ```bash
   # Pull the required model
   ollama pull gemma3:4b
   ```

3. **Whisper installation issues:**
   ```bash
   # Install with pip
   pip install openai-whisper
   ```

4. **API rate limits:** The system handles rate limiting automatically with retries and backoff

## Configuration

The system uses external configuration for flexibility. Edit `src/config/rag_config.yaml` to customize:

- **Scoring weights** per user profile
- **Source preferences** for different user types
- **Reranking parameters**
- **Profile-specific settings**

## Requirements

- **Python 3.9+**
- **Ollama** (for local LLM inference)
- **LangChain + LangGraph** (workflow orchestration)
- **FastAPI** (API server)
- **RAGAS** (evaluation framework)
- **Medical APIs**: All integrations are free and use official REST APIs:
  - PubMed, ArXiv, ClinicalTrials.gov, WHO GHO, MedlinePlus Web Service, bioRxiv, medRxiv
- **Optional**: SerpAPI key (web search - currently disabled)
- **Social Media Dependencies**: OpenAI Whisper, yt-dlp (for YouTube claim verification)

## Architecture

**Enhanced Workflow:**
- **Regular queries:** `load_user_profile` → `route_query_type` → `retrieve_documents` → `rerank_documents` → `generate_answer`
- **Social media:** `load_user_profile` → `route_query_type` → `process_social_media` → `retrieve_documents` → `verify_claims`

**Key Components:**
- **Data Sources:** External medical APIs only (no local vector store)
- **LLM:** Open source models via Ollama (Gemma, Llama, etc.)
- **Configuration:** External YAML for scoring weights and user profiles
- **Reranking:** Composite scoring with configurable weights (see rag_config.yaml):
  - Relevance score (70%): Combines keyword matching (40%) and semantic similarity (60%)
  - Source weight (30%): Profile-specific source preferences and safety controls
- **Personalization:** Profile-specific prompts and source preferences
- **Social Media Processing:** URL detection → audio download → transcription → claim extraction → fact verification
- **Safety Features:** Feature flags, automatic fallback, backward compatibility

## License

MIT