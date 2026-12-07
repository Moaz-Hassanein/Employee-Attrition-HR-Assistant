# Employee Attrition HR Assistant

## Overview

Employee Attrition HR Assistant is an agentic, LLM-powered HR support application built with LangGraph. It dynamically decides which of three specialized tools can answer an HR request:

- predict employee attrition risk with a trained machine-learning classifier.
- retrieve evidence from a corpus of HR retention research through ChromaDB.
- query employee roles, departments, benefits, policies, training programs, and their relationships in Neo4j.

The application is intended for HR research and decision support. The agent is grounded in tool outputs and explicitly avoids inventing employee data or unsupported research findings. Individual predictions are statistical estimates and must not be used to make employment decisions.

The project provides both a command-line interface and a Streamlit GUI.

## Key Features

- **ML-based attrition prediction:** validates employee attributes, reports missing or invalid values, and returns a likely-stay/likely-leave label with a probability.
- **RAG-based HR research retrieval:** embeds HR research documents and retrieves semantically similar chunks from a persistent ChromaDB collection.
- **Neo4j knowledge graph queries:** searches role and department nodes, resource nodes, graph relationships, and the graph overview.
- **Dynamic LangGraph routing:** the LLM selects tools, asks for missing information, or generates a final answer.
- **Missing-information handling:** the agent can call `ask_user` and resume after the user supplies an answer.
- **Iteration control:** tool execution stops after 5 iterations and routing moves to final generation.
- **Early finalization protection:** prediction requests cannot finish before a successful ML prediction unless the maximum iteration limit or an explicit stopping condition is reached.
- **Tool-level error handling:** the ML, RAG, and graph tools return structured JSON statuses rather than silently continuing as if a tool succeeded.
- **Grounded generation:** final responses use the conversation and accumulated tool results, with research claims expected to cite retrieved source filenames.

## System Architecture

### Component Flow

```mermaid
flowchart LR
    U[User<br/>CLI or Streamlit] --> D[LangGraph Decision Node]

    D -->|employee data or attrition request| ML[ML Tool<br/>employee_attrition_prediction]
    D -->|HR literature or retention question| RAG[RAG Tool<br/>hr_retention_search]
    D -->|roles, benefits, policies, training, graph structure| KG[Graph Tool<br/>hr_graph_search]
    D -->|missing user information| ASK[Ask User Tool<br/>ask_user]
    D -->|enough information or limit reached| G[Generation Node]

    ML --> MLP[Random Forest Pipeline<br/>joblib model]
    RAG --> EMB[FastEmbed<br/>BAAI/bge-small-en-v1.5]
    EMB --> CH[ChromaDB<br/>hr_retention collection]
    KG --> NEO[Neo4j]

    MLP --> T[Tool Results in Agent State]
    CH --> T
    NEO --> T
    ASK -->|end for user response| U
    T --> D
    T --> G
    G --> U
```

### LangGraph State

`AgentState` extends LangGraph's `MessagesState` and adds:

- `iteration_count`: the number of decision iterations completed;
- `selected_action`: `tools`, `ask_user`, or `generate`;
- `tool_results`: accumulated structured JSON tool outputs;
- `iteration_logs`: iteration, selected action, tool inputs, and tool outputs;
- `pending_question`: a question for the user, when `ask_user` was used;
- `final_answer`: the final LLM-generated response.

The graph begins with the `decision` node. That node binds the LLM to the four available tools, adds the previous tool results as context, and invokes the model. A tool-call response routes to `tools`; a JSON `{"action":"ask_user","question":"..."}` response routes to the terminal `ask_user` state; otherwise it proceeds toward `generate`.

`ToolNode` executes tool calls. Outputs are parsed from JSON, collected in `tool_results`, and logged. When a tool returns `ask_user` with `waiting_for_user`, the graph ends for the interface to present the question. The CLI or GUI appends the user response to the message history and invokes the graph again.

## Technologies Used

| Area | Implementation |
|---|---|
| Language | Python 3.11 |
| Agent orchestration | LangGraph |
| Tool interfaces | LangChain `@tool` and `ToolNode` |
| Ollama integration | `langchain-ollama`, `ChatOllama` |
| Gemini integration | `langchain-google-genai`, `ChatGoogleGenerativeAI` |
| Vector database | ChromaDB, persistent local storage |
| Embeddings | FastEmbed with `BAAI/bge-small-en-v1.5`, 384 dimensions |
| Knowledge graph | Neo4j Python driver |
| ML preprocessing | pandas, scikit-learn `ColumnTransformer`, `OneHotEncoder` |
| ML model | scikit-learn `RandomForestClassifier` with 300 trees |
| Model persistence | joblib |
| PDF extraction | PyMuPDF |
| Chunking/tokenization | LangChain text splitters are installed; the repository's active `chunk_documents.py` uses `transformers.AutoTokenizer` with `bert-base-uncased` |
| GUI | Streamlit |
| Testing | pytest |
| Environment configuration | python-dotenv |

The repository contains the `langchain-openai` package in `requirements.txt`, but no OpenAI provider branch is implemented in `agent/llm.py`. The implemented providers are Ollama and Gemini.

## Project Structure

```text
Employee-Attrition-HR-Assistant/
|-- README.md
|-- requirements.txt
|-- tests.txt                   # Ready-to-use test questions for testing the agent.
|-- LICENSE
|-- .gitattributes
|-- .gitignore
|-- .env.example
|-- .env                         # local configuration; ignored by Git
|-- agent/
|   |-- __init__.py
|   |-- graph.py                # LangGraph nodes and routing
|   |-- llm.py                  # Ollama/Gemini model factory
|   |-- state.py                # AgentState definition
|   |-- tools.py                # LangChain tools exposed to the agent
|   |-- test_agent.py           # interactive integrated-agent example
|   |-- test_tool.py            # direct RAG tool example
|   `-- agent_graph.png         # pre-generated graph image
|-- interface/
|   |-- __init__.py
|   |-- cli/
|   |   |-- __init__.py
|   |   `-- main.py             # interactive terminal interface
|   `-- gui/
|       |-- __init__.py
|       `-- app.py              # Streamlit interface
|-- ml/
|   |-- __init__.py
|   |-- README.md               # ML-specific documentation
|   |-- data/                   # IBM HR dataset and source metadata
|   |-- model/                  # saved attrition model bundle
|   |-- features.py             # feature lists, target, and file paths
|   |-- train_model.py          # classifier training pipeline
|   |-- predict.py              # validation and prediction function
|   `-- test_predict.py         # pytest unit tests
|-- rag/
|   |-- __init__.py
|   |-- corpus/
|   |   |-- README.md
|   |   |-- documents/          # source PDFs
|   |   |-- extracted_text/     # page-marked plain text
|   |   |-- chunks/chunks.json  # generated text chunks
|   |   |-- embeddings/         # NumPy embeddings and metadata
|   |   |-- documents_metadata.json
|   |   `-- sources.xlsx
|   |-- chroma_db/              # persistent ChromaDB data
|   |-- analyze_structure.py
|   |-- check_overlap.py
|   |-- check_text_quality.py
|   |-- extract_text.py
|   |-- chunk_documents.py
|   |-- embed_chunks.py
|   |-- store_in_chroma.py
|   |-- retriever.py
|   |-- evaluate_retrieval.py
|   `-- validate_*.py           # chunk, metadata, embedding, and database validators
|-- graph_database/
|   |-- __init__.py
|   |-- data/raw/               # source HR attrition CSV
|   |-- data/graph/
|   |   |-- roles.csv
|   |   `-- documents/          # benefit, policy, and training Markdown files
|   |-- preprocess_roles.py     # generates graph roles.csv
|   |-- build_graph.py          # constraints, role nodes, and resources
|   |-- connection.py           # Neo4j connectivity
|   |-- config.py               # Neo4j and graph data configuration
|   `-- queries.py              # graph query helpers
|-- utils/
|   |-- __init__.py
|   `-- logger.py               # file logger configuration
`-- logs/
    |-- .gitkeep
    `-- agent.log               # agent execution log
```

## Installation and Setup

### Prerequisites

- Python 3.11
- pip
- Ollama or a Gemini API key
- Neo4j Desktop, Neo4j Server, or Neo4j Aura
- PowerShell is the recommended shell on Windows

### Clone and Create a Virtual Environment

```powershell
git clone <repository-url>
Set-Location Employee-Attrition-HR-Assistant

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation, use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Configure Environment Variables

Copy the provided template:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and replace placeholders. Do not commit real credentials.

### Ollama Setup

Install Ollama separately, start its service, and pull the model selected by the interface:

```powershell
ollama pull qwen3.5:4b
```

The default Ollama endpoint is `http://localhost:11434`. The interface hardcodes `qwen3.5:4b` as the Ollama model; `OLLAMA_MODEL` in the template is informational and is not read by `agent/llm.py`.

### Gemini Setup

Set `GEMINI_API_KEY` in `.env`. The interface hardcodes `gemini-3.5-flash-lite` as the Gemini model.

### Neo4j Setup

1. Start Neo4j and enable the database named by `NEO4J_DATABASE` (normally `neo4j`).
2. Create or confirm credentials matching `NEO4J_USERNAME` and `NEO4J_PASSWORD`.
3. Verify connectivity:

```powershell
python -m graph_database.connection
```

Initialize the graph:

```powershell
python -m graph_database.preprocess_roles
python -m graph_database.build_graph
```

`preprocess_roles.py` is optional if `graph_database/data/graph/roles.csv` already exists. `build_graph.py` creates uniqueness constraints for `Department`, `JobRole`, `Benefit`, `Policy`, and `Training`; loads department-role relationships; and parses all Markdown resource files under `graph_database/data/graph/documents/`.

### ChromaDB and RAG Setup

A prepared persistent database already exists in `rag/chroma_db/` and normally requires no rebuild. To prepare the corpus from source PDFs, run the scripts from the `rag` directory:

```powershell
Set-Location rag
python extract_text.py
python chunk_documents.py
python embed_chunks.py
python store_in_chroma.py
Set-Location ..
```

These steps extract PDFs with PyMuPDF, chunk text into 800-token segments with 120-token overlap behavior implemented in `chunk_documents.py`, generate 384-dimensional `BAAI/bge-small-en-v1.5` embeddings, and store the chunks in the `hr_retention` collection using cosine distance.

To validate the existing database:

```powershell
python rag\validate_chroma.py
python rag\validate_embeddings.py
```

### ML Model Setup

The trained `ml/model/attrition_model.joblib` artifact is already committed. Retrain it only when the source dataset or training pipeline changes:

```powershell
python -m ml.train_model
```

The training command creates an 80/20 stratified split, fits a balanced random forest, prints classification metrics and ROC-AUC, and replaces the saved model bundle.

## Configuration

### Environment Variables

| Variable | Used by | Required | Purpose |
|---|---|---|---|
| `LLM_PROVIDER` | Template only | No by current code | Provider label in a generic template; interface selection does not read it |
| `OLLAMA_BASE_URL` | `agent/llm.py` | Ollama only | Ollama API base URL |
| `OLLAMA_MODEL` | Template only | No by current code | Ollama model name in `.env.example`; CLI/GUI currently hardcode `qwen3.5:4b` |
| `GEMINI_API_KEY` | `agent/llm.py` | Gemini only | Google Gemini API key |
| `GEMINI_MODEL` | Template only | No by current code | Gemini model name in `.env.example`; CLI/GUI currently hardcode `gemini-3.5-flash-lite` |
| `NEO4J_URI` | Neo4j driver | Neo4j tool only | Neo4j bolt URI |
| `NEO4J_USERNAME` | Neo4j driver | Neo4j tool only | Neo4j username |
| `NEO4J_PASSWORD` | Neo4j driver | Neo4j tool only | Neo4j password |
| `NEO4J_DATABASE` | Build and query modules | Neo4j tool only | Neo4j database name |

The code reads `NEO4J_DATABASE` exactly. The table uses an uppercase spelling but an exact variable name must be used: `NEO4J_DATABASE`.

### Safe `.env.example`

```dotenv
# Implemented providers: ollama or gemini
LLM_PROVIDER=ollama

# Ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3.5:4b

# Gemini
GEMINI_API_KEY=replace-with-your-gemini-api-key
GEMINI_MODEL=gemini-3.5-flash-lite

# Neo4j
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=replace-with-your-neo4j-password
NEO4J_DATABASE=neo4j
```

The `.env` file is ignored by Git. Never place real credentials in source-controlled documentation or committed files.

## Running the Project

### CLI

```powershell
python -m interface.cli.main
```

The CLI prompts for provider and model, initializes the graph, accepts a question, and prints missing-information prompts or final answers. Choose Ollama or Gemini. Enter `exit` or `quit` to stop.

### Streamlit GUI

```powershell
streamlit run interface/gui/app.py
```

Open the local URL displayed by Streamlit. In the sidebar, select Ollama or Gemini, choose the displayed model, and click **Initialize Agent** before submitting a chat prompt.

### Direct Integrated-Agent Example

```powershell
python -m agent.test_agent
```

The example uses Ollama and `qwen3.5:4b`, asks for missing employee details interactively, and prints the final answer and iteration logs.

### LLM Provider Selection

Both interfaces currently present fixed choices:

- Ollama: `qwen3.5:4b`
- Gemini: `gemini-3.5-flash-lite`

The provider is passed directly to `get_llm()`; `.env` variables for Ollama and Gemini configure the endpoint or API credential. Changing to a different model requires updating the interface/model configuration and ensuring the provider supports tool calling.

## Agent Tools

### 1. `employee_attrition_prediction`

**Purpose:** classify an employee as likely to stay or leave.

**Input:** a dictionary containing these 10 exact feature names:

```text
Department
JobRole
OverTime
Age
MonthlyIncome
JobSatisfaction
WorkLifeBalance
YearsAtCompany
YearsSinceLastPromotion
DistanceFromHome
```

**Output:** JSON with one of these statuses:

- `ok`: `prediction`, `attrition_risk`, `inputs_used`, `ignored_fields`, and disclaimer;
- `missing_information`: `missing_fields`;
- `invalid_input`: `errors` and, when relevant, `ignored_fields`;
- `error`: model-loading or inference failure details.

Categorical values are validated against values seen during training. Ages and numeric fields must be within the dataset training ranges. The result also ignores unknown extra fields.

### 2. `hr_retention_search`

**Purpose:** retrieve HR retention research from the local ChromaDB collection.

**Input:** a non-empty string query.

**Output:** JSON with `status` set to `ok`, `no_results`, or `error`. Successful results contain up to 5 chunks, each with:

- `content`: retrieved text;
- `metadata`: source filename, chunk index, and token count;
- `distance`: cosine distance returned by ChromaDB.

The tool embeds the query with `BAAI/bge-small-en-v1.5` and searches the `hr_retention` collection.

### 3. `hr_graph_search`

**Purpose:** search Neo4j for structured HR entities and relationships.

**Input options:**

- `name`: exact node name;
- `label`: one of `Department`, `JobRole`, `Benefit`, `Policy`, or `Training`;
- `relationship_type`: `AVAILABLE_FOR`, `APPLIES_TO`, `BELONGS_TO`, or `OFFERED_TO`;
- `target_label`: optional related-node label.

Leave all parameters empty to retrieve a graph overview. Use a relationship type plus a source name for relationship searches:

```json
{"relationship_type":"AVAILABLE_FOR","name":"Sales Representative","target_label":"Benefit"}
```

**Output:** JSON with `success`, `not_found`, or `error` and a search-specific type such as `relationship_search`, `graph_overview`, `label_search`, or `node_search`.

### 4. `ask_user`

**Purpose:** request missing information required to complete the user's request.

**Input:** a question string.

**Output:** `{"status":"waiting_for_user","question":"..."}`. The graph terminates so the interface can collect the next response.

## Agent Workflow

1. The interface creates initial state with the human message and empty tool/results collections.
2. The decision node increments `iteration_count`, presents the conversation and prior tool results to the LLM, and asks for exactly one action.
3. If the response includes tool calls, `ToolNode` executes them and returns tool messages.
4. Tool JSON is appended to `tool_results` and the latest iteration log.
5. The graph returns to decision unless it has reached 5 iterations or `ask_user` was called.
6. At iteration 5 or when an answer is complete, the graph routes to generation.
7. The generation node receives all human/tool conversation context and tool results, then produces `final_answer`.

The maximum is 5 iterations. Before tool execution on iteration 5, the decision node replaces the selected action with `generate` and records a skipped-tool log. An additional routing guard sends every 5-iteration state to generation.

For general research questions, the route can immediately generate a final answer after enough context exists. For queries containing prediction-specific phrases such as "predict attrition" or "attrition risk," routing prevents finalization until an ML tool result with a successful status has been found. The route does not infer a successful prediction merely from the presence of a prediction tool call.

The generation prompt requires:

- direct answers grounded in user and tool context;
- RAG evidence citations using `[Source: filename.txt]`;
- no fabricated study findings;
- separate known and missing employee fields;
- no prediction unless all required features exist;
- no recommendation to use attrition predictions for real employment decisions.

## Data and Models

### ML Dataset

`ml/data/ibm_hr_attrition.csv` is based on the IBM HR Analytics Employee Attrition & Performance dataset and contains 1,470 fictional, anonymized employees. The target is `Attrition`, where `Yes` represents the positive "left" class and `No` represents "stayed".

The model intentionally uses 10 features:

- 3 categorical: `Department`, `JobRole`, `OverTime`;
- 7 numeric: `Age`, `MonthlyIncome`, `JobSatisfaction`, `WorkLifeBalance`, `YearsAtCompany`, `YearsSinceLastPromotion`, `DistanceFromHome`.

The pipeline one-hot encodes categorical values and passes numeric values unchanged to a balanced random forest. The model is trained on an 80/20 stratified split with a fixed random state of 42.

The saved artifact is `ml/model/attrition_model.joblib`. It stores the pipeline, feature order, category values, numeric ranges, and test ROC-AUC metadata.

ML-specific README documentation reports recall for the positive class of 0.62 and ROC-AUC of 0.74 for the saved/reference training result. Re-training may produce a new measured result.

### HR Research Corpus

The corpus contains 13 research papers and 1 OECD report in PDF format. PDFs are extracted with page markers, producing `.txt` files under `rag/corpus/extracted_text/`.

Active chunking logic uses `bert-base-uncased` to count tokens and creates word-based chunks with a maximum of 800 tokens and overlap behavior. The generated corpus contains 461 chunks in `rag/corpus/chunks/chunks.json`.

`BAAI/bge-small-en-v1.5` generates 384-dimensional embeddings for each chunk. Metadata records the model, dimension, total embedding count, and chunk IDs. The persistent ChromaDB collection is named `hr_retention`, uses cosine space, and is stored under `rag/chroma_db/`.

### Neo4j Graph Model

The graph uses these node labels:

- `Department`
- `JobRole`
- `Benefit`
- `Policy`
- `Training`

The role CSV contains department-job-role combinations derived from the HR attrition dataset. Resource Markdown files describe benefits, policies, and training programs and identify eligible job roles.

Relationships:

- `(JobRole)-[:BELONGS_TO]->(Department)`
- `(Benefit)-[:AVAILABLE_FOR]->(JobRole)`
- `(Training)-[:OFFERED_TO]->(JobRole)`
- `(Policy)-[:APPLIES_TO]->(JobRole)`

Resource files with `Eligible roles: all roles` are linked to every matching job-role node.

## Testing

### ML Tests

Run the repository's pytest suite for the ML tool:

```powershell
python -m pytest ml
```

`ml/test_predict.py` verifies valid predictions, case-insensitive text values, missing fields, invalid values, non-dictionary input, blank text, odd inputs, and extra fields.

Run the ML tool directly with example cases:

```powershell
python -m ml.predict
python -m ml.train_model
```

### RAG Tests and Validation

Run individual validation scripts:

```powershell
python rag\validate_embeddings.py
python rag\validate_chroma.py
```

`validate_embeddings.py` verifies 461 embeddings of shape `(461, 384)`, finite values, and metadata count. `validate_chroma.py` verifies that the collection contains 461 records and that returned embeddings have shape `(5, 384)`.

Interactive retrieval precision evaluation is available at:

```powershell
python rag/evaluate_retrieval.py
```

It prompts for relevance judgments and reports Precision@5.

### Direct Tool Tests

The repository includes an RAG tool example:

```powershell
python -m agent.test_tool
```

The current `test_tool.py` directly invokes `hr_retention_search` and is not a pytest test. The ML tool example can be run with `python -m ml.predict`.

### Integrated Agent Test

```powershell
python -m agent.test_agent
```

This test uses Ollama, `qwen3.5:4b`, interactive user answers, and a mixed ML/RAG/Neo4j request. Neo4j must be running and initialized for that test to exercise the graph tool successfully.

No repository-wide pytest suite or automated pass result is claimed by this README. The only checked-in pytest test module identified is `ml/test_predict.py`; tests have not been claimed as passing unless you run them and see passing results.

## Logging

The agent uses `utils/logger.py` to write INFO-level records to `logs/agent.log`. Logging includes:

- iteration starts;
- selected actions;
- tool inputs;
- tool execution completion and success/error status;
- tool outputs;
- collected tool results;
- pending questions;
- final-answer generation and character count;
- prediction gating warnings.

The logger creates the `logs/` directory if it does not exist and uses UTF-8 file encoding. It does not provide console/file rotation or a separate debug log. There is no confirmed PII-redaction policy for logged values, so avoid using real sensitive employee data until a redaction policy is implemented.

## Limitations and Future Improvements

- The ML model is trained from a small public HR dataset and must not be used for real employment decisions.
- Predictions require 10 exact features and validate numeric values against dataset-observed ranges.
- Ollama and Gemini are the only implemented providers; `langchain-openai` is installed but `agent/llm.py` has no OpenAI branch.
- The CLI and GUI use fixed model choices and do not currently read `LLM_PROVIDER`, `OLLAMA_MODEL`, or `GEMINI_MODEL` from `.env`.
- Neo4j startup and credentials are required for graph-tool queries; the RAG tool depends on the persisted ChromaDB database.
- RAG grounding is prompt-driven and not a formal citation-verification system.
- The maximum agent iteration count is fixed at 5.
- No single repository-wide pytest command or automated CI workflow was identified.
- Streamlit chat state is session-local and resets with the browser session or a manual clear.
- Logs do not redact employee values or rotate by size/date.
- Graph database initialization is database-write operation and can merge resources into an existing graph.
- The corpus scripts need to be run from `rag/` because `extract_text.py` and related scripts use relative paths.
