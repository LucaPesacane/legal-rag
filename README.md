# Legal RAG

Question answering on inheritance and divorce law of Italy, Estonia and Slovenia.
It offers a single agent (Task A) and a multi-agent system (Task B) in a Streamlit app.

## Requirements

- Python 3.11 and Git
- A Groq API key (https://console.groq.com)
- The `Contest_Data` dataset: it is not in this repository and the app does not work without it
- About 8 GB of free disk space (libraries and models)
- Docker, only for the Docker option (about 10 GB more)

## Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/LucaPesacane/legal-rag.git
   cd legal-rag
   ```

2. Copy the dataset so that these folders exist:

   ```
   data/Contest_Data/Italy
   data/Contest_Data/Estonia
   data/Contest_Data/slovenia
   ```

3. Create a text file named `.env` in the main folder, with this line:

   ```
   GROQ_API_KEY=your_key
   ```

4. Create the Python environment.

   Windows (PowerShell):

   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\activate
   ```

   Linux or macOS:

   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   ```

5. Install the libraries and build the search indexes (needed once, about 40 minutes on a laptop CPU):

   ```bash
   pip install -r requirements.txt
   python scripts/build_indexes.py
   ```

## Run

```bash
streamlit run app.py
```

Open http://localhost:8501. The first start and the first question are slow, because the models are downloaded and loaded.

Task A is the default. To use Task B, tick "Enable multi-agent supervisor" in the Configuration page.

## Run with Docker

Complete the setup first: the image includes the dataset and the indexes.

```bash
docker build -t legal-rag .
docker run -p 8501:8501 --env-file .env legal-rag
```

Open http://localhost:8501.
