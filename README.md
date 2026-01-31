# NL to LLVM IR Transpiler

Questo repository contiene l'implementazione di un'architettura **Multi-Agent** progettata per la generazione, la validazione e la correzione automatica di codice **LLVM IR** a partire da specifiche in linguaggio naturale.

Il sistema sfrutta tecniche di **RAG (Retrieval-Augmented Generation)** e un workflow iterativo deterministico per garantire la correttezza sintattica e semantica del codice generato.

---

## ⚙️ Setup e Prerequisiti

### 1. Configurazione dell'Ambiente Python

Installare le dipendenze necessarie tramite `pip`. Si consiglia l'utilizzo di un virtual environment.

```bash
pip install -r requirements.txt
```

### 2. Configurazione della Toolchain (MinGW & Clang)
Il framework necessita di una toolchain specifica per la conversione in IR. È richiesto **MinGW** configurato con GCC e clang.

- **Download**: Scaricare la build GCC + LLVM da [WinLibs](https://winlibs.com/)

- Estrarre l'archivio (`.zip`) e aggiungere la directory bin (es. `C:\mingw64\bin`) alla variabile d'ambiente di sistema `$env:PATH`.

Verificare la corretta installazione:

```bash
gcc --version
clang --version
```

## 🔐 Configurazione Variabili d'Ambiente
Creare un file `.env` nella root del progetto per gestire le credenziali e i parametri di configurazione.

Esempio di configurazione per Google Vertex AI (configurazione attuale):

```Ini, TOML
API_KEY=your_api_key_here

# Google Vertex AI Specifics
GOOGLE_APPLICATION_CREDENTIALS="path/to/your/service_account.json"
PROJECT_ID="your-project-id"
LOCATION="us-central1"
```

## 🛠 Configurazione del Client LLM (Online Phase)
Il workflow (`online_phase.ipynb`) utilizza una classe base per l'interazione con il Large Language Model. Attualmente, l'implementazione è preconfigurata per utilizzare GoogleClient (Vertex AI).

Per cambiare provider, è necessario modificare l'inizializzazione nella classe `BaseLlvmWorkflow`.

### Istruzioni per il cambio di Client
Individuare la definizione di BaseLlvmWorkflow e modificare l'attributo self.client. Si prega di fare riferimento alla documentazione ufficiale di [datapizza-ai](https://docs.datapizza.ai/0.0.9/API%20Reference/Clients/clients/) per i dettagli sui client supportati e i relativi parametri.

Codice attuale (Vertex AI):

```Python
# Importazione variabili ambiente
load_dotenv()
credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
project_id = os.getenv("PROJECT_ID")
location = os.getenv("LOCATION")

class BaseLlvmWorkflow(ABC):
    def __init__(self):
        # CONFIGURAZIONE ATTUALE: GOOGLE VERTEX AI
        self.client = GoogleClient(
            model="gemini-2.5-pro",
            temperature=0.5,
            credentials_path=credentials_path,
            project_id=project_id, 
            location=location, 
            use_vertexai=True
        )
```

Per generalizzare il workflow sostituire l'istanza GoogleClient con il client desiderato (es. OpenAIClient, AnthropicClient) importato dalla libreria datapizza-ai, assicurandosi di aggiornare le variabili d'ambiente nel file `.env` di conseguenza.

## 📂 Struttura del Progetto
La struttura delle directory viene generata automaticamente tramite la funzione `create_project_structure` in `utils.py`. Di seguito l'organizzazione logica:

```Plaintext
project_root/
├── input/                         # dataset
│   ├── test_set.csv               # test set
│   ├── humaneval.json             # dataset con task_id puliti
│   └── test_runners/              # test runner in C++
│
├── results_clang/                 # risultati conversione clang
│   ├── ir/                        # codice LLVM IR
│   └── binaries/                  # eseguibili
│
├── results_llm/                   # ai workflow
│   ├── logs/                      # logging
│   ├── single_agent/              # output pipeline single-agent
│   └── multi_agent/               # output pipeline multi-agent
│
├── vector_db/                     # chromaDB persistence
│
├── offline_phase.ipynb            # costruzione knowledge base
├── online_phase.ipynb             # esecuzione workflow (single & multi agent)
├── result_analysis.ipynb          # metriche e valutazione performance
├── utils.py                       # funzioni helper
```
## 🚀 Utilizzo
Il workflow è suddiviso in due fasi distinte: offline (preparazione) e online (inferenza), seguite dall'analisi.

### 1. Fase Offline: Costruzione Knowledge Base
Eseguire questo notebook per inizializzare il database vettoriale (ChromaDB).

```Bash
jupyter notebook offline_phase.ipynb
```

### 2. Fase Online: Esecuzione Workflow
Questo notebook esegue la pipeline generativa. Assicurarsi di aver configurato correttamente il Client LLM come descritto nella sezione [🛠 Configurazione del Client LLM (Online Phase)](#-configurazione-del-client-llm-online-phase).

```Bash
jupyter notebook online_phase.ipynb
```

### 3. Analisi dei Risultati
Confronto delle performance delle pipeline *single-agent* e *multi-agent*.

```Bash
jupyter notebook result_analysis.ipynb
```