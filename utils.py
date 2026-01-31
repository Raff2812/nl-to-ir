from pathlib import Path
import subprocess
import re
import json
from sentence_transformers import SentenceTransformer
import chromadb
from enum import Enum
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm


# definizione path cartelle di progetto
BASE_DIR = Path(__file__).resolve().parent

DOCS_DIR = BASE_DIR / "docs"

INPUT_DIR = BASE_DIR / "input"
TEST_DATASET = INPUT_DIR / "test_set.csv"
TEST_RUNNERS = INPUT_DIR / "test_runners"

CLANG_DIR = BASE_DIR / "results_clang"
CLANG_IR  = CLANG_DIR / "ir"
CLANG_EXE = CLANG_DIR / "binaries"
CLANG_STATS = CLANG_DIR / "stats.json"

LLM_DIR = BASE_DIR / "results_llm"
LLM_LOGS = LLM_DIR / "logs"

SINGLE_AGENT = LLM_DIR / "single_agent"
MULTI_AGENT  = LLM_DIR / "multi_agent"

SA_IR, SA_EXE = SINGLE_AGENT / "ir", SINGLE_AGENT / "binaries"
MA_IR, MA_EXE = MULTI_AGENT / "ir", MULTI_AGENT / "binaries"

DB_DIR = BASE_DIR / "vector_db"


# creazione cartelle in base ai path
def create_project_structure():
    for value in globals().values():
        if isinstance(value, Path) and not value.suffix: 
                value.mkdir(parents=True, exist_ok=True)

# enum per i tipi di workflow degli agenti
class AgentWorkflowMode(Enum):
    MULTI = "multi_agent"
    SINGLE = "single_agent"

# funzioni per la gestione dei path e nomi sicuri
def get_unique_path(path: Path) -> Path:
    """Restituisce un percorso univoco aggiungendo un suffisso incrementale se necessario."""
    counter = 1
    original_path = path
    while path.exists():
        # Esempio: test.cpp -> test_1.cpp -> test_2.cpp
        path = original_path.with_name(f"{original_path.stem}_{counter}{original_path.suffix}")
        counter += 1
    return path

def get_safe_id(task_id: str) -> str:
    """Trasforma 'HumanEval/10' in 'HumanEval_10' per i nomi dei file."""
    return task_id.replace("/", "_")


####################################################################
# Funzioni di utilità per la fase OFFLINE
####################################################################


# costanti di compilazione Clang++
CLANG_TARGET = "--target=x86_64-w64-windows-gnu"
CLANG_CMD_BASE = ['clang++', CLANG_TARGET]

# estrazione firme funzioni
def extract_all_cpp_signatures(cpp_code: str) -> list[tuple[str, str]]:
    # rimozione commenti
    temp_code = re.sub(r'/\*.*?\*/', '', cpp_code, flags=re.DOTALL)
    temp_code = re.sub(r'//.*', '', temp_code)

    # keyword
    forbidden = {'if', 'for', 'while', 'switch', 'catch', 'else'}

    # tipo di ritorno + nome + argomenti
    pattern = r'(([^;\n{}]+?)\s+(\w+)\s*\([^)]*?\))(?=\s*\{)'
    matches = re.findall(pattern, temp_code, flags=re.DOTALL)

    valid_signatures = []

    for full_sig, return_type_part, func_name in matches:
        # controllo tipo di ritorno e nome funzione
        if return_type_part in forbidden or func_name in forbidden:
            continue

        # normalizzazione spaziatura
        cleaned_sig = " ".join(full_sig.split()).strip()
        # Check veloce sulla prima parola per scartare blocchi di controllo (es. if)
        # first_word = cleaned_sig.split()[0] if cleaned_sig else ""

        # no dichiarazioni
        if ';' in cleaned_sig:
            continue
        
        valid_signatures.append((func_name, cleaned_sig))

    return valid_signatures


# esegue comandi di compilazione
def _run_compilation(clang_cmd: list[str] | str, input_data=None) -> dict[str, object]:
    """"Esegue il comando di compilazione e cattura l'output in modo standard."""
    try:
        res = subprocess.run(clang_cmd, input=input_data, capture_output=True, text=True, check=True, encoding='utf-8')
        return {"success": True, "stdout": res.stdout, "stderr": res.stderr}
    except subprocess.CalledProcessError as e:
        return {"success": False, "error_msg": e.stderr}
    
def _run_test_exe(exe_path, timeout=5):
    """Esegue un binario con timeout e standardizza la risposta."""
    try:
        res = subprocess.run([str(exe_path)], capture_output=True, text=True, timeout=timeout)
        return {
            "success": res.returncode == 0,
            "stdout": res.stdout,
            "error_msg": res.stderr if res.returncode != 0 else None,
            "return_code": res.returncode
        }
    except subprocess.TimeoutExpired:
        return {"success": False, "error_msg": f"TIMEOUT dopo {timeout}s"}
    except Exception as e:
        return {"success": False, "error_msg": str(e)}
    
def _clean_llvm_ir(raw_ir_lines : list[str]) -> list[str]:
    """Pulisce il codice LLVM IR rimuovendo metadati e boilerplate non necessari."""
    clean_ir_lines = []
    for line in raw_ir_lines:
        line = line.strip()
        
        # esclusione intestazioni globali, attributi e commenti IR
        if not line or line.startswith((';', '!', 'target ', 'source_filename', 'attributes #')):
            continue
        if "metadata !" in line or "@llvm.experimental.noalias" in line:
            continue

        # Strip di riferimenti ad attributi e debug info (es. , !dbg)
        line = re.sub(r' #\d+', '', line)
        line = re.sub(r', !.*', '', line)
        clean_ir_lines.append(line)
    
    return clean_ir_lines

def plot_line_code_reduction(line_code_stats: dict | None = None, savefig: bool = True, filename: str = "ir_clean_lines_code.pdf") -> None:
    """Genera un grafico a barre per visualizzare la riduzione delle linee di codice LLVM IR."""

    if line_code_stats is None:
        line_code_stats = json.load(open(CLANG_STATS, "r", encoding="utf-8"))

    # calcolo dati totali prima e dopo la pulizia
    total_before = sum(item['before'] for item in line_code_stats.values())
    total_after = sum(item['after'] for item in line_code_stats.values())
    reduction_pct = ((total_before - total_after) / total_before) * 100

    labels = ['Original IR', 'Cleaned IR']
    values = [total_before, total_after]

    # stile
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 12,
        "axes.labelweight": "bold",
    })
    fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
    colors = ['#4C72B0', '#55A868']
    bars = ax.bar(labels, values, color=colors, width=0.5, linewidth=1.2)

    # etichettatura barre
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{int(height)}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold')


    ax.set_ylim(0, 240000)
    ax.set_yticks([0, 50000, 100000, 150000, 200000])

    ax.set_ylabel('Total Number of Lines', fontsize=12)
    ax.set_title('LLVM IR Transformation: Code Volume Reduction', fontsize=14, pad=20)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.yaxis.grid(True, linestyle='--', alpha=0.6)
    plt.figtext(0.5, 0.02, rf"Reduction: $\Delta = {reduction_pct:.1f}\%$",
                ha="center", fontsize=11, bbox={"facecolor":"white", "alpha":0.5, "pad":5})
    plt.tight_layout()

    if savefig:
        plt.savefig(CLANG_DIR / filename)

def extract_function_from_llvm(task_id: str, llvm_code: str) -> str | None:
    """
    Estrae il blocco define di una specifica funzione dal codice LLVM IR.
    
    Individua l'header della funzione tramite il nome associato al task_id 
    e isola l'intero corpo bilanciando le parentesi graffe.
    """
    
    try:
        # caricamento mappa nomi funzioni per identificare il target
        with open(f"{INPUT_DIR}/function_names.json", "r", encoding="utf-8") as f:
            function_names = json.load(f)
    except FileNotFoundError:
        print(f"[!] function_names.json non trovato.")
        return None

    target_name = function_names.get(task_id, None)

    if not target_name:
        print(f"[!] Nessun target_name per {task_id}")
        return None

    # ricerca dell'header di definizione della funzione
    # il pattern cattura la riga define fino all'apertura del corpo
    for match in re.finditer(r"^define\s+(?:.*?)\{", llvm_code, re.MULTILINE):
        header_start = match.start()
        header_end = match.end()
        header_text = llvm_code[header_start:header_end]

        # controllo presenza del nome target nell'header individuato
        if target_name in header_text:
            
            # logica di bilanciamento parentesi per estrarre il corpo completo
            depth = 0
            for i in range(header_start, len(llvm_code)):
                if llvm_code[i] == '{':
                    depth += 1
                elif llvm_code[i] == '}':
                    depth -= 1
                    # estrazione terminata quando il bilanciamento torna a zero
                    if depth == 0:
                        extracted = llvm_code[header_start:i+1]
                        return extracted

    print(f"[!] Funzione contenente '{target_name}' non trovata nel codice LLVM.")
    return None

def convert_cpp_to_llvm_ir(funcs: dict[str, str], ir_dir = CLANG_IR) -> tuple[dict[str, str], dict[str, dict[str, int]]]:
    llvm_results = {}
    output_folder = Path(ir_dir)
    if not output_folder.exists():
        output_folder.mkdir(parents=True, exist_ok=True)

    # verifica file preesistenti
    if CLANG_STATS.exists():
        with open(CLANG_STATS, "r", encoding="utf-8") as f:
            line_code_cache = json.load(f)
        print(f"[*] Statistiche delle linee di codice caricate correttamente da {CLANG_STATS}")

        missing_ir_code = False

        for task_id, function in funcs.items():
            safe_task_id = get_safe_id(task_id)
            ir_file_path = output_folder / f"{safe_task_id}.ll"

            # verifica esistenza
            if ir_file_path.exists():
                llvm_results[task_id] = ir_file_path.read_text(encoding='utf-8')
            else:
                missing_ir_code = True
                print(f"[!] File IR mancante per il task {task_id}, rigenerazione in corso...")

        if not missing_ir_code:
            print(f"[*] Codice LLVM IR preesistente caricato per {len(llvm_results)}/{len(funcs)} task.")
            return llvm_results, line_code_cache
    
    line_code_cache = {}

    # clang flags per generazione llvm ir
    custom_clang_flags = ["-S", "-emit-llvm", "-x", "c++",
        "-O0", "-Xclang", "-disable-O0-optnone",
        "-fno-discard-value-names",
        "-fno-ident",
        "-fno-asynchronous-unwind-tables",
        "-fno-exceptions",
        "-fno-rtti",
        "-g0", "-o", "-", "-"]
    
    clang_cmd = CLANG_CMD_BASE + custom_clang_flags

    for task_id, function in funcs.items():
        safe_task_id = get_safe_id(task_id)
        ir_file_path = output_folder / f"{safe_task_id}.ll"

        # verifica esistenza
        if ir_file_path.exists():
            llvm_results[task_id] = ir_file_path.read_text(encoding='utf-8')
            print(f"[*] Task {task_id}: IR già esistente, caricamento da file.")
            continue

        # generazione LLVM IR
        res = _run_compilation(clang_cmd = clang_cmd, input_data=function)

        # caso successo
        if res["success"]:
            # codice llvm ir, conteggio righe
            raw_ir = str(res["stdout"])
            lines_raw = raw_ir.splitlines()
            before_len = len(lines_raw)

            # pulizia codice ir
            clean_ir_lines = _clean_llvm_ir(lines_raw)
            after_len = len(clean_ir_lines)
            final_ir = "\n".join(clean_ir_lines).strip()

            # salvataggio risultati
            ir_file_path.write_text(final_ir, encoding="utf-8")
            llvm_results[task_id] = final_ir
            line_code_cache[task_id] = {"before": before_len, "after": after_len}

            print(f"[+] Task {task_id}: IR generato e salvato con successo.")
        else:
            error_log = f"ERRORE COMPILAZIONE:\n{str(res['error_msg'])}"
            llvm_results[task_id] = error_log
            line_code_cache[task_id] = {"before": 0, "after": 0}

    # aggiornamento finale del counter delle linee di codice prima e dopo la pulizia
    with open(CLANG_STATS, "w", encoding="utf-8") as f:
        json.dump(line_code_cache, f, indent=4, ensure_ascii=False)
    print(f"[*] File relativo alle lunghezze del codice LLVM IR aggiornato in {CLANG_STATS}")

    return llvm_results, line_code_cache

def link_and_verify_llvm_results(llvm_results: dict, function_names: dict, tests: dict,
                        ir_dir=CLANG_IR, test_dir=TEST_RUNNERS, exes_dir = CLANG_EXE) -> None:
    """
    Valida la correttezza funzionale dei moduli LLVM IR tramite compilazione e test unitari.
    
    Il processo linka il file .ll generato con un test runner C++, produce un eseguibile 
    e verifica il comportamento a runtime catturando successi, errori di link o crash.
    """
    output_ir_folder = Path(ir_dir)
    testing_folder = Path(test_dir)
    exes_folder = Path(exes_dir)

    # struttura comando lanciato
    # clang++ --target=x86_64-w64-windows-gnu test_runner.cpp generated_ir.ll -o output.exe

    # creazione cartelle
    for folder in [output_ir_folder, testing_folder, exes_folder]:
        folder.mkdir(parents=True, exist_ok=True)

    for task_id, ir_result in llvm_results.items():
        safe_task_id = get_safe_id(task_id)
        ir_file = output_ir_folder / f"{safe_task_id}.ll"
        test_file = testing_folder / f"test_{safe_task_id}_runner.cpp"
        exe_path = exes_folder / f"{safe_task_id}.exe"

        # verifica preesistenza
        if not ir_file.exists():
            ir_file.write_text(ir_result, encoding="utf-8")
        if not test_file.exists():
            test_file.write_text(tests[task_id], encoding="utf-8")

        func_name = function_names.get(task_id, f"func_{safe_task_id}")
        print(f"--- Testing su {func_name} (ID: {task_id}) ---")

        # definizone del comando di compilazione e linking completo
        # operazione effettuata se e solo se l'eseguibile non esiste già
        if not exe_path.exists():
            # compilazione e linking
            compile_cmd = CLANG_CMD_BASE + [str(test_file), str(ir_file), "-o", str(exe_path)]

            res = _run_compilation(clang_cmd=compile_cmd)
            if res['success']:
                print(f"OK: Compilazione completata.")
            else:
                print(f"COMPILE ERROR:\n{res['error_msg']}")
                continue

        # esecuzione dell'eseguibile con timeout 
        # effettuata sempre, anche se l'exe esiste già
        res = _run_test_exe(exe_path=exe_path, timeout=5)
        if res['success']:
            print(f"SUCCESS: Output:\n{res['stdout']}")
        else:
            print(f"RUNTIME ERROR (Code {res.get('return_code', 'N/A')}):\n{res['error_msg']}")


# estrae solo i commenti nel prompt ignorando sintassi c++
def extract_comments(prompt: str) -> str:
    content = []

    # estraiamo il contenuto dei blocchi /* ... */
    segments = prompt.split("/*")
    for seg in segments[1:]:
        if "*/" in seg:
            # isoliamo il testo prima della chiusura del commento
            content.append(seg.split("*/")[0].strip())

    # estraiamo i commenti a riga singola //
    for line in prompt.splitlines():
        if "//" in line:
            # dividiamo la riga al primo match dei doppi slash
            parts = line.split("//")
            if len(parts) > 1:
                comment = parts[1].strip()
                # aggiungiamo solo se il commento non è una riga vuota
                if comment:
                    content.append(comment)

    return "\n".join(content).strip()

# funzione che pulisce il prompt per inserirla nella kb
def clean_prompt_for_kb(prompt: str, function_name: str | None = None) -> str:
    prompt = extract_comments(prompt)
    ok_lines = []

    if function_name is None:
        function_name = ""

    func_call = str(function_name) + "("
    skip_next = False
    for line in prompt.splitlines():
        low = line.lower().strip()

        # eliminazione esempi
        examples = ['example', 'for example', 'examples', 'input:', 'output:']
        if any(k in low for k in examples):
            continue

        if skip_next:
            skip_next = False
            continue

        # eliminazione chiamate alla funzione come esempio
        if '>>>' in low  or '==' in low or '->' in low or '=>' in low:
            skip_next = True
            continue

        if function_name:
            if func_call in low:
                skip_next = True
                continue

        ok_lines.append(line)

    return '\n'.join(ok_lines)

def populate_knowledge_base(dataset: pd.DataFrame, model: SentenceTransformer, 
                            collection: chromadb.Collection) -> None:
    
    for index, row in tqdm(dataset.iterrows()):
        prompt_id = get_safe_id(row['task_id'])
        existing = collection.get(ids=[prompt_id])
        if existing['ids']:
            print(f"[*] Task {prompt_id} già presente. Salto...")
            continue

        text = str(row['prompt'])
        match = re.split(r'>>>|For Example|Example|Examples', text, flags=re.IGNORECASE)
        prompt_text = match[0].strip()

        # costruzione embedding
        embedding = model.encode(prompt_text).tolist()
        collection.add(
            embeddings=[embedding],
            documents=[prompt_text],
            ids=[prompt_id]
        )
        print(f"Prompt '{prompt_id}' aggiunto con successo.")



def extract_similar_llvm_code(model: SentenceTransformer, 
                              query: str,
                              threshold: float = 0.35,
                              top_k: int = 1):
    
    """Estrae codice LLVM simile semanticamente alla query data,
    basato su embedding e ricerca vettoriale."""

    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_or_create_collection(name="prompts_collection",
                                             metadata={"hnsw:space": "cosine"})
    
    # conversione in embedding
    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    valid_results = []

    if results:
        # Iteriamo su tutti i risultati trovati (l'indice [0] è perché abbiamo inviato una sola query_embedding)
        for i in range(len(results['ids'][0])):
            distance = results['distances'][0][i]

            # Filtriamo in base alla soglia
            if distance < threshold:
                
                # prendi l'id 
                id = get_safe_id(results['ids'][0][i])

                # cerca il file corrispondente
                ir_file_path = CLANG_IR / f"{id}.ll"

                if ir_file_path.exists():
                    llvm_code = ir_file_path.read_text(encoding='utf-8')

                    llvm_code_extacted = extract_function_from_llvm(task_id=id, llvm_code=llvm_code)

                    if llvm_code_extacted:
                        valid_results.append({
                            "task_id": results['ids'][0][i],
                            "distance": distance,
                            "llvm_code": llvm_code_extacted
                        })


    return valid_results


def get_mangled_name(cpp_signature : str):
    """
    Ottiene il nome mangled di una funzione tramite compilazione llvm ir al volo
    """
    # configurazione del comando clang per l'emissione di ir
    custom_clang_flags = ["-xc++", "-S", "-emit-llvm","-", "-o", "-"] 
    cmd = CLANG_CMD_BASE + custom_clang_flags

    # compilazione della signature per ottenere l'ir
    result = _run_compilation(cmd, input_data=cpp_signature)

    if not result["success"]:
        print(f"[!] errore mangling: {result.get('error_msg')}")
        return None

    # ricerca del pattern del nome mangled nell'output ir generato
    # il pattern isola l'identificatore che inizia con @ e segue lo standard itanium (_Z)
    match = re.search(r"define .* @(_Z[\w\d_]+)\(", str(result['stdout']))

    return match.group(1) if match else None


#######################################################
# Funzioni di utilità per la fase ONLINE
#######################################################


def compile_llm_llvm_code(task_id: str, llvm_ir_code: str, mode: AgentWorkflowMode) -> dict[str, object]:
    task_id = get_safe_id(task_id)

    # salvataggio file con llvm ir generato
    if mode == AgentWorkflowMode.SINGLE:
        ir_path = Path(SA_IR) / f"{task_id}.ll"
        exe_path = Path(SA_EXE) / f"{task_id}.exe"
    else:
        ir_path = Path(MA_IR) / f"{task_id}.ll"
        exe_path = Path(MA_EXE) / f"{task_id}.exe"

    ir_path = get_unique_path(ir_path)
    ir_path.parent.mkdir(exist_ok=True, parents=True)
    ir_path.write_text(llvm_ir_code, encoding="utf-8")

    # test runner relativo al task
    test_path = TEST_RUNNERS / f"test_{task_id}_runner.cpp"
    exe_path.parent.mkdir(exist_ok=True, parents=True)

    # comando di compilazione e linking
    compile_cmd = CLANG_CMD_BASE + [str(test_path), str(ir_path), "-o", str(exe_path)]

    return _run_compilation(clang_cmd=compile_cmd)


def test_runner_llm_llvm_code(task_id: str, mode: AgentWorkflowMode) -> dict[str, object]:
    if mode == AgentWorkflowMode.SINGLE:
        exe_path = Path(SA_EXE) / f"{task_id}.exe"
    else:
        exe_path = Path(MA_EXE) / f"{task_id}.exe"

    return _run_test_exe(exe_path=exe_path, timeout=5)




#####################################################################
# Funzioni di utilità per confronto risultati dei vari llm workflow
#####################################################################

def categorize_syntax_error(msg):
    """
    Categorizza i messaggi di errore di sintassi in base a pattern noti.
    """
    
    if pd.isna(msg): return "None"
    
    if 'expected' in msg:
        return "Structural: Expected Token"
    elif "undefined reference" in msg:
        return "Linking: Missing Definition"
    elif "type mismatch" in msg:
        return "Semantic: Type Mismatch"
    elif "ptr type" in msg:
        return "Compatibility: Pointers Usage"
    else:
        return "Other Syntax Errors"
    
def plot_syntax_errors_frequency(df: pd.DataFrame, mode: str, ax = None):
    """
    Genera un grafico a barre per visualizzare la frequenza delle categorie di errori sintattici.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    
    data = (df['syntax_error_taxonomy']
            .value_counts()
            .drop('None', errors='ignore'))
    
    data.plot(
        kind='bar', 
        ax=ax,           
        color='skyblue',
        title=f'Errori Sintattici: {mode}', 
    )
    
    if not data.empty:
        ax.bar_label(ax.containers[0]) # type: ignore
    
    ax.set_xlabel("Categorie")
    ax.set_ylabel("Frequenza")

def compute_compilation_rate(df: pd.DataFrame) -> str:
    if df.empty:
        return "0.0%"

    # calcola la percentuale di task univoci che hanno almeno un tentativo con syntax_ok=True
    success_rate = df.groupby('task_id')['syntax_ok'].any().mean()
    
    return f"{success_rate * 100:.1f}%"

def compute_test_pass_rate(df: pd.DataFrame) -> str:
    if df.empty:
        return "0.0%"

    # calcola la percentuale di task univoci che hanno almeno un tentativo con logic_ok=True
    success_rate = df.groupby('task_id')['logic_ok'].any().mean()
    
    return f"{success_rate * 100:.1f}%"

def merge_llm_results_with_test_set(llm_results: pd.DataFrame, mode: AgentWorkflowMode) -> pd.DataFrame:
    """
    Unisce i risultati LLM con il test set originale, mantenendo solo le colonne rilevanti.
    """
    test_set = pd.read_csv(TEST_DATASET)

    cols_to_drop = set(test_set.columns) - set(llm_results.columns)
    cols_to_drop.remove('complex-data-type') 

    merged_df = llm_results.merge(test_set, on='task_id', how='left')
    
    # aggiunta colonne per analisi rag
    if mode == AgentWorkflowMode.MULTI:
        cols_to_drop = list(cols_to_drop - set(['found_similar_code', 'similar_task_id']))

    merged_df = merged_df.drop(columns=cols_to_drop)

    return merged_df

def plot_comparative_complex_data(df_single, df_multi):
    """
    Genera un grafico a 4 subplot che confronta i risultati logic_ok basandosi sulla colonna complex-data-type.
    """
    
    # --- LOGICA DI PULIZIA INTERNA ---
    # Per il Multi-Agent, isoliamo l'ultimo tentativo di ogni task_id
    # per assicurarci che ogni task pesi esattamente come 1 (indipendentemente dai tentativi)
    df_m_clean = (df_multi.sort_values(by=['task_id', 'attempt_number'], ascending=True)
                  .drop_duplicates(subset=['task_id'], keep='last'))
    
    # Per il Single-Agent facciamo lo stesso per sicurezza (anche se solitamente è già 1:1)
    df_s_clean = df_single.drop_duplicates(subset=['task_id'])

    # --- CALCOLO CONTEGGI UNIVOCI ---
    def get_counts(df):
        # Raggruppiamo per tipo e risultato, contando i task_id univoci
        return df.groupby(['complex-data-type', 'logic_ok'])['task_id'].nunique()

    counts_s = get_counts(df_s_clean)
    counts_m = get_counts(df_m_clean)
    
    # Scala Y globale basata sui task univoci
    global_max = max(counts_s.max() if not counts_s.empty else 0, 
                     counts_m.max() if not counts_m.empty else 0)
    y_limit = global_max * 1.2

    # --- RENDERING GRAFICO ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    colors = {False: '#E57373', True: '#81C784'}
    datasets = [(df_s_clean, "SINGLE-AGENT", axes[0]), (df_m_clean, "MULTI-AGENT", axes[1])]
    complex_types = [False, True]

    for df, agent_name, row_axes in datasets:
        current_counts = get_counts(df)
        
        for i, c_type in enumerate(complex_types):
            ax = row_axes[i]
            # Estraiamo i dati (True/False) per il tipo di dato corrente
            data = current_counts.get(c_type, pd.Series(dtype=int))
            
            if not data.empty:
                bars = ax.bar(data.index.astype(str), data.values, 
                              color=[colors[idx] for idx in data.index], 
                              edgecolor='black', alpha=0.8, width=0.6)
                
                total_tasks_in_category = data.sum()
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + (y_limit*0.02),
                            f'{int(height)} task\n({(height/total_tasks_in_category*100):.1f}%)',
                            ha='center', va='bottom', fontweight='bold')

            ax.set_ylim(0, y_limit)
            ax.set_title(f"{agent_name} | Complex Data: {c_type}", fontsize=12, fontweight='bold', pad=15)
            ax.spines[['top', 'right']].set_visible(False)
            if i == 0: ax.set_ylabel("Numero di Task Univoci")

    plt.tight_layout()
    plt.show()


def plot_attempts_performance(multi_agent_result, max_attempts=3):
    """
    Crea un confronto side-by-side tra Syntax e Logic success rate per tentativo.
    """
    total_unique_tasks = multi_agent_result['task_id'].nunique()
    
    
    # Per Syntax: prendiamo l'ultimo tentativo riuscito per ogni task
    df_syntax = (multi_agent_result[multi_agent_result['syntax_ok']]
                 .sort_values(by=['task_id', 'attempt_number'], ascending=[True, False])
                 .drop_duplicates(subset=['task_id'], keep='first'))

    # Per Logic: prendiamo l'ultimo tentativo in assoluto e verifichiamo se la logica è ok
    last_attempt_df = (multi_agent_result
                       .sort_values(by=['task_id', 'attempt_number'], ascending=[True, False])
                       .drop_duplicates(subset=['task_id'], keep='first'))
    df_logic = last_attempt_df[last_attempt_df['logic_ok']]

    # --- 2. Setup della visualizzazione ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    plots_config = [
        (df_syntax, ax1, 'Syntax OK', 'syntax_ok'),
        (df_logic, ax2, 'Logic OK', 'logic_ok')
    ]

    for df_sub, ax, title, col_name in plots_config:
        # Conteggio successi per ogni slot di tentativo (1, 2, 3...)
        success_counts = df_sub['attempt_number'].value_counts().sort_index()
        counts_pos = [success_counts.get(i, 0) for i in range(1, max_attempts + 1)]
        
        # I falliti sono i task totali meno quelli che hanno almeno un successo nel df filtrato
        failed_count = total_unique_tasks - df_sub['task_id'].nunique()

        # Labels e Valori (Successi positivi, Fallimenti negativi per l'effetto visivo)
        labels = [f'Attempt {i}' for i in range(1, max_attempts + 1)] + [f'Failed ({title})']
        values = counts_pos + [-failed_count]
        colors = ['#81C784'] * max_attempts + ['#E57373'] # Verde per successi, Rosso per fail

        # Plotting barre orizzontali
        bars = ax.barh(labels, values, color=colors, edgecolor='black', alpha=0.8)
        ax.axvline(0, color='black', linewidth=1) # Linea di demarcazione centrale

        # Aggiunta dei numeri sulle barre
        for bar in bars:
            width = bar.get_width()
            label_x = width + (0.5 if width >= 0 else -0.5)
            ax.text(label_x, bar.get_y() + bar.get_height()/2, 
                    f'{abs(int(width))}', 
                    va='center', ha='left' if width >= 0 else 'right',
                    fontweight='bold', fontsize=11)

        # Styling finale del subplot
        ax.set_title(f'Multi-Agent: {title} Analysis', fontsize=14, pad=20)
        ax.set_xlabel('Number of Tasks')
        ax.grid(axis='x', linestyle='--', alpha=0.3)
        
        # Bilanciamento asse X per centrare lo 0
        limit = max(max(counts_pos), failed_count) * 1.3
        ax.set_xlim(-limit, limit)

    plt.tight_layout()
    plt.show()


def compute_improvements(multi_agent_results: pd.DataFrame) -> dict:
    """
    Calcola quanti task sono passati da False a True tra i tentativi.
    Un task è 'improved' se il tentativo attuale è True e uno dei due precedenti era False.
    """
    df = multi_agent_results.sort_values(by=['task_id', 'attempt_number'])
    details = {}

    for feat in ['syntax_ok', 'logic_ok']:
        prev_1 = df.groupby('task_id')[feat].shift(1)
        prev_2 = df.groupby('task_id')[feat].shift(2)
        
        # Maschera: Ora True, ma almeno uno dei precedenti era False
        improved_mask = (df[feat] == True) & ((prev_1 == False) | (prev_2 == False))
        
        # Estraiamo i task_id univoci
        improved_ids = df[improved_mask]['task_id'].unique().tolist()
        
        details[feat] = {
            'count': len(improved_ids),
            'ids': improved_ids
        }

    return details


def compute_worsening(multi_agent_results: pd.DataFrame) -> dict:
    """
    Calcola quanti task sono passati da True a False (regressioni).
    Un task è 'worsened' se il tentativo attuale è False e uno dei due precedenti era True.
    """
    df = multi_agent_results.sort_values(by=['task_id', 'attempt_number'])
    details = {}

    for feat in ['syntax_ok', 'logic_ok']:
        prev_1 = df.groupby('task_id')[feat].shift(1)
        prev_2 = df.groupby('task_id')[feat].shift(2)
        
        # Maschera: Ora False, ma almeno uno dei precedenti era True
        worsened_mask = (df[feat] == False) & ((prev_1 == True) | (prev_2 == True))
        
        # Estraiamo i task_id univoci
        worsened_ids = df[worsened_mask]['task_id'].unique().tolist()
        
        details[feat] = {
            'count': len(worsened_ids),
            'ids': worsened_ids
        }

    return details