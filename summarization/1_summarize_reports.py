"""Step 1 of the summarization pipeline: summarize every report (REFERTO) with a local LLM
(qwen2.5, run through ollama) to at most ~250 words, so it fits BERT's 512-token limit.
Output: data/dataset_riassunto_250_parole.xlsx, with a new REFERTO_RIASSUNTO column.
Run from anywhere with:  python summarization/1_summarize_reports.py"""
import os
import pandas as pd
import ollama
from tqdm import tqdm
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# The data/ folder sits next to this script's folder. Building the path from the script's own
# location means the script works no matter which folder you launch it from.
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
FILE_INPUT = os.path.join(DATA_DIR, "Database EcoTSA-Coronaropatia.xlsx")
FILE_OUTPUT = os.path.join(DATA_DIR, "dataset_riassunto_250_parole.xlsx")
COLONNA_TESTO = "REFERTO"
RIGA_INTESTAZIONE = 1

print("Caricamento dataset Excel...")
df = pd.read_excel(FILE_INPUT, header=RIGA_INTESTAZIONE)

# Creiamo la colonna se non esiste già
if "REFERTO_RIASSUNTO" not in df.columns:
    df["REFERTO_RIASSUNTO"] = ""

def summarize_report_ollama(text):
    if pd.isna(text) or not isinstance(text, str) or text.strip() == "":
        return ""
        
    prompt = f"""Sei un medico cardiologo esperto. Riassumi il seguente referto in MASSIMO 250 parole. 
MANTIENI INTATTE tutte le diagnosi, le conclusioni cliniche e i valori numerici chiave. Non aggiungere informazioni inventate. 
Fornisci esclusivamente il testo grezzo del riassunto richiesto. Non includere introduzioni discorsive, saluti o conclusioni. 
È fondamentale non superare il limite di parole.
    
Referto originale:
{text}
    
Riassunto:"""

    try:
        response = ollama.chat(model='qwen2.5', messages=[
            {'role': 'system', 'content': 'Sei un assistente medico preciso, sintetico e analitico. Rispondi solo in italiano.'},
            {'role': 'user', 'content': prompt}
        ])
        return response['message']['content'].strip()
    except Exception as e:
        return f"ERRORE: {e}"

print("Inizio generazione riassunti (con salvataggio automatico ogni 10 referti)...")

# Il ciclo iterrows ci permette di salvare passo passo
for index, row in tqdm(df.iterrows(), total=len(df), desc="Riassumendo i referti"):
    
    # Se il referto è già stato riassunto (in caso di riavvio post-caduta di linea), lo salta!
    if pd.notna(row.get("REFERTO_RIASSUNTO")) and str(row.get("REFERTO_RIASSUNTO")).strip() != "":
        continue

    testo_originale = row[COLONNA_TESTO]
    riassunto = summarize_report_ollama(testo_originale)
    
    df.at[index, "REFERTO_RIASSUNTO"] = riassunto
    
    # Salvataggio fisico del file ogni 10 righe elaborate
    if (index + 1) % 10 == 0:
        df.to_excel(FILE_OUTPUT, index=False)

print("Salvataggio finale del dataset...")
df.to_excel(FILE_OUTPUT, index=False)
print("Finito!")