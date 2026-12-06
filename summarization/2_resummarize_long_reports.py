"""Step 2 of the summarization pipeline: re-summarize, with a stricter 200-word prompt, the
reports in specific Excel rows (RIGHE_EXCEL_DA_RIFARE) whose summary was still too long,
and save the final dataset used for training: data/dataset_riassunto_definitivo.xlsx.
Run from anywhere with:  python summarization/2_resummarize_long_reports.py"""
import os
import pandas as pd
import ollama

# Same idea as in step 1: paths are built from this script's location, so it works from any folder.
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
# Note: this input file came from an intermediate step between step 1 and this script that is
# not part of the repository (see the README), so it is no longer present in data/.
FILE_INPUT = os.path.join(DATA_DIR, "dataset_riassunto_corretto.xlsx")
FILE_OUTPUT = os.path.join(DATA_DIR, "dataset_riassunto_definitivo.xlsx")
COLONNA_ORIGINALE = "REFERTO"
COLONNA_RIASSUNTO = "REFERTO_RIASSUNTO"

RIGHE_EXCEL_DA_RIFARE = [29, 137] 

print("Caricamento dataset...")
df = pd.read_excel(FILE_INPUT)

def summarize_targeted(text):
    if pd.isna(text) or str(text).strip() == "": return ""
    
    prompt = f"""Sei un medico cardiologo esperto. Riassumi il seguente referto in MASSIMO 200 PAROLE. 
MANTIENI INTATTE tutte le diagnosi, le conclusioni cliniche e i valori numerici chiave, ma elimina le descrizioni anatomiche ridondanti.
È fondamentale non superare il limite di parole. Fornisci esclusivamente il testo grezzo del riassunto. Non includere introduzioni discorsive.
    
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

print(f"Inizio rielaborazione di {len(RIGHE_EXCEL_DA_RIFARE)} referti...")

for riga_excel in RIGHE_EXCEL_DA_RIFARE:
    idx = riga_excel - 2 
    
    # Controllo di sicurezza per evitare di andare fuori dai limiti del file
    if 0 <= idx < len(df):
        print(f"Rielaborazione riga Excel {riga_excel}...")
        testo_originale = df.at[idx, COLONNA_ORIGINALE]
        nuovo_riassunto = summarize_targeted(testo_originale)
        df.at[idx, COLONNA_RIASSUNTO] = nuovo_riassunto
    else:
        print(f"Attenzione: la riga Excel {riga_excel} non esiste nel dataset.")

print(f"Salvataggio dataset in {FILE_OUTPUT}...")
df.to_excel(FILE_OUTPUT, index=False)
print("Finito! Le 2 celle sono state sovrascritte e il file è pronto.")