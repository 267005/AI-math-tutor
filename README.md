# Matematický AI Tutor pro předmět Matematika I (FSI VUT)

**Veřejná webová aplikace (spuštění ihned v prohlížeči):** [https://fsi-math-tutor.streamlit.app/](https://fsi-math-tutor.streamlit.app/)

Specializovaný výukový chatbot pro předmět **Matematika I (1M)** na Fakultě strojního inženýrství VUT v Brně. Kombinuje jazykový model (OpenAI API), vyhledávání ve skriptech a sbírkách FSI VUT (**ChromaDB / RAG**) a deterministickou symbolickou verifikaci výpočtů v knihovně **SymPy**.

## Hlavní funkce
* **Režim Učitel:** Výklad matematických pojmů a metod krok za krokem s citacemi definic a vět ze studijních podkladů FSI a vykreslením grafů funkcí.
* **Režim Zkoušející:** Generování originálních typových příkladů, vyhodnocení studentových odpovědí i kontrola ručně psaného postupu z fotografie (OCR) bez okamžitého prozrazení výsledku.
* **Zkouškový test nanečisto:** 5příkladový test pokrývající hlavní okruhy Matematiky I (limita, derivace, integrál, průběh funkce, matice) s automatickým bodováním a rozborem postupu.

## Požadavky (pro lokální spuštění)
* Nainstalovaný **Python 3.10** nebo novější
* Platný **OpenAI API klíč**

## Postup instalace a spuštění (lokálně)

1. **Stažení projektu:**
   Naklonujte tento repozitář nebo rozbalte stažený archiv a otevřete terminál (příkazový řádek) v kořenové složce projektu:
   ```bash
   git clone https://github.com/267005/fsi-math-tutor.git
   cd fsi-math-tutor
   2. **Vytvoření a aktivace virtuálního prostředí (doporučeno):**
   * **Windows:**
     ```bash
     python -m venv venv
     venv\Scripts\activate
     ```
   * **Linux / macOS:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Instalace potřebných knihoven:**
   ```bash
   pip install -r requirements.txt
