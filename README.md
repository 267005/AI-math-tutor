\# Matematický AI Tutor pro předmět Matematika I (FSI VUT)



Specializovaný výukový chatbot pro předmět \*\*Matematika I (1M)\*\* na Fakultě strojního inženýrství VUT v Brně. Kombinuje jazykový model (OpenAI API), vyhledávání ve skriptech a sbírkách FSI VUT (\*\*ChromaDB / RAG\*\*) a deterministickou symbolickou verifikaci výpočtů v knihovně \*\*SymPy\*\*.



\## Hlavní funkce

\- \*\*Režim Učitel:\*\* Výklad matematických pojmů a metod krok za krokem s citacemi definic a vět ze studijních podkladů FSI a vykreslením grafů funkcí.

\- \*\*Režim Zkoušející:\*\* Generování originálních typových příkladů, vyhodnocení studentových odpovědí i kontrola ručně psaného postupu z fotografie (OCR) bez okamžitého prozrazení výsledku.

\- \*\*Zkouškový test nanečisto:\*\* 5příkladový test pokrývající hlavní okruhy Matematiky I (limita, derivace, integrál, průběh funkce, matice) s automatickým bodováním a rozborem postupu.



\## Požadavky

\- Nainstalovaný \*\*Python 3.10\*\* nebo novější

\- Platný \*\*OpenAI API klíč\*\*



\## Postup instalace a spuštění (lokálně)



1\. \*\*Stažení projektu:\*\*

&#x20;  Naklonujte tento repozitář nebo rozbalte stažený archiv a otevřete terminál (příkazový řádek) v kořenové složce projektu:

&#x20;  ```bash

&#x20;  git clone \[https://github.com/TVOJE\_JMENO/fsi-math-tutor.git](https://github.com/TVOJE\_JMENO/fsi-math-tutor.git)

&#x20;  cd fsi-math-tutor

&#x20;  ```



2\. \*\*Vytvoření a aktivace virtuálního prostředí (doporučeno):\*\*

&#x20;  - \*\*Windows:\*\*

&#x20;    ```bash

&#x20;    python -m venv venv

&#x20;    venv\\Scripts\\activate

&#x20;    ```

&#x20;  - \*\*Linux / macOS:\*\*

&#x20;    ```bash

&#x20;    python3 -m venv venv

&#x20;    source venv/bin/activate

&#x20;    ```



3\. \*\*Instalace potřebných knihoven:\*\*

&#x20;  ```bash

&#x20;  pip install -r requirements.txt

&#x20;  ```



4\. \*\*Nastavení OpenAI API klíče:\*\*

&#x20;  Zkopírujte soubor `.env.example`, přejmenujte jej na `.env` a doplňte svůj klíč:

&#x20;  ```env

&#x20;  OPENAI\_API\_KEY=sk-vas-api-klic

&#x20;  ```

&#x20;  \*(Alternativně lze API klíč vložit až po spuštění aplikace přímo do textového pole v levém postranním panelu.)\*



5\. \*\*Spuštění webové aplikace:\*\*

&#x20;  ```bash

&#x20;  streamlit run app.py

&#x20;  ```

&#x20;  \*(Na Windows lze aplikaci spustit také poklikáním na soubor `spustit.bat`.)\*



&#x20;  Po spuštění se aplikace automaticky otevře v prohlížeči na adrese `http://localhost:8501`.



\## Poznámka k databázi podkladů

Předpřipravená vektorová databáze se studijními materiály FSI VUT je již součástí repozitáře ve složce `data/chroma\_db/`, takže aplikaci lze spustit ihned bez opětovného zpracování dokumentů. Pro případnou aktualizaci databáze z podkladů slouží skript `python build\_db.py`.

