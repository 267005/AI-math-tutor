import json
import os
import re
import time
from pathlib import Path
from typing import Literal, Optional

import chromadb
import pymupdf
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

# Bezplatné modely Gemini — při vyčerpání denní kvóty jednoho přejde skript automaticky na další
GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
]


class AllModelsQuotaExhausted(Exception):
    pass


class MathBlock(BaseModel):
    typ_bloku: Literal[
        "definice",
        "veta",
        "dukaz",
        "poznamka",
        "teorie_prehled",
        "reseny_priklad",
        "nereseny_priklad",
    ]
    oznaceni: Optional[str] = Field(
        default=None, description="Např. 'Věta 3.2', 'Příklad 2a', 'Definice 3.1'"
    )
    tema: str = Field(
        description="Konkrétní matematické téma malými písmeny bez diakritiky, např. 'integraly_per_partes'"
    )
    metodicky_pokyn: Optional[str] = Field(
        default=None,
        description="Specifický pokyn ze zadání, např. 'Zderivujte bez úpravy'",
    )
    obsah_latex: str = Field(
        description="Zadání příkladu nebo znění definice/věty s korektním LaTeXem ($...$ nebo $$...$$)"
    )
    postup_latex: Optional[str] = Field(
        default=None, description="Stručné klíčové kroky řešení v LaTeXu, pokud jsou uvedeny"
    )
    vysledek_latex: Optional[str] = Field(
        default=None,
        description="Finální výsledek v LaTeXu (včetně výsledků uvedených až na konci dokumentu)",
    )


class ExtractedDocument(BaseModel):
    hlavni_tema: str
    bloky: list[MathBlock]


CATEGORY_DIRS = {
    "prednasky": "prednaska",
    "cviceni": "cviceni",
    "resene": "resene_priklady",
    "neresene": "neresene_priklady",
}

EXTRACTION_PROMPT = """
Jsi expert na matematickou sazbu (LaTeX) z Ústavu matematiky FSI VUT v Brně.
Převeď přiložený PDF dokument do strukturovaných matematických bloků.

Pravidla:
1. Všechny vzorce, matice, limity, derivace a integrály zapiš v čistém LaTeXu ($...$ nebo $$...$$).
2. U ručně psaných přednášek pečlivě rekonstruuj matice (\\begin{pmatrix}...\\end{pmatrix}), indexy a zlomky.
3. U dvousloupcových sbírek správně spáruj zadání s příslušným výsledkem, i když jsou vedle sebe nebo na konci pod 'Výsledek:'.
4. Zachovej specifické metodické pokyny (např. 'Zderivujte bez úpravy').
5. Postup piš stručně a přehledně; nikdy nevymýšlej postup ani výsledek, pokud v podkladech chybí (ponech null).
"""


def parse_filename_metadata(filename: str, category: str) -> dict:
    stem = Path(filename).stem
    parts = stem.split("_")
    predmet = parts[0] if re.match(r"^\d+[A-Z]+$", parts[0]) else "1M"
    return {
        "predmet": predmet,
        "kategorie": category,
        "zdrojovy_soubor": filename,
    }

def parse_extracted_json(raw_text: str) -> ExtractedDocument:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()

    try:
        data = json.loads(cleaned, strict=False)
    except json.JSONDecodeError:
        fixed_slashes = re.sub(r'(?<!\\)\\(?![\\"/bfnrtu])', r"\\\\", cleaned)
        data = json.loads(fixed_slashes, strict=False)

    return ExtractedDocument.model_validate(data)

def generate_with_quota_rotation(
    client: genai.Client,
    pdf_bytes: bytes,
    exhausted_models: set[str],
) -> tuple[ExtractedDocument, str]:
    available = [m for m in GEMINI_MODELS if m not in exhausted_models]
    if not available:
        raise AllModelsQuotaExhausted("Všem bezplatným modelům dnes došla kvóta.")

    for model_name in available:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(
                            data=pdf_bytes,
                            mime_type="application/pdf",
                        ),
                        EXTRACTION_PROMPT,
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=ExtractedDocument,
                        temperature=0.1,
                    ),
                )
                if not response.text:
                    raise RuntimeError(f"Model {model_name} vrátil prázdnou odpověď.")
                return parse_extracted_json(response.text), model_name

            except (ValidationError, json.JSONDecodeError):
                if attempt == 0:
                    print(f"    [Nevalidní JSON z {model_name}, zkouším znovu...]")
                    time.sleep(2)
                    continue
                print(f"    [Opakovaně nevalidní JSON z {model_name}, přepínám na další model]")
                break

            except Exception as e:
                err_str = str(e)
                if "404" in err_str or "NOT_FOUND" in err_str:
                    print(f"    [Model {model_name} není dostupný, přepínám na další]")
                    exhausted_models.add(model_name)
                    break

                is_quota = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str
                if is_quota:
                    is_daily = "PerDay" in err_str or "RPD" in err_str or "limit: 0" in err_str
                    if not is_daily and attempt == 0:
                        print(f"    [Minutový limit u {model_name}, čekám 35 s...]")
                        time.sleep(35)
                        continue
                    print(f"    [Denní limit vyčerpán pro {model_name}, přepínám na další model]")
                    exhausted_models.add(model_name)
                    break

                is_overloaded = any(code in err_str for code in ("500", "502", "503", "504", "UNAVAILABLE"))
                if is_overloaded:
                    if attempt == 0:
                        print(f"    [Server {model_name} dočasně přetížen (503), čekám 10 s...]")
                        time.sleep(10)
                        continue
                    print(f"    [Model {model_name} stále přetížen, zkouším další model]")
                    break

                raise

    raise RuntimeError("Všechny modely jsou momentálně přetížené nebo nedostupné, zkus to za chvíli znovu.")

def extract_pdf_gemini(
    client: genai.Client,
    pdf_path: Path,
    exhausted_models: set[str],
) -> ExtractedDocument:
    doc = pymupdf.open(pdf_path)
    num_pages = len(doc)
    max_pages_per_call = 12  # Celé menší PDF na 1 dotaz; delší rozdělí po 12 stranách

    all_blocks: list[MathBlock] = []
    main_topic = pdf_path.stem

    for start in range(0, num_pages, max_pages_per_call):
        end = min(start + max_pages_per_call, num_pages)
        if start == 0 and end == num_pages:
            pdf_bytes = pdf_path.read_bytes()
        else:
            sub_doc = pymupdf.open()
            sub_doc.insert_pdf(doc, from_page=start, to_page=end - 1)
            pdf_bytes = sub_doc.tobytes()
            sub_doc.close()

        parsed, used_model = generate_with_quota_rotation(client, pdf_bytes, exhausted_models)
        if start == 0 and parsed.hlavni_tema:
            main_topic = parsed.hlavni_tema
        all_blocks.extend(parsed.bloky)
        print(f"    [{used_model} | strany {start + 1}–{end}/{num_pages}] +{len(parsed.bloky)} bloků")

    doc.close()
    return ExtractedDocument(hlavni_tema=main_topic, bloky=all_blocks)


def run_extraction(pause_seconds: float = 5.0):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("Chybí proměnná GEMINI_API_KEY v souboru .env.")

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=90_000))
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    pending: list[tuple[str, Path]] = []
    total_pdfs = 0
    for folder_name, category in CATEGORY_DIRS.items():
        folder_path = RAW_DIR / folder_name
        if not folder_path.exists():
            continue
        for pdf_path in sorted(folder_path.glob("*.pdf")):
            total_pdfs += 1
            out_file = PROCESSED_DIR / f"{pdf_path.stem}.json"
            if not out_file.exists():
                pending.append((category, pdf_path))

    print(f"Celkem PDF: {total_pdfs} | Již hotovo: {total_pdfs - len(pending)} | Zbývá: {len(pending)}\n")

    exhausted_models: set[str] = set()
    processed_count = 0

    try:
        for idx, (category, pdf_path) in enumerate(pending, 1):
            print(f"[{idx}/{len(pending)}] Zpracovávám [{category}]: {pdf_path.name} ...")
            meta = parse_filename_metadata(pdf_path.name, category)
            extracted = extract_pdf_gemini(client, pdf_path, exhausted_models)

            out_file = PROCESSED_DIR / f"{pdf_path.stem}.json"
            output_data = {
                **meta,
                "hlavni_tema": extracted.hlavni_tema,
                "bloky": [b.model_dump() for b in extracted.bloky],
            }
            out_file.write_text(
                json.dumps(output_data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            processed_count += 1
            print(f"  -> Uloženo {len(extracted.bloky)} bloků")
            time.sleep(pause_seconds)

        print(f"\nExtrakce kompletní! Nově zpracováno souborů: {processed_count}")

    except AllModelsQuotaExhausted:
        remaining = len(pending) - processed_count
        print(
            f"\nDnešní bezplatná kvóta vyčerpána. Nově uloženo: {processed_count} souborů, zbývá: {remaining}."
        )
        print("Zbytek můžeš kdykoliv dokončit zítra po obnovení kvóty prostým znovuspuštěním.")


def build_vector_database():
    print("\nSestavuji vektorovou databázi ChromaDB ze všech dostupných JSON souborů...")
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection("fsi_matematika")
    except Exception:
        pass

    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )
    collection = client.get_or_create_collection(
        name="fsi_matematika",
        embedding_function=emb_fn,
        metadata={"hnsw:space": "cosine"},
    )

    documents, metadatas, ids = [], [], []
    json_count = 0
    for json_file in sorted(PROCESSED_DIR.glob("*.json")):
        if json_file.name.startswith("_"):
            continue
        json_count += 1
        data = json.loads(json_file.read_text(encoding="utf-8"))
        predmet = data.get("predmet", "1M")
        kategorie = data.get("kategorie", "")
        zdroj = data.get("zdrojovy_soubor", json_file.name)

        for idx, blok in enumerate(data.get("bloky", [])):
            typ = blok.get("typ_bloku", "")
            oznaceni = blok.get("oznaceni") or ""
            tema = blok.get("tema") or data.get("hlavni_tema", "obecne")
            pokyn = blok.get("metodicky_pokyn") or ""
            obsah = blok.get("obsah_latex", "")
            postup = blok.get("postup_latex") or ""
            vysledek = blok.get("vysledek_latex") or ""

            text_to_embed = f"Téma: {tema}. {oznaceni} ({typ}). {pokyn} {obsah}".strip()
            if postup:
                text_to_embed += f"\nPostup: {postup}"
            if vysledek:
                text_to_embed += f"\nVýsledek: {vysledek}"

            documents.append(text_to_embed)
            ids.append(f"{json_file.stem}_b{idx}")
            metadatas.append(
                {
                    "predmet": str(predmet),
                    "kategorie": str(kategorie),
                    "zdrojovy_soubor": str(zdroj),
                    "typ_bloku": str(typ),
                    "oznaceni": str(oznaceni),
                    "tema": str(tema),
                    "metodicky_pokyn": str(pokyn),
                    "obsah_latex": str(obsah),
                    "postup_latex": str(postup),
                    "vysledek_latex": str(vysledek),
                }
            )

    for i in range(0, len(documents), 100):
        collection.add(
            documents=documents[i : i + 100],
            metadatas=metadatas[i : i + 100],
            ids=ids[i : i + 100],
        )
    print(f"Vektorová databáze hotova! Zpracováno {json_count} dokumentů, celkem {collection.count()} bloků.")


if __name__ == "__main__":
    run_extraction(pause_seconds=5.0)
    build_vector_database()