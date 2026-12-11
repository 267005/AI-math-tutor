import json
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

_CHROMA_COLLECTION = None


def get_chroma_collection():
    global _CHROMA_COLLECTION
    if _CHROMA_COLLECTION is None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
        _CHROMA_COLLECTION = client.get_or_create_collection(
            name="fsi_matematika",
            embedding_function=emb_fn,
            metadata={"hnsw:space": "cosine"},
        )
    return _CHROMA_COLLECTION


def build_vector_database(reset: bool = True):
    global _CHROMA_COLLECTION
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if reset:
        try:
            client.delete_collection("fsi_matematika")
            _CHROMA_COLLECTION = None
        except Exception:
            pass

    collection = get_chroma_collection()
    documents, metadatas, ids = [], [], []

    for json_file in sorted(PROCESSED_DIR.glob("*.json")):
        if json_file.name.startswith("_"):
            continue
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

    if documents:
        for i in range(0, len(documents), 100):
            collection.add(
                documents=documents[i : i + 100],
                metadatas=metadatas[i : i + 100],
                ids=ids[i : i + 100],
            )
    print(f"Zaindexováno {len(documents)} bloků. Celkem v DB: {collection.count()}")


def search_knowledge_base(
    query: str,
    n_results: int = 4,
    typ_bloku_filter: list[str] | None = None,
    predmet_filter: str | None = None,
) -> list[dict]:
    collection = get_chroma_collection()
    conditions = []

    if predmet_filter:
        conditions.append({"predmet": predmet_filter})
    if typ_bloku_filter:
        conditions.append({"typ_bloku": {"$in": typ_bloku_filter}})

    where_clause = None
    if len(conditions) == 1:
        where_clause = conditions[0]
    elif len(conditions) > 1:
        where_clause = {"$and": conditions}

    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where_clause,
    )

    hits = []
    if results and results.get("metadatas") and results.get("distances"):
        for meta, dist in zip(results["metadatas"][0], results["distances"][0]):
            hits.append({**meta, "distance": round(dist, 4)})
    return hits