try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import html
import os
import random
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

from core.mock_exam import generate_mock_exam, grade_mock_exam
from core.orchestrator import MathTutorOrchestrator, text_mentions_graph_concepts
from core.rag_retriever import get_chroma_collection

MODE_TEACHER = "Učitel (výklad látky)"
MODE_EXAMINER = "Zkoušející (procvičování)"

TEACHER_QUESTION_POOL = [
    "Vysvětli metodu integrace per partes a ukaž vzorový příklad.",
    "Jak se počítá hodnost a inverzní matice pomocí Gaussovy eliminace?",
    "Kdy použiji L'Hospitalovo pravidlo při výpočtu limity?",
    "Jak postupovat při rozkladu racionální funkce na parciální zlomky?",
    "Vysvětli substituční metodu u neurčitého integrálu.",
    "Jak najdu lokální extrémy a inflexní body funkce jedné proměnné?",
    "Jaký je geometrický význam určitého integrálu a Newtonův-Leibnizův vzorec?",
    "Vysvětli Frobeniovu větu a řešení soustav lineárních rovnic.",
    "Jak se počítá derivace složené a inverzní funkce?",
    "Jak určím definiční obor a asymptoty grafu funkce?",
    "Vysvětli Taylorův polynom a jeho využití pro aproximaci funkcí.",
    "Jak se počítá determinant matice 3×3 a 4×4?",
    "Vysvětli pojem nevlastní integrál a kdy konverguje.",
    "Jak se řeší homogenní soustava lineárních rovnic a co je fundamentální systém?",
    "Jaký je vztah mezi spojitostí a diferencovatelností funkce v bodě?",
    "Vysvětli Lagrangeovu větu o střední hodnotě a její geometrický význam.",
    "Jak vyšetřím průběh funkce a nakreslím její graf?",
    "Jak se počítá objem a povrch rotačního tělesa pomocí určitého integrálu?",
    "Kdy má posloupnost vlastní limitu a jak se používá věta o sevřené posloupnosti?",
    "Vysvětli pojem lineární nezávislosti vektorů, báze a dimenze vektorového prostoru.",
    "Jak se počítá derivace parametricky zadané funkce a rovnice tečny?",
    "Vysvětli logaritmické derivování a kdy je výhodné ho použít.",
    "Jaké jsou typy nespojitosti funkce v bodě a jak je rozpoznám?",
    "Vysvětli Bolzanovu a Weierstrassovu větu pro spojité funkce na uzavřeném intervalu.",
    "Jak se integrují goniometrické výrazy a kdy použít univerzální substituci?",
    "Jak se integrují iracionální funkce s odmocninou z kvadratického trojčlenu?",
    "Jak se počítá délka oblouku rovinné křivky pomocí určitého integrálu?",
    "Vysvětli skalární, vektorový a smíšený součin vektorů v prostoru.",
    "Jak se zapisují rovnice přímky a roviny v prostoru a jak určit jejich odchylku?",
    "Vysvětli goniometrický a exponenciální tvar komplexního čísla a Moivreovu větu.",
    "Jak se řeší binomické rovnice v oboru komplexních čísel?",
    "Vysvětli Cramerovo pravidlo pro řešení soustav lineárních rovnic.",
    "Jak se počítá inverzní matice pomocí adjungované matice a determinantu?",
    "Jak souvisí druhá derivace s konvexností a konkávností grafu funkce?",
    "Vysvětli substituci v určitém integrálu a na co si dát pozor u mezí.",
    "Vysvětli geometrický a fyzikální význam první derivace funkce.",
]

EXAMINER_QUESTION_POOL = [
    "Zadej mi příklad na derivaci složené funkce.",
    "Chci procvičit neurčitý integrál racionální funkce.",
    "Dej mi vypočítat determinant matice 3×3.",
    "Zadej mi příklad na výpočet limity pomocí L'Hospitalova pravidla.",
    "Chci procvičit integraci metodou per partes.",
    "Dej mi příklad na výpočet inverzní matice.",
    "Zadej mi příklad na určitý integrál.",
    "Chci procvičit limitu posloupnosti.",
    "Dej mi příklad na substituci v neurčitém integrálu.",
    "Zadej mi příklad na určení hodnosti matice.",
    "Chci procvičit derivaci podílu a součinu funkcí.",
    "Dej mi příklad na zjednodušení algebraického nebo goniometrického výrazu.",
    "Zadej mi příklad na nevlastní integrál.",
    "Chci procvičit výpočet obsahu plochy pod křivkou pomocí určitého integrálu.",
    "Zadej mi příklad na vyšetření průběhu racionální funkce.",
    "Chci procvičit derivaci cyklometrických funkcí (arcsin, arctg).",
    "Dej mi příklad na derivaci logaritmické a exponenciální funkce.",
    "Zadej mi příklad na limitu funkce v nevlastním bodě (x jde do nekonečna).",
    "Chci procvičit limitu funkce vedoucí na neurčitý výraz 0/0.",
    "Dej mi příklad na limitu funkce s goniometrickými výrazy.",
    "Zadej mi příklad na neurčitý integrál goniometrické funkce.",
    "Chci procvičit neurčitý integrál iracionální funkce s odmocninou.",
    "Dej mi příklad na rozklad racionální funkce na parciální zlomky a její integraci.",
    "Zadej mi příklad na substituci v určitém integrálu.",
    "Chci procvičit cyklickou integraci metodou per partes (např. e^x · sin x).",
    "Dej mi vypočítat determinant matice 4×4.",
    "Zadej mi příklad na hodnost matice 3×4.",
    "Chci procvičit výpočet inverzní matice 3×3.",
    "Dej mi příklad na derivaci funkce typu f(x)^g(x) pomocí logaritmického derivování.",
    "Zadej mi příklad na určitý integrál goniometrické funkce na intervalu [0, pi/2].",
    "Chci procvičit limitu posloupnosti vedoucí na Eulerovo číslo e.",
    "Dej mi příklad na základní tabulkový neurčitý integrál.",
    "Zadej mi příklad na nevlastní integrál na intervalu od 1 do nekonečna.",
    "Chci procvičit zjednodušení výrazu s mocninami a logaritmy.",
    "Dej mi příklad na derivaci složené goniometrické funkce.",
    "Zadej mi příklad na vyšetření průběhu polynomické funkce 3. stupně.",
]

st.set_page_config(
    page_title="AI Tutor Matematiky I | FSI VUT",
    page_icon="∑",
    layout="wide",
)

# --- STYL ŠKOLNÍ TABULE, KŘÍDOVÉHO KURZORU A NÁHLEDU OTÁZEK ---
st.markdown(
    """
    <style>
    /* Matná zelená školní tabule s jemným křídovým popraškem */
    [data-testid="stAppViewContainer"] {
        background-color: #162b22;
        background-image:
            radial-gradient(circle at 18% 22%, rgba(255, 255, 255, 0.04) 0%, transparent 45%),
            radial-gradient(circle at 82% 75%, rgba(255, 255, 255, 0.03) 0%, transparent 50%),
            radial-gradient(rgba(255, 255, 255, 0.04) 1px, transparent 0),
            linear-gradient(160deg, #1b352a 0%, #14271f 55%, #0f1f18 100%);
        background-size: 100% 100%, 100% 100%, 28px 28px, 100% 100%;
        color: #f3f6f4;
    }

    /* Kurzor jako malá bílá křída */
    [data-testid="stAppViewContainer"],
    [data-testid="stSidebar"],
    .stButton > button,
    [data-testid="stExpander"] summary,
    [data-baseweb="radio"] label {
        cursor: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='24' height='24' viewBox='0 0 24 24'%3E%3Cpath d='M2.5 21.5l2.4-5.4L17.6 3.4c.8-.8 2.1-.8 2.9 0l.1.1c.8.8.8 2.1 0 2.9L7.9 19.1l-5.4 2.4z' fill='%23f8fafc' stroke='%231e293b' stroke-width='1.2' stroke-linejoin='round'/%3E%3Cpath d='M5.2 15.8l3 3' stroke='%23cbd5e1' stroke-width='1.2'/%3E%3C/svg%3E") 2 22, auto !important;
    }

    input, textarea {
        cursor: text !important;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    /* Spodní lišta pro chat input bez bílého okraje */
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div {
        background: transparent !important;
        border-top: none !important;
    }

    /* Levý panel jako dřevěný rám tabule */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #241d18 0%, #1b1512 100%);
        border-right: 3px solid #6e4e37;
    }
    [data-testid="stSidebar"] * {
        color: #f4efe6;
    }

    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.2rem;
    }

    /* Křídové nadpisy */
    h1, h2, h3 {
        color: #fde68a !important;
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.35);
    }

    /* Bubliny zpráv */
    [data-testid="stChatMessage"] {
        background: rgba(0, 0, 0, 0.16);
        border: none;
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.65rem;
    }

    /* Karta úlohy ve zkouškovém testu nanečisto */
    .exam-card {
        background: rgba(11, 23, 18, 0.78);
        border: 1px solid rgba(253, 230, 138, 0.28);
        border-left: 4px solid #f59e0b;
        border-radius: 10px;
        padding: 0.9rem 1.15rem;
        margin-bottom: 0.45rem;
    }
    .exam-badge {
        display: inline-block;
        background: rgba(245, 158, 11, 0.18);
        color: #fde68a;
        border: 1px solid rgba(253, 230, 138, 0.45);
        border-radius: 6px;
        padding: 2px 9px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.35rem;
    }

    /* Tlačítka ve stylu křídových popisků */
    .stButton > button {
        background-color: rgba(255, 255, 255, 0.07);
        color: #f3f6f4;
        border: 1px solid rgba(255, 255, 255, 0.22);
        border-radius: 8px;
        transition: all 0.15s ease;
    }
    .stButton > button:hover {
        background-color: rgba(253, 230, 138, 0.16);
        border-color: #fde68a;
        color: #ffffff;
    }

    /* Hlavní tlačítko Příklad */
    .stButton > button[kind="primary"] {
        background-color: #c26d2d;
        border: 1px solid #f6ad55;
        color: #ffffff;
        font-weight: 600;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #d97a34;
        border-color: #fde68a;
    }

    /* Náhled celé startovní otázky nad tlačítkem po najetí myší */
    [data-testid="stColumn"] {
        position: relative;
    }
    .qs-hover-box {
        opacity: 0;
        visibility: hidden;
        pointer-events: none;
        position: absolute;
        bottom: calc(100% + 8px);
        left: 0;
        right: 0;
        z-index: 999;
        background-color: #0e1e17;
        color: #fef3c7;
        border: 1px solid #fde68a;
        border-radius: 8px;
        padding: 0.55rem 0.75rem;
        font-size: 0.88rem;
        line-height: 1.35;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.45);
        transform: translateY(4px);
        transition: opacity 0.15s ease, transform 0.15s ease, visibility 0.15s;
    }
    [data-testid="stColumn"]:hover .qs-hover-box {
        opacity: 1;
        visibility: visible;
        transform: translateY(0);
    }

    /* Rozbalovací box použitých podkladů a SymPy */
    [data-testid="stExpander"] {
        background-color: rgba(12, 24, 19, 0.72);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 10px;
    }

    /* Vstupní pole v sidebaru */
    [data-testid="stSidebar"] input {
        background-color: rgba(255, 255, 255, 0.08) !important;
        border: 1px solid rgba(244, 239, 230, 0.25) !important;
        color: #ffffff !important;
    }

    .katex-display {
        overflow-x: auto;
        overflow-y: hidden;
        padding: 0.35rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def resolve_api_key(manual_key: str) -> str | None:
    if manual_key.strip():
        return manual_key.strip()
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ.get("OPENAI_API_KEY")
    try:
        return st.secrets.get("OPENAI_API_KEY")
    except Exception:
        return None


@st.cache_resource
def get_db_stats() -> int:
    try:
        return get_chroma_collection().count()
    except Exception:
        return 0


def sample_quick_questions():
    """Vylosuje 3 nové startovní dotazy bez okamžitého opakování předchozí trojice."""
    prev_t = set(st.session_state.get("quick_start_teacher", []))
    avail_t = [q for q in TEACHER_QUESTION_POOL if q not in prev_t] or TEACHER_QUESTION_POOL
    st.session_state.quick_start_teacher = random.sample(avail_t, 3)

    prev_e = set(st.session_state.get("quick_start_examiner", []))
    avail_e = [q for q in EXAMINER_QUESTION_POOL if q not in prev_e] or EXAMINER_QUESTION_POOL
    st.session_state.quick_start_examiner = random.sample(avail_e, 3)


if hasattr(st, "dialog"):
    @st.dialog("Detail grafu ve vysokém rozlišení", width="large")
    def open_large_plot_modal(img_bytes: bytes):
        st.image(img_bytes, use_container_width=True)
else:
    open_large_plot_modal = None


def render_plot_with_zoom(img_bytes: bytes, key_suffix: str):
    """Vykreslí ostrý náhled grafu v responzivním kontejneru s možností otevřít ho ve velkém okně."""
    col_plot, _ = st.columns([3, 2])
    with col_plot:
        st.image(img_bytes, use_container_width=True)
        if open_large_plot_modal is not None:
            if st.button("Zvětšit graf", key=f"zoom_btn_{key_suffix}"):
                open_large_plot_modal(img_bytes)
        else:
            with st.expander("Zobrazit graf ve velké velikosti", expanded=False):
                st.image(img_bytes, use_container_width=True)


def trigger_example_generation(
    orch: MathTutorOrchestrator,
    difficulty: str = "stejna",
    custom_topic: str | None = None,
):
    """Přepne mód na Zkoušející a naplánuje vygenerování příkladu na zadané nebo aktuální téma."""
    clean_custom = custom_topic.strip() if custom_topic else ""
    topic = clean_custom or orch.get_effective_topic()
    diff_labels = {
        "stejna": f"Vygeneruj příklad na téma: {topic}" if topic else "Vygeneruj cvičný příklad.",
        "tezsi": f"Vygeneruj těžší příklad na téma: {topic}" if topic else "Vygeneruj těžší cvičný příklad.",
        "lehci": f"Vygeneruj lehčí příklad na téma: {topic}" if topic else "Vygeneruj lehčí cvičný příklad.",
    }
    st.session_state.target_mode_radio = MODE_EXAMINER
    st.session_state.pending_action = {
        "type": "generate_task",
        "difficulty": difficulty,
        "explicit_topic": clean_custom or None,
        "display_prompt": diff_labels[difficulty],
    }


def trigger_teacher_plot_explanation():
    """Naplánuje vygenerování grafu k vzorovému příkladu z posledního výkladu v režimu Učitel."""
    st.session_state.target_mode_radio = MODE_TEACHER
    st.session_state.pending_action = {
        "type": "explain_with_plot",
        "display_prompt": "Vykresli graf k vzorovému příkladu z výkladu a vysvětli ho.",
    }


def trigger_problem_hint():
    """Naplánuje vygenerování metodické nápovědy k aktuálně rozdělanému příkladu."""
    st.session_state.target_mode_radio = MODE_EXAMINER
    st.session_state.pending_action = {
        "type": "request_hint",
        "display_prompt": "Poraď mi prosím s postupem u tohoto příkladu.",
    }


def trigger_reveal_solution():
    """Naplánuje zobrazení celého správného postupu a výsledku k aktuálně rozdělanému příkladu."""
    st.session_state.target_mode_radio = MODE_EXAMINER
    st.session_state.pending_action = {
        "type": "reveal_solution",
        "display_prompt": "Ukaž mi správné řešení a celý postup.",
    }


def trigger_topic_explanation(orch: MathTutorOrchestrator):
    """Přepne mód na Učitel a vygeneruje strukturovaný výklad k aktuálnímu tématu."""
    topic = orch.get_effective_topic() or "aktuálně probíraná látka"
    st.session_state.target_mode_radio = MODE_TEACHER
    st.session_state.pending_action = {
        "type": "chat",
        "prompt": f"Vysvětli podrobně teorii, vzorce a vzorový příklad k tématu: {topic}",
    }


def should_show_teacher_plot_button(orch: MathTutorOrchestrator, messages: list[dict]) -> bool:
    """Rozhodne, zda se má v režimu Učitel vedle tlačítka Příklad zobrazit i tlačítko pro graf."""
    if orch.has_graph_in_last_teacher_reply():
        return True
    if not messages:
        return False
    recent_msgs_text = " ".join(m.get("content", "") for m in messages[-2:])
    return text_mentions_graph_concepts(recent_msgs_text)


# --- INICIALIZACE STAVU RELACE ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "orchestrator" not in st.session_state:
    st.session_state.orchestrator = None
if "pending_action" not in st.session_state:
    st.session_state.pending_action = None
if "target_mode_radio" not in st.session_state:
    st.session_state.target_mode_radio = None
if "mode_radio" not in st.session_state:
    st.session_state.mode_radio = MODE_TEACHER
if "uploader_nonce" not in st.session_state:
    st.session_state.uploader_nonce = 0
if "mock_exam" not in st.session_state:
    st.session_state.mock_exam = None
if "quick_start_teacher" not in st.session_state or "quick_start_examiner" not in st.session_state:
    sample_quick_questions()

# Aplikování programového přepnutí režimu PŘED vykreslením st.radio
if st.session_state.target_mode_radio:
    st.session_state.mode_radio = st.session_state.target_mode_radio
    st.session_state.target_mode_radio = None

is_exam_active = st.session_state.mock_exam is not None
is_exam_locked = is_exam_active and st.session_state.mock_exam.get("status") == "in_progress"

# --- BOČNÍ PANEL ---
with st.sidebar:
    st.title("Matematika I · FSI VUT")
    st.caption("RAG nad skripty M1 + symbolická kontrola SymPy")

    db_count = get_db_stats()
    if db_count > 0:
        st.success(f"Znalostní báze aktivní ({db_count} bloků)")
    else:
        st.error("ChromaDB nebyla nalezena ve složce data/chroma_db.")

    st.divider()

    mode_label = st.radio(
        "Režim asistenta",
        options=[MODE_TEACHER, MODE_EXAMINER],
        key="mode_radio",
        disabled=is_exam_active,
    )
    selected_mode = "ucitel" if mode_label == MODE_TEACHER else "zkousejici"

    st.divider()

    custom_topic_input = st.text_input(
        "Téma pro nový příklad (volitelné)",
        placeholder="např. integrace per partes, limity, matice...",
        help="Zadej téma, pokud chceš vygenerovat příklad z jiného okruhu učiva, než o kterém se právě bavíte.",
        disabled=is_exam_active,
    )

    if st.button(
        "Příklad",
        key="sidebar_btn_priklad",
        use_container_width=True,
        type="primary",
        disabled=is_exam_active,
    ):
        if st.session_state.orchestrator:
            trigger_example_generation(
                st.session_state.orchestrator,
                difficulty="stejna",
                custom_topic=custom_topic_input,
            )
            st.rerun()

    if st.button(
        "Zkouškový test nanečisto (5 okruhů)",
        key="sidebar_btn_mock_exam",
        use_container_width=True,
        disabled=is_exam_locked,
        help="Vygeneruje 5 příkladů z hlavních okruhů M1 a přepne do testovacího režimu bez možnosti nápovědy.",
    ):
        if st.session_state.orchestrator:
            with st.spinner("Generuji zkouškový test nanečisto z 5 okruhů Matematiky I..."):
                st.session_state.mock_exam = generate_mock_exam(st.session_state.orchestrator)
            st.rerun()

    st.divider()

    env_key_present = bool(resolve_api_key(""))
    manual_api_key = ""
    if not env_key_present:
        manual_api_key = st.text_input(
            "OpenAI API klíč",
            type="password",
            placeholder="sk-...",
        )

    if st.button("Nová konverzace", use_container_width=True, disabled=is_exam_locked):
        st.session_state.messages = []
        st.session_state.mock_exam = None
        st.session_state.uploader_nonce += 1
        sample_quick_questions()
        if st.session_state.orchestrator:
            st.session_state.orchestrator.reset_conversation()
        st.rerun()

# Kontrola klíče a inicializace orchestrátoru
active_api_key = resolve_api_key(manual_api_key)
if not active_api_key:
    st.warning("Chybí `OPENAI_API_KEY`. Nastav ho v souboru `.env` nebo v postranním panelu.")
    st.stop()

if st.session_state.orchestrator is None:
    st.session_state.orchestrator = MathTutorOrchestrator(
        api_key=active_api_key,
        predmet="vse",
    )

orch: MathTutorOrchestrator = st.session_state.orchestrator
orch.set_mode(selected_mode)

# ==============================================================================
# REŽIM ZKOUŠKOVÉHO TESTU NANEČISTO (UZAMČENÉ TESTOVACÍ ROZHRANÍ BEZ CHATU)
# ==============================================================================
if is_exam_active:
    exam = st.session_state.mock_exam

    if exam.get("status") == "in_progress":
        st.subheader("Zkouškový test nanečisto — Matematika I (5 hlavních okruhů)")
        st.info(
            "Během testu je běžný chat i nápověda uzamčena. Vyplň své výsledky u všech 5 příkladů "
            "(můžeš psát běžnou matematickou notací i v LaTeXu, např. `\\frac{1}{2}`, `x*e^(2*x) + C`, `2`) "
            "a poté test odevzdej k vyhodnocení."
        )

        with st.expander("Rychlá nápověda k zápisu výsledků (LaTeX / symboly)", expanded=False):
            st.markdown(
                "- **Zlomky a odmocniny:** `\\frac{a}{b}` nebo `(a)/(b)`, `\\sqrt{x}`\n"
                "- **Nekonečno a konstanty:** `\\infty` (nebo `oo`), `\\pi`, `e^x`\n"
                "- **Neurčitý integrál:** nezapomeň připsat `+ C`\n"
                "- **Matice 3×3:** `\\begin{pmatrix} 1 & 2 & 3 \\\\ 4 & 5 & 6 \\\\ 7 & 8 & 9 \\end{pmatrix}`\n"
                "- **4. příklad (průběh funkce):** vypiš stručně definiční obor $D_f$, rovnice asymptot a souřadnice lokálních extrémů."
            )

        submitted_answers: dict[int, str] = {}
        for prob in exam["problems"]:
            num = prob["number"]
            st.markdown(
                f'<div class="exam-card">'
                f'<div class="exam-badge">Příklad {num} / 5 · {html.escape(prob["topic"])}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.markdown(prob["zadani"])

            if prob["operation"] == "curve_sketch":
                ans_val = st.text_area(
                    f"Výsledek k příkladu {num} (definiční obor, asymptoty, lokální extrémy):",
                    value=exam["student_answers"].get(num, ""),
                    key=f"mock_exam_ans_{num}",
                    height=88,
                    placeholder="Např.: D_f = R \\ {0}, svislá asymptota x = 0, šikmá asymptota y = x, lokální maximum [-1; -2], lokální minimum [1; 2]",
                )
            else:
                ans_val = st.text_input(
                    f"Výsledek k příkladu {num}:",
                    value=exam["student_answers"].get(num, ""),
                    key=f"mock_exam_ans_{num}",
                    placeholder="Zapiš konečný výsledek...",
                )
            submitted_answers[num] = ans_val

        st.divider()
        col_submit, col_cancel, _ = st.columns([2.2, 1.2, 2.6])
        with col_submit:
            if st.button(
                "Odevzdat test k vyhodnocení",
                key="btn_submit_mock_exam",
                type="primary",
                use_container_width=True,
            ):
                with st.spinner("Vyhodnocuji tvé výsledky pomocí SymPy a sestavuji postupy řešení..."):
                    st.session_state.mock_exam = grade_mock_exam(orch, exam, submitted_answers)
                st.rerun()
        with col_cancel:
            if st.button("Zrušit test", key="btn_cancel_mock_exam", use_container_width=True):
                st.session_state.mock_exam = None
                st.rerun()

    else:
        # VYHODNOCENÝ ZKOUŠKOVÝ TEST NANEČISTO
        report = exam["report"]
        st.subheader("Výsledkový protokol — Zkouškový test nanečisto (M1)")

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Celkový bodový zisk", f"{report['total_points']} / {report['max_points']} b.")
        with m2:
            st.metric("Úspěšnost", f"{report['percentage']} %")
        with m3:
            st.metric("Celkový verdikt", "PROSPĚL" if report["passed"] else "NEPROSPĚL")

        if report["passed"]:
            st.success(f"Test úspěšně splněn ({report['percentage']} %). {report['overall_advice']}")
        else:
            st.warning(f"Test zatím nesplněn ({report['percentage']} %, minimum je 50 %). {report['overall_advice']}")

        col_ok_topics, col_bad_topics = st.columns(2)
        with col_ok_topics:
            st.markdown("**Zvládnuté okruhy M1:**")
            if report["mastered_topics"]:
                for t in report["mastered_topics"]:
                    st.markdown(f"- {t}")
            else:
                st.markdown("- *Zatím žádný okruh s plným bodovým ziskem.*")

        with col_bad_topics:
            st.markdown("**Kde jsi ztrácel body:**")
            if report["lost_point_topics"]:
                for t in report["lost_point_topics"]:
                    st.markdown(f"- {t}")
            else:
                st.markdown("- *Bez ztráty bodů — všechny okruhy zvládnuty!*")

        st.divider()
        st.markdown("### Podrobné vyhodnocení a postupy řešení")

        for item in report["items"]:
            num = item["number"]
            pts = item["points"]
            max_pts = item["max_points"]
            status_tag = "Správně" if pts >= 1.5 else ("Částečně správně" if pts > 0 else "Chyba / nevyplněno")

            with st.expander(
                f"Příklad {num}: {item['topic']} — {pts} / {max_pts} b. ({status_tag})",
                expanded=True,
            ):
                st.markdown("**Zadání:**")
                st.markdown(item["zadani"])
                st.markdown(f"**Tvá odpověď:** `{item['student_answer']}`")
                if item.get("expected_latex"):
                    st.markdown(f"**Ověřený výsledek (SymPy):** $${item['expected_latex']}$$")
                st.markdown(f"**Hodnocení:** {item['feedback']}")
                st.markdown("**Postup řešení krok za krokem:**")
                st.markdown(item["solution_steps"])
                if item.get("plot_bytes"):
                    render_plot_with_zoom(item["plot_bytes"], key_suffix=f"mock_exam_plot_{num}")

        st.divider()
        c_back, c_new_exam, _ = st.columns([1.8, 1.6, 2.6])
        with c_back:
            if st.button(
                "Ukončit test a vrátit se do chatu",
                key="btn_exit_graded_exam",
                type="primary",
                use_container_width=True,
            ):
                st.session_state.mock_exam = None
                st.rerun()
        with c_new_exam:
            if st.button("Nový test nanečisto", key="btn_restart_mock_exam", use_container_width=True):
                with st.spinner("Generuji nový zkouškový test nanečisto..."):
                    st.session_state.mock_exam = generate_mock_exam(orch)
                st.rerun()

    st.stop()


# ==============================================================================
# BĚŽNÝ REŽIM KONVERZACE (UČITEL / ZKOUŠEJÍCÍ)
# ==============================================================================
if selected_mode == "ucitel":
    st.subheader("Režim Učitel — výklad teorie, grafy a vzorové příklady")
    st.caption("Zeptej se na teorii, požádej o vykreslení grafu funkce nebo nahraj fotku postupu ke kontrole.")
else:
    st.subheader("Režim Zkoušející — interaktivní procvičování")
    st.caption("Napiš výsledek nebo nahraj fotku celého svého postupu (ikonkou sponky v poli níže) ke kontrole.")

current_topic_display = orch.get_effective_topic()
if current_topic_display:
    st.caption(f"Aktuální téma: **{current_topic_display}**")

# Rychlé ukázkové dotazy vylosované z poolu při prázdném chatu
if not st.session_state.messages:
    col_qs_title, col_qs_shuffle = st.columns([4, 1])
    with col_qs_title:
        st.markdown("**Rychlý start (najeď myší pro zobrazení celé otázky):**")
    with col_qs_shuffle:
        if st.button("Jiné návrhy", key="btn_shuffle_qs", use_container_width=True):
            sample_quick_questions()
            st.rerun()

    cols = st.columns(3)
    examples = (
        st.session_state.quick_start_teacher
        if selected_mode == "ucitel"
        else st.session_state.quick_start_examiner
    )
    for idx, (col, ex_text) in enumerate(zip(cols, examples)):
        with col:
            st.markdown(
                f'<div class="qs-hover-box">{html.escape(ex_text)}</div>',
                unsafe_allow_html=True,
            )
            if st.button(ex_text, key=f"qs_btn_{selected_mode}_{idx}", use_container_width=True):
                st.session_state.pending_action = {"type": "chat", "prompt": ex_text}
                st.rerun()

# Vykreslení historie zpráv (včetně nahraných obrázků studenta a vygenerovaných grafů)
for msg_idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg.get("user_image"):
            st.image(msg["user_image"], caption="Přiložený postup / zadání", width=420)
        st.markdown(msg["content"])
        if msg.get("images"):
            for img_idx, img_bytes in enumerate(msg["images"]):
                render_plot_with_zoom(img_bytes, key_suffix=f"hist_{msg_idx}_{img_idx}")
        if msg["role"] == "assistant" and msg.get("tools"):
            with st.expander("Použité podklady FSI a ověření SymPy"):
                for t in msg["tools"]:
                    st.markdown(f"**Nástroj:** `{t['tool']}`")
                    if "sources" in t:
                        if t["sources"]:
                            for src in t["sources"]:
                                st.markdown(f"- `{src}`")
                        else:
                            st.markdown("- *Nenalezeny žádné odpovídající bloky v databázi.*")
                    if "args" in t:
                        st.json({"vstup": t["args"], "vystup": t.get("result")})

# --- OVLÁDACÍ PANEL POD KONVERZACÍ ---
if selected_mode == "ucitel" and st.session_state.messages:
    st.divider()
    show_plot_btn = should_show_teacher_plot_button(orch, st.session_state.messages)
    if show_plot_btn:
        col_ex, col_plot, col_info = st.columns([1, 1.3, 2.7])
        with col_ex:
            if st.button("Příklad", key="main_btn_priklad", type="primary", use_container_width=True):
                trigger_example_generation(orch, difficulty="stejna")
                st.rerun()
        with col_plot:
            if st.button("Graf k výkladu", key="main_btn_teacher_plot", use_container_width=True):
                trigger_teacher_plot_explanation()
                st.rerun()
        with col_info:
            st.caption("Procvič téma v režimu Zkoušející nebo vykresli graf ke vzorovému příkladu.")
    else:
        col_ex, col_info = st.columns([1, 3])
        with col_ex:
            if st.button("Příklad", key="main_btn_priklad", type="primary", use_container_width=True):
                trigger_example_generation(orch, difficulty="stejna")
                st.rerun()
        with col_info:
            st.caption("Přepne do režimu Zkoušející a vygeneruje početní příklad k aktuálnímu tématu.")

elif selected_mode == "zkousejici" and (orch.active_problem or orch.get_effective_topic()):
    st.divider()
    has_active_problem = orch.active_problem is not None
    c1, c2, c3, c4, c5, c6 = st.columns([1, 1, 1, 1.25, 1.15, 1.15])
    with c1:
        if st.button("Další příklad", key="btn_diff_same", use_container_width=True):
            trigger_example_generation(orch, difficulty="stejna")
            st.rerun()
    with c2:
        if st.button("Těžší příklad", key="btn_diff_hard", use_container_width=True):
            trigger_example_generation(orch, difficulty="tezsi")
            st.rerun()
    with c3:
        if st.button("Lehčí příklad", key="btn_diff_easy", use_container_width=True):
            trigger_example_generation(orch, difficulty="lehci")
            st.rerun()
    with c4:
        if st.button(
            "Pomoc s příkladem",
            key="btn_help_problem",
            use_container_width=True,
            disabled=not has_active_problem,
        ):
            trigger_problem_hint()
            st.rerun()
    with c5:
        if st.button(
            "Správné řešení",
            key="btn_reveal_solution",
            use_container_width=True,
            disabled=not has_active_problem,
        ):
            trigger_reveal_solution()
            st.rerun()
    with c6:
        if st.button("Výklad k tématu", key="btn_explain_topic", use_container_width=True):
            trigger_topic_explanation(orch)
            st.rerun()

# --- VSTUPNÍ POLE S MOŽNOSTÍ PŘILOŽENÍ OBRÁZKU ---
chat_placeholder = (
    "Napiš dotaz, požádej o graf nebo přilož obrázek..."
    if selected_mode == "ucitel"
    else "Napiš výsledek nebo přilož fotku celého postupu..."
)

user_text_from_input = ""
uploaded_image_bytes: bytes | None = None

try:
    chat_val = st.chat_input(
        chat_placeholder,
        accept_file=True,
        file_type=["png", "jpg", "jpeg", "webp"],
    )
    if chat_val is not None:
        if isinstance(chat_val, str):
            user_text_from_input = chat_val.strip()
        else:
            user_text_from_input = (getattr(chat_val, "text", None) or "").strip()
            files = getattr(chat_val, "files", None) or []
            if files:
                uploaded_image_bytes = files[0].getvalue()
except TypeError:
    fallback_file = st.file_uploader(
        "Nahrát obrázek postupu nebo zadání (PNG, JPG)",
        type=["png", "jpg", "jpeg", "webp"],
        key=f"fallback_uploader_{st.session_state.uploader_nonce}",
    )
    user_text_from_input = (st.chat_input(chat_placeholder) or "").strip()
    if fallback_file is not None:
        uploaded_image_bytes = fallback_file.getvalue()
        st.session_state.uploader_nonce += 1

action = st.session_state.pending_action
st.session_state.pending_action = None

if user_text_from_input or uploaded_image_bytes:
    if uploaded_image_bytes and not user_text_from_input:
        user_text_from_input = (
            "Zkontroluj prosím můj postup a výsledek na přiloženém obrázku."
            if selected_mode == "zkousejici"
            else "Podívej se prosím na přiložený obrázek a zkontroluj postup nebo příklad vyřeš."
        )
    action = {
        "type": "chat",
        "prompt": user_text_from_input,
        "image_bytes": uploaded_image_bytes,
    }

if action:
    display_user_msg = action.get("display_prompt") or action["prompt"]
    msg_image_bytes = action.get("image_bytes")

    st.session_state.messages.append(
        {
            "role": "user",
            "content": display_user_msg,
            "user_image": msg_image_bytes,
        }
    )
    with st.chat_message("user"):
        if msg_image_bytes:
            st.image(msg_image_bytes, caption="Přiložený postup / zadání", width=420)
        st.markdown(display_user_msg)

    with st.chat_message("assistant"):
        spinner_text = (
            "Analyzuji přiložený obrázek a kontroluji postup..."
            if msg_image_bytes
            else "Vyhledávám v podkladech FSI a ověřuji výpočet..."
        )
        with st.spinner(spinner_text):
            try:
                if action["type"] == "generate_task":
                    reply = orch.generate_task_for_topic(
                        display_user_msg,
                        difficulty=action["difficulty"],
                        explicit_topic=action.get("explicit_topic"),
                    )
                elif action["type"] == "explain_with_plot":
                    reply = orch.explain_last_topic_with_plot(display_user_msg)
                elif action["type"] == "request_hint":
                    reply = orch.request_hint_for_active_problem(display_user_msg)
                elif action["type"] == "reveal_solution":
                    reply = orch.reveal_solution_for_active_problem(display_user_msg)
                else:
                    reply = orch.send_message(
                        action["prompt"],
                        image_bytes=msg_image_bytes,
                    )
            except Exception as e:
                reply = f"Došlo k chybě při komunikaci s modelem: `{e}`"

        st.markdown(reply)
        generated_images = list(orch.last_turn_images)
        for img_idx, img_bytes in enumerate(generated_images):
            render_plot_with_zoom(
                img_bytes,
                key_suffix=f"new_{len(st.session_state.messages)}_{img_idx}",
            )

        tools_used = list(orch.last_turn_tools)
        if tools_used:
            with st.expander("Použité podklady FSI a ověření SymPy"):
                for t in tools_used:
                    st.markdown(f"**Nástroj:** `{t['tool']}`")
                    if "sources" in t:
                        if t["sources"]:
                            for src in t["sources"]:
                                st.markdown(f"- `{src}`")
                        else:
                            st.markdown("- *Nenalezeny žádné odpovídající bloky v databázi.*")
                    if "args" in t:
                        st.json({"vstup": t["args"], "vystup": t.get("result")})

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": reply,
            "images": generated_images,
            "tools": tools_used,
        }
    )
    st.rerun()