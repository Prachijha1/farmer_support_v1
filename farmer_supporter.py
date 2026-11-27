import base64
import json
import re
import subprocess
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
import mimetypes
import os
from typing import Annotated, Literal, Optional, TypedDict

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from openai import AuthenticationError, OpenAI
from imageio_ffmpeg import get_ffmpeg_exe
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv
ROOT = Path(__file__).resolve().parent
BAU_PDFS = tuple(ROOT / name for name in ("bau_data1.pdf", "bau_data2.pdf"))


class MissingOpenAIKey(RuntimeError):
    pass


def openai_key():
    load_dotenv(ROOT / ".env")
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise MissingOpenAIKey
    return key


@lru_cache(maxsize=1)
def model():
    return ChatOpenAI(model="gpt-4.1-mini", api_key=openai_key(), temperature=0, timeout=60)


# ==========================================
# 1. STATE & ROUTER SCHEMA
# ==========================================
SoilStatus = Literal["low", "medium", "high"]
SOIL_ADJUSTMENT = {"low": 25, "medium": 0, "high": -25}
SOIL_NUTRIENTS = {"soil_n": "नाइट्रोजन", "soil_p": "फॉस्फोरस", "soil_k": "पोटाश"}


class FarmerState(TypedDict):
    messages: Annotated[list, add_messages]
    image_path: Optional[str]
    video_path: Optional[str]
    audio_path: Optional[str]
    intent: Optional[Literal["disease", "fertilizer", "pesticide", "general"]]
    slots: dict
    last_fertilizer_slots: dict
    missing_slots: list[str]
    tool_result: Optional[str]
    reply_text: str


class RouterOutput(BaseModel):
    intent: Literal["disease", "fertilizer", "pesticide", "general"]
    crop: Optional[str] = Field(None, description="Crop name in English, e.g., paddy, wheat, maize")
    land_area: Optional[float] = Field(None, description="Numeric land area", gt=0, allow_inf_nan=False)
    unit: Optional[Literal["dismil", "acre", "hectare", "katha", "bigha"]] = Field(None, description="dismil, acre, hectare, katha, bigha")
    pest_or_disease: Optional[str] = Field(None, description="Pest or disease name if mentioned")

    grade: Optional[Literal["DAP", "SSP", "10-26-26", "12-32-16", "19-19-19"]] = None
    rdf_profile: Optional[str] = None
    soil_n: Optional[SoilStatus] = None
    soil_p: Optional[SoilStatus] = None
    soil_k: Optional[SoilStatus] = None
    nitrogen_percent: Optional[int] = Field(None, ge=-100, le=100)


# ==========================================
# 2. HELPERS (FILE ENCODING & BIHAR MATH)
# ==========================================
def encode_file_to_media_block(file_path: str) -> dict:
    mime_type, _ = mimetypes.guess_type(file_path)
    if not mime_type:
        mime_type = "image/jpeg"
    with open(file_path, "rb") as f:
        b64_data = base64.b64encode(f.read()).decode("utf-8")
    return {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_data}"}}


UNIT_TO_HECTARE = {
    "hectare": Decimal("1"), "acre": Decimal("0.4047"),
    "dismil": Decimal("0.004047"), "katha": Decimal("0.0126"),
    "bigha": Decimal("0.2529"),
}
CROP_ALIASES = {"dhan": "paddy", "धान": "paddy", "rice": "paddy",
                "gehun": "wheat", "गेहूँ": "wheat", "गेहूं": "wheat", "makka": "maize"}
CROP_TERMS = {"paddy": "धान rice", "wheat": "गेहूँ गेहूं गेहू", "maize": "मक्का मकई",
              "mustard": "सरसों राई", "potato": "आलू", "lentil": "मसूर", "chickpea": "चना"}


@lru_cache(maxsize=8)
def read_bau_cache(pdf, pdf_mtime, cache_mtime):
    cache = ROOT / f".{pdf.stem}.ocr.json"
    data = json.loads(cache.read_text())
    with pdf.open("rb") as source:
        if data["sha256"] != file_digest(source, "sha256").hexdigest():
            return {}
    return data["pages"]


def bau_pages(pdf):
    cache = ROOT / f".{pdf.stem}.ocr.json"
    if pdf.is_file() and cache.is_file():
        return read_bau_cache(pdf, pdf.stat().st_mtime_ns, cache.stat().st_mtime_ns)
    return {}


class RetrievedRDF(BaseModel):
    passage: int
    quote: str
    label: str
    nitrogen: Decimal
    phosphorus: Decimal
    potassium: Decimal


def lookup_rdf(crop, profile=None):
    table = json.loads((ROOT / "bau_rdf.json").read_text())
    entry = table.get(crop)
    if entry and (not profile or profile in entry["rates"]):
        return entry["rates"][profile or entry["default"]]
    crop_terms = re.findall(r"[a-z]+|[ऀ-ॿ]+", f"{crop} {CROP_TERMS.get(crop, '')}")
    dose_terms = ("उर्वरक", "खाद", "पोटाश", "नत्रजन", "fertilizer", "npk")
    matches = []
    for pdf in BAU_PDFS:
        for page, body in bau_pages(pdf).items():
            for start in range(0, len(body), 1600):
                excerpt = body[start:start + 2100]
                normalized = excerpt.casefold()
                crop_score = sum(term in normalized for term in crop_terms)
                dose_score = sum(term in normalized for term in dose_terms)
                if crop_score and dose_score:
                    matches.append((3 * crop_score + dose_score, f"{pdf.name}, पृ. {page}", excerpt))
    matches.sort(key=lambda result: result[0], reverse=True)
    matches = matches[:10]
    if not matches:
        return None
    excerpts = "\n".join(f"[{i}] {excerpt}" for i, (_, _, excerpt) in enumerate(matches, 1))
    try:
        result = model().with_structured_output(RetrievedRDF).invoke(
            f"Find a clear field RDF for {crop}, profile {profile or 'unspecified'}, in kg N:P2O5:K2O per hectare. "
            "Use only BAU excerpts. Skip nursery doses, garbled numbers and mismatched profiles. "
            "Return passage 0 if unsupported. Copy the exact supporting quote and describe the crop conditions in Hindi.\n"
            + excerpts
        )
    except ValueError:
        return None
    if not result or not 1 <= result.passage <= len(matches) or not result.quote.strip():
        return None
    _, source, excerpt = matches[result.passage - 1]
    if " ".join(result.quote.split()) not in " ".join(excerpt.split()):
        return None
    rate = (result.nitrogen, result.phosphorus, result.potassium)
    quoted = {Decimal(number) for number in re.findall(r"\d+(?:\.\d+)?", result.quote)}
    if any(not value.is_finite() or value < 0 for value in rate) or not set(rate) <= quoted:
        return None
    return dict(zip(("N", "P", "K"), rate), source=source, label=result.label)


def fertilizer_weights(rdf, hectares, grade, nitrogen_percent=0, soil=None):
    grades = json.loads((ROOT / "fertilizer_grades.json").read_text())
    n, p, k = (Decimal(str(rdf[key])) * hectares for key in ("N", "P", "K"))
    soil = soil or {}
    n *= 1 + Decimal(SOIL_ADJUSTMENT.get(soil.get("soil_n"), nitrogen_percent)) / 100
    p *= 1 + Decimal(SOIL_ADJUSTMENT.get(soil.get("soil_p"), 0)) / 100
    k *= 1 + Decimal(SOIL_ADJUSTMENT.get(soil.get("soil_k"), 0)) / 100
    product = grades[grade]
    primary = p * 100 / product["P"]
    remaining_n = n - p * product["N"] / product["P"]
    remaining_k = k - p * product["K"] / product["P"]
    if min(remaining_n, remaining_k) < 0:
        return None
    return [(name, weight, grades[name]["bag_kg"]) for name, weight in (
        (grade, primary), ("Urea", remaining_n * 100 / grades["Urea"]["N"]),
        ("MOP", remaining_k * 100 / grades["MOP"]["K"]),
    )]


def compute_fertilizer_bags(crop, area, unit, grade="DAP", profile=None, nitrogen_percent=0, soil=None):
    crop = CROP_ALIASES.get(crop.casefold(), crop.casefold())
    try:
        hectares = Decimal(str(area)) * UNIT_TO_HECTARE[unit.casefold()]
        if not hectares.is_finite() or hectares <= 0:
            raise ValueError("invalid area")
    except (InvalidOperation, KeyError, ValueError):
        return "कृपया खेत का सही रकबा और उसकी इकाई बताइए।"
    rdf = lookup_rdf(crop, profile)
    if not rdf:
        return "इस फसल की खाद की मात्रा का संदर्भ नहीं मिला। अपने नज़दीकी कृषि विज्ञान केंद्र (KVK) से पूछिए।"
    products = fertilizer_weights(rdf, hectares, grade, nitrogen_percent, soil)
    if products is None:
        return f"{grade} से फॉस्फोरस पूरा करने पर नाइट्रोजन या पोटाश ज़्यादा पड़ेगा। SSP चुनिए।"
    lines = [
        f"{area:g} {unit} ≈ {hectares:.4f} हेक्टेयर।",
        f"हिसाब का आधार: {rdf['label']}। N:P₂O₅:K₂O = {rdf['N']}:{rdf['P']}:{rdf['K']} किलो/हेक्टेयर। स्रोत: {rdf['source']}।",
    ]
    soil = soil or {}
    if not soil and not nitrogen_percent:
        lines.append("यह हिसाब मिट्टी में पोषक तत्व मध्यम मानकर, पूरी सिफारिश के आधार पर किया है।")
    elif any(key not in soil and (key != "soil_n" or not nitrogen_percent) for key in SOIL_NUTRIENTS):
        lines.append("जिन पोषक तत्वों की जानकारी नहीं मिली, उन्हें मध्यम माना गया है।")
    for key, label in SOIL_NUTRIENTS.items():
        if key in soil:
            status = soil[key]
            hindi = {"low": "कम", "medium": "मध्यम", "high": "अधिक"}[status]
            lines.append(f"Soil Health Card: {label} {hindi} ({SOIL_ADJUSTMENT[status]:+d}%)।")
    if nitrogen_percent and "soil_n" not in soil:
        lines.append(f"आपके बताए Soil Health Card के अनुसार नाइट्रोजन में {nitrogen_percent:+d}% बदलाव लगाया गया है।")
    if unit in {"bigha", "katha"}:
        lines.append("यह हिसाब बिहार की अनुमानित स्थानीय नाप पर है।")
    for name, weight, bag in products:
        if weight:
            bags = weight / bag
            purchase = bags.to_integral_value(rounding=ROUND_CEILING)
            lines.append(f"{name}: {weight:.2f} किलो (लगभग {bags:.2f} बोरा, {bag} किलो वाला)। खरीदने हों तो {purchase} पूरे बोरे।")
    return "\n".join(lines)


# ==========================================
# 3. LANGGRAPH NODES
# ==========================================
def normalize_input_node(state: FarmerState) -> dict:
    if state.get("audio_path"):
        with OpenAI(api_key=openai_key(), timeout=60) as client, Path(state["audio_path"]).open("rb") as audio:
            transcript = client.audio.transcriptions.create(model="gpt-4o-mini-transcribe", file=audio).text
        return {"messages": [HumanMessage(content=transcript)], "audio_path": None}
    return {}


def route_and_extract_node(state: FarmerState) -> dict:
    """Detects intent, merges slots with memory, and checks what's missing."""
    # If user sent an image, route straight to disease detection
    if state.get("image_path") or state.get("video_path"):
        return {"intent": "disease", "missing_slots": []}

    structured_llm = model().with_structured_output(RouterOutput)
    extracted: RouterOutput = structured_llm.invoke([
        SystemMessage(content=(
            "Extract intent (disease, fertilizer, pesticide, general) and any mentioned "
            "crop, land_area, unit, or pest_or_disease from the latest user message. "
            f"Pending intent: {state.get('intent') if state.get('missing_slots') else None}. "
            "Keep pending intent when answering a follow-up. Dhan/धान means paddy; gehun means wheat. "
            "Return grade only if specified. For rdf_profile use improved_or_hybrid, upland_early, "
            "direct_seeded_improved, direct_seeded_aromatic, irrigated_timely, irrigated_late, or rainfed "
            "if the farmer explicitly mentions matching conditions. If conditions are given that match none, "
            "describe them in rdf_profile. Leave unspecified fields null. Only extract nitrogen_percent "
            "when the farmer explicitly gives a percentage adjustment from their Soil Health Card. "
            "Extract soil_n, soil_p or soil_k as low, medium or high only when the farmer gives a reading "
            "for that nutrient. Recognize N/nitrogen/नाइट्रोजन, P/phosphorus/फॉस्फोरस and "
            "K/potassium/potash/पोटाश. A reply like 'N low, P high' is fertilizer intent."
            f" Previous fertilizer calculation exists: {bool(state.get('last_fertilizer_slots'))}."
        )),
        *state["messages"],
    ])

    slots = dict(state.get("slots") or {}) if extracted.intent == state.get("intent") else {}
    soil = {key: getattr(extracted, key) for key in SOIL_NUTRIENTS if getattr(extracted, key) is not None}
    soil_followup = (soil or extracted.nitrogen_percent is not None) and not any(
        (extracted.crop, extracted.land_area, extracted.unit)
    )
    intent = extracted.intent
    if soil_followup and state.get("last_fertilizer_slots") and not slots:
        intent = "fertilizer"
        slots = dict(state["last_fertilizer_slots"])
    slots.update(soil)
    if extracted.land_area is not None and extracted.unit is None:
        slots.pop("unit", None)
    if extracted.crop and extracted.crop != slots.get("crop"):
        slots.pop("rdf_profile", None)
    for field in ["crop", "land_area", "unit", "pest_or_disease", "grade", "rdf_profile", "nitrogen_percent"]:
        val = getattr(extracted, field)
        if val is not None:
            slots[field] = val

    missing = []
    if extracted.intent == "disease" and not (state.get("image_path") or state.get("video_path")):
        missing.append("clear crop photo")
    elif intent == "fertilizer":
        for req in ["crop", "land_area", "unit"]:
            if not slots.get(req):
                missing.append(req)
    elif extracted.intent == "pesticide":
        for req in ["crop", "pest_or_disease", "land_area"]:
            if not slots.get(req):
                missing.append(req)

    return {"intent": intent, "slots": slots, "missing_slots": missing}


def ask_followup_node(state: FarmerState) -> dict:
    labels = {
        "crop": "फसल का नाम", "land_area": "खेत का रकबा",
        "unit": "नाप की इकाई (डिसमिल, कट्ठा, बीघा या एकड़)",
        "pest_or_disease": "कीट या बीमारी का नाम",
        "clear crop photo": "फसल की साफ़ तस्वीर",
    }
    missing = " और ".join(labels[key] for key in state["missing_slots"])
    reply = f"कृपया {missing} बता दीजिएगा?"
    return {"messages": [AIMessage(content=reply)], "reply_text": reply}


def disease_node(state: FarmerState) -> dict:
    if state.get("video_path"):
        with TemporaryDirectory() as directory:
            target = Path(directory)
            subprocess.run(
                [get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-i", state["video_path"],
                 "-an", "-vf", "fps=1/3:start_time=0:round=up,scale=1024:1024:force_original_aspect_ratio=decrease",
                 "-frames:v", "8", str(target / "frame-%02d.jpg")],
                capture_output=True, check=True, timeout=30,
            )
            media = [encode_file_to_media_block(path) for path in sorted(target.glob("frame-*.jpg"))]
    else:
        media = [encode_file_to_media_block(state["image_path"])]
    if not media:
        return {"tool_result": "कृपया साफ़ फोटो या छोटा वीडियो भेजें।"}
    msg = HumanMessage(content=[
        {"type": "text", "text": (
            "You are an Indian plant pathologist. Identify the crop and likely disease in these images. "
            "Give: 1) Crop & Disease name, 2) Confidence % (if <70%, say photo is unclear), "
            "3) 2-3 safe, standard Indian treatment steps."
        )},
        *media,
    ])
    diagnosis = model().invoke([msg]).text
    return {"tool_result": diagnosis, "image_path": None}


def fertilizer_node(state: FarmerState) -> dict:
    s = state["slots"]
    result = compute_fertilizer_bags(
        s["crop"], s["land_area"], s["unit"], s.get("grade", "DAP"),
        s.get("rdf_profile"), s.get("nitrogen_percent", 0),
        {key: s[key] for key in SOIL_NUTRIENTS if key in s},
    )
    return {"tool_result": result}


def pesticide_node(state: FarmerState) -> dict:
    return {"tool_result": "इस फसल और कीट के लिए मंज़ूर दवा की पुष्टि नहीं मिली। अपने नज़दीकी कृषि विज्ञान केंद्र (KVK) से पूछिए।"}


def format_response_node(state: FarmerState) -> dict:
    if state["intent"] == "fertilizer":
        lines = state["tool_result"].splitlines()
        lines.append("अगर Soil Health Card है, तो अगली बार बताइए कौन-सा पोषक तत्व कम या अधिक है (जैसे नाइट्रोजन कम, फॉस्फोरस अधिक)। कम होने पर 25% बढ़ाएँगे और अधिक होने पर 25% घटाएँगे।")
        reply = "\n".join(f"- {line}" for line in lines)
        return {"messages": [AIMessage(content=reply)], "reply_text": reply, "slots": {},
                "last_fertilizer_slots": dict(state["slots"])}
    safety = (
        "Include brief spray safety tips (morning/evening spray, mask/gloves, waiting period)."
        if state["intent"] in ("disease", "pesticide") else ""
    )
    resp = model().invoke([
        SystemMessage(content=(
            "Convert the verified agricultural data below into a short, bulleted reply "
            f"in simple conversational Hindi for a Bihar farmer. Do not change any numbers. {safety}\n\n"
            f"Data: {state.get('tool_result') or 'Answer the farmer politely in Hindi.'}"
        )),
        *state["messages"],
    ])
    return {
        "messages": [AIMessage(content=resp.text)],
        "reply_text": resp.text,
        "slots": {},  # Reset slots after completing a full answer
    }


# ==========================================
# 4. BUILD GRAPH
# ==========================================
def decide_next(state: FarmerState) -> str:
    if state["missing_slots"]:
        return "ask_followup"
    return {
        "disease": "disease_node",
        "fertilizer": "fertilizer_node",
        "pesticide": "pesticide_node",
    }.get(state["intent"], "format_response")


builder = StateGraph(FarmerState)
for name, fn in [
    ("normalize_input", normalize_input_node),
    ("route_and_extract", route_and_extract_node),
    ("ask_followup", ask_followup_node),
    ("disease_node", disease_node),
    ("fertilizer_node", fertilizer_node),
    ("pesticide_node", pesticide_node),
    ("format_response", format_response_node),
]:
    builder.add_node(name, fn)

builder.add_edge(START, "normalize_input")
builder.add_edge("normalize_input", "route_and_extract")
builder.add_conditional_edges("route_and_extract", decide_next, {
    "ask_followup": "ask_followup",
    "disease_node": "disease_node",
    "fertilizer_node": "fertilizer_node",
    "pesticide_node": "pesticide_node",
    "format_response": "format_response",
})
builder.add_edge("ask_followup", END)
builder.add_edge("disease_node", "format_response")
builder.add_edge("fertilizer_node", "format_response")
builder.add_edge("pesticide_node", "format_response")
builder.add_edge("format_response", END)

app = builder.compile(checkpointer=InMemorySaver())


def run_turn(text="", *, thread_id, media_path=None, media_kind=None):
    payload = {"messages": [], "image_path": None, "audio_path": None, "video_path": None, "tool_result": None}
    if media_path:
        path = Path(media_path).expanduser()
        mime, _ = mimetypes.guess_type(path)
        if media_kind not in {"image", "audio", "video"} or not mime or not mime.startswith(media_kind + "/"):
            raise ValueError("File type does not match the selected input.")
        if not path.is_file() or path.stat().st_size > 12 * 1024 * 1024:
            raise ValueError("Choose an existing file of 12 MB or less.")
        payload[f"{media_kind}_path"] = str(path.resolve())
    if text.strip():
        payload["messages"] = [HumanMessage(content=text.strip())]
    elif media_kind in {"image", "video"}:
        payload["messages"] = [HumanMessage(content=f"Check this crop {media_kind}.")]
    elif not media_path:
        raise ValueError("Enter a message or attach a file.")
    return app.invoke(payload, config={"configurable": {"thread_id": thread_id}})["reply_text"]


def request_error(exc):
    if isinstance(exc, MissingOpenAIKey):
        return "Set OPENAI_API_KEY in .env and restart the app."
    if isinstance(exc, AuthenticationError):
        return "OpenAI rejected OPENAI_API_KEY. Check .env and restart the app."
    if isinstance(exc, ValueError):
        return "Check the message or attachment."
    return f"Request failed ({type(exc).__name__}). Check the API configuration and connection."


if __name__ == "__main__":
    from uuid import uuid4

    thread_id = uuid4().hex
    print("Bihar Farmer Supporter | text, image: path, audio: path, video: path | exit to quit")
    while True:
        try:
            entry = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if entry.casefold() in {"exit", "quit"}:
            break
        if not entry:
            continue
        kind, separator, path = entry.partition(":")
        try:
            if separator and kind.casefold() in {"image", "audio", "video"}:
                reply = run_turn(thread_id=thread_id, media_kind=kind.casefold(), media_path=path.strip())
            else:
                reply = run_turn(entry, thread_id=thread_id)
            print(reply)
        except Exception as exc:
            print(request_error(exc))
