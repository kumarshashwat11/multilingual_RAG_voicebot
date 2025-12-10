
from transformers import  AutoTokenizer, AutoModelForSeq2SeqLM
from config import TRANSLATION_MODEL, HF_TOKEN
import langdetect
import torch

# Cache models
_tokenizer = None
_model = None

# Mapping from langdetect codes → IndicTrans2 codes
INDIC_TRANS_CODE = {
    "hi": "hin_Deva",
    "pa": "pan_Guru",
    "bn": "ben_Beng",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "mr": "mar_Deva",
    "gu": "guj_Gujr",
    "kn": "kan_Knda",
    "ml": "mal_Mlym",
    "or": "ory_Orya",
    "as": "asm_Beng",
    "en": "eng_Latn",
}
def load_model():
    global _tokenizer, _model

    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(
            TRANSLATION_MODEL,
            trust_remote_code=True,
            token=HF_TOKEN
        )

        _model = AutoModelForSeq2SeqLM.from_pretrained(
            TRANSLATION_MODEL,
            trust_remote_code=True,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            token=HF_TOKEN
        )

    return _tokenizer, _model

# def detect_language(text: str) -> str:
#     try:
#         return langdetect.detect(text)
#     except:
#         return "en"

def translate(text: str, src_lang: str, tgt_lang: str = "en") -> str:
    if not isinstance(text, str):
        text = str(text)
    if not text.strip() or src_lang == tgt_lang:
        return text

    tokenizer, model = load_model()

    # IndicTrans2 uses src_lang/tgt_lang codes like "hin_Deva", "eng_Latn"
    
    src_code = INDIC_TRANS_CODE.get(src_lang, "eng_Latn")
    tgt_code = INDIC_TRANS_CODE.get(tgt_lang, "eng_Latn")

    # THIS IS THE CRUCIAL PART: Prefix with <2src> <2tgt>
    prefixed_text = text.strip #f"<2{tgt_code[:3].lower()}> <2{src_code[:3].lower()}> {text.strip()}"
    #  prefixed_text = f"<2{tgt_code}> {text.strip()}"

    inputs = tokenizer(
        prefixed_text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    ).to(model.device)

    with torch.no_grad():
            output_tokens = model.generate(
                **inputs,
                forced_bos_token_id=tokenizer.lang_code_to_id[tgt_code],  # Auto-select correct BOS
                max_length=512,
                num_beams=5,
                early_stopping=True
            )

    translated = tokenizer.decode(output_tokens[0], skip_special_tokens=True)
    return translated.strip()    
        

def generate_in_vernacular(text: str, lang: str = "hi") -> str:
    # English → Indic (final response)
    return translate(text, src_lang="hi", tgt_lang=lang)