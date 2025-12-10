from transformers import AutoTokenizer
import soundfile as sf
# import tempfile
from config import TTS_MODEL, HF_TOKEN
import torch
from parler_tts import ParlerTTSForConditionalGeneration


model = ParlerTTSForConditionalGeneration.from_pretrained("ai4bharat/indic-parler-tts")
tokenizer = AutoTokenizer.from_pretrained("ai4bharat/indic-parler-tts")
description_tokenizer = AutoTokenizer.from_pretrained("ai4bharat/indic-parler-tts")

SPEAKER_DESC = {
    "hi": "a young female hindi speaker with clear voice",
    "pa": "a middle-aged male punjabi speaker",
    "bn": "a female bengali speaker with soft tone",
    "ta": "a young male tamil speaker",
    "te": "a female telugu speaker with neutral accent",
    "mr": "a male marathi speaker",
    "gu": "a female gujarati speaker",
    "kn": "a male kannada speaker",
    "ml": "a female malayalam speaker",
    "en": "a young female indian english speaker"
}
def text_to_speech(text, output_path="output.wav", lang="hi"):
 
    if not isinstance(text, str):
        text = str(text)
    if not text.strip():
        text = "क्षमा करें, कुछ समझ नहीं आया।"  # fallback silent case
    description = SPEAKER_DESC.get(lang, SPEAKER_DESC["hi"])  # fallback to Hindi
    desc_inputs = description_tokenizer(
        description, return_tensors="pt"
    ).to(model.device)

    prompt_inputs = tokenizer(
        text, return_tensors="pt"
    ).to(model.device)
 

    

    # Generate audio
    with torch.no_grad():
        output = model.generate(
            input_ids=desc_inputs.input_ids,
            attention_mask=desc_inputs.attention_mask,

            prompt_input_ids=prompt_inputs.input_ids,
            prompt_attention_mask=prompt_inputs.attention_mask,
            
            
            do_sample=True,
            temperature=0.8,  # Adjust for variety (0.7-1.0)
            num_beams=1,      # Faster inference
            max_new_tokens=1500  # Limit for short responses
        )

    # Decode and save audio (24kHz WAV)
    audio_arr = output[0].cpu().numpy().squeeze()
    sf.write(output_path, audio_arr, samplerate=model.config.sampling_rate)  # Parler-TTS standard rate
    return output_path
    