
import torch
import torchaudio
import whisper
import numpy as np
# from transformers import Wav2Vec2Processor, Wav2Vec2ConformerForCTC
from config import STT_MODEL, HF_TOKEN



# processor = Wav2Vec2Processor.from_pretrained(
#     STT_MODEL,
#     token=HF_TOKEN,
#     trust_remote_code=True
# )
# model = Wav2Vec2ConformerForCTC.from_pretrained(
#     STT_MODEL,
#     token=HF_TOKEN, 
#     trust_remote_code=True,
# ).to(device)

# model.eval()

# using # STT_MODEL = "ai4bharat/indic-conformer-600m-multilingual" but error prone
# def speech_to_text(audio_path: str) -> str:
#     """
#     Transcribe audio using .
#     Supports Hindi, Punjabi, Tamil, Bengali, code-mixed, etc. automatically.
#     """
#     # Load audio in HF-recommended format (torchaudio.load)
#     speech, sr = torchaudio.load(audio_path)

#     # Model expects 16k audio – resample if needed
#     if sr != 16000:
#         resampler = torchaudio.transforms.Resample(sr, 16000)
#         speech = resampler(speech)
#         sr = 16000

#     # Convert to mono (required)
#     if speech.shape[0] > 1:
#         speech = torch.mean(speech, dim=0, keepdim=True)

#     # Convert to torch tensor
#     inputs = processor(
#         speech.squeeze(),
#         sampling_rate=16000,
#         return_tensors="pt"
#     )
#     with torch.no_grad():
#         logits = model(inputs.input_values.to(device)).logits

#     predicted_ids = torch.argmax(logits, dim=-1)

#     # Decode IDs → text
#     transcription = processor.batch_decode(predicted_ids)[0]

#     return transcription.strip()
_device = "cuda" if torch.cuda.is_available() else "cpu"
model = whisper.load_model(
    STT_MODEL, 
    device=_device
)
def speech_to_text(audio_path: str) -> str:
    """
    Transcribe audio using Whisper-small.
    Auto-detects language.
    Works for Hindi, Marathi, Bengali, Punjabi, Tamil, Telugu, Gujarati, Kannada, Malayalam,
    English, and mixed-language audio.
    """

    # Whisper prefers 16-bit PCM WAV, but supports most formats internally.
    # Using Whisper’s built-in audio loading:
    result = model.transcribe(
        audio_path,
        fp16=(_device == "cuda"),  # use fp16 only on GPU
        language=None,            # auto-detect language
        temperature=0.1           # stable output
    )

    return result["text"].strip()