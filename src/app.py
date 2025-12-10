import gradio as gr
import tempfile
import os
import soundfile as sf
import numpy as np

from stt import speech_to_text
from tts import text_to_speech
import rag_chain





def process_audio(audio):
    sr, audio_array = audio

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, audio_array, sr, format='WAV')
        # tmp.write(audio)
        audio_path = tmp.name

    transcript = speech_to_text(audio_path)
    
    response_text = rag_chain.run_rag(transcript)
    
    output_audio = text_to_speech(response_text)
    
    contexts = "\n".join([doc.page_content[:200] for doc in rag_chain.compression_retriever.get_relevant_documents(transcript)[:3]])
    
    os.unlink(audio_path)
    return transcript, contexts, response_text, output_audio

demo = gr.Interface(
    fn=process_audio,
    inputs=gr.Audio(sources="microphone", type="numpy", label="Record your query (Hindi/English)"),
    outputs=[
        gr.Textbox(label="Transcript"),
        gr.Textbox(label="Retrieved Context"),
        gr.Textbox(label="Response"),
        gr.Audio(label="Audio Reply")
    ],
    title="Voicebot for Indian Govt Schemes",
    description="Speak in Hindi/English about Govt schemes",
    examples=None,  
    allow_flagging="never"  
)

if __name__ == "__main__":
    demo.launch(show_api=False, share=True)