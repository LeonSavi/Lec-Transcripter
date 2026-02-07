import whisper
import os
import ffmpeg
import nltk
from nltk.tokenize import sent_tokenize

from pathlib import Path
from typing import Generator,Iterable

import transformers
import torch

from pedalboard import Pedalboard, NoiseGate, Compressor, Gain, HighpassFilter, Limiter
from pedalboard.io import AudioFile
import noisereduce as nr
import soundfile as sf

from api import HF_TOKEN

import subprocess

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1" # faster download of models from hf: https://pypi.org/project/hf-transfer/

quantization_config = transformers.BitsAndBytesConfig(load_in_8bit=True,llm_int8_enable_fp32_cpu_offload=True)

MODEL = whisper.load_model("large-v3-turbo")
TRANSFORMER = transformers.pipeline(
    "text-generation",
    model='Qwen/Qwen2.5-1.5B-Instruct',
    # model_kwargs={"quantization_config": quantization_config},
    device_map="auto",
    token=HF_TOKEN
)

MAX_CHUNK = 512

ROOT = Path('audios')
ENHANCED_DIR = ROOT / 'enhanced'
ENHANCED_DIR.mkdir(parents=True, exist_ok=True)
TRANS_DIR = 'transcriptions' 


def restructure_lecture(chunks, topic = 'Transformers'):

    cleaned_text = []

    for chunk in chunks:

        SYSTEM_MESSAGE = f"""
            You are an academic editor.
            Rewrite the following lecture transcript on {topic} to be clear and professional.
            Do not add intro/outro text, just provide the cleaned transcript.
            """
        
        messages = [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": chunk},
        ]

        outputs = TRANSFORMER(
            messages,
            max_new_tokens=max(MAX_CHUNK,256),
        )

        clean_txt = outputs[0]["generated_text"][-1]['content'] # the answer

        cleaned_text.append(clean_txt)

    return '\n\n'.join(cleaned_text)


def get_wav(file: Path):

    command = [
        "ffmpeg",
        "-y",               # Overwrite if file exists
        "-i", str(file),    # Input
        "-ac", "2",         # Channels
        "-ar", "44100",     # Sample rate
        "-vn",              # No video
        str(file.with_suffix('.wav'))    # Output
    ]
    
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    


def audio_cleaner(audio_file: Path) -> Path:

    get_wav(audio_file)

    sr = 44100
    path_audio = str(audio_file.with_suffix('.wav'))
    with AudioFile(path_audio).resampled_to(sr) as f:
        audio = f.read(f.frames)

    reduced_noise = nr.reduce_noise(y=audio, sr=sr, stationary=True, prop_decrease=0.75)

    board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=80), 
        NoiseGate(threshold_db=-45, ratio=1.5, release_ms=400),
        Compressor(threshold_db=-24, ratio=4, attack_ms=10, release_ms=100),
        Gain(gain_db=3),
        Limiter(threshold_db=-1.0)
    ])

    effected = board(reduced_noise, sr)

    # .stem = no extension
    output_path = ENHANCED_DIR / f"enhanced_{audio_file.stem}.wav"
    
    with AudioFile(str(output_path), 'w', sr, effected.shape[0]) as f:
        f.write(effected)
    
    return output_path


def get_cleaned_files(root:str) -> Iterable:

    for i in ROOT.glob('*.mp4'):
        yield audio_cleaner(i)



def transcribe(file) -> Generator:

    result = MODEL.transcribe(str(file))
    
    return (file.name, result["text"])


def semantic_chunking(text, max_chunk_size=1000):
    """Split text at sentence boundaries while respecting size limits
    https://medium.com/@jonigl/using-ollama-with-python-a-simple-guide-0752369e1e55
    """
    sentences = sent_tokenize(text)
    chunks = []
    current_chunk = ""

    for sentence in sentences:
        if len(current_chunk + sentence) <= max_chunk_size:
            current_chunk += sentence + " "
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = sentence + " "

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks


if '__main__'==__name__:
    
    for cleaned_file in get_cleaned_files(ROOT):
        print('--TRANSCRIBING--')   
        filename, text = transcribe(cleaned_file)
        print('--CHUNKING--')   
        chunks = semantic_chunking(text,max_chunk_size=MAX_CHUNK)
        print('--TRANSFORMER--')   
        text = restructure_lecture(chunks)
        
        with open(TRANS_DIR + '/' +f"{cleaned_file.stem}.txt", "w") as f:
            f.write(text)

    
