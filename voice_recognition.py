from transformers import WhisperProcessor, WhisperForConditionalGeneration
from datasets import load_dataset
import pyaudio
import numpy as np
import requests

processor = WhisperProcessor.from_pretrained("./whisper-tiny-carleton-final")
model = WhisperForConditionalGeneration.from_pretrained("./whisper-tiny-carleton-final")
model.config.forced_decoder_ids = None

def recordAudio():
    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16,
                    rate=16000,
                    channels=1,
                    input=True,
                    frames_per_buffer=1024)
    print('RECORDING NOW.....')
    frames = []
    for i in range(0, int(16000/1024*5)):
        raw_data = stream.read(1024)
        frames.append(raw_data)
    stream.stop_stream()
    stream.close()
    p.terminate()
    
    audio_bytes = b''.join(frames)
    audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

    return audio_np

def transcribeAudio(sample):
    inputs = processor(sample, 
                        sampling_rate=16000, 
                        return_tensors="pt", 
                        return_attention_mask=True)
    predicted_ids = model.generate(inputs.input_features,
                                attention_mask=inputs.attention_mask,
                                language='english')
    transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)
    return transcription

def main():
    sample = recordAudio()
    
    # 1. Get the transcription (which is a list)
    transcription_list = transcribeAudio(sample)
    
    # 2. Extract the first item and strip any extra whitespace
    transcription_text = transcription_list[0].strip()
    print(f"TRANSCRIBED AUDIO: '{transcription_text}'")

    # 3. Send the clean string to the API
    response = requests.post("http://localhost:5001/parse", json={"query": transcription_text})
    
    # 4. Better error handling! Check the status code before parsing JSON
    if response.status_code == 200:
        print("\nAPI Response:")
        print(response.json())
    else:
        print(f"\nAPI Error ({response.status_code}):")
        print(response.text) # Prints the actual error message instead of crashing

if __name__ == '__main__':
    main()
