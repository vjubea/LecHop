from datasets import load_dataset, Audio
from transformers import WhisperProcessor, WhisperForConditionalGeneration, Seq2SeqTrainingArguments, Seq2SeqTrainer
import torch
from dataclasses import dataclass
from typing import Any, Dict, List, Union

# 1. Load the dataset using the audiofolder feature
print("Loading dataset...")
dataset = load_dataset("audiofolder", data_dir="./carleton_audio", split="train")

# Force 16kHz sampling rate
dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

# 2. Load the Processor and Model
processor = WhisperProcessor.from_pretrained("openai/whisper-tiny", language="English", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny")
model.config.use_cache = False

# 3. Pre-process the audio and text
def prepare_dataset(batch):
    audio = batch["audio"]
    batch["input_features"] = processor.feature_extractor(audio["array"], sampling_rate=audio["sampling_rate"]).input_features[0]
    batch["labels"] = processor.tokenizer(batch["transcription"]).input_ids
    return batch

print("Processing audio spectrograms... (This might take a minute)")
processed_dataset = dataset.map(prepare_dataset, remove_columns=dataset.column_names)

# 4. Data Collator (Handles padding for different length audio clips)
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # Replace padding with -100 to ignore loss correctly
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        
        # Strip BOS token
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch

data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

# 5. Training Configuration
training_args = Seq2SeqTrainingArguments(
    output_dir="./whisper-tiny-carleton",  
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,  # Simulates a batch size of 8
    learning_rate=1e-5,
    warmup_steps=10,
    max_steps=150, # 150 steps is a good starting point for an 80-sample dataset
    fp16=False, # Must be False for Mac CPU/MPS
    eval_strategy="no",
    save_strategy="steps",
    save_steps=50,
    logging_steps=10,
    predict_with_generate=True,
)

trainer = Seq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=processed_dataset,
    data_collator=data_collator,
)

# 6. Train and Save!
print("Starting Fine-Tuning...")
trainer.train()

print("Saving custom model...")
trainer.save_model("./whisper-tiny-carleton-final")
processor.save_pretrained("./whisper-tiny-carleton-final")
print("Done! Your model is ready.")