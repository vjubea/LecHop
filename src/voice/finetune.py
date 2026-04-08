"""
Fine-tune Whisper Tiny on Carleton voice clips in data/audio/.

Uses metadata.csv (file_name, transcription) + .m4a files. Decoding uses the
bundled ffmpeg from imageio-ffmpeg (no system ffmpeg required).

Run from repo root:
    .venv/bin/python whisper/finetune_whisper.py
"""
from __future__ import annotations

import io
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import imageio_ffmpeg
import torch
from dataclasses import dataclass
from typing import Any, Dict, List, Union

from datasets import Dataset, Audio, load_dataset
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)

ROOT = Path(__file__).resolve().parent.parent.parent   # project root (src/voice/ is two levels down)
AUDIO_DIR = ROOT / "data" / "audio"


def load_audio_16k_mono(path: str) -> np.ndarray:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-nostdin",
        "-threads",
        "0",
        "-i",
        path,
        "-f",
        "wav",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    data, sr = sf.read(io.BytesIO(proc.stdout))
    if sr != 16000:
        raise ValueError(f"Expected 16 kHz wav from ffmpeg, got {sr}")
    # mono float32 [-1, 1]
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data.astype(np.float32)


def build_carleton_dataset() -> Dataset:
    """Load rows from metadata.csv; skip missing files (e.g. gaps in numbering)."""
    meta_path = AUDIO_DIR / "metadata.csv"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing {meta_path}")

    df = pd.read_csv(meta_path)
    rows: list[dict] = []
    for _, r in df.iterrows():
        fn = str(r["file_name"]).strip()
        if not fn or fn.startswith("."):
            continue
        fp = AUDIO_DIR / fn
        if not fp.is_file():
            print(f"  [skip] missing file: {fn}")
            continue
        text = str(r["transcription"]).strip()
        if not text:
            continue
        arr = load_audio_16k_mono(str(fp))
        rows.append(
            {
                "audio": {"array": arr, "sampling_rate": 16000},
                "transcription": text,
            }
        )

    if not rows:
        raise RuntimeError("No audio rows loaded — check carleton_audio/ and metadata.csv")

    print(f"Loaded {len(rows)} clips from {AUDIO_DIR}")
    # Do not cast to datasets.Audio() — recent `datasets` versions require
    # torchcodec for that path, which is brittle on some GPU stacks.
    return Dataset.from_list(rows)


# ---------------------------------------------------------------------------
# Fallback: HuggingFace audiofolder (needs torchcodec + working FFmpeg stack)
# ---------------------------------------------------------------------------
def try_audiofolder() -> Dataset | None:
    try:
        ds = load_dataset(
            "audiofolder", data_dir=str(AUDIO_DIR), split="train"
        )
        ds = ds.cast_column("audio", Audio(sampling_rate=16000))
        return ds
    except Exception as e:
        print(f"audiofolder load failed ({type(e).__name__}), using ffmpeg decode path.")
        return None


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def main() -> None:
    print("Loading dataset...")
    dataset = try_audiofolder()
    if dataset is None:
        dataset = build_carleton_dataset()

    processor = WhisperProcessor.from_pretrained(
        "openai/whisper-tiny", language="English", task="transcribe"
    )
    model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny")
    model.config.use_cache = False

    def prepare_dataset(batch):
        audio = batch["audio"]
        batch["input_features"] = processor.feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"]
        ).input_features[0]
        batch["labels"] = processor.tokenizer(batch["transcription"]).input_ids
        return batch

    print("Processing audio spectrograms... (may take a minute)")
    processed_dataset = dataset.map(
        prepare_dataset,
        remove_columns=dataset.column_names,
        batched=False,
    )

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
    use_fp16 = torch.cuda.is_available()
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(ROOT / "models" / "whisper-tiny-carleton"),
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=1e-5,
        warmup_steps=10,
        max_steps=150,
        fp16=use_fp16,
        bf16=False,
        eval_strategy="no",
        save_strategy="steps",
        save_steps=50,
        logging_steps=10,
        predict_with_generate=True,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=processed_dataset,
        data_collator=data_collator,
    )

    print(f"Device: {'CUDA fp16' if use_fp16 else 'CPU fp32'}")
    print("Starting fine-tuning...")
    trainer.train()

    out_dir = ROOT / "models" / "whisper-tiny-carleton-final"
    print(f"Saving to {out_dir}...")
    trainer.save_model(str(out_dir))
    processor.save_pretrained(str(out_dir))
    print("Done.")


if __name__ == "__main__":
    main()
