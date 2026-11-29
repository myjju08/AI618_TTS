"""Live Qwen3-TTS generation, Whisper WER, and emotion2vec scoring.

Heavy packages are imported only when LiveEvaluator is constructed, so replay
works in a clean Python environment.
"""

import hashlib
import json
import random
import re
from pathlib import Path

TARGET_LABEL = {"anger": "angry", "happiness": "happy", "sadness": "sad"}


def word_error_rate(reference, hypothesis):
    """Original lowercase alphanumeric token Levenshtein WER, rounded to 4 places."""
    left = re.findall(r"[a-z0-9]+", reference.lower())
    right = re.findall(r"[a-z0-9]+", hypothesis.lower())
    row = list(range(len(right) + 1))
    for i, token in enumerate(left, 1):
        next_row = [i]
        for j, other in enumerate(right, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1,
                                row[j - 1] + (token != other)))
        row = next_row
    return round(row[-1] / max(len(left), 1), 4)


def score_row(target_probability, wer, wpm):
    """Fitness used by the completed GA10 search; higher is better."""
    penalty = (1.5 * max(0.0, wer - 0.05)
               + max(0.0, wpm - 230) / 120
               + max(0.0, 100 - wpm) / 100)
    return round(target_probability - penalty, 6)


class LiveEvaluator:
    """Generate one waveform per (utterance, instruction, seed), then score it."""

    def __init__(self, output_dir, tts_model, ser_model, asr_model, device="cuda:0", seed=2027):
        import numpy as np
        import soundfile as sf
        import torch
        import torchaudio
        from funasr import AutoModel
        from qwen_tts import Qwen3TTSModel
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.np, self.sf, self.torch, self.torchaudio = np, sf, torch, torchaudio
        self.seed = seed
        self.output_dir = Path(output_dir)
        self.audio_dir = self.output_dir / "audio"
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.trace_path = self.output_dir / "live_scores.jsonl"
        self.cache = {}
        if self.trace_path.exists():
            for line in self.trace_path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.cache[(row["id"], row["instruction"], row["seed"])] = row
        self.tts = Qwen3TTSModel.from_pretrained(
            tts_model, device_map=device,
            dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
            attn_implementation="sdpa")
        self.ser = AutoModel(model=ser_model, hub="ms", device="cpu", disable_update=True)
        self.asr_processor = AutoProcessor.from_pretrained(asr_model)
        self.asr = AutoModelForSpeechSeq2Seq.from_pretrained(asr_model).to("cpu").eval()

    def score(self, case, instruction):
        if "text" not in case:
            raise ValueError("Live evaluation requires MELD utterance text")
        key = (case["id"], instruction, self.seed)
        if key in self.cache:
            return self.cache[key]
        digest = hashlib.sha256(f"{case['id']}|{instruction}|{self.seed}".encode()).hexdigest()[:16]
        path = self.audio_dir / f"{case['id']}_{digest}.wav"
        if not path.exists():
            random.seed(self.seed)
            self.np.random.seed(self.seed)
            self.torch.manual_seed(self.seed)
            if self.torch.cuda.is_available():
                self.torch.cuda.manual_seed_all(self.seed)
            waves, sample_rate = self.tts.generate_custom_voice(
                text=case["text"], language="English", speaker="Ryan", instruct=instruction)
            self.sf.write(path, waves[0], sample_rate, subtype="PCM_16")
        wave, sample_rate = self.sf.read(path, dtype="float32")
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        duration = len(wave) / sample_rate
        if duration <= 0:
            raise ValueError(f"Empty audio: {path}")
        sample16 = (self.torchaudio.functional.resample(self.torch.from_numpy(wave),
                                                       sample_rate, 16000)
                    if sample_rate != 16000 else self.torch.from_numpy(wave))
        asr_input = self.asr_processor(sample16.numpy(), sampling_rate=16000,
                                       return_tensors="pt")
        with self.torch.inference_mode():
            tokens = self.asr.generate(asr_input.input_features.to(self.asr.device),
                                       max_new_tokens=128)
        transcript = self.asr_processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
        wer = word_error_rate(case["text"], transcript)
        result = self.ser.generate(str(path), granularity="utterance",
                                   extract_embedding=False)[0]
        probabilities = {label.split("/")[-1]: float(probability)
                         for label, probability in zip(result["labels"], result["scores"])}
        target_probability = probabilities.get(TARGET_LABEL[case["emotion"]], 0.0)
        wpm = 60 * len(case["text"].split()) / duration
        row = {"id": case["id"], "instruction": instruction, "seed": self.seed,
               "split": case["split"], "target": case["emotion"], "audio": str(path),
               "transcript": transcript, "emotion2vec_target_prob": target_probability,
               "wer": wer, "wpm": round(wpm, 2),
               "score": score_row(target_probability, wer, wpm)}
        with self.trace_path.open("a") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.cache[key] = row
        return row
