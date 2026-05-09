from io import BytesIO
import numpy as np
import librosa
import torch
from pydub import AudioSegment

SAMPLE_RATE = 16000
DURATION = 1.0
TARGET_LENGTH = int(SAMPLE_RATE * DURATION)

N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 256


def load_audio(file_path: str) -> np.ndarray:
    audio_segment = AudioSegment.from_file(file_path)

    audio_segment = audio_segment.set_frame_rate(SAMPLE_RATE)
    audio_segment = audio_segment.set_channels(1)
    audio_segment = audio_segment.set_sample_width(2)  # 16-bit

    samples = np.array(audio_segment.get_array_of_samples()).astype(np.float32)

    # normalize int16 -> [-1, 1]
    samples = samples / 32768.0

    if len(samples) < TARGET_LENGTH:
        pad = TARGET_LENGTH - len(samples)
        samples = np.pad(samples, (0, pad), mode="constant")
    else:
        samples = samples[:TARGET_LENGTH]

    return samples


def extract_mel_spectrogram(audio: np.ndarray) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)

    return mel_db.astype(np.float32)


def preprocess_audio(file_path: str) -> torch.Tensor:
    audio = load_audio(file_path)
    mel = extract_mel_spectrogram(audio)

    mel = np.expand_dims(mel, axis=0)   # (1, n_mels, time)
    mel = np.expand_dims(mel, axis=0)   # (1, 1, n_mels, time)

    return torch.tensor(mel, dtype=torch.float32)

def load_full_audio(file_path: str) -> np.ndarray:
    audio_segment = AudioSegment.from_file(file_path)

    audio_segment = audio_segment.set_frame_rate(SAMPLE_RATE)
    audio_segment = audio_segment.set_channels(1)
    audio_segment = audio_segment.set_sample_width(2)

    samples = np.array(audio_segment.get_array_of_samples()).astype(np.float32)
    samples = samples / 32768.0

    return samples


def split_audio_into_segments(file_path: str):
    audio = load_full_audio(file_path)

    onset_frames = librosa.onset.onset_detect(
        y=audio,
        sr=SAMPLE_RATE,
        backtrack=True,
        units="samples"
    )

    if len(onset_frames) == 0:
        return [audio[:TARGET_LENGTH]]

    segments = []

    for i in range(len(onset_frames)):
        start = onset_frames[i]

        if i + 1 < len(onset_frames):
            end = onset_frames[i + 1]
        else:
            end = min(start + TARGET_LENGTH, len(audio))

        segment = audio[start:end]

        if len(segment) < int(0.2 * SAMPLE_RATE):
            continue

        if len(segment) < TARGET_LENGTH:
            segment = np.pad(segment, (0, TARGET_LENGTH - len(segment)), mode="constant")
        else:
            segment = segment[:TARGET_LENGTH]

        segments.append(segment)

    return segments


def preprocess_audio_array(audio: np.ndarray) -> torch.Tensor:
    if len(audio) < TARGET_LENGTH:
        audio = np.pad(audio, (0, TARGET_LENGTH - len(audio)), mode="constant")
    else:
        audio = audio[:TARGET_LENGTH]

    mel = extract_mel_spectrogram(audio)

    mel = np.expand_dims(mel, axis=0)
    mel = np.expand_dims(mel, axis=0)

    return torch.tensor(mel, dtype=torch.float32)


def load_full_audio(file_path: str) -> np.ndarray:
    audio_segment = AudioSegment.from_file(file_path)
    audio_segment = audio_segment.set_frame_rate(SAMPLE_RATE)
    audio_segment = audio_segment.set_channels(1)
    audio_segment = audio_segment.set_sample_width(2)

    samples = np.array(audio_segment.get_array_of_samples()).astype(np.float32)
    samples = samples / 32768.0

    return samples


def split_audio_into_segments(file_path: str):
    audio = load_full_audio(file_path)

    window_size = TARGET_LENGTH
    hop_size = int(0.8 * SAMPLE_RATE)

    segments = []

    for start in range(0, len(audio), hop_size):
        end = start + window_size
        segment = audio[start:end]

        if len(segment) < int(0.4 * SAMPLE_RATE):
            continue

        energy = np.sqrt(np.mean(segment ** 2))
        if energy < 0.01:
            continue

        if len(segment) < TARGET_LENGTH:
            segment = np.pad(segment, (0, TARGET_LENGTH - len(segment)), mode="constant")
        else:
            segment = segment[:TARGET_LENGTH]

        segments.append(segment)

    return segments


def preprocess_audio_array(audio: np.ndarray) -> torch.Tensor:
    if len(audio) < TARGET_LENGTH:
        audio = np.pad(audio, (0, TARGET_LENGTH - len(audio)), mode="constant")
    else:
        audio = audio[:TARGET_LENGTH]

    mel = extract_mel_spectrogram(audio)

    mel = np.expand_dims(mel, axis=0)
    mel = np.expand_dims(mel, axis=0)

    return torch.tensor(mel, dtype=torch.float32)