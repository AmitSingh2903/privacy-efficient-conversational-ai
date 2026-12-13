import numpy as np
from scipy.signal import butter, sosfilt
from scipy.fft import rfft, irfft
import soundfile as sf

SR = 16000
AUDIO_DIM = 24


def read(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim != 1 or sr % SR:
        raise ValueError("Expected one channel with integer 16 kHz ratio")
    if sr != SR:
        x = sosfilt(butter(6, 7400, fs=sr, output="sos"), x)[::sr//SR]
    return x.astype("float32")


def corrupt(mono, snr, seed, recording=None, hz=20):
    # Scale on completed feature frames. Silent frames remain silent. This is
    # controlled signal-dependent corruption, not stationary background noise.
    rng = np.random.default_rng(seed)
    if recording is None:
        noise = rng.standard_normal(len(mono), dtype=np.float32)
    else:
        raw = read(recording)
        noise = np.resize(np.roll(raw, rng.integers(len(raw))), len(mono))
    def power(x):
        return float(np.mean(x*x, dtype=np.float64))
    if not power(mono) or not power(noise):
        raise ValueError("SNR undefined on silence")
    step = SR//hz
    starts = np.arange(0, len(mono), step)
    a = np.add.reduceat(mono.astype(float)**2, starts)
    b = np.add.reduceat(noise.astype(float)**2, starts)
    if ((b == 0) & (a > 0)).any():
        raise ValueError("Silent noise block")
    scaled = noise * np.repeat(np.sqrt(a/b.clip(1e-25) * 10**(-snr/10)), step)[:len(mono)]
    # Floating point throughout. No waveform normalization or integer saturation.
    return (mono + scaled).astype("float32"), 10*np.log10(power(mono)/power(scaled))


def acoustic(wave, hz=20):
    frames = wave[:len(wave)//(SR//hz)*(SR//hz)].reshape(-1, SR//hz)
    energy = np.log(1e-9 + (frames**2).mean(1))
    spectrum = abs(rfft(frames * np.hanning(frames.shape[1]).astype("float32"), 1024))**2
    edges = 700*(10**(np.linspace(0, 2595*np.log10(1+8000/700), 18)/2595)-1)
    freq = np.linspace(0, 8000, spectrum.shape[1])
    bank = np.array([np.maximum(0, np.minimum((freq-a)/(b-a), (c-freq)/(c-b)))
                     for a, b, c in zip(edges, edges[1:], edges[2:])], dtype="float32")
    mel = np.log(1e-8 + spectrum @ bank.T)
    diff = np.diff(mel, axis=0, prepend=mel[:1])
    flux = np.maximum(diff, 0).mean(1)
    centered = frames - frames.mean(1, keepdims=True)
    corr = irfft(abs(rfft(centered, 2048))**2)
    lag = corr[:, 40:229].argmax(1) + 40
    conf = corr[np.arange(len(lag)), lag] / (corr[:, 0] + 1e-8)
    voice = (energy > -11) & (conf > 0.30)
    pitch = np.where(voice, SR/lag, 0)
    delta = np.diff(pitch, prepend=0)
    delta[(pitch == 0) | (np.roll(pitch, 1) == 0)] = 0
    idx = np.arange(len(voice))
    run = (idx - np.maximum.accumulate(np.where(voice != np.roll(voice, 1), idx, 0)) + 1)/hz
    return np.column_stack([energy, pitch, delta, conf, voice, flux, run*voice,
                            run*~voice, mel]).astype("float32")
