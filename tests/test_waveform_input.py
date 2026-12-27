import unittest
from types import SimpleNamespace

import torch

from src.mimo_audio.mimo_audio import MimoAudio


class WaveformInputTests(unittest.TestCase):
    def setUp(self):
        self.model = MimoAudio.__new__(MimoAudio)
        self.model.device = "cpu"
        self.model.mimo_audio_tokenizer = SimpleNamespace(
            config=SimpleNamespace(sampling_rate=100, nfft=8)
        )
        self.model.audio_channels = 1
        self.model.group_size = 1
        self.model.wav2mel = lambda wav: wav.unsqueeze(0)
        self.model.encode_batch = lambda input_features, input_lens: input_features.T

    def test_channel_first_tensors_are_chunked_in_time(self):
        mono = torch.arange(3100, dtype=torch.float32)
        for audio in (mono, mono[None], torch.stack([mono - 1, mono + 1])):
            with self.subTest(shape=audio.shape):
                result = self.model.preprocess_input(audio)
                torch.testing.assert_close(result, mono)

    def test_rejects_empty_or_batched_waveforms(self):
        for audio in (torch.empty(0), torch.empty(0, 100), torch.zeros(2, 1, 100)):
            with self.subTest(shape=audio.shape), self.assertRaises(ValueError):
                self.model.preprocess_input(audio)
