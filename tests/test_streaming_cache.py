import unittest
from types import SimpleNamespace

import torch

from src.mimo_audio_tokenizer import MiMoAudioTokenizer, StreamingCache, StreamingConfig


class StreamingCacheTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = SimpleNamespace(
            config=SimpleNamespace(avg_pooler=1, stride_size=1, hop_length=1),
            encoder=SimpleNamespace(decode_vq=lambda codes: codes),
            decoder=lambda states, lengths: [
                part.T for part in states.split(lengths.tolist())
            ],
        )
        self.config = StreamingConfig(left_overlap=3, right_overlap=1)

    def decode(self, values, lengths, **kwargs):
        codes = torch.tensor(values, dtype=torch.float32).reshape(-1, 1)
        return MiMoAudioTokenizer.streaming_decode(
            self.tokenizer, codes, lengths, streaming_config=self.config, **kwargs
        )

    def test_omitted_cache_starts_an_independent_stream(self):
        _, first = self.decode([1, 2], [2])
        audio, second = self.decode([7, 8], [2], last_chunk=True)
        self.assertEqual(audio[0].tolist(), [[7, 8]])
        self.assertIsNot(first, second)

        resumed, _ = self.decode([3], [1], history_cache=first, last_chunk=True)
        self.assertEqual(resumed[0].tolist(), [[2, 3]])

    def test_cached_batch_preserves_input_lengths(self):
        cache = StreamingCache()
        self.decode([1, 2, 3], [1, 2], history_cache=cache)
        lengths = torch.tensor([2, 1])
        audio, returned = self.decode([4, 5, 6], lengths, history_cache=cache, last_chunk=True)
        self.assertIs(returned, cache)
        self.assertEqual(lengths.tolist(), [2, 1])
        self.assertEqual([item.tolist() for item in audio], [[[1, 4, 5]], [[3, 6]]])
