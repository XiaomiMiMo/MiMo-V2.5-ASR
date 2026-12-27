import unittest

import torch

from src.mimo_audio.process_speechdata import StreamingInputSegment


def tokenize(text, **kwargs):
    ids = {"<|sostm|>": 11, "<|eot|>": 12, "<|eostm|>": 13, "hello": 14}
    return {"input_ids": torch.tensor([[ids[text]]])}


class StreamingSegmentTests(unittest.TestCase):
    def test_call_arguments_apply_to_all_segments(self):
        audio = torch.tensor([1, 2, 3, 4])
        for prompt in ({"text": "hello"}, {"tokenized_text": torch.tensor([14])}):
            with self.subTest(prompt=prompt):
                segment = StreamingInputSegment(audio=audio, text_zeroemb_idx=99, **prompt)
                tokens = segment.to_input_id(tokenize, group_size=2, audio_channels=2)
                self.assertEqual(tuple(tokens.shape), (3, 10))
                self.assertEqual(tokens[0].tolist(), [11, -100, 14, -100, 12, -100, 99, -100, 13, -100])
                self.assertEqual(tokens[1:, 6:8].tolist(), [[1, 3], [2, 4]])

    def test_explicit_grouping_is_used_for_splitting_and_packing(self):
        segment = StreamingInputSegment(
            text="hello", audio=torch.arange(24), audio_segment_size=1,
            tokenizer=tokenize, group_size=2, audio_channels=2,
        )
        tokens = segment.to_input_id(tokenize, group_size=4, audio_channels=3)
        self.assertEqual(tuple(tokens.shape), (4, 24))
        self.assertEqual(tokens[1:, 12:20].T.reshape(-1).tolist(), list(range(24)))
