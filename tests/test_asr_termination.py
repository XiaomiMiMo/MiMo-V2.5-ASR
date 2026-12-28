import unittest
from unittest.mock import Mock

import torch

from src.mimo_audio.mimo_audio import MimoAudio, MiMoStopper


class AsrTerminationTest(unittest.TestCase):
    def test_keeps_last_text_group_unless_it_is_a_stop_token(self):
        model = MimoAudio.__new__(MimoAudio)
        model.audio_channels = 1
        model.group_size = 2
        model.im_end_idx = 99
        model.generate_kwargs = {}
        model.get_task_sampler = Mock(return_value={"global": None, "local": None})
        model.tokenizer = Mock(eos_token_id=98)
        model.tokenizer.decode.side_effect = lambda ids, **kw: ",".join(map(str, ids.tolist()))
        prompt = torch.zeros((2, 2), dtype=torch.long)
        for last, expected in [(8, "7,8"), (98, "7"), (99, "7")]:
            with self.subTest(last=last):
                stopper = MiMoStopper(group_size=2, audio_channels=1, stop_tokens=[98, 99])
                output = torch.tensor([[0, 0, 0, 0, 7, 0, 7, 0, last, 0, last, 0]])
                model.model = Mock()
                model.model.generate.return_value = output
                text = model.forward(prompt, stopping_criteria=[stopper], max_new_tokens=2)
                self.assertTrue(stopper(output, None).item())
                self.assertEqual(text, expected)
