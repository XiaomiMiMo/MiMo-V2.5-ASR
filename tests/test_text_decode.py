"""Small, offline checks for the ASR decode path."""

import unittest
from unittest.mock import patch

import torch
from transformers import GenerationConfig

from src.mimo_audio.modeling_mimo_audio import (
    MiMoAudioConfig,
    MiMoAudioForCausalLM,
    MiMoSampler,
)


class FixedSampler:
    def __init__(self, tokens):
        self.tokens = iter(tokens)

    def sample(self, scores, removed_tokens=None):
        return scores.new_tensor([next(self.tokens)], dtype=torch.long)


class TextDecodeTest(unittest.TestCase):
    def test_asr_argmax_without_sorting(self):
        sampler = MiMoSampler(do_sample=False, temperature=1.0, top_p=1.0)
        scores = torch.tensor([[2.0, 3.0, 3.0, -10.0], [1.0, 0.1, 0.0, 0.0]])
        with patch.object(torch, "sort", wraps=torch.sort) as sort:
            self.assertEqual(sampler.sample(scores).tolist(), [1, 0])
            sort.assert_not_called()
        self.assertEqual(sampler.sample(scores, removed_tokens=[0, 1]).tolist(), [2, 2])

    def test_greedy_sampler_respects_custom_processing(self):
        class SelectSmallest(MiMoSampler):
            def process(self, scores):
                return -scores

        sampler = SelectSmallest(do_sample=False, temperature=1.0, top_p=1.0)
        self.assertEqual(sampler.sample(torch.tensor([[0.5, 1.0]])).item(), 0)

    @torch.inference_mode()
    def test_cached_text_skips_speech_encoder_and_switches_back_for_audio(self):
        config = MiMoAudioConfig(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            intermediate_size=64,
            group_size=4,
            audio_channels=2,
            speech_vocab_size="33-17",
            speech_zeroemb_idx="32-16",
            delay_pattern="0-1",
            local_dim=32,
            local_layers=1,
            local_attn_heads=2,
            local_ffn_dim=64,
            input_local_layers=1,
            input_full_attention=True,
            sliding_window=None,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
        model = (
            MiMoAudioForCausalLM(
                config,
                dict(
                    model_name_or_path="",
                    sosp_idx=4,
                    eosp_idx=5,
                    sostm_idx=6,
                    eostm_idx=7,
                    eot_idx=8,
                    empty_idx=3,
                ),
            )
            .eval()
            .bfloat16()
        )
        # Text, audio and text in the prompt. Decode alternates back to audio.
        prompt = torch.tensor([[1, 32, 16], [3, 12, 4], [12, 32, 16]])
        encoded = prompt.repeat_interleave(4, dim=0).reshape(1, -1)
        local_calls = []
        decoder_inputs = []
        model.input_local_transformer.register_forward_hook(
            lambda *_: local_calls.append(1)
        )
        model.model.register_forward_pre_hook(
            lambda module, args, kwargs: decoder_inputs.append(
                kwargs["inputs_embeds"].clone()
            ),
            with_kwargs=True,
        )
        result = model.generate(
            encoded,
            GenerationConfig(
                max_length=7, pad_token_id=0, bos_token_id=1, eos_token_id=2
            ),
            global_sampler=FixedSampler([10, 3, 14, 15]),
            local_sampler=MiMoSampler(do_sample=False),
        )

        self.assertEqual(result[0, ::12].tolist(), [1, 3, 12, 10, 3, 14, 15])
        self.assertEqual(
            len(local_calls), 2
        )  # mixed prompt, then one generated audio group
        self.assertEqual(len(decoder_inputs), 4)
        channels = result.view(1, -1, 3).transpose(1, 2)
        for step in (1, 2, 3):
            start = (step + 2) * config.group_size
            expected = model._prepare_input_embeds(
                channels[:, :, start : start + config.group_size]
            )
            torch.testing.assert_close(decoder_inputs[step], expected, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
