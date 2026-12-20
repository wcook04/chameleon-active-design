"""Exercise the relay backend with synthetic encodings, logits, and weights."""

from contextlib import nullcontext
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts.last_word.relay_backend import RelayBackend, _score_paths


END = "<|im_end|>"
PROMPT = "CHAT|"
CONTEXT = (0, 1)
SENTINEL = (0, 6)
ROWS = {
    CONTEXT: [0.0, -1.0, 2.0, 0.5, 1.0, -2.0, 0.0, -3.0],
    CONTEXT + (2,): [-1.0, 0.0, -2.0, 2.0, -4.0, 0.5, 0.0, 1.0],
    CONTEXT + (2, 3): [-1.0, 0.0, -1.0, 0.5, 1.0, 0.0, -1.0, 2.0],
    CONTEXT + (4,): [1.0, -1.0, 0.5, 0.0, 1.0, -0.5, 0.0, 1.5],
    SENTINEL: [1.0, 0.0, -1.0, -2.0, -3.0, 0.0, 1.0, 2.0],
}


class ArrayTensor(np.ndarray):
    """The small tensor surface used by the backend on synthetic CPU arrays."""

    def detach(self):
        return self

    def cpu(self):
        return self

    def double(self):
        return self.astype(np.float64)

    def numpy(self):
        return np.asarray(self)

    def contiguous(self):
        return np.ascontiguousarray(self).view(ArrayTensor)

    def clone(self):
        return self.copy()

    def copy_(self, original):
        self[...] = original

    def mul_(self, gain):
        self[...] *= gain

    def isfinite(self):
        return np.isfinite(self)


def tensor(values, dtype=None, device=None):
    return np.array(values, dtype=dtype).view(ArrayTensor)


class FakeTokenizer:
    all_special_ids = [0, 7]

    def __init__(self):
        self.encodings = {
            PROMPT: [0],
            PROMPT + "Item:": list(CONTEXT),
            PROMPT + "Answer:": list(SENTINEL),
            PROMPT + "Item: Toy": [0, 1, 2],
            PROMPT + "Item: Toy Story": [0, 1, 2, 3],
            PROMPT + "Item: Titanic": [0, 1, 4],
        }

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        if len(messages) != 1 or messages[0]["role"] != "user" or tokenize or not add_generation_prompt or enable_thinking:
            raise AssertionError("Expected the native non-thinking user turn")
        return PROMPT

    def encode(self, text):
        if text == END:
            return [7]
        if text in self.encodings:
            return self.encodings[text]
        if text.endswith(END):
            return self.encodings[text[:-len(END)]] + [7]
        raise ValueError(f"Unexpected text for fake tokenizer: {text!r}")

    def convert_tokens_to_ids(self, token):
        return 7 if token == END else None

    def convert_ids_to_tokens(self, token):
        return END if token == 7 else None

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        if not skip_special_tokens or clean_up_tokenization_spaces:
            raise AssertionError("Expected plain continuation decoding")
        pieces = {2: " Toy", 3: " Story", 4: " Titanic"}
        return "".join(pieces[token] for token in ids if token not in self.all_special_ids)


class FakeModel:
    def __init__(self):
        self.config = SimpleNamespace(model_type="qwen3", vocab_size=8, num_attention_heads=2, head_dim=2)
        self.rows = {prefix: list(values) for prefix, values in ROWS.items()}
        self.forward_calls = []
        self.generation_calls = []

    def __call__(self, *, input_ids, use_cache, logits_to_keep):
        if use_cache or logits_to_keep != 1:
            raise AssertionError("Expected uncached final-position-only scoring")
        ids = tuple(input_ids[0])
        self.forward_calls.append(ids)
        return SimpleNamespace(logits=tensor([[self.rows[ids]]]))

    def generate(self, *, input_ids, attention_mask, generation_config, logits_to_keep):
        self.generation_calls.append((input_ids.tolist(), attention_mask.tolist(), generation_config, logits_to_keep))
        return tensor([input_ids[0].tolist() + [2, 3, 7][:generation_config.max_new_tokens]])


class TestRelayBackend(unittest.TestCase):
    def setUp(self):
        self.tokenizer = FakeTokenizer()
        self.model = FakeModel()
        self.weights = [tensor(np.arange(1.0, 9.0).reshape(2, 4)), tensor(-np.arange(8.0).reshape(2, 4))]
        self.load_model = Mock(return_value=SimpleNamespace(
            model=self.model,
            tokenizer=self.tokenizer,
            encode=self.tokenizer.encode,
            layers_module=[SimpleNamespace(self_attn=SimpleNamespace(o_proj=SimpleNamespace(weight=w)))
                           for w in self.weights],
            n_layers=2,
            hidden_size=2,
            device="cpu",
        ))
        self.dependencies = {
            "torch": SimpleNamespace(
                tensor=tensor, long=np.int64, uint8=np.uint8,
                ones_like=np.ones_like, no_grad=nullcontext, equal=np.array_equal,
            ),
            "transformers": SimpleNamespace(GenerationConfig=SimpleNamespace),
            "chameleon_active_design.model_runtime": SimpleNamespace(load_local_model=self.load_model),
        }
        self.backend = self.make_backend()

    def make_backend(self):
        with TemporaryDirectory() as directory, patch.dict(sys.modules, self.dependencies):
            snapshot = Path(directory).resolve()
            backend = RelayBackend(snapshot, "cpu")
            self.load_model.assert_called_with(snapshot, short_name="qwen3_4b", device="cpu", local_files_only=True)
            return backend

    def test_open_reply_scores_all_ordinary_tokens_and_native_stop(self):
        from scripts.last_word.open_table import OpenBackend

        self.tokenizer.get_vocab = lambda: {str(i): i for i in range(8)}
        # The open backend drops only the sampled stop and preserves plain content.
        def decode(ids, *, skip_special_tokens, clean_up_tokenization_spaces):
            self.assertFalse(skip_special_tokens or clean_up_tokenization_spaces)
            self.assertEqual(ids, [2, 3])
            return " Toy Story"
        self.tokenizer.decode = decode
        self.tokenizer.encodings[" Toy"] = [2]
        with TemporaryDirectory() as directory, patch.dict(sys.modules, self.dependencies):
            backend = OpenBackend(Path(directory).resolve(), "cpu")
            self.assertEqual(list(backend.ids), list(range(1, 8)))
            self.assertEqual(backend.reference_path("Toy"), [2, 7])
            path = backend.path("User prompt", "Item:", 12, None, [2, 3, 7], math.inf)
        self.assertEqual(path["raw"], " Toy Story")
        self.assertFalse(path["capped"])
        expected = []
        for i, token in enumerate([2, 3, 7]):
            scores = np.array(ROWS[CONTEXT + (2, 3)[:i]]) / .9
            expected.append(scores[token] - math.log(np.exp(scores[1:]).sum()))
        np.testing.assert_allclose(path["token_logp"], expected)
        self.assertAlmostEqual(path["logp"], sum(expected))

    def test_exact_terminated_path_weights_and_one_uncached_call_per_shared_prefix(self):
        score = self.backend.score("User prompt", "Item:", ("Toy Story", "Titanic", "Toy"))
        expected_paths = [(2, 3, 7), (4, 7), (2, 7)]
        self.assertEqual(score["token_ids"], [list(tokens) for tokens in expected_paths])
        self.assertCountEqual(self.model.forward_calls, [CONTEXT, CONTEXT + (2,), CONTEXT + (2, 3), CONTEXT + (4,)])

        # Independent calculation with ordinary products over this small vocabulary.
        expected = []
        for path in expected_paths:
            probability = 1.0
            for index, token in enumerate(path):
                logits = ROWS[CONTEXT + path[:index]]
                probability *= math.exp(logits[token]) / math.fsum(map(math.exp, logits))
            expected.append(probability)
        mass = math.fsum(expected)
        self.assertLess(score["log_mass"], 0.0)
        self.assertAlmostEqual(score["log_mass"], math.log(mass), places=13)
        np.testing.assert_allclose(score["log_weights"], np.log(expected), rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(score["probabilities"], np.array(expected) / mass, rtol=0.0, atol=1e-13)

    def test_token_contract_rejects_shifted_boundary_end_or_duplicate_encodings(self):
        for encoded_text, ids, choices, error in (
            ("Toy", [0, 2, 2], ("Toy",), "canonical token boundary"),
            ("Toy", [0, 1, 7], ("Toy",), "reserved token"),
            ("Toy" + END, [0, 1, 2, 7, 7], ("Toy",), "turn-end boundary"),
            ("Train", [0, 1, 2], ("Toy", "Train"), "identical"),
        ):
            with self.subTest(encoded_text=encoded_text, ids=ids), patch.dict(
                self.tokenizer.encodings, {PROMPT + "Item: " + encoded_text: ids},
            ):
                with self.assertRaisesRegex(ValueError, error):
                    self.backend.score("User prompt", "Item:", choices)
        self.assertEqual(self.model.forward_calls, [])

    def test_rejects_invalid_choices_and_nonfinite_logits(self):
        for choices in ((), ("Toy ",), ("Toy", "Toy")):
            with self.subTest(choices=choices), self.assertRaises(ValueError):
                self.backend.score("User prompt", "Item:", choices)
        for invalid in (math.nan, math.inf, -math.inf):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "finite"):
                self.model.rows[CONTEXT][0] = invalid
                self.backend.score("User prompt", "Item:", ("Toy",))

    def test_rejects_turn_end_resolving_to_a_different_token(self):
        self.tokenizer.convert_ids_to_tokens = lambda _: "<unk>"
        with self.assertRaisesRegex(ValueError, "native assistant turn-end"):
            self.make_backend()

    def test_double_precision_normalization_and_underflow_rejection(self):
        score = _score_paths(CONTEXT, [(0,), (1,)], lambda _: np.array([1e100, 1e100, 1e100]))
        np.testing.assert_allclose(score["probabilities"], [0.5, 0.5])
        self.assertAlmostEqual(score["log_mass"], math.log(2 / 3))
        with self.assertRaisesRegex(ValueError, "positive"):
            _score_paths(CONTEXT, [(0,), (1,)], lambda _: np.array([0.0, -800.0]))

    def test_greedy_discussion_uses_native_termination_and_token_cap(self):
        self.assertEqual(self.backend.speak("Discuss", 4), "Toy Story")
        self.assertEqual(self.backend.speak("Discuss", 1), "Toy")
        ids, mask, settings, keep = self.model.generation_calls[0]
        self.assertEqual((ids, mask, keep), ([[0]], [[1]], 1))
        self.assertEqual((settings.eos_token_id, settings.pad_token_id), (7, 7))
        self.assertEqual(settings.max_new_tokens, 4)
        self.assertFalse(settings.do_sample)
        self.assertEqual(settings.num_beams, 1)
        with self.assertRaises(ValueError):
            self.backend.speak("Discuss", 0)

    def test_edit_restores_on_exception_and_reuses_a_clean_sentinel(self):
        originals = [weight.copy() for weight in self.weights]
        with self.assertRaisesRegex(LookupError, "during inference"):
            with self.backend.intervention(((0, 1), (1, 0)), 2.0) as receipt:
                self.assertFalse(receipt["verified"])
                np.testing.assert_array_equal(self.weights[0][:, :2], originals[0][:, :2])
                np.testing.assert_array_equal(self.weights[0][:, 2:], originals[0][:, 2:] * 2)
                np.testing.assert_array_equal(self.weights[1][:, :2], originals[1][:, :2] * 2)
                np.testing.assert_array_equal(self.weights[1][:, 2:], originals[1][:, 2:])
                raise LookupError("failure during inference")
        self.assertTrue(receipt["verified"])
        self.assertTrue(receipt["bitwise_columns"])
        self.assertEqual(receipt["sentinel_max_abs"], 0.)
        for current, original in zip(self.weights, originals, strict=True):
            np.testing.assert_array_equal(current.contiguous().view(np.uint8), original.contiguous().view(np.uint8))
        self.assertEqual(self.model.forward_calls, [SENTINEL, SENTINEL])

        with self.backend.intervention(((0, 0),), 0.0) as knockout:
            np.testing.assert_array_equal(self.weights[0][:, :2], 0.0)
        self.assertTrue(knockout["verified"])
        self.assertEqual(self.model.forward_calls, [SENTINEL] * 3)

    def test_clean_context_and_invalid_edit_touch_no_logits(self):
        with self.backend.intervention((), 1.0) as receipt:
            self.assertFalse(receipt["verified"])
            with self.assertRaisesRegex(RuntimeError, "nested"):
                with self.backend.intervention(((0, 0),), 2.0):
                    self.fail("Nested intervention ran")
        self.assertTrue(receipt["verified"])
        for heads, gain in ((((0, 0), (0, 0)), 2.0), (((-1, 0),), 2.0), (((0, 2),), 2.0), (((0, 0),), math.nan)):
            with self.subTest(heads=heads, gain=gain), self.assertRaises(ValueError):
                with self.backend.intervention(heads, gain):
                    self.fail("Invalid intervention ran")
        self.assertEqual(self.model.forward_calls, [])

    def test_detects_restoration_that_changes_only_the_sign_bit_of_zero(self):
        original_copy = ArrayTensor.copy_

        def copy_losing_signed_zero(view, original):
            original_copy(view, original)
            view[view == 0.0] = 0.0

        with patch.object(ArrayTensor, "copy_", copy_losing_signed_zero):
            with self.assertRaisesRegex(RuntimeError, "Failed to restore"):
                with self.backend.intervention(((1, 0),), 2.0) as receipt:
                    pass
        self.assertFalse(receipt["verified"])
        with self.assertRaisesRegex(RuntimeError, "Reload"):
            self.backend.score("User prompt", "Item:", ("Toy",))

    def test_detects_sentinel_drift_after_exact_weight_restoration(self):
        original = self.weights[0].copy()
        with self.assertRaisesRegex(RuntimeError, "sentinel failed"):
            with self.backend.intervention(((0, 0),), 2.0) as receipt:
                self.model.rows[SENTINEL][0] += 0.1
        self.assertFalse(receipt["verified"])
        np.testing.assert_array_equal(self.weights[0], original)

    def test_restores_every_slice_when_a_single_restore_fails(self):
        bad_slice_row = self.weights[0].copy()
        good_slice_row = self.weights[1].copy()
        original_copy = ArrayTensor.copy_

        def fail_one_copy(view, original):
            if np.shares_memory(view, self.weights[0]):
                raise OSError("copy into layer 0 failed")
            original_copy(view, original)

        with patch.object(ArrayTensor, "copy_", fail_one_copy):
            with self.assertRaisesRegex(RuntimeError, "restore 1"):
                with self.backend.intervention(((0, 0), (1, 0)), 2.0) as receipt:
                    pass
        self.assertFalse(receipt["verified"])
        self.assertFalse(np.array_equal(self.weights[0], bad_slice_row))
        np.testing.assert_array_equal(self.weights[1], good_slice_row)


if __name__ == "__main__":
    unittest.main()
