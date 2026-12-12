import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from tokenizers import Tokenizer
from bios.tokenization import encode_record, find_tokenizer, token_span


class TokenizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = Tokenizer.from_file(str(find_tokenizer()))

    def test_bundled_tokenizer_without_a_local_cache(self):
        with tempfile.TemporaryDirectory() as empty_home, patch.object(Path, 'home', return_value=Path(empty_home)):
            path = find_tokenizer()
            self.assertEqual(path, Path(__file__).resolve().parents[1] / 'data/generated/tokenized_pilot/tokenizer.json')
            tokenizer = Tokenizer.from_file(str(path))
            self.assertEqual(tokenizer.token_to_id('<|endoftext|>'), 50256)

    def test_completion_boundary_and_eos(self):
        prompt, completion = 'Question: When?\nAnswer:', ' April 13, 1958.'
        ids, start, _ = encode_record(self.tokenizer, prompt, completion)
        self.assertEqual(self.tokenizer.decode(ids[:start]), prompt)
        self.assertEqual(self.tokenizer.decode(ids[start:-1]), completion)
        self.assertEqual(ids[-1], 50256)
        self.assertEqual(list(struct.unpack('<'+'H'*len(ids), struct.pack('<'+'H'*len(ids), *ids))), ids)

    def test_unicode_and_no_truncation(self):
        text = 'Zoë café 北京 ' * 300
        ids, start, _ = encode_record(self.tokenizer, text)
        self.assertGreater(len(ids), 512)
        self.assertEqual(start, 0)
        self.assertEqual(self.tokenizer.decode(ids[:-1]), text)

    def test_fact_span_includes_entire_value(self):
        text = 'She was born in April 1958.'
        ids, _, offsets = encode_record(self.tokenizer, text)
        span = [text.index('April'), text.index('April') + len('April 1958')]
        a, b = token_span(offsets, span)
        self.assertEqual(self.tokenizer.decode(ids[a:b]).strip(), 'April 1958')
        self.assertLessEqual(offsets[a][0], span[0])
        self.assertGreaterEqual(offsets[b-1][1], span[1])


if __name__ == '__main__':
    unittest.main()
