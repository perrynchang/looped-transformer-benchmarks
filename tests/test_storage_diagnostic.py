import json
from pathlib import Path
import unittest
from tokenizers import Tokenizer
from experiments.diagnose_storage import select_people, make_probes


class StorageDiagnosticTests(unittest.TestCase):
    def test_partition_and_gold_isolation(self):
        source = Path('data/generated/bios_pilot')
        splits = json.loads((source/'splits.json').read_text())
        selected = select_people(splits, 8, 4915)
        self.assertEqual(selected, select_people(splits, 8, 4915))
        self.assertFalse(set(sum(selected.values(), [])) & set(splits['test']))
        tokenizer = Tokenizer.from_file('data/generated/tokenized_pilot/tokenizer.json')
        qa, bio = make_probes(source, tokenizer, selected, 4915)
        self.assertEqual(len(qa), 96)
        for original, shuffled in zip(bio[::2], bio[1::2]):
            self.assertEqual(original['target_ids'], shuffled['target_ids'])
            self.assertNotEqual(original['name_person_id'], shuffled['name_person_id'])
            self.assertIn(shuffled['name_person_id'], selected[original['partition']])
            self.assertNotIn(original['answer'], original['prompt'])
            self.assertEqual(tokenizer.decode(original['prompt_ids']), original['prompt'])
            self.assertEqual(tokenizer.decode(original['target_ids']).strip(), original['answer'])
            # A period would mean the probe exposed preceding biography sentences.
            self.assertNotIn('.', original['prompt'])


if __name__ == '__main__':
    unittest.main()
