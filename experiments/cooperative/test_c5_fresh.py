"""Small checks of C5's schedule and wall-overlap rejection."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from . import c5_fresh as c5


class ScheduleTests(unittest.TestCase):
    def test_schedule(self):
        streams = set()
        for batch in range(4096):
            donor, retries, specialist, adapted = c5.draws(17,batch)
            self.assertEqual(donor,411000000+100*batch)
            tags = {donor,retries,specialist,adapted,specialist+7,specialist+8}
            self.assertEqual(len(tags),6)
            self.assertFalse(streams & tags)
            streams.update(tags)
        self.assertEqual(c5.draws(17,4095)[3],411409560)
        for args in ((53,0),(17,-1),(17,4096)):
            with self.assertRaises(ValueError):
                c5.draws(*args)

    def test_overlap(self):
        mask = bytes(900)
        with patch.object(c5,"COUNT",1), patch.object(c5.audit,"audit_file",return_value=({},[mask],None)):
            with self.assertRaisesRegex(ValueError,"overlap"):
                c5.inspect_table(Path("unused"),{c5.hashlib.sha256(mask).digest()})

    def test_question_extraction(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(c5,"COUNT",1):
            table = Path(tmp)/"test.csv"
            q = b"S"+b" "*898+b"G"
            table.write_bytes(c5.audit.HEADER+b","+q+b",hidden,111\n")
            self.assertEqual(c5.question_bytes(table),q)
