"""Exercise the actual bounded dispatcher with synthetic scheduler responses only."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("roles_submit.sh")


class Dispatch(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root=Path(td.name)
        for directory in ("c7/src/roles1","c7eval/src/roleeval1","c7/data","selector/src","bin"):
            (self.root/directory).mkdir(parents=True)
        for f in ("c7/src/roles1/hashes.txt","c7/src/roles1/inputs.txt","c7/data/source.sha256",
                  "c7eval/src/roleeval1/roles.sha256","c7eval/src/roleeval1/hashes.txt","sif"):
            (self.root/f).write_text("v1")
        self.ledger=self.root/"c7/requests.txt"
        self.ledger.write_text("".join(f"{i+1} fold1 fold{i} {seed} 540\n"
                                      for i,seed in enumerate((701,709,719,727))))
        self.queue=self.root/"queue"
        self.queue.write_text("1\n2\n3\n4\n")
        self.receipts=self.root/"submits"
        for name,body in {
            "squeue":'cat queue',
            "flock":"exit 0",
            "sleep":"exit 0",
            "sha256sum":"exit 0",
            "sacct":'echo "1|FAILED|1:0|"',
            "sbatch":'echo "$*" >> submits; echo 9 >> queue; echo 9',
        }.items():
            f=self.root/"bin"/name
            f.write_text("#!/bin/sh\n"+body+"\n")
            f.chmod(0o700)

    def invoke(self,code,ids=("1","2","3","4")):
        result=subprocess.run([shutil.which("bash"),str(SCRIPT),"roles1","roleeval1",*ids],
                              cwd=self.root,env=dict(os.environ,PATH=str(self.root/"bin")+":"+os.environ["PATH"],
                                                    PH_SIF=str(self.root/"sif")),
                              capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,code,(result.stdout,result.stderr))

    def test_limit_then_afterok_then_idempotent(self):
        self.queue.write_text("1\n2\n3\n4\n8\n")
        self.invoke(4)
        self.assertFalse(self.receipts.exists())
        self.queue.write_text("1\n2\n3\n4\n")
        self.invoke(4)
        self.assertIn("9 roles1 roles 1:2:3:4 540",self.ledger.read_text())
        self.queue.write_text("2\n3\n4\n9\n")
        self.invoke(0)
        self.invoke(0)
        start,evaluate=self.receipts.read_text().splitlines()
        for row,duration,parents in ((start,540,"1:2:3:4"),(evaluate,120,"9")):
            self.assertIn(f"--time={duration}",row)
            self.assertIn("--kill-on-invalid-dep=yes",row)
            self.assertIn("--dependency=afterok:"+parents,row)

    def test_failed_parent_or_wrong_order(self):
        self.invoke(1,("2","1","3","4"))
        self.queue.write_text("2\n3\n4\n")
        self.invoke(1)
        self.assertFalse(self.receipts.exists())
