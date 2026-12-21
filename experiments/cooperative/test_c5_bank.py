"""Isolate C5 startup. No solver, data, cluster, file writes or optimizer."""
import sys
from types import SimpleNamespace
import pytest
import torch

from . import c5_bank as bank


def test_native_probe_is_graded_even_in_frozen_collection(monkeypatch,tmp_path):
    class Checked(Exception):
        pass
    def frozen(*args):
        x=torch.tensor(1.,requires_grad=True)
        grad=torch.autograd.grad(x**2,x,create_graph=True)[0]
        assert torch.autograd.grad(grad,x)[0]==2
        raise Checked
    monkeypatch.setitem(sys.modules,"c3train",SimpleNamespace(
        CACHES={17:("cache","digest")},verify=lambda:None,
        load_bank=lambda *a:{"train":{"valid":None}}))
    monkeypatch.setitem(sys.modules,"io_utils",SimpleNamespace(
        start=lambda *a:None,digest=lambda *a:"digest",save_json=None))
    monkeypatch.setitem(sys.modules,"pg_cache",SimpleNamespace(source_bank=None))
    monkeypatch.setitem(sys.modules,"c4_train",SimpleNamespace(frozen=frozen))
    monkeypatch.setattr(bank,"select_rows",lambda _:SimpleNamespace(
        cuda=lambda:torch.arange(sum(bank.GROUPS))))
    with torch.no_grad(),pytest.raises(Checked):
        bank.build(tmp_path,tmp_path/"cache",tmp_path,tmp_path)
