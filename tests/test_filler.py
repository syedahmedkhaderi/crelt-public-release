"""Opt-in registry and query-independent random-passage control."""
import hashlib
import json
import os
import subprocess
import sys
from types import SimpleNamespace


def test_filler_registry_is_opt_in():
    code = '''
import hashlib, json
from crelt import arms
plan = [(m, s, a.to_dict()) for m, s, a in arms.study_plan() if a.block != 'filler']
print(json.dumps([arms.assert_counts()['total'],
                  sum(a.block == 'filler' for m,s,a in arms.study_plan()),
                  hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()]))
'''
    def registry(extra):
        env = {**os.environ, 'CRELT_EXTRA_BLOCKS': extra, 'CRELT_WINDOW_RAGOFF': '1'}
        return json.loads(subprocess.check_output([sys.executable, '-c', code], env=env, text=True))
    default, filler = registry(''), registry('filler')
    assert default[:2] == [236, 0]
    assert filler[:2] == [254, 18]
    assert default[2] == filler[2]


def test_random_passages_are_repeatable_and_query_independent():
    from crelt.arms import filler_arms
    from crelt.dialogue import DialogueState, TurnRecord, retrieve_for_block
    retriever = SimpleNamespace(chunks=[f'passage_{i}' for i in range(1000)])
    state = DialogueState(dialogue_id=0, conv_seed=42)
    arm = filler_arms()[0]
    first = retrieve_for_block(['a'], [state], arm, retriever)
    assert first == retrieve_for_block(['b'], [state], arm, retriever)
    state.turns.append(TurnRecord(turn_index=0, query='a'))
    second = retrieve_for_block(['a'], [state], arm, retriever)
    assert len(first[0]) == len(second[0]) == 2
    assert first != second
