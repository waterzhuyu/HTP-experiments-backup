from htp_reproduction.queue_stage2_tokenizers import JOBS, eligible_gpus, paths


def test_only_both_thresholds_satisfied_are_eligible():
    assert eligible_gpus('0, 1, 0\n1, 100, 1\n2, 101, 0\n3, 2, 2\n4, 23999, 99\n') == [0, 1]
    assert eligible_gpus('') == []


def test_queue_scope_excludes_active_chengdu_c_and_every_reproduction_attempt():
    assert JOBS == [('chengdu', 'E3-b'), ('porto', 'E3-c'), ('porto', 'E3-b')]
    names = [paths(*job)[0] for job in JOBS]
    assert len(set(names)) == 3
    assert all(n.startswith('stage2_') and n.endswith('_full_tokenizer_seed42_attempt1') for n in names)
