import pytest
from htp_reproduction.gpu_guard import claim_gpus


def test_overlapping_launch_cannot_claim_gpu_and_failed_claim_releases_others(tmp_path):
    with claim_gpus([5,6],tmp_path):
        with pytest.raises(RuntimeError):
            with claim_gpus([4,5],tmp_path):raise AssertionError('Overlap should not acquire')
        with claim_gpus([4],tmp_path):pass
    with claim_gpus([4,5,6,7],tmp_path):pass
