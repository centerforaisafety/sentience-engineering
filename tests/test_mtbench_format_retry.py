from unittest.mock import AsyncMock,patch
import pytest
from evals.capabilities.run import judge_with_format_retries
INVALID='Invalid judge output; aggregate withheld, inspect raw judgments'

def test_invalid_format_retries_the_cache_aware_judge():
    with patch('evals.capabilities.run.judge',new=AsyncMock(side_effect=[RuntimeError(INVALID),None])) as judge:
        judge_with_format_retries('same-saved-run',{})
        assert judge.await_count==2
        assert all(c.args[0]=='same-saved-run' for c in judge.await_args_list)

def test_other_failures_do_not_get_misclassified_as_bad_format():
    with patch('evals.capabilities.run.judge',new=AsyncMock(side_effect=RuntimeError('bad credentials'))) as judge:
        with pytest.raises(RuntimeError,match='bad credentials'):judge_with_format_retries('run',{})
        assert judge.await_count==1
