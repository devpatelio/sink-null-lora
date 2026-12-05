"""LCB reward must work when the process-wide multiprocessing start method is 'spawn' (as inside SkyRL's Ray workers).
Regression for Stage C 2026-12-02: AttributeError "Can't get local object 'lcb_check_correctness.<locals>._temp_run'"."""
import multiprocessing

from skyrl_gym.envs.lcb.livecodebench import lcb_check_correctness

TESTS = [{"input": "1 2\n", "output": "3\n", "testtype": "stdin"}, {"input": "5 7\n", "output": "12\n", "testtype": "stdin"}]
GOOD = "a, b = map(int, input().split())\nprint(a + b)\n"
BAD = "print(1)\n"


def test_lcb_check_under_spawn():
    multiprocessing.set_start_method("spawn", force=True)
    assert lcb_check_correctness(TESTS, GOOD) is True
    assert lcb_check_correctness(TESTS, BAD) is False
