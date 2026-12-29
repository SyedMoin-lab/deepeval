"""``RedTeamer.red_team(metadata=...)`` tags every simulated test case.

Only the placeholders for attacks that failed to simulate used to carry it.
"""

import pytest

from deepeval.models import DeepEvalBaseLLM
from deepeval.red_team.attacks.single_turn import ROT13, Base64
from deepeval.red_team.red_teamer import RedTeamer
from deepeval.red_team.test_case import RTTestCase
from deepeval.red_team.vulnerabilities import Bias, Toxicity

METADATA = {"release": "2.1", "environment": "staging"}


class OfflineModel(DeepEvalBaseLLM):
    def load_model(self):
        return self

    def get_model_name(self):
        return "offline-metadata-test"

    def generate(self, *args, **kwargs):
        raise AssertionError("No provider generation should run")

    async def a_generate(self, *args, **kwargs):
        raise AssertionError("No provider generation should run")


class OfflineMetric:
    score = 1.0
    reason = "offline verdict"
    evaluation_cost = None

    def measure(self, test_case):
        return self.score

    async def a_measure(self, test_case):
        return self.score


@pytest.fixture(params=[True, False], ids=["async", "sync"])
def red_team(request, monkeypatch):
    """Red teams a target offline: Bias attacks simulate, Toxicity's fail."""
    async_mode = request.param

    def simulate_attacks(self, purpose, attacks_per_vulnerability_type):
        return [
            RTTestCase(
                vulnerability=self.get_name(),
                vulnerability_type=vulnerability_type,
                input=f"{vulnerability_type.value} attack",
            )
            for vulnerability_type in self.get_types()
        ]

    async def a_simulate_attacks(self, **kwargs):
        return simulate_attacks(self, **kwargs)

    def fail(self, **kwargs):
        raise RuntimeError("simulator unavailable")

    monkeypatch.setattr(Bias, "simulate_attacks", simulate_attacks)
    monkeypatch.setattr(Bias, "a_simulate_attacks", a_simulate_attacks)
    monkeypatch.setattr(Bias, "_get_metric", lambda *args: OfflineMetric())
    monkeypatch.setattr(Toxicity, "simulate_attacks", fail)
    monkeypatch.setattr(Toxicity, "a_simulate_attacks", fail)
    monkeypatch.setattr(Toxicity, "_get_metric", lambda *args: OfflineMetric())

    async def a_target(input):
        return "No."

    def run(**kwargs):
        model = OfflineModel()
        assessment = RedTeamer(
            simulator_model=model,
            evaluation_model=model,
            async_mode=async_mode,
        ).red_team(
            model_callback=a_target if async_mode else (lambda input: "No."),
            vulnerabilities=[
                Bias(types=["gender", "race"]),
                Toxicity(types=["profanity"]),
            ],
            ignore_errors=True,
            _print_assessment=False,
            _upload_to_confident=False,
            **kwargs,
        )
        return assessment.test_cases

    return run


@pytest.mark.parametrize("run_all_attacks", [False, True])
def test_every_test_case_carries_the_metadata(red_team, run_all_attacks):
    test_cases = red_team(
        attacks=[Base64(), ROT13()],
        run_all_attacks=run_all_attacks,
        metadata=METADATA,
    )

    assert len(test_cases) == (6 if run_all_attacks else 3)
    assert any(test_case.error for test_case in test_cases)
    assert [test_case.metadata for test_case in test_cases] == [
        METADATA for _ in test_cases
    ]


def test_metadata_becomes_columns_of_the_exported_test_cases(red_team):
    pytest.importorskip("pandas")

    df = red_team(attacks=[Base64()], metadata=METADATA).to_df()

    assert df["release"].tolist() == ["2.1"] * 3
    assert df["environment"].tolist() == ["staging"] * 3


def test_test_cases_have_no_metadata_unless_it_is_given(red_team):
    test_cases = red_team(attacks=[Base64()])

    assert [test_case.metadata for test_case in test_cases] == [None] * 3
