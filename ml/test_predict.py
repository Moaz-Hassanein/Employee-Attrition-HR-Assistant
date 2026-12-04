"""Tests for the ML tool. Run from the repository root: python -m pytest ml"""
from ml.features import FEATURES
from ml.predict import predict_attrition

EMPLOYEE = {
    "Department": "Research & Development",
    "JobRole": "Research Scientist",
    "OverTime": "No",
    "Age": 40,
    "MonthlyIncome": 6000,
    "JobSatisfaction": 4,
    "WorkLifeBalance": 3,
    "YearsAtCompany": 8,
    "YearsSinceLastPromotion": 1,
    "DistanceFromHome": 5,
}


def test_valid_employee_returns_probability():
    result = predict_attrition(EMPLOYEE)
    assert result["status"] == "ok"
    assert 0.0 <= result["attrition_risk"] <= 1.0
    assert result["prediction"] in ("Likely to leave", "Likely to stay")


def test_text_values_are_case_insensitive():
    result = predict_attrition({**EMPLOYEE, "OverTime": "no", "Department": "SALES", "JobRole": "sales executive"})
    assert result["status"] == "ok"


def test_missing_fields_are_reported():
    result = predict_attrition({"Department": "Sales"})
    assert result["status"] == "missing_information"
    assert set(result["missing_fields"]) == set(FEATURES) - {"Department"}


def test_invalid_values_are_reported_not_raised():
    result = predict_attrition({**EMPLOYEE, "Age": "old", "JobSatisfaction": 9, "JobRole": "Pilot"})
    assert result["status"] == "invalid_input"
    assert len(result["errors"]) == 3


def test_non_dict_input_is_rejected():
    assert predict_attrition("Age 30")["status"] == "invalid_input"


def test_blank_text_counts_as_missing():
    result = predict_attrition({**EMPLOYEE, "Department": "   "})
    assert result["status"] == "missing_information"
    assert result["missing_fields"] == ["Department"]


def test_odd_inputs_never_raise():
    odd_inputs = [
        {**EMPLOYEE, "Age": 10**400},
        {**EMPLOYEE, 1: 2, None: 3, "a": 4},
        {**EMPLOYEE, "Age": float("nan")},
        {**EMPLOYEE, "Age": "45"},
        {},
        None,
    ]
    for features in odd_inputs:
        assert "status" in predict_attrition(features)


def test_extra_fields_are_ignored():
    result = predict_attrition({**EMPLOYEE, "Name": "x"})
    assert result["status"] == "ok"
    assert result["ignored_fields"] == ["Name"]
