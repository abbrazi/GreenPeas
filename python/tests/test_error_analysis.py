"""Python tests for ``greenpeas.error_analysis``."""

from __future__ import annotations

from pathlib import Path

import pytest
import stim

from greenpeas.codes import SurfaceCode
from greenpeas.error_analysis import CorrelationLevel, get_driver

DATA = Path(__file__).resolve().parents[2] / "data"

CASES = [
    (SurfaceCode, 3, "surface3"),
    (SurfaceCode, 5, "surface5"),
]

CORRELATION_LEVELS = [
    CorrelationLevel.L0,
    CorrelationLevel.L1,
    CorrelationLevel.L2,
]


@pytest.mark.parametrize(("code_class", "distance", "name"), CASES)
@pytest.mark.parametrize("level", CORRELATION_LEVELS)
def test_driver_compile_detector_error_model(
    code_class: type,
    distance: int,
    name: str,
    level: CorrelationLevel,
) -> None:
    code = code_class(distance)
    reference_path = DATA / "dems" / f"{name}_{level.name}.dem"

    circuit = code.get_memory(rounds=distance, p=0.001)

    driver = get_driver(circuit, correlation_level=level)
    actual = driver.compile_detector_error_model(circuit)

    expected = stim.DetectorErrorModel.from_file(str(reference_path))

    assert actual == expected


@pytest.mark.parametrize("level", CORRELATION_LEVELS)
def test_driver_reuse(level: CorrelationLevel) -> None:
    """A driver sized for d5 can compile a d3 circuit."""
    d5_circuit = SurfaceCode(5).get_memory(rounds=5, p=0.001)
    d3_circuit = SurfaceCode(3).get_memory(rounds=3, p=0.001)
    reference_path = DATA / "dems" / f"surface3_{level.name}.dem"

    driver = get_driver(d5_circuit, correlation_level=level)
    original = driver.compile_detector_error_model()
    actual = driver.compile_detector_error_model(d3_circuit)
    assert driver.compile_detector_error_model() == actual
    assert driver.compile_detector_error_model(d5_circuit) == original

    expected = stim.DetectorErrorModel.from_file(str(reference_path))
    assert actual == expected


def test_class_width_limit_and_reuse() -> None:
    circuit = stim.Circuit("M(0.125) 0") + 32 * stim.Circuit("DETECTOR rec[-1]")
    too_wide = circuit + stim.Circuit("DETECTOR rec[-1]")
    driver = get_driver(too_wide)
    with pytest.raises(OverflowError, match="32 targets"):
        driver.compile_detector_error_model()

    actual = driver.compile_detector_error_model(circuit)
    assert sorted(actual, key=str) == sorted(circuit.detector_error_model(), key=str)


@pytest.mark.parametrize("empty", ["", "M 0", "R 0\nDETECTOR"])
def test_empty_export_on_reuse(empty: str) -> None:
    circuit = stim.Circuit("M(0.125) 0\nDETECTOR rec[-1]")
    driver = get_driver(circuit)
    assert driver.compile_detector_error_model() == circuit.detector_error_model()
    empty_circuit = stim.Circuit(empty)
    empty_result = driver.compile_detector_error_model(empty_circuit)
    assert empty_result == stim.DetectorErrorModel()
    assert driver.compile_detector_error_model(circuit) == circuit.detector_error_model()
