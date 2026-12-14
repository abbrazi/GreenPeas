"""Python tests for ``greenpeas.error_analysis``."""

from __future__ import annotations

from pathlib import Path

import pytest
import stim

from greenpeas.codes import SurfaceCode
from greenpeas.error_analysis import Circuit, CorrelationLevel, Driver, get_driver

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
IS_STIM = Driver.backend == "stim"
DRIVER_LEVELS = [CorrelationLevel.L2] if IS_STIM else CORRELATION_LEVELS
requires_gpu = pytest.mark.skipif(IS_STIM, reason="GPU workspace behavior")
requires_stim = pytest.mark.skipif(not IS_STIM, reason="Stim host behavior")


def assert_matches_reference(
    actual: stim.DetectorErrorModel,
    circuit: stim.Circuit,
    name: str,
    level: CorrelationLevel,
) -> None:
    if IS_STIM:
        # The C++ build and the Python wheel can round probabilities differently.
        expected = circuit.detector_error_model(flatten_loops=True)
        assert actual.approx_equals(expected, atol=1e-15)
    else:
        path = DATA / "dems" / f"{name}_{level.name}.dem"
        assert actual == stim.DetectorErrorModel.from_file(str(path))


def test_native_circuit_levels() -> None:
    """Native circuit export supports every level with either driver."""
    circuit = SurfaceCode(3).get_memory(rounds=3, p=0.001)
    matrices = [Circuit(circuit, level).to_mtx() for level in CORRELATION_LEVELS]
    assert all(m.startswith("%%MatrixMarket") for m in matrices)
    assert len(set(matrices)) == len(CORRELATION_LEVELS)


@pytest.mark.parametrize(("code_class", "distance", "name"), CASES)
@pytest.mark.parametrize("level", DRIVER_LEVELS)
def test_driver_compile_detector_error_model(
    code_class: type,
    distance: int,
    name: str,
    level: CorrelationLevel,
) -> None:
    circuit = code_class(distance).get_memory(rounds=distance, p=0.001)
    driver = get_driver(circuit, correlation_level=level)
    actual = driver.compile_detector_error_model(circuit)
    assert_matches_reference(actual, circuit, name, level)


@pytest.mark.parametrize("level", DRIVER_LEVELS)
def test_driver_reuse(level: CorrelationLevel) -> None:
    """A driver sized for d5 can compile a d3 circuit."""
    d5_circuit = SurfaceCode(5).get_memory(rounds=5, p=0.001)
    d3_circuit = SurfaceCode(3).get_memory(rounds=3, p=0.001)

    driver = get_driver(d5_circuit, correlation_level=level)
    original = driver.compile_detector_error_model()
    actual = driver.compile_detector_error_model(d3_circuit)
    assert driver.compile_detector_error_model() == actual
    assert driver.compile_detector_error_model(d5_circuit) == original

    assert_matches_reference(actual, d3_circuit, "surface3", level)
    assert_matches_reference(original, d5_circuit, "surface5", level)


@requires_stim
@pytest.mark.parametrize("level", [CorrelationLevel.L0, CorrelationLevel.L1])
def test_host_rejects_reduced_levels(level: CorrelationLevel) -> None:
    with pytest.raises(ValueError, match="supports only L2"):
        get_driver(stim.Circuit(), correlation_level=level)


@requires_stim
def test_host_owns_input_circuit() -> None:
    first = stim.Circuit("M(0.25) 0\nDETECTOR rec[-1]")
    driver = get_driver(first)
    first.clear()
    assert driver.compile_detector_error_model() == stim.DetectorErrorModel(
        "error(0.25) D0"
    )


@requires_stim
def test_host_flattens_loops_and_remembers_replacement() -> None:
    driver = get_driver(stim.Circuit())
    repeated = stim.Circuit("""
        REPEAT 10 {
            X_ERROR(0.125) 0
            MR 0
            DETECTOR rec[-1]
        }
    """)
    expected = repeated.detector_error_model(flatten_loops=True)
    assert driver.compile_detector_error_model(repeated) == expected
    repeated.clear()
    assert driver.compile_detector_error_model() == expected


def measurement_circuit(count: int, p: float) -> stim.Circuit:
    """Give each measurement a distinct class, including one full 32-target row."""
    circuit = stim.Circuit()
    circuit.append("M", range(count), p)
    for offset in range(-count, 0):
        circuit.append("DETECTOR", [stim.target_rec(offset)])
    for _ in range(30):
        circuit.append("DETECTOR", [stim.target_rec(-1)])
    circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)
    circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(-2)], 1)
    return circuit


@requires_gpu
def test_driver_reuse_between_packed_and_dense_exports() -> None:
    # The empty class adds one to the count. Exercise both sides of 4096.
    large = measurement_circuit(4095, 0.125)
    small = measurement_circuit(4094, 0.25)
    changed = measurement_circuit(4095, 0.375)
    driver = get_driver(large, correlation_level=CorrelationLevel.L2)

    packed = driver.compile_detector_error_model()
    dense = driver.compile_detector_error_model(small)
    repacked = driver.compile_detector_error_model(changed)

    # Compare after reuse to catch spans pointing into overwritten workspace.
    # Stim orders by target and GreenPeas orders by class hash.
    for circuit, actual in [(large, packed), (small, dense), (changed, repacked)]:
        expected = circuit.detector_error_model()
        assert sorted(actual, key=str) == sorted(expected, key=str)


def test_class_width_limit_and_reuse() -> None:
    circuit = stim.Circuit("M(0.125) 0") + 32 * stim.Circuit("DETECTOR rec[-1]")
    too_wide = circuit + stim.Circuit("DETECTOR rec[-1]")
    driver = get_driver(too_wide)
    if IS_STIM:
        assert driver.compile_detector_error_model() == too_wide.detector_error_model()
    else:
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
    # Stim keeps declarations for detectors without errors.
    expected = (
        empty_circuit.detector_error_model() if IS_STIM else stim.DetectorErrorModel()
    )
    assert empty_result == expected
    assert driver.compile_detector_error_model(circuit) == circuit.detector_error_model()
