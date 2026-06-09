"""EEPROM category conftest.

Opts the EEPROM test category into the cross-category session-level
prerequisites defined in ``tests/transceiver/conftest.py``.

Per the prerequisite matrix in ``docs/testplan/transceiver/test_plan.md``,
EEPROM consumes only the ``links_verified`` gate. ``presence_verified``
is intentionally NOT requested because EEPROM owns its own reportable
presence test cases, and ``gold_fw_verified`` is intentionally NOT
requested because EEPROM reads are firmware-version-independent (a
gold-FW mismatch should not skip EEPROM tests session-wide).
"""

import pytest

from tests.transceiver.eeprom.cmis.test_cdb_background_mode import (
    DEFAULT_STRESS_TEST_ITERATIONS,
)


def pytest_addoption(parser):
    """Expose EEPROM-category-specific CLI options."""
    parser.addoption(
        "--cdb-stress-iters",
        action="store",
        type=int,
        default=DEFAULT_STRESS_TEST_ITERATIONS,
        help=(
            "Override CDB firmware-version read iterations for "
            "test_cdb_background_mode_stress_test. Used as the FALLBACK when "
            "a port does not define EEPROM_ATTRIBUTES.cdb_stress_iteration_count "
            "in the inventory (which is the primary source of truth, per "
            "docs/testplan/transceiver/eeprom_test_plan.md). Default: "
            f"{DEFAULT_STRESS_TEST_ITERATIONS}. Useful for one-off soak runs "
            "without editing the inventory; per-port inventory values always "
            "win over this flag."
        ),
    )


@pytest.fixture(autouse=True, scope="session")
def _eeprom_session_prerequisites(links_verified):
    """Autouse wrapper that pulls in the session-scoped prerequisite gates
    consumed by EEPROM tests.

    Requesting ``links_verified`` ensures the gate runs once per session
    before any EEPROM test executes; on failure the gate calls
    ``pytest.skip(...)`` and every EEPROM test is skipped with a clear
    reason.
    """
    return
