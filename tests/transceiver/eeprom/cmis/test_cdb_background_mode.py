import logging
import re
import uuid

import pytest

from tests.common.platform.interface_utils import get_lport_to_first_subport_mapping
from tests.transceiver.utils.cli_parser_helper import (
    parse_read_eeprom,
    RC_FAILURE,
)
from tests.transceiver.utils.cmis_helper import (
    CMIS_PAGE_01_CDB_CAP_PAGE,
    CMIS_PAGE_01_CDB_CAP_OFFSET,
    CMIS_PAGE_01_CDB_BG_MODE_BIT,
)

logger = logging.getLogger(__name__)

pytestmark = [
    pytest.mark.topology('ptp-256')
]

CMD_SFP_READ_EEPROM_SFPUTIL = "sudo sfputil read-eeprom"
CMD_SFP_FWVERSION_SFPUTIL = "sudo sfputil show fwversion"

# ──────────────────────────────────────────────────────────────────────
# LogAnalyzer suppression.  TC13 deliberately exercises the I2C bus under
# concurrent EEPROM polling and CDB firmware-version reads; transient I2C
# error messages may appear in syslog/dmesg while the stress is running.
# The test scans dmesg itself and applies STRESS_TEST_I2C_ERROR_THRESHOLD,
# so let it own the failure decision — don't double-trip on loganalyzer at
# the framework level.  Patterns are intentionally narrow (i2c only) so
# unrelated kernel errors still surface.
# ──────────────────────────────────────────────────────────────────────

_EXPECTED_STRESS_LOG_PATTERNS = [
    r".*i2c[-_].*(error|fail|timeout|nack).*",
    r".*(error|fail|timeout|nack).*i2c[-_].*",
    r".*pmon#xcvrd.*Failed to read EEPROM.*",
]


@pytest.fixture(autouse=True)
def ignore_expected_loganalyzer_i2c_errors(duthost, loganalyzer):
    """Tell loganalyzer to ignore I2C error strings that the CDB stress test
    intentionally tolerates (up to STRESS_TEST_I2C_ERROR_THRESHOLD).

    The test owns the I2C-error pass/fail decision via its own dmesg scan;
    framework-level loganalyzer should not double-count.

    No-ops when loganalyzer is disabled (e.g. ``--disable_loganalyzer``).
    """
    if loganalyzer:
        loganalyzer[duthost.hostname].ignore_regex.extend(_EXPECTED_STRESS_LOG_PATTERNS)


# Final-fallback iteration count for the CDB background-mode stress test.
# Used when neither the per-port inventory attribute
# ``EEPROM_ATTRIBUTES.cdb_stress_iteration_count`` nor the ``--cdb-stress-iters``
# CLI flag supplies a value.  Matches the documented default in
# ``docs/testplan/transceiver/eeprom_test_plan.md``.
DEFAULT_STRESS_TEST_ITERATIONS = 10

# Maximum tolerated background EEPROM read failure rate during the TC13 stress
# test.  A healthy module under CDB background mode should see essentially zero
# background-read failures; anything above a few percent indicates structural
# I2C bus disruption, not transient I/O noise.  The observed rate is always
# logged in the pass line so an operator can spot drift even when under
# threshold.
STRESS_EEPROM_MAX_FAIL_RATE = 0.05

# Number of I2C kernel-log errors tolerated before aborting a stress-test
# iteration loop.  A small number of transient errors can appear during normal
# background-mode operation; only a sustained burst warrants an early abort.
# The test result line always reports the observed count alongside this
# threshold so an operator can distinguish "0 errors" from "≤3 errors,
# under threshold".
STRESS_TEST_I2C_ERROR_THRESHOLD = 3

# Stem for /tmp file names used by _RemoteBgReader.  Centralized here so the
# session-scoped cleanup fixture in this directory's conftest.py uses the
# same prefix for stale-file cleanup.  Update both call sites if the stem
# ever changes.
BG_READER_TMP_PREFIX = "/tmp/test_cmis_bg"


class _RemoteBgReader(object):
    """Manage a background EEPROM polling loop running on the DUT.

    The bash loop is launched under ``setsid`` so it (and any in-flight
    ``sfputil`` child) form a dedicated process group; join() signals the
    whole group via ``kill -- -<pgid>`` instead of just SIGTERM-ing bash and
    leaving an orphan ``sfputil read-eeprom`` in flight on the I2C bus.

    Temp-file names include a short UUID fragment so concurrent test runs
    (e.g. parallel tox invocations) cannot collide on the same DUT files.
    All temp files share the ``BG_READER_TMP_PREFIX`` so the session-scoped
    cleanup fixture in conftest.py can ``rm -f`` everything left behind
    after a SIGKILL'd pytest run.
    """

    def __init__(self, host, sfp_port):
        safe_port = re.sub(r"[^A-Za-z0-9_.-]", "_", str(sfp_port))
        run_id = uuid.uuid4().hex[:8]
        self.host = host
        self.port = sfp_port
        # Process-group ID of the bash loop.  Equal to bash's own PID because
        # ``setsid`` makes bash the leader of a freshly-minted session/group.
        self.pgid = None
        # Final counters; populated by join() from the bash loop's EXIT trap.
        self.fail_count = 0
        self.total_count = 0
        # /tmp paths used by the bash loop and torn down at join() time.
        stem = f"{BG_READER_TMP_PREFIX}_{safe_port}_{run_id}"
        self.fail_file = f"{stem}_fail"
        self.total_file = f"{stem}_total"
        self.pgid_file = f"{stem}_pgid"

    def start(self):
        """Launch the background loop and capture its PGID."""
        # Sequence:
        #   1. setsid bash -c '...' &        — bash becomes a new session leader
        #      (PGID == bash's own PID), runs detached from the test runner's
        #      job-control group so 'kill -- -<pgid>' is safe.
        #   2. Bash writes its own PID ($$) to pgid_file so we can capture the
        #      real PGID — the captured ``$!`` would point at the setsid
        #      wrapper, not bash, since setsid forks before exec'ing.
        #   3. After spawning, poll pgid_file for up to ~2 s and echo its
        #      contents.  That value (bash's PID) is the PGID we use for
        #      signal delivery in join().
        cmd = (
            "setsid bash -c '"
            f"echo $$ > \"{self.pgid_file}\"; "
            "fail_count=0; total_count=0; "
            "write_counts() { "
            f"echo \"$fail_count\" > \"{self.fail_file}\"; "
            f"echo \"$total_count\" > \"{self.total_file}\"; "
            "}; "
            "trap \"write_counts; exit 0\" TERM INT EXIT; "
            "while true; do "
            "total_count=$((total_count + 1)); "
            f"{CMD_SFP_READ_EEPROM_SFPUTIL} -p {self.port} -n 0 -o 0 -s 1 >/dev/null 2>&1 || "
            "fail_count=$((fail_count + 1)); "
            "done"
            f"' </dev/null >/dev/null 2>&1 & "
            # Wait up to ~2 s for bash to record its PID in pgid_file.
            f"for _ in $(seq 1 20); do "
            f"if [ -s \"{self.pgid_file}\" ]; then "
            f"cat \"{self.pgid_file}\"; exit 0; "
            f"fi; "
            f"sleep 0.1; "
            f"done; "
            f"echo \"\"; exit 1"
        )
        result = self.host.shell(cmd, module_ignore_errors=True)
        if result.get('rc', RC_FAILURE) == 0:
            try:
                pgid_str = (result.get('stdout') or '').strip()
                self.pgid = int(pgid_str)
                if self.pgid <= 0:
                    raise ValueError(f"non-positive PGID: {pgid_str!r}")
            except (TypeError, ValueError) as exc:
                logger.error(
                    "Port %s: failed to parse background reader PGID: %s",
                    self.port, exc,
                )
                self.pgid = None

    def join(self, timeout=10):
        """Stop the background process group and retrieve the final counters.

        Sends SIGTERM to the whole process group (``-<pgid>``), polls every
        100 ms for up to ``timeout`` seconds, then escalates to SIGKILL on
        the group as a fallback.  Both signals target ``-<pgid>`` so any
        in-flight ``sfputil`` child dies with bash — no orphans.

        Args:
            timeout: maximum seconds to wait for the remote process group to
                     exit after receiving SIGTERM (default 10 s).
        """
        wait_iterations = max(1, int(timeout / 0.1))
        if self.pgid is not None:
            # kill -- -<PGID> targets the whole process group.
            self.host.shell(f"kill -- -{self.pgid}", module_ignore_errors=True)
            # SIGTERM wait loop — break as soon as the group leader is gone.
            self.host.shell(
                f"for _ in $(seq 1 {wait_iterations}); do "
                f"kill -0 {self.pgid} 2>/dev/null || break; "
                f"sleep 0.1; "
                f"done",
                module_ignore_errors=True,
            )
            # SIGKILL fallback — emit a sentinel so the warning below knows
            # whether the escalation actually fired.
            kill_check = self.host.shell(
                f"if kill -0 {self.pgid} 2>/dev/null; then "
                f"  kill -9 -- -{self.pgid} 2>/dev/null; echo killed; "
                f"else "
                f"  echo exited; "
                f"fi",
                module_ignore_errors=True,
            )
            if "killed" in (kill_check.get("stdout") or ""):
                logger.warning(
                    "Port %s: background EEPROM reader PGID %d ignored "
                    "SIGTERM for %.1fs; escalated to SIGKILL",
                    self.port, self.pgid, timeout,
                )
        fail_result = self.host.shell(
            f"cat {self.fail_file} 2>/dev/null || echo 0",
            module_ignore_errors=True,
        )
        total_result = self.host.shell(
            f"cat {self.total_file} 2>/dev/null || echo 0",
            module_ignore_errors=True,
        )
        # Best-effort cleanup of this reader's /tmp files.  The session-scoped
        # cleanup fixture in conftest.py picks up anything we miss (e.g. when
        # pytest is SIGKILL'd before we reach join()).
        self.host.shell(
            f"rm -f {self.fail_file} {self.total_file} {self.pgid_file}",
            module_ignore_errors=True,
        )
        try:
            self.fail_count = int((fail_result.get('stdout') or '0').strip())
        except (TypeError, ValueError):
            self.fail_count = 0
        try:
            self.total_count = int((total_result.get('stdout') or '0').strip())
        except (TypeError, ValueError):
            self.total_count = 0


def test_cdb_background_mode_support_test(duthost, port_attributes_dict):
    """Verify CMIS CDB background mode hardware capability against inventory configuration.

    Prerequisites per port (both must be satisfied or the port is silently skipped):
    - EEPROM_ATTRIBUTES: cmis_active_optical = True  (non-DAC CMIS module)
    - EEPROM_ATTRIBUTES: cdb_background_mode_supported is defined (True or False)

    Stem-port detection (used to skip breakout sub-ports that share an EEPROM
    with their parent) comes from
    ``tests.common.platform.interface_utils.get_lport_to_first_subport_mapping``
    — a port is the stem iff it maps to itself, so no per-platform port-number
    modulus is needed.

    For qualifying stem ports, reads CMIS Page 01h at sfputil offset 0xA3
    (= CMIS global byte 163 decimal, absolute address 0xA3 in the 256-byte
    page view) using:
        sfputil read-eeprom -p <port> -n 0x01 -o 0xA3 -s 1

    Extracts bit 5 of the returned byte and validates against expected configuration:
        cdb_background_mode_supported = True  → bit 5 must be 1 (hardware supports it)
        cdb_background_mode_supported = False → bit 5 must be 0 (hardware does not)

    Aggregates all failures for reporting.

    CMIS reference:
        Page 01h (Capabilities Advertising), CMIS global byte 163 (decimal) = 0xA3, bit 5:
        CDB background mode support advertisement.
        sfputil: -n 0x01 -o 0xA3  (upper page, 0xA3 - 0x80 = 0x23 = 35 bytes from page start)
    """
    if duthost.facts.get("asic_type") == "vs":
        pytest.skip("Skipping CDB background mode verification on virtual switch testbed")

    # Stem-detection mapping resolved once — get_lport_to_first_subport_mapping
    # hits the DUT (ansible facts / sonic-db-cli), so we don't want to call it
    # per port inside the loop.
    lport_to_first = get_lport_to_first_subport_mapping(duthost)

    all_failures = []

    for port, port_attrs in port_attributes_dict.items():
        # Only test stem (parent) ports.  In a breakout deployment a single
        # physical transceiver is represented by one stem port and one or more
        # sub-ports that share the same EEPROM; running CDB reads against the
        # sub-ports is redundant and can cause false failures on some ASIC
        # drivers.  Stem == port maps to itself in the lport→first-subport
        # mapping (a port absent from the mapping is skipped defensively).
        first_subport = lport_to_first.get(port)
        if first_subport is None or first_subport != port:
            logger.debug("Port %s is a breakout sub-port (stem=%s), skipping CDB check",
                         port, first_subport)
            continue
        if not port_attrs:
            logger.debug("Port %s has no attributes, skipping", port)
            continue

        eeprom_attrs = port_attrs.get("EEPROM_ATTRIBUTES", {})

        # Prerequisite 1: port must be a non-DAC CMIS module
        if not eeprom_attrs.get("cmis_active_optical"):
            logger.debug("Port %s: cmis_active_optical is not True, skipping CDB check", port)
            continue

        # Prerequisite 2: expected CDB background mode support must be defined
        expected_cdb_bg_mode = eeprom_attrs.get("cdb_background_mode_supported")
        if expected_cdb_bg_mode is None:
            logger.debug("Port %s: cdb_background_mode_supported not defined, skipping", port)
            continue

        # Read CMIS Page 01h, CMIS global byte 163 (decimal) = 0xA3 (sfputil offset 0xA3)
        cmd = (
            f"{CMD_SFP_READ_EEPROM_SFPUTIL} -p {port}"
            f" -n 0x{CMIS_PAGE_01_CDB_CAP_PAGE:02X}"
            f" -o {CMIS_PAGE_01_CDB_CAP_OFFSET} -s 1"
        )
        result = duthost.command(cmd, module_ignore_errors=True)
        if result.get('rc', RC_FAILURE) != 0:
            all_failures.append(
                f"{port}: sfputil read-eeprom page 0x{CMIS_PAGE_01_CDB_CAP_PAGE:02X} failed "
                f"with rc={result.get('rc')}, stderr: {result.get('stderr', '')}"
            )
            continue

        stdout_lines = result.get('stdout_lines', [])
        if not stdout_lines:
            all_failures.append(
                f"{port}: sfputil read-eeprom page 0x{CMIS_PAGE_01_CDB_CAP_PAGE:02X} "
                f"returned empty output"
            )
            continue

        byte_map = parse_read_eeprom(stdout_lines)
        if not byte_map:
            all_failures.append(
                f"{port}: no parseable byte found in sfputil read-eeprom output "
                f"(page 0x{CMIS_PAGE_01_CDB_CAP_PAGE:02X}, "
                f"offset 0x{CMIS_PAGE_01_CDB_CAP_OFFSET:02X})"
            )
            continue

        # Extract bit 5 from the single returned byte
        raw_byte = next(iter(byte_map.values()))
        actual_bit = (raw_byte >> CMIS_PAGE_01_CDB_BG_MODE_BIT) & 0x01
        expected_bit = 1 if expected_cdb_bg_mode else 0

        if actual_bit != expected_bit:
            all_failures.append(
                f"{port}: CDB background mode mismatch: "
                f"expected bit {CMIS_PAGE_01_CDB_BG_MODE_BIT} = {expected_bit} "
                f"(cdb_background_mode_supported={expected_cdb_bg_mode}), "
                f"got bit {CMIS_PAGE_01_CDB_BG_MODE_BIT} = {actual_bit} "
                f"(raw byte: 0x{raw_byte:02X}, "
                f"page 0x{CMIS_PAGE_01_CDB_CAP_PAGE:02X} "
                f"offset 0x{CMIS_PAGE_01_CDB_CAP_OFFSET:02X})"
            )
        else:
            logger.debug(
                "Port %s CDB background mode verified: bit %d = %d "
                "(cdb_background_mode_supported=%s, raw byte: 0x%02X)",
                port, CMIS_PAGE_01_CDB_BG_MODE_BIT, actual_bit, expected_cdb_bg_mode, raw_byte,
            )

    if all_failures:
        pytest.fail("CDB background mode verification failures:\n" + "\n".join(all_failures))


def test_cdb_background_mode_stress_test(request, duthost, port_attributes_dict):
    """CDB background mode stress test for CMIS transceivers.

    Prerequisites per port (both must be satisfied or the port is silently skipped):
    - EEPROM_ATTRIBUTES: cmis_active_optical = True  (non-DAC CMIS module)
    - EEPROM_ATTRIBUTES: cdb_background_mode_supported = True

    For each qualifying stem port the test:
    1. Records a wall-clock timestamp watermark before the stress run begins
       (``date +%s`` on the DUT).  Subsequent dmesg scans filter by that
       timestamp via ``dmesg -T`` so a ring-buffer wrap during the run cannot
       mis-window the I2C-error scan.
    2. Starts a background thread that continuously reads the EEPROM identifier
       byte via 'sfputil read-eeprom -p <port> -n 0 -o 0 -s 1', simulating
       concurrent I2C bus traffic against the running CDB operations.
    3. Reads the CDB firmware version via 'sfputil show fwversion <port>' for
       N iterations.  N is resolved per port via this precedence:
         a. ``EEPROM_ATTRIBUTES.cdb_stress_iteration_count`` from the inventory
            (primary source of truth, see eeprom_test_plan.md CMIS TC 2);
         b. ``--cdb-stress-iters`` CLI flag (one-off override);
         c. ``DEFAULT_STRESS_TEST_ITERATIONS`` (documented default = 10).
    4. After each iteration, scans dmesg for new I2C error messages (errors,
       failures, timeouts, NACKs) emitted at-or-after the watermark.  A small
       number of transient errors is tolerated (see
       ``STRESS_TEST_I2C_ERROR_THRESHOLD``); the loop aborts early only when
       the cumulative count exceeds the threshold.
    5. Stops the background EEPROM thread (joins with a 10 s timeout).
    6. Reports a failure if the background EEPROM fail rate exceeds
       STRESS_EEPROM_MAX_FAIL_RATE (50 %), indicating structural I2C bus
       disruption.

    Expected result: all configured iterations of CDB firmware version reads
    complete successfully, AND the count of I2C kernel-log errors observed
    during the run stays at-or-below ``STRESS_TEST_I2C_ERROR_THRESHOLD`` (a
    small number of transient errors is tolerated by design).  The final
    per-port log line reports the observed I2C-error count so an operator can
    tell "0 errors" from "≤threshold errors" at a glance.

    Aggregates all failures for reporting.
    """
    if duthost.facts.get("asic_type") == "vs":
        pytest.skip("Skipping CDB background mode stress test on virtual switch testbed")

    # Stem-detection mapping resolved once — see TC12 for full rationale.
    lport_to_first = get_lport_to_first_subport_mapping(duthost)

    all_failures = []

    for port, port_attrs in port_attributes_dict.items():
        # Only test stem ports — see TC12 for the full rationale.
        first_subport = lport_to_first.get(port)
        if first_subport is None or first_subport != port:
            logger.debug("Port %s is a breakout sub-port (stem=%s), skipping stress test",
                         port, first_subport)
            continue

        if not port_attrs:
            logger.debug("Port %s has no attributes, skipping", port)
            continue

        eeprom_attrs = port_attrs.get("EEPROM_ATTRIBUTES", {})

        # Prerequisite 1: non-DAC CMIS module
        if not eeprom_attrs.get("cmis_active_optical"):
            logger.debug("Port %s: cmis_active_optical is not True, skipping", port)
            continue

        # Prerequisite 2: CDB background mode must be supported
        if not eeprom_attrs.get("cdb_background_mode_supported"):
            logger.debug(
                "Port %s: cdb_background_mode_supported is not True, skipping", port
            )
            continue

        # Per-port iteration count.  Lookup order (per reviewer guidance):
        #   1. EEPROM_ATTRIBUTES.cdb_stress_iteration_count from the inventory
        #      (primary source of truth, see eeprom_test_plan.md CMIS TC 2).
        #   2. ``--cdb-stress-iters`` CLI flag (one-off override).
        #   3. ``DEFAULT_STRESS_TEST_ITERATIONS`` (documented default = 10).
        iterations = eeprom_attrs.get(
            "cdb_stress_iteration_count",
            request.config.getoption("--cdb-stress-iters", DEFAULT_STRESS_TEST_ITERATIONS),
        )

        logger.info(
            "Port %s: starting CDB background mode stress test (%d iterations)",
            port, iterations,
        )

        # ------------------------------------------------------------------ #
        # Step 1 – Capture a timestamp watermark before the stress test       #
        # begins. ``date +%s`` on the DUT is the only state we need — every  #
        # dmesg scan below filters by 'epoch ≥ start_epoch', which is robust #
        # against ring-buffer wraps and concurrent ``dmesg -c`` invocations  #
        # (both of which would invalidate a line-number watermark).           #
        # ------------------------------------------------------------------ #
        ts_result = duthost.shell("date +%s", module_ignore_errors=True)
        try:
            start_epoch = int(ts_result.get('stdout_lines', ['0'])[0].strip())
        except (ValueError, IndexError):
            start_epoch = 0

        # ------------------------------------------------------------------ #
        # Step 2 – Start the module-level _RemoteBgReader.  The bash loop    #
        # runs on the DUT in a fresh process group (via setsid); join() can  #
        # signal the whole group so an in-flight sfputil child never         #
        # outlives bash.  Final counters live as attributes on the reader    #
        # object — no mutable-list trickery needed.                          #
        # ------------------------------------------------------------------ #
        bg_reader = _RemoteBgReader(duthost, port)
        bg_reader.start()
        # If start() never captured a PGID (shell rc!=0 or pgid_file never
        # appeared), the stress test would otherwise run a "stress" loop with
        # zero background load — defeating the test's purpose.  Treat as a
        # per-port failure and move on.
        if bg_reader.pgid is None:
            all_failures.append(
                f"{port}: failed to start background EEPROM reader "
                f"(no PGID captured); stress traffic would be absent — skipping port"
            )
            continue

        port_failures = []

        # Cumulative I2C error count across all iterations for this port.
        # We tolerate a small number of transient errors (see STRESS_TEST_I2C_ERROR_THRESHOLD)
        # before aborting the loop — a single spurious kernel message should not
        # fail an otherwise healthy stress run.
        #
        # The dmesg scan below re-tails from the watermark every iteration, so
        # each scan returns every error seen since the watermark — not just
        # what's new since the previous iteration.  Without de-dup the same
        # line would be counted N times and the threshold would trip almost
        # immediately on a single transient error.
        #
        # The seen-set also makes the count robust against a dmesg ring-buffer
        # wrap mid-test: even if old errors fall out of dmesg between scans,
        # the seen-set retains them so the cumulative count never shrinks.
        cumulative_i2c_errors = []
        seen_i2c_errors = set()

        try:
            # ------------------------------------------------------------------ #
            # Step 3 – CDB firmware version read loop                            #
            # ------------------------------------------------------------------ #
            for iteration in range(1, iterations + 1):
                logger.debug(
                    "Port %s: CDB stress iteration %d/%d",
                    port, iteration, iterations,
                )

                cmd = f"{CMD_SFP_FWVERSION_SFPUTIL} {port}"
                result = duthost.command(cmd, module_ignore_errors=True)
                if result.get('rc', RC_FAILURE) != 0:
                    port_failures.append(
                        f"Iteration {iteration}/{iterations}: "
                        f"sfputil show fwversion failed with rc={result.get('rc')}, "
                        f"stderr: {result.get('stderr', '')}"
                    )

                # -------------------------------------------------------------- #
                # Step 4 – Check kernel dmesg for new I2C errors                 #
                # dmesg -T emits human-readable timestamps in '[Mon Jan  1       #
                # 12:34:56 2026]' form.  We re-parse each line's timestamp with  #
                # ``date -d`` and keep only those at-or-after ``start_epoch``,   #
                # so a ring-buffer wrap or concurrent ``dmesg -c`` during the    #
                # run cannot misalign the scan.  Errors strictly older than the  #
                # watermark are silently filtered.                                #
                # '|| true' ensures the shell command always exits 0 so that     #
                # module_ignore_errors=True is sufficient and grep's exit-1-on-  #
                # no-match never looks like a command failure.                   #
                # -------------------------------------------------------------- #
                dmesg_check = duthost.shell(
                    "sudo dmesg -T 2>&1 | "
                    "grep -iE 'i2c.*(error|fail|timeout|nack)|(error|fail).*i2c' | "
                    "awk -v start=" + str(start_epoch) + " '"
                    "match($0, /\\[([A-Za-z]+ +[A-Za-z]+ +[0-9]+ +[0-9:]+ +[0-9]+)\\]/, m) {"
                    " cmd = \"date -d \\\"\" m[1] \"\\\" +%s 2>/dev/null\";"
                    " cmd | getline ts; close(cmd);"
                    " if (ts != \"\" && ts+0 >= start+0) print $0"
                    "}' || true",
                    module_ignore_errors=True,
                )
                new_i2c_errors = [
                    ln for ln in dmesg_check.get('stdout_lines', []) if ln.strip()
                ]
                if new_i2c_errors:
                    # Only admit lines we haven't seen on any earlier iteration
                    # of this port's stress loop.  Without this filter the same
                    # error gets re-counted on every iteration (the dmesg scan
                    # is cumulative since the watermark, not iteration-delta).
                    truly_new = [ln for ln in new_i2c_errors if ln not in seen_i2c_errors]
                    if truly_new:
                        seen_i2c_errors.update(truly_new)
                        cumulative_i2c_errors.extend(truly_new)
                        logger.warning(
                            "Port %s: %d new I2C error(s) after iteration %d "
                            "(%d cumulative, threshold=%d)",
                            port, len(truly_new), iteration,
                            len(cumulative_i2c_errors), STRESS_TEST_I2C_ERROR_THRESHOLD,
                        )
                        if len(cumulative_i2c_errors) > STRESS_TEST_I2C_ERROR_THRESHOLD:
                            port_failures.append(
                                f"I2C kernel errors exceeded threshold "
                                f"({len(cumulative_i2c_errors)} > {STRESS_TEST_I2C_ERROR_THRESHOLD}) "
                                f"after iteration {iteration}/{iterations}:\n    "
                                + "\n    ".join(cumulative_i2c_errors[:10])
                            )
                            logger.warning(
                                "Port %s: I2C error threshold exceeded — aborting stress loop",
                                port,
                            )
                            break

        finally:
            # ------------------------------------------------------------------ #
            # Step 5 – Stop background process group unconditionally             #
            # ------------------------------------------------------------------ #
            bg_reader.join(timeout=10)

        # ------------------------------------------------------------------ #
        # Step 6 – Evaluate background EEPROM read failure rate               #
        # ------------------------------------------------------------------ #
        total = bg_reader.total_count
        failed = bg_reader.fail_count
        fail_rate = (failed / total) if total > 0 else 0.0
        if total > 0:
            logger.info(
                "Port %s: background EEPROM reads — %d total, %d failed (%.2f%%)",
                port, total, failed, fail_rate * 100,
            )
            if fail_rate > STRESS_EEPROM_MAX_FAIL_RATE:
                port_failures.append(
                    f"Background EEPROM read failure rate too high: "
                    f"{failed}/{total} ({fail_rate * 100:.2f}%) reads failed "
                    f"(threshold: {STRESS_EEPROM_MAX_FAIL_RATE * 100:.2f}%)"
                )
        else:
            logger.warning("Port %s: background EEPROM reader made no attempts", port)

        if port_failures:
            all_failures.append(f"{port}:\n  " + "\n  ".join(port_failures))
        else:
            # Surface the observed fail-rate in the pass line too so drift below
            # the threshold is still visible at a glance.
            logger.info(
                "Port %s: CDB background mode stress test passed (%d iterations, "
                "%d/%d background EEPROM reads succeeded, fail-rate %.2f%% ≤ %.2f%%, "
                "I2C kernel errors observed: %d (≤ threshold %d))",
                port, iterations, total - failed, total,
                fail_rate * 100, STRESS_EEPROM_MAX_FAIL_RATE * 100,
                len(cumulative_i2c_errors), STRESS_TEST_I2C_ERROR_THRESHOLD,
            )

    if all_failures:
        pytest.fail(
            "CDB background mode stress test failures:\n" + "\n".join(all_failures)
        )
