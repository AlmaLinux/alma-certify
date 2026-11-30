"""The NVMe smart-log check, across the shapes nvme-cli prints it in.

The regression: nvme-cli 2.11 and 2.12 always print critical_warning as a
decoded object rather than an int, and AlmaLinux 9.6 and 10.0 ship 2.11. A
healthy drive reported {"value": 0, "available_spare": 0, ...} and the check
failed it because the object was not literally 0. Other 2.x releases print the
object only under -H or -v.

Also: a controller whose log could not be read was skipped silently, so a run
where no controller answered passed having checked nothing. That is now an error.
"""

import json

import pytest

from alma_certify import procutil
from alma_certify.config import Config
from alma_certify.registry import RunContext
from alma_certify.result import Status
from alma_certify.validate.storage import NvmeErrorLog


def decoded(value):
    """critical_warning as nvme-cli 2.11 prints it."""
    return {
        "value": value,
        "available_spare": value & 1,
        "temp_threshold": (value & 2) >> 1,
        "reliability_degraded": (value & 4) >> 2,
        "ro": (value & 8) >> 3,
        "vmbu_failed": (value & 0x10) >> 4,
        "pmr_ro": (value & 0x20) >> 5,
    }


def smart_log(critical_warning=0, media_errors=0, **extra):
    log = {
        "critical_warning": critical_warning,
        "temperature": 310,
        "avail_spare": 100,
        "spare_thresh": 10,
        "percent_used": 1,
        "media_errors": media_errors,
        "num_err_log_entries": 0,
    }
    log.update(extra)
    return log


@pytest.fixture
def ctx(tmp_path):
    summary = {"disks": [
        {"name": "nvme0n1", "transport": "nvme"},
        {"name": "nvme1n1", "transport": "nvme"},
    ]}
    context = RunContext(Config.load("/nonexistent"), str(tmp_path),
                         inventory={"summary": summary})
    context.log = lambda msg: None
    return context


def run_with(ctx, logs):
    """Run the check with each controller answering its log from `logs`."""
    seen = []

    def cmd(argv, timeout=None, artifact=None, check=False):
        assert argv[:2] == ["nvme", "smart-log"], argv
        ctrl = argv[2].rsplit("/", 1)[-1]
        seen.append(ctrl)
        out = logs[ctrl]
        if isinstance(out, procutil.CmdResult):
            return out
        return procutil.CmdResult(argv=list(argv), returncode=0, stderr="",
                                  stdout=out if isinstance(out, str) else json.dumps(out))

    ctx.cmd = cmd
    result = NvmeErrorLog().run(ctx)
    assert seen == ["nvme0", "nvme1"]
    return result


# --- healthy drives pass, whatever nvme-cli version printed the log ----------

@pytest.mark.parametrize("warning", [0, decoded(0)], ids=["int", "decoded-object"])
def test_a_healthy_drive_passes(ctx, warning):
    result = run_with(ctx, {"nvme0": smart_log(warning), "nvme1": smart_log(warning)})
    assert result.status == Status.PASS, result.reason


def test_the_exact_log_from_the_el10_report_passes(ctx):
    """The critical_warning object from the failed catalog run, verbatim."""
    reported = {"value": 0, "available_spare": 0, "temp_threshold": 0,
                "reliability_degraded": 0, "ro": 0, "vmbu_failed": 0, "pmr_ro": 0}
    result = run_with(ctx, {"nvme0": smart_log(reported), "nvme1": smart_log(reported)})
    assert result.status == Status.PASS, result.reason


@pytest.mark.parametrize("media_errors", [0, 0.0, "0"])
def test_media_error_counter_shapes_all_read_as_zero(ctx, media_errors):
    log = smart_log(0, media_errors)
    result = run_with(ctx, {"nvme0": log, "nvme1": log})
    assert result.status == Status.PASS, result.reason


# --- real warnings still fail, in either shape -------------------------------

@pytest.mark.parametrize("shape", [int, decoded], ids=["int", "decoded-object"])
def test_a_set_warning_bit_fails_and_names_the_bit(ctx, shape):
    result = run_with(ctx, {"nvme0": smart_log(shape(0)),
                            "nvme1": smart_log(shape(0x04))})
    assert result.status == Status.FAIL
    assert "nvme1" in result.reason and "nvme0" not in result.reason
    assert "0x04" in result.reason
    assert "reliability_degraded" in result.reason


def test_several_bits_and_a_reserved_bit_are_all_reported(ctx):
    result = run_with(ctx, {"nvme0": smart_log(decoded(0x49)),
                            "nvme1": smart_log(0)})
    assert result.status == Status.FAIL
    assert "available_spare" in result.reason
    assert "read_only" in result.reason
    assert "reserved bits 0x40" in result.reason


def test_media_errors_fail(ctx):
    result = run_with(ctx, {"nvme0": smart_log(decoded(0), 3), "nvme1": smart_log(0)})
    assert result.status == Status.FAIL
    assert "nvme0: media_errors=3" in result.reason


# --- a shape we cannot read is a test error, not a disk verdict --------------

@pytest.mark.parametrize("warning", [
    {"available_spare": 0},  # an object without the raw value
    "unknown",
    [0],
    True,
], ids=["object-without-value", "word", "list", "bool"])
def test_an_unreadable_critical_warning_is_an_error_not_a_failure(ctx, warning):
    result = run_with(ctx, {"nvme0": smart_log(warning), "nvme1": smart_log(0)})
    assert result.status == Status.ERROR
    assert "nvme0" in result.reason and "critical_warning" in result.reason


def test_a_real_failure_outranks_an_unreadable_log(ctx):
    result = run_with(ctx, {"nvme0": smart_log("unknown"),
                            "nvme1": smart_log(decoded(0x08))})
    assert result.status == Status.FAIL
    assert "read_only" in result.reason


# --- a controller that never answered is not a checked controller ------------

def failed(stdout="", stderr="", returncode=1, timed_out=False):
    return procutil.CmdResult(argv=["nvme", "smart-log"], returncode=returncode,
                              stdout=stdout, stderr=stderr, timed_out=timed_out)


def denied(ctrl):
    """nvme-cli 2.x with -o json, run without root: exit 1, the error as JSON."""
    return failed(stdout='{\n  "error":"/dev/%s: Permission denied"\n}\n' % ctrl)


def test_no_controller_answering_is_an_error_not_a_pass(ctx):
    result = run_with(ctx, {"nvme0": denied("nvme0"), "nvme1": denied("nvme1")})
    assert result.status == Status.ERROR
    assert result.reason.startswith("NVMe health not checked:")
    assert "nvme0: nvme smart-log failed: /dev/nvme0: Permission denied" in result.reason
    assert "nvme1: nvme smart-log failed: /dev/nvme1: Permission denied" in result.reason


def test_one_unanswered_controller_keeps_the_others_pass_from_counting(ctx):
    result = run_with(ctx, {"nvme0": smart_log(decoded(0)), "nvme1": denied("nvme1")})
    assert result.status == Status.ERROR
    assert "nvme1" in result.reason and "nvme0" not in result.reason


@pytest.mark.parametrize("res, said", [
    (failed(stderr="smart-log: Inappropriate ioctl for device\n"),
     "nvme smart-log failed: smart-log: Inappropriate ioctl for device"),
    (failed(returncode=2), "nvme smart-log failed: exit status 2"),
    (failed(returncode=0, stdout='{"error":"nvme0: Resource temporarily unavailable"}'),
     "nvme smart-log failed: nvme0: Resource temporarily unavailable"),
    (failed(returncode=0, timed_out=True), "nvme smart-log timed out"),
    (failed(returncode=0, stdout="Smart Log for NVME device:nvme0\n"),
     "nvme smart-log printed no JSON log"),
    (failed(returncode=0, stdout="[]"), "nvme smart-log printed no JSON log"),
    (failed(returncode=0, stdout=json.dumps({"temperature": 310, "media_errors": 0})),
     "no critical_warning in the log"),
    (failed(returncode=0, stdout=json.dumps({"critical_warning": 0})),
     "no media_errors in the log"),
], ids=["stderr", "bare-exit", "error-json-exit-0", "timeout", "text-not-json", "not-an-object",
        "no-critical-warning", "no-media-errors"])
def test_each_way_of_not_answering_is_an_error_that_says_why(ctx, res, said):
    result = run_with(ctx, {"nvme0": res, "nvme1": smart_log(0)})
    assert result.status == Status.ERROR
    assert "nvme0: " + said in result.reason


def test_a_real_failure_outranks_an_unanswered_controller(ctx):
    result = run_with(ctx, {"nvme0": denied("nvme0"),
                            "nvme1": smart_log(0, media_errors=5)})
    assert result.status == Status.FAIL
    assert "nvme1: media_errors=5" in result.reason


def test_a_controller_is_read_once_however_many_namespaces_it_has(ctx):
    ctx.inventory["summary"]["disks"].insert(
        1, {"name": "nvme0n2", "transport": "nvme"})
    result = run_with(ctx, {"nvme0": denied("nvme0"), "nvme1": smart_log(0)})
    assert result.status == Status.ERROR
    assert result.reason.count("nvme0: nvme smart-log") == 1
