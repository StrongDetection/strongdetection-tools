import json
import uuid

import pytest

from strongdetection_tools import get_logger


def _name():
    return f"t.{uuid.uuid4().hex}"


def _lines(capsys):
    return capsys.readouterr().out.strip().splitlines()


def test_default_is_the_text_format(capsys, monkeypatch):
    monkeypatch.delenv("LOG_FORMAT", raising=False)
    get_logger(_name()).info("hello")
    assert "| INFO     |" in _lines(capsys)[0]


def test_json_with_static_fields_and_extra(capsys):
    log = get_logger(_name(), fmt="json", fields={"run_id": "r1"})
    log.info("tile %s done", "KIDS_0.0_-28.2", extra={"objects": 3})
    event = json.loads(_lines(capsys)[0])
    assert event["message"] == "tile KIDS_0.0_-28.2 done"
    assert (event["run_id"], event["objects"], event["level"]) == ("r1", 3, "INFO")


def test_json_keeps_the_traceback_on_one_line(capsys):
    log = get_logger(_name(), fmt="json")
    try:
        1 / 0
    except ZeroDivisionError:
        log.exception("failed")
    lines = _lines(capsys)
    assert len(lines) == 1 and "ZeroDivisionError" in json.loads(lines[0])["exception"]


def test_logfmt_quotes_values_with_spaces(capsys):
    get_logger(_name(), fmt="logfmt", fields={"tile": "a"}).info("two words")
    line = _lines(capsys)[0]
    assert 'message="two words"' in line and "tile=a" in line


def test_format_from_environment_and_custom_string(capsys, monkeypatch):
    monkeypatch.setenv("LOG_FORMAT", "%(levelname)s %(run_id)s %(message)s")
    get_logger(_name(), fields={"run_id": "r7"}).warning("x")
    assert _lines(capsys) == ["WARNING r7 x"]


def test_second_call_updates_format_without_new_handlers(capsys):
    name = _name()
    get_logger(name, fmt="text")
    log = get_logger(name, fmt="json", fields={"worker": 2})
    log.info("once")
    lines = _lines(capsys)
    assert len(lines) == 1 and json.loads(lines[0])["worker"] == 2


def test_unknown_format_is_an_error():
    with pytest.raises(ValueError, match="unknown log format"):
        get_logger(_name(), fmt="xml")
