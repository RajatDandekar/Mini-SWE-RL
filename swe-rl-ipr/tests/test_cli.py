"""Tests for ipr.cli — the command-line entry point."""

from __future__ import annotations

import pytest

from ipr.cli import build_parser, main


def test_build_parser_registers_subcommands():
    parser = build_parser()
    # parse a known subcommand and confirm it binds a handler function
    args = parser.parse_args(["demo"])
    assert args.cmd == "demo"
    assert callable(args.fn)

    # train carries its tunable knobs with sane defaults
    targs = parser.parse_args(["train"])
    assert targs.rounds == 60 and targs.group == 12

    # a subcommand is required
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_ipr_demo_returns_zero(capsys):
    rc = main(["demo"])
    assert rc == 0
    # the demo prints the magic-moment table
    out = capsys.readouterr().out
    assert "cheats caught by IPR" in out
