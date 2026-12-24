from typer.testing import CliRunner

from rag_bench import __version__
from rag_bench.cli import app


def test_info_command_prints_version():
    result = CliRunner().invoke(app, ["info"])

    assert result.exit_code == 0
    assert __version__ in result.output
