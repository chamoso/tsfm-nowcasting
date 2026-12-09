from src.experiments.figure_overview import figure_f1_overview


def test_overview_figure_renders(tmp_path):
    figure_f1_overview(tmp_path)
    assert (tmp_path / "F1_overview.pdf").stat().st_size > 10000
    assert (tmp_path / "F1_overview.png").exists()
