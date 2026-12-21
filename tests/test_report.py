from __future__ import annotations

from offcourse.report import (
    build_plots,
    importance_plot,
    render_report,
    save_png,
    timeline_plot,
    trajectory_gallery,
    write_report,
)


def test_plots_are_real_pngs(trained, tiny_dataset, tmp_path) -> None:
    plots = build_plots(tiny_dataset, trained.bundle, trained.results)
    assert set(plots) == {"hero", "timeline", "confusion", "importance"}
    for name, data in plots.items():
        assert data.startswith(b"\x89PNG\r\n\x1a\n"), f"{name} is not a PNG"
        assert len(data) > 5_000

    path = tmp_path / "hero.png"
    save_png(plots["hero"], path)
    assert path.read_bytes() == plots["hero"]


def test_individual_plot_functions(trained, tiny_dataset) -> None:
    assert trajectory_gallery(tiny_dataset).startswith(b"\x89PNG")
    assert timeline_plot(tiny_dataset, trained.bundle).startswith(b"\x89PNG")
    assert importance_plot(trained.results).startswith(b"\x89PNG")


def test_report_is_self_contained_and_escaped(trained, tiny_dataset, tmp_path) -> None:
    plots = build_plots(tiny_dataset, trained.bundle, trained.results)
    results = dict(trained.results)
    results["dataset"] = tiny_dataset.summary()
    html_text = render_report(
        results,
        plots,
        dataset_summary=results["dataset"],
        title="<script>alert(1)</script>",
    )
    assert "<script>" not in html_text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_text
    assert html_text.count("data:image/png;base64,") == 4
    assert "http://" not in html_text
    assert "https://" not in html_text
    assert "<img" in html_text
    assert "UAV trajectory anomaly report" in html_text
    assert "Supervised macro-F1" in html_text
    assert "gps_spoofing" in html_text

    path = tmp_path / "report.html"
    write_report(path, html_text)
    assert path.read_text(encoding="utf-8") == html_text
