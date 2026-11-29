"""The brand: one logo and one palette, the same everywhere."""

from __future__ import annotations

from pathlib import Path

from voxmaris import brand

PACKAGE = Path(brand.__file__).parent


def test_the_logo_is_always_the_same_and_the_v_stands_out() -> None:
    cells = brand.logo_cells()
    assert cells == brand.logo_cells()
    n = len(cells)
    bottom_of_the_v = cells[int(0.78 * n)][n // 2]
    top_corner = cells[1][1]
    assert bottom_of_the_v > 0.8  # the call is bright...
    assert top_corner < 0.3  # ...the water around it dark


def test_the_pages_carry_the_generated_logo_and_palette() -> None:
    for page in (PACKAGE / "listen_page.html", PACKAGE / "app/library.html"):
        html = page.read_text()
        assert brand.logo_svg(12).split(">", 1)[1] in html  # the logo, after its sizing attributes
        assert f"--accent:{brand.DARK['accent']}" in html
        assert f"--accent:{brand.LIGHT['accent']}" in html
        assert 'rel="icon"' in html


def test_the_shipped_logo_files_match_the_generator(tmp_path: Path) -> None:
    written = brand.write_assets(tmp_path)
    assert {p.name for p in written} >= {"logo.svg", "logo-small.svg", "favicon.ico"}
    assert (tmp_path / "logo.svg").read_text() == (PACKAGE / "assets/logo.svg").read_text()


def test_magma_runs_from_black_to_cream() -> None:
    assert brand.magma(0.0) == (0, 0, 4)
    assert brand.magma(1.0) == brand.rgb("#fcfdbf")
    assert brand.hex_colour(brand.magma(0.5)) == "#b5367a"


def test_the_logo_command_writes_the_files(tmp_path: Path, monkeypatch: object) -> None:
    import runpy  # noqa: PLC0415
    import sys  # noqa: PLC0415

    folder = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["brand", str(folder)])  # type: ignore[attr-defined]
    runpy.run_module("voxmaris.brand", run_name="__main__")
    assert (folder / "logo.svg").is_file() and (folder / "logo-512.png").is_file()
    assert brand.magma(2.0) == brand.magma(1.0)  # louder than loudest is still the top colour
