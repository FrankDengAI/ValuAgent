from __future__ import annotations

from pathlib import Path

from valuagent.analysis import defect_gallery, heatmap, lollipop, parallel_coords, reliability, tsne_viz


def main() -> None:
    out = Path("outputs/figures")
    out.mkdir(parents=True, exist_ok=True)
    import numpy as np

    rng = np.random.default_rng(0)
    zf = rng.normal(size=(400, 32))
    zc = rng.normal(size=(400, 32))
    g = rng.integers(0, 4, size=(400,))
    tsne_viz.render_tsne_ddvr(zf, zc, g, out / "fig2_tsne.png")
    parallel_coords.render_parallel_coordinates(
        ["B5", "B10", "ValuAgent"],
        rng.uniform(0.5, 1.0, size=(3, 5)),
        ["Acc1", "Bnd", "MAE", "ECE", "Cons"],
        out / "fig3_parallel.png",
    )
    heatmap.render_gain_heatmap(rng.uniform(-0.2, 0.4, size=(4, 5)), [f"B{k}" for k in range(1, 5)], list("ABCDE"), out / "fig4_heatmap.png")
    lollipop.render_boundary_ablation_lollipop(["w/o VCCI", "w/o DDVR", "w/o UCGB"], np.array([9.6, 7.4, 2.5]), out / "fig5_lollipop.png")
    reliability.render_reliability_diagram(np.linspace(0, 1, 15), np.linspace(0, 1, 15) ** 1.1, out / "fig7_reliability.png")
    defect_gallery.render_appendix_defect_gallery(out_path=out / "figA1_gallery.png")
    print("wrote:", out)


if __name__ == "__main__":
    main()
