"""Mohr-Coulomb failure analysis + NPWGD pore-pressure / salinity context."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from usgs_npwgd.duckdb_io import require_db
from usgs_npwgd.reporting import log_dataframe
from usgs_npwgd.runner import npwgd_fetch
from usgs_npwgd.tutorial_config import load_config

logger = logging.getLogger(__name__)


def mohr_coulomb_check(stress: pd.DataFrame, cohesion: float, phi_deg: float) -> pd.DataFrame:
    phi = np.radians(phi_deg)
    k = np.tan(np.pi / 4 + phi / 2) ** 2
    eff_s3 = stress["sigma3_MPa"] - stress["pore_pressure_MPa"]
    eff_s1 = stress["sigma1_MPa"] - stress["pore_pressure_MPa"]
    s1_crit = eff_s3 * k + 2 * cohesion * np.tan(np.pi / 4 + phi / 2)
    return stress.assign(effective_sigma1=eff_s1, effective_sigma3=eff_s3, fails=eff_s1.ge(s1_crit))


def main() -> None:
    cfg = load_config(Path(__file__))
    cfg.configure_logging()
    require_db()

    stress = pd.read_csv(cfg.data_path("stress"))
    rock = pd.read_csv(cfg.data_path("rock")).iloc[0]

    logger.info("=== %s ===", cfg.run.get("title", "Geomechanics"))
    log_dataframe(
        "Mohr-Coulomb check",
        mohr_coulomb_check(stress, rock["cohesion_MPa"], rock["friction_angle_deg"])[
            ["case", "effective_sigma1", "effective_sigma3", "fails"]
        ],
    )
    shale_df = npwgd_fetch(cfg)
    shale = shale_df.iloc[0]
    log_dataframe("NPWGD shale fluids (context)", shale_df)
    for mult in (1.0, 1.25, 1.5):
        stressed = stress.copy()
        stressed["pore_pressure_MPa"] = stress["pore_pressure_MPa"] * mult
        n_fail = int(mohr_coulomb_check(stressed, rock["cohesion_MPa"], rock["friction_angle_deg"])["fails"].sum())
        logger.info(
            "Pore-pressure sensitivity (×%.2f, shale TDS≈%.0f mg/L): %d/%d cases fail Mohr-Coulomb",
            mult,
            float(shale.get("mean_TDS", 0)),
            n_fail,
            len(stress),
        )


if __name__ == "__main__":
    main()
