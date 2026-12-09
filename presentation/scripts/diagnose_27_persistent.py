#!/usr/bin/env python
"""Slide 27, tracking failure 2022:3800: why did the track survive 8 days?  Read only.

From the 2022 identity run tracking tables (03_tracking/data/tables):
  live_tracking_states.csv        per image: state, tracked_cpa, front_radius, radial_displacement
  normalized_candidate_scores.csv per image: C, A, K, D, candidate_score, outcome
for track 3800 it prints, per day: images, OBSERVED / PREDICTED_ONLY counts, median front
radius (R_sun via observation_geometry), median radial displacement per image (px), and the
medians of C, A, K, D and the candidate score; and over the whole track: the share of images
with |radial displacement| < 1 px, and the share of accepted candidates with K = 1.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path.home()
RUN = HOME / "stereo_cor2_e12/runs/e12_2022_identity_002"
TAB = RUN / "stage_runs/03_05_tracking_association_gates/03_tracking/data/tables"
TRACK = 3800


def main():
    st = pd.read_csv(TAB / "live_tracking_states.csv", low_memory=False)
    st = st[st.track_id.eq(TRACK)].copy()
    sc = pd.read_csv(TAB / "normalized_candidate_scores.csv", low_memory=False)
    sc = sc[sc.track_id.eq(TRACK) & sc.selected_rejected_outcome.eq("ACCEPTED")].copy()
    geo = pd.read_csv(RUN / "stage_runs/08_catalog/08_catalog/data/tables/observation_geometry.csv").set_index("pair_index")
    st["front_rsun"] = st.front_radius / geo.rsun_px.reindex(st.pair_index).to_numpy()
    st["day"] = pd.to_datetime(st.timestamp, format="mixed").dt.strftime("%m-%d")
    sc["day"] = pd.to_datetime(sc.timestamp, format="mixed").dt.strftime("%m-%d")
    print("states:", st.state.value_counts().to_dict())
    print("birth: r_min px", st.birth_r_min_px.iloc[0], " birth CPA", round(float(st.original_birth_cpa.iloc[0]), 1))
    a = st.groupby("day").agg(images=("pair_index", "size"),
                              observed=("state", lambda s: int((s == "OBSERVED").sum())),
                              cpa=("tracked_cpa", "median"), front_rsun=("front_rsun", "median"),
                              radial_disp_px=("radial_displacement", "median"))
    b = sc.groupby("day")[["C", "A", "K", "D", "candidate_score"]].median()
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(a.join(b).to_string())
    obs = st[st.state.eq("OBSERVED")]
    print(f"OBSERVED images with |radial displacement| < 1 px: {(obs.radial_displacement.abs() < 1).mean():.1%} of {len(obs)}")
    print(f"accepted candidates with K = 1: {(sc.K >= 0.999).mean():.1%} of {len(sc)}; median score {sc.candidate_score.median():.3f}")
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
