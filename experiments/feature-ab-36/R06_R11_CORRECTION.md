# Correction: R06, R11 and R12 identities in Feature A/B 36

The completed artifacts, not the earlier historical label, are authoritative.

| Registry ID | Exact successful generator | Width | Status in B-252 |
|---|---|---:|---|
| R06 | `GROUP_PCA_PRICE`: four train-only z-scored price groups, four PCA components each | 16 | included |
| R11 | `MICRO4_EVENTS`: six event fields per group | 24 | excluded |
| R12 | `GROUP_PCA_VOLUME`: four train-only z-scored volume groups, three PCA components each | 12 | included |

The prior R06/MICRO4-events identification was incorrect.  No historic
24-column event reconstruction is used in the combined experiment, and none
of the completed single-family metrics are altered.  Source of truth is
`src/hft/features/feature_ab36.py` and the ordered schemas persisted in the
completed R06, R11 and R12 artifacts.
